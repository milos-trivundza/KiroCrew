"""Layer 1 -- Pumble as a concrete :class:`MessagingTransport`.

Wraps the low-level :class:`PumbleClient` in the channel-neutral transport
contract, so the Pumble channel rides the shared ``TurnDriver`` (credential and
exfil redaction + tool-approval ladder + SEL audit) instead of a hand-rolled
turn loop.

Dependency direction is ``pumble -> messaging`` (allowed); the neutral
``messaging`` package never imports ``pumble``.

Security: :meth:`authorize` is **deny-by-default** and owner-only. A Pumble app
is reachable by every member of the workspace it is installed in, so an empty
``allowed_user_ids`` MUST authorize nobody (fail closed), never everybody.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from kiro_crew.messaging.transport import (
    ConfiguredChannelTarget,
    InboundMessage,
    MessagingTransport,
    TransportCapabilities,
)
from kiro_crew.pumble.client import PUMBLE_CHUNK_LIMIT, PumbleClient, PumbleInbound
from kiro_crew.sel import sel

logger = logging.getLogger(__name__)

# How many ``user_id -> conversation_id`` pairings to remember from observed
# inbound DMs. Pumble's REST surface for opening a DM is not pinned, so the only
# way this transport learns a peer's conversation is by having been messaged by
# them. Bounded because an unbounded map on a long-lived gateway is a leak.
_DM_MAP_LIMIT = 256

# Pumble's capabilities, declared against what THIS code does rather than what
# the platform could support -- the capability ledger is a contract other layers
# are entitled to trust, so an aspirational flag here becomes a bug elsewhere.
#
# threads=True is earned: send_message forwards the thread root, receive()
# populates InboundMessage.thread_id from it, and a reply therefore lands in the
# same Pumble thread it came from.
#
# supports_session_resume=False because inbound derives its session key from the
# route alone and never resolves the dashboard mirror binding; declaring it would
# promise a two-way link whose replies silently start a separate session.
PUMBLE_CAPABILITIES = TransportCapabilities(
    threads=True,
    max_message_chars=PUMBLE_CHUNK_LIMIT,
    # Earned, not aspirational: the renderer posts an `actions` block for the
    # approval prompt, the Stop control and the [OPTIONS:] trailer.
    rich_blocks=True,
    # The trailer's choices are rendered as real buttons. This number and that
    # rendering are ONE decision: render_options_as_text keeps only the body half
    # of apply_options_cap, so a non-zero cap with no button rendering would make
    # the options silently disappear from the reply instead of degrading to text.
    max_buttons=10,
    # Status reactions on the triggering message (👀 while working, ✅ when done).
    reactions=True,
    supports_proactive_send=True,
    supports_session_resume=False,
    returns_message_id=True,
)


@dataclass
class PumbleInboundMessage(InboundMessage):
    """Inbound message carrying the raw Pumble message id and its blocks.

    Pumble-local: the neutral ``InboundMessage`` stays unchanged and consumers
    read these via ``getattr(msg, "message_id", "")`` / ``getattr(msg, "blocks", [])``.

    ``blocks`` is carried because that is where a MENTION lives: Pumble encodes one
    as ``{"type": "user", "user_id": ...}`` nested in the rich-text tree, and that
    is the only place it reliably appears -- the wire's own ``md`` direct-mention
    list can be empty on a message that does mention a user, so it is not read at
    all.

    ``member_ids`` is the conversation's member list (wire ``u``). It is carried
    because it is the only thing that distinguishes a DM the bot is IN from a DM
    between two other people, which Pumble delivers identically -- an app receives
    a message event because an AUTHORIZING USER is a recipient, not because the bot
    is in the channel.
    """

    message_id: str = ""
    blocks: list[Any] = dataclass_field(default_factory=list)
    member_ids: tuple[str, ...] = ()


# A dispatch callback consumes a normalized, already-authorized message and
# drives a turn. The gateway supplies the real implementation.
DispatchFn = Callable[[InboundMessage], Awaitable[None]]


class PumbleTransport(MessagingTransport):
    """Concrete Pumble transport over the low-level ``PumbleClient``."""

    channel_type = "pumble"

    def __init__(
        self,
        client: PumbleClient,
        *,
        allowed_user_ids: Iterable[str] = (),
        dispatch: DispatchFn | None = None,
        interaction_dispatch: Callable[[Any], Awaitable[None]] | None = None,
    ) -> None:
        self._client = client
        # Deny-by-default: freeze the allow-list as strings (matching
        # InboundMessage.user_id) so it cannot mutate under an in-flight decision.
        self._allowed: frozenset[str] = frozenset(str(u) for u in allowed_user_ids if str(u))
        self._dispatch = dispatch
        self._interaction_dispatch = interaction_dispatch
        # Insertion-ordered so the oldest pairing is the one evicted.
        self._dm_conversations: OrderedDict[str, str] = OrderedDict()
        self.capabilities = PUMBLE_CAPABILITIES

    @property
    def client(self) -> PumbleClient:
        """The underlying app client (held + exposed, not hidden)."""
        return self._client

    # -- Live config --------------------------------------------------------
    def reconfigure(self, section: Any) -> None:
        """Adopt a reloaded ``pumble`` section's allow-list.

        Called by the dispatcher's config applier, so an allow-list edit from the
        dashboard, the CLI or ``$EDITOR`` takes effect on the next frame instead of
        the next restart -- including a REVOCATION, which is the case that matters.
        The frozenset is REPLACED wholesale so an in-flight authorization decision
        keeps reading one consistent set.

        Fails closed on shape: an ``allowed_user_ids`` that is not a list keeps the
        PREVIOUS set and logs at WARNING, rather than rebuilding the roster from a
        value it cannot read (the watcher already skips a section the loader marked
        degraded). A removed peer's learned DM pairing is dropped with it, so a
        proactive send cannot resolve through a route learned while they were
        allowed. Every change is SEL-audited by count rather than by id.

        Adopted BEFORE audited: ``sel()`` can raise, and an audit that ran first
        would leave a revoked id authorized until SEL recovered.
        """
        raw = getattr(section, "allowed_user_ids", None)
        if not isinstance(raw, (list, tuple)):
            logger.warning(
                "pumble: allowed_user_ids is not a list in the reloaded config; keeping "
                "the previous allow-list (%d user(s))",
                len(self._allowed),
            )
            return
        updated = frozenset(str(u) for u in raw if str(u))
        if updated == self._allowed:
            return
        previous = self._allowed
        self._allowed = updated
        for revoked in previous - updated:
            self._dm_conversations.pop(revoked, None)
        added, removed = len(updated - previous), len(previous - updated)
        logger.info("pumble: allowed_user_ids reloaded (+%d/-%d user(s))", added, removed)
        sel().log_api_access(
            caller="config",
            operation="pumble_transport.reconfigure",
            outcome="allow_list_changed",
            source="pumble",
            resources=f"added={added} removed={removed} size={len(updated)}",
        )

    # -- Tier-1 core --------------------------------------------------------
    async def send_message(
        self, conversation_id: str, content: str, thread_id: str | None = None
    ) -> str:
        return await self._client.send_message(conversation_id, content, thread_id or None)

    async def resolve_conversation(self, user_id: str) -> str:
        """Return the DM conversation for *user_id*, opening one if needed.

        The learned pairing is consulted FIRST: it costs no request, and a peer who
        just messaged the bot is the common case for a proactive reply.

        Falling back to Pumble's direct-channel endpoint is what lets a cron result
        or a subagent completion reach an allow-listed peer who has never messaged
        the bot -- previously that returned "" and the send was simply dropped.

        Only an ALLOW-LISTED peer gets a channel opened. Without that check this
        method would be a way to make the bot open a DM with any user id supplied
        to it, which is broader than the inbound side and exactly the asymmetry
        this channel is meant not to have.
        """
        uid = str(user_id)
        learned = self._dm_conversations.get(uid, "")
        if learned:
            return learned
        if uid not in self._allowed:
            sel().log_api_access(
                caller=uid or "unknown",
                operation="pumble_transport.resolve_conversation",
                outcome="denied",
                source="pumble",
            )
            return ""
        opened = await self._client.open_direct_conversation(uid)
        if opened:
            # Remember it so a burst of proactive sends costs one lookup, not one
            # per message.
            self.remember_direct_conversation(uid, opened)
        return opened

    async def fetch_history(
        self, conversation_id: str, thread_id: str | None = None
    ) -> list[InboundMessage]:
        # Sessions persist via conversation_log; this transport does not page
        # Pumble's own history.
        return []

    def configured_targets(self) -> list[ConfiguredChannelTarget]:
        """Advertise allow-listed peers as reachable.

        Every id here is already on the allow-list, and ``resolve_conversation``
        opens a DM for exactly an allow-listed peer -- consulting the learned map
        first, then falling back to ``open_direct_conversation``. So an
        allow-listed peer resolves whether or not a conversation has been seen
        from it, and reporting ``available=False`` on the unseen ones (as this
        did) contradicted the resolver: the UI showed them unusable and owner-DM
        inference skipped them, yet a proactive send would in fact reach them.

        The security property is unchanged: this only ever iterates
        ``self._allowed``, so availability is scoped to the allow-list and never
        becomes "anyone is reachable" -- the resolver still audits and denies any
        non-allow-listed id.
        """
        return [
            ConfiguredChannelTarget(
                f"user:{user_id}",
                f"Pumble DM · {user_id}",
                available=True,
            )
            for user_id in sorted(self._allowed)
        ]

    async def resolve_configured_target(self, target_id: str) -> tuple[str, str | None] | None:
        kind, separator, value = target_id.partition(":")
        if kind != "user" or not separator or value not in self._allowed:
            return None
        conversation_id = await self.resolve_conversation(value)
        if not conversation_id:
            return None
        return conversation_id, None

    # -- Outbound authorization --------------------------------------------
    def may_send_to(
        self, conversation_id: str, thread_id: str | None = None, *, principal: str = ""
    ) -> bool:
        """Re-decide a proactive send against the live roster. Fails closed.

        A Pumble conversation id is a CHANNEL id and is unrelated to the author id
        the roster holds, so the conversation cannot answer this on its own the way
        a Telegram private ``chat_id`` can. The decision therefore rests on
        *principal*, and a route that names none is refused.

        The routes that reach that refusal are a ``unified`` DM bucket, whose key
        collapses several peers by design so nothing at this seam establishes which
        one the persisted link currently points at, and a SHARED-CHANNEL route,
        whose ``forum`` key names the conversation rather than a person because its
        audience is a room. Refusing costs an unattended notice there and is the
        correct trade at a network egress boundary; the default
        ``per-channel-peer`` DM scope carries its peer in the key and is
        unaffected.
        """
        if not conversation_id:
            return False
        return bool(principal) and principal in self._allowed

    # -- Lifecycle ----------------------------------------------------------
    async def connect(self) -> None:
        await self._client.start()

    async def disconnect(self) -> None:
        await self._client.close()

    # -- Inbound adapter ----------------------------------------------------
    def authorize(self, msg: InboundMessage) -> bool:
        """Owner-only, deny-by-default. Empty allow-list authorizes nobody."""
        allowed = bool(msg.user_id) and msg.user_id in self._allowed
        if not allowed:
            # Audit ALL denials (including an empty/missing user_id) so
            # deny-by-default is observable, mirroring DiscordTransport.
            sel().log_api_access(
                caller=msg.user_id or "unknown",
                operation="pumble_transport.authorize",
                outcome="denied",
                source="pumble",
            )
        return allowed

    def remember_direct_conversation(self, user_id: str, conversation_id: str) -> None:
        """Learn a peer's DM conversation, evicting the oldest past the bound.

        Called by the DISPATCHER, not by ``receive``, and only once it has
        confirmed the conversation is a DIRECT one the bot is positively a member
        of. ``receive`` runs before that check, and Pumble delivers every message
        an authorizing user sends -- in public channels and in their DMs with
        colleagues -- so learning there let the owner's latest message anywhere
        overwrite their "DM", and a cron result or subagent completion addressed
        to the owner then posted into that conversation instead.

        Only an ALLOW-LISTED peer is recorded, so an unauthorized sender can never
        seed a pairing that a later proactive send would resolve through.
        """
        if not user_id or not conversation_id or user_id not in self._allowed:
            return
        self._dm_conversations.pop(user_id, None)
        self._dm_conversations[user_id] = conversation_id
        while len(self._dm_conversations) > _DM_MAP_LIMIT:
            self._dm_conversations.popitem(last=False)

    async def receive_interaction(self, interaction: Any) -> None:
        """Authorize a button press, then dispatch it.

        A press is a DECISION -- it can approve a tool -- so it goes through the
        SAME deny-by-default owner-only gate as a message, and is audited
        identically. Without this the press path would be authorized only by the
        host profile, and any workspace member who could see the prompt could
        press Approve.

        The press deliberately does NOT call ``remember_direct_conversation``: that map
        is what proactive sends resolve through, and a press is not evidence the
        peer opened a DM with the bot.
        """
        if self._interaction_dispatch is None:
            return
        msg = PumbleInboundMessage(
            channel_type=self.channel_type,
            user_id=getattr(interaction, "user_id", ""),
            conversation_id=getattr(interaction, "conversation_id", ""),
            text="",
            thread_id=None,
            message_id="",
        )
        if not self.authorize(msg):
            return
        await self._interaction_dispatch(interaction)

    async def receive(self, raw_envelope: Any) -> None:
        """Normalize -> authorize -> dispatch.

        The client decodes frames into ``PumbleInbound``; this adapter maps that
        onto the neutral ``InboundMessage``, enforces deny-by-default auth, and
        hands an authorized message to the turn dispatcher. A message with no text
        is dropped: there is nothing for a turn to act on.
        """
        if not isinstance(raw_envelope, PumbleInbound):
            return
        inbound = raw_envelope
        if not inbound.text:
            return
        msg = PumbleInboundMessage(
            channel_type=self.channel_type,
            user_id=inbound.user_id,
            conversation_id=inbound.conversation_id,
            text=inbound.text,
            thread_id=inbound.thread_root_id or None,
            message_id=inbound.message_id,
            blocks=list(inbound.blocks),
            member_ids=inbound.recipient_ids,
        )
        if not self.authorize(msg):
            return
        # No DM learning here: see remember_direct_conversation for why it waits
        # for the dispatcher's membership check.
        if self._dispatch is not None:
            # Received from a person: its start is FOREGROUND (kiro_crew.start_priority).
            msg.person_origin = True
            await self._dispatch(msg)
