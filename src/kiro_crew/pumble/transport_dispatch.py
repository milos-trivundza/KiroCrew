"""Full dispatch: PumbleTransport -> TurnDriver -> PumbleRenderer.

``PumbleTransport.receive()`` decodes the frame, drops the bot's own messages,
authorizes the sender, then hands a normalized ``InboundMessage`` to
:meth:`PumbleDispatcher.handle_message`, which mirrors the iMessage/Feishu shape:

    governance gate -> command intercept (/new, /compact, /help)
    -> pre-turn (busy fold / generation rotation) -> renderer
    -> drive_turn(...)           # shared redaction + approval ladder + audit
    -> post-turn persist + threshold notice   # guarded, inside drive_turn
    -> renderer.close() + session release     # in drive_turn's finally

Pumble DOES broker tool approvals in-channel. A module-level
``_APPROVALS = PendingApprovals("pumble")`` registry backs a real
``SessionApprovalDecider`` handed to ``drive_turn``, so the ``INTERACTIVE``
ladder asks rather than blanket-denies. The renderer posts an EPHEMERAL prompt
carrying Approve/Deny buttons; a press arrives as a ``BLOCK_INTERACTION`` frame
that ``transport.receive_interaction`` authorizes through the SAME
deny-by-default owner-only gate as a message BEFORE it reaches dispatch, so a
workspace member who merely saw the prompt cannot press it. The button value
carries a NONCE the renderer minted via the registry as the prompt rendered;
``resolve()`` validates that nonce BEFORE approving anything, so a press on a
prompt whose decision already resolved cannot answer a later one. A typed 1/2
answer still resolves the prompt but is no longer advertised, since the buttons
are now the affordance. ``ChannelTurn.auto_approve_session`` remains wired to
the process-global safety-override grant (the same one the dashboard toggle
drives) for the YOLO/away path; it does NOT weaken the PreToolUse gate -- the
sensitive-path keystone, the governance ceiling and the deny-list all run ahead
of that rung, so a hard deny still wins.

A typed approval answer MUST be read (``_maybe_resolve_approval``) BEFORE
``resolve_pre_turn``: the session is busy for the whole time a prompt is open,
so the busy path would otherwise fold "1"/"2" into the running turn as steering
-- the decision would never reach the registry and the tool would deny itself on
timeout instead.

Sessions are keyed on the ROUTE and the THREAD: every message is answered in a
thread (its own, or a new one under it), and each thread is a session --
``direct_topic`` in a DM, ``forum`` elsewhere. Keying every conversation on the peer
made
one agent context span the owner's DM and every channel they mentioned the bot
in -- so private DM context could be repeated into a room, a mention in one
channel was folded into a turn running in another, and approvals typed anywhere
answered a prompt raised somewhere else.

Dependency direction is ``pumble -> messaging`` (allowed).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from kiro_crew.agent_switch_command import (
    ChannelAgentPicks,
    LiveDefaultAgent,
    handle_channel_agent_command,
)
from kiro_crew.config import live
from kiro_crew.config.sections import (
    ACTIVATION_ALWAYS,
    ACTIVATION_MENTION,
    _normalize_threshold_pair,
)
from kiro_crew.history import mint_row_mid
from kiro_crew.messaging.approval import PendingApprovals, SessionApprovalDecider
from kiro_crew.messaging.commands import (
    COMPACT_ACCOUNT_CHANGED_TEXT,
    YOLO_PHRASING_PLAIN,
    compact_unsupported_backend,
    context_recycle_warning,
    cron_command_reply,
    recycle_backend,
    recycle_warning_should_send,
    run_yolo_command,
    spawn_task_reply,
    stop_running_turn,
    task_arg_reply,
)
from kiro_crew.messaging.conversation import ConversationState, reserve_new_generation
from kiro_crew.messaging.dispatch import (
    ChannelTurn,
    admit_inbound_callback,
    build_directive_consumer,
    drive_turn,
    inbound_permitted,
)
from kiro_crew.messaging.driver import APPROVAL_AUTO, APPROVAL_INTERACTIVE, APPROVAL_TRUST
from kiro_crew.messaging.inbound_spool import InboundRoute
from kiro_crew.messaging.link import (
    CHAT_TYPE_DIRECT,
    CHAT_TYPE_FORUM,
    CHAT_TYPE_PRIVATE_TOPIC,
    ChannelLink,
    build_dm_session_key,
    seed_generation,
)
from kiro_crew.messaging.pre_turn import resolve_pre_turn, settled_session_key
from kiro_crew.messaging.queue_drain import owner_token
from kiro_crew.messaging.queue_receipt import ReceiptQueue, receipt_address_key
from kiro_crew.messaging.session_trust import add_trusted_session, is_session_trusted
from kiro_crew.messaging.transport import InboundMessage
from kiro_crew.pumble.client import (
    CHANNEL_TYPE_FORBIDDEN,
    CHANNEL_TYPE_UNKNOWN,
    DIRECT_CHANNEL_TYPES,
)
from kiro_crew.pumble.commands import HELP_TEXT, STOP_COMMAND, parse_command
from kiro_crew.pumble.renderer import (
    PUMBLE_ACTION_APPROVE,
    PUMBLE_ACTION_DENY,
    PUMBLE_ACTION_OPTION,
    PUMBLE_ACTION_STOP,
    PUMBLE_ACTION_TRUST,
    PumbleOfferLedger,
    PumbleRenderer,
    chosen_option_text,
    offer_scope,
)
from kiro_crew.pumble.transport import PUMBLE_CAPABILITIES, PumbleInboundMessage
from kiro_crew.safety_override import safety_override
from kiro_crew.sel import sel
from kiro_crew.start_priority import person_priority


def _blocks_mention_user(blocks: Any, user_id: str) -> bool:
    """Whether a Pumble block tree contains a user mention of *user_id*.

    Pumble encodes a mention as ``{"type": "user", "user_id": "<id>"}`` and nests
    it inside a rich-text tree whose depth is not fixed, so this recurses over
    lists and dicts rather than assuming a shape. Pure and module-level so the
    wire assumption is unit-testable without a dispatcher.

    Only ``type == "user"`` counts. ``channel`` and ``here`` mentions are
    deliberately NOT a match: those address a room, and treating "@here" as
    addressing the bot would make it answer broadcast traffic -- exactly the
    behaviour the activation gate exists to stop.
    """
    if isinstance(blocks, dict):
        if blocks.get("type") == "user" and str(blocks.get("user_id") or "") == user_id:
            return True
        return any(_blocks_mention_user(value, user_id) for value in blocks.values())
    if isinstance(blocks, list):
        return any(_blocks_mention_user(item, user_id) for item in blocks)
    return False


if TYPE_CHECKING:
    from kiro_crew.config.loader import KiroCrewConfig
    from kiro_crew.context import ContextBuilder
    from kiro_crew.history import ConversationLog
    from kiro_crew.pumble.client import PumbleClient, PumbleInteraction
    from kiro_crew.pumble.transport import PumbleTransport
    from kiro_crew.session import SessionManager

#: A conversation's session namespace, ``(chat_type, scope)``. See ``_route``.
Route = tuple[str, str]

#: The DM chat types: full context, and the peer is the only audience.
_DM_CHAT_TYPES = (CHAT_TYPE_DIRECT, CHAT_TYPE_PRIVATE_TOPIC)

#: The thread notices and command replies go to ("" = top level). Per message,
#: because every frame is dispatched in its own task.
_REPLY_THREAD: ContextVar[str] = ContextVar("pumble_reply_thread", default="")

#: Bound on the per-thread maps below.
_THREAD_MAP_LIMIT = 512

logger = logging.getLogger(__name__)

# One registry per channel, as a module singleton, so two channels cannot collide
# on a session key that happens to match.
_APPROVALS = PendingApprovals("pumble")

# The typed approval vocabulary. Deliberately tiny and exact-match: anything else
# is an ordinary message, and treating a chatty "yes, go ahead, but skip the
# second one" as approval would approve a tool on a guess.
_APPROVE_REPLIES = frozenset(("1", "y", "yes", "approve", "ok"))
_DENY_REPLIES = frozenset(("2", "n", "no", "deny", "stop"))
_APPROVAL_NOT_PENDING = "That prompt already expired — nothing was approved. Ask again."


class _PumbleReceiptSurface:
    """One Pumble conversation's receipt bubble, with its address bound.

    Satisfies ``messaging.queue_receipt.ReceiptSurface``. Pumble has no threaded
    edit distinction -- the message id identifies the message outright -- so only
    the conversation needs binding.
    """

    label = "pumble"

    def __init__(self, client: "PumbleClient", conversation_id: str) -> None:
        self._client = client
        self._conversation_id = conversation_id
        # A Pumble message id is valid only in the conversation it was posted to,
        # so the conversation alone names the bubble's address.
        self.address_key = receipt_address_key("pumble", conversation_id)

    async def send_receipt(self, body: str) -> Any | None:
        return await self._client.send_message(self._conversation_id, body)

    async def edit_receipt(self, msg_id: Any, body: str) -> bool:
        # edit_message raises on every refusal, so returning is the edit landing.
        await self._client.edit_message(self._conversation_id, str(msg_id), body)
        return True


class PumbleDispatcher:
    """Coordinates Pumble turns onto the shared ``TurnDriver``.

    One instance per gateway lifetime. Holds per-peer conversation state (the
    generation counter and the awaiting-compact flag). ``handle_message`` is
    wired as the transport's dispatch callback; ``client`` is set by the gateway
    after construction, because the client needs the transport that needs this.
    """

    def __init__(
        self,
        *,
        sessions: "SessionManager",
        ctx_builder: "ContextBuilder",
        cfg: "KiroCrewConfig",
        agent: str | None = None,
        conv_log: "ConversationLog | None" = None,
        cron_service: Any = None,
        subagent_manager: Any = None,
        task_runner: Any = None,
        approval_mode: str = APPROVAL_INTERACTIVE,
    ) -> None:
        self.sessions = sessions
        self.ctx_builder = ctx_builder
        self.cfg = cfg
        self.agent = agent
        self.conv_log = conv_log
        self.cron_service = cron_service
        self.subagent_manager = subagent_manager
        self.task_runner = task_runner
        self.approval_mode = approval_mode
        self.client: "PumbleClient | None" = None
        # Set by the gateway like ``client``. Held so a DM the bot is positively a
        # member of can be learned as the peer's proactive-send conversation --
        # which only the dispatcher can decide, since it owns the membership check.
        self.transport: "PumbleTransport | None" = None
        # ``agent.default_agent`` read live, pinned per conversation: the agent is
        # part of the session key, so ``bucket_fn`` reseeds a conversation that
        # follows the default into the new agent's bucket.
        self._default_agent = LiveDefaultAgent()
        self._conv: ConversationState[Route] = ConversationState(
            seed_fn=self._seed_gen, bucket_fn=self._resolve_agent
        )
        # Per-conversation agent picked with ``/kiro agent``, keyed by ROUTE like
        # ``_conv``, because the agent is part of the session key.
        self._agent_picks: ChannelAgentPicks[Route] = ChannelAgentPicks()
        # Present so `/kiro stop` can clear the caller's burst under the same lock
        # the end-of-turn drain takes. Pumble does not enqueue receipts itself, but
        # under a unified ``dm_scope`` its session key is shared with channels that
        # do, and stop_running_turn clears only the entries the caller's own
        # ``owner_token`` marks.
        self._queue = ReceiptQueue()
        # One per channel, not per turn: a renderer is rebuilt for every turn, so
        # "which option offer is live in this conversation" has to be held here to
        # survive long enough to be retired.
        self._offers = PumbleOfferLedger()
        # Room threads the bot has answered in: a follow-up there needs no mention.
        self._engaged_threads: OrderedDict[str, None] = OrderedDict()
        # "{conversation}:{user}" -> route of that user's newest turn, for a
        # command typed at the top level.
        self._last_turns: OrderedDict[str, Route] = OrderedDict()
        # One-shot latch so the unknown-bot-id warning is logged once rather than
        # once per refused message.
        self._warned_missing_bot_id = False
        self._warned_forbidden_conversation = False
        # Live config: an allow-list edit is pushed onto the transport
        # (``PumbleTransport.reconfigure``), and every per-turn field -- the
        # activation modes, the thresholds, the rotation windows -- is read through
        # ``_live_cfg`` at point of use, so a settings save takes effect on the
        # next message instead of the next restart. Held on self: the watcher
        # holds the owner WEAKLY.
        self._config_sub = live.watch_section(
            self, "pumble", "messaging", target="transport", name="PumbleDispatcher"
        )

    # -- Live config ---------------------------------------------------------
    def _live_cfg(self) -> "KiroCrewConfig":
        """The config in force NOW, for a per-turn read.

        The watcher's snapshot when armed, else a fingerprint-cached ``load()``,
        else the boot copy. None of the fields read through here is an
        authorization decision -- the allow-list lives on the transport and is
        replaced by ``reconfigure`` -- so a momentarily unreadable file keeps the
        turn running on the value the operator last had in force.

        ``messaging.dm_scope`` is deliberately NOT read here: it is restart-marked,
        because it decides the session key itself, so it comes from the boot copy.
        """
        return live.current(self.cfg, log_prefix="pumble")

    def _thresholds(self) -> tuple[int, int]:
        """``(soft, hard)`` context thresholds from the live config.

        Runs the loader's own pair normalization, so a reloaded inverted pair
        cannot make the soft nudge unreachable (``_maybe_notice`` tests
        ``pct >= hard`` first).
        """
        section = self._live_cfg().pumble
        return _normalize_threshold_pair(
            int(getattr(section, "soft_threshold_pct", 80)),
            int(getattr(section, "hard_threshold_pct", 95)),
        )

    # -- Advisory delivery --------------------------------------------------
    async def _notify(self, conversation_id: str, text: str) -> None:
        """Deliver an advisory notice, best-effort.

        Command acknowledgements, help text and compaction notices are status
        chatter rather than the answer, so a delivery failure while sending one
        must not abort the dispatch that produced it.
        """
        if self.client is None:
            logger.error("pumble: advisory notice dropped, dispatcher has no client")
            return
        try:
            await self.client.send_message(conversation_id, text, _REPLY_THREAD.get() or None)
        except Exception:
            # ERROR with a traceback, not a bare class name: a swallowed advisory
            # is indistinguishable from a command that never arrived, which is
            # exactly the ambiguity that makes a broken command undebuggable.
            logger.error("pumble: advisory notice not delivered", exc_info=True)

    async def _deliver(self, conversation_id: str, text: str) -> bool:
        """Send *text* and report whether it LANDED.

        For a caller that acts on the answer: ``stop_running_turn`` arms its
        second-press escalation only behind a warning that reached the user, so a
        swallowed failure must read as ``False`` rather than as a success.
        """
        if self.client is None:
            return False
        try:
            return bool(
                await self.client.send_message(conversation_id, text, _REPLY_THREAD.get() or None)
            )
        except Exception:
            logger.error("pumble: reply not delivered", exc_info=True)
            return False

    # -- Command dispatch --------------------------------------------------
    async def _handle_command(self, msg: InboundMessage, sub: str, arg: str, route: Route) -> None:
        """Run one ``/kiro`` subcommand.

        Every branch that needs a service checks it is present and says so
        plainly: a gateway can boot without cron, subagents or the task runner,
        and answering a command with silence is indistinguishable from the channel
        being broken.

        The session key is the ROTATED one for ``spawn`` and ``task`` because both
        deliver their result later and route it by that key; binding the current
        generation would send a completion to a conversation ``/kiro new`` has
        already abandoned.
        """
        user_id = msg.user_id
        conversation_id = msg.conversation_id

        if sub == "help":
            await self._notify(conversation_id, HELP_TEXT)
            return

        if sub == "ping":
            await self._notify(conversation_id, "🏓 pong")
            return

        if sub == "new":
            self._conv.bump_gen(route)
            saved = await reserve_new_generation(
                self.sessions, self._session_key(route), channel_type="Pumble"
            )
            message = "✅ Started a fresh conversation."
            if not saved:
                message += "\n⚠️ The new conversation could not be saved for restart."
            await self._notify(conversation_id, message)
            return

        if sub == "compact":
            self._conv.clear_awaiting(route)
            await self._handle_compact(msg, route)
            return

        if sub == "stop":
            if self.client is None:
                return
            # The helper owns the whole Stop: the compaction decline and its
            # second-press escalation, the Stop record ahead of the busy check,
            # the cooperative cancel and the cancelled-turn restore. It sends the
            # reply itself through ``deliver``.
            await stop_running_turn(
                self.sessions,
                self._session_key(route),
                queue=self._queue,
                surface=_PumbleReceiptSurface(self.client, conversation_id),
                owner=owner_token("pumble", (user_id,)),
                deliver=lambda reply: self._deliver(conversation_id, reply),
            )
            return

        if sub == "agent":
            reply = await handle_channel_agent_command(
                self._agent_picks,
                route,
                arg,
                conv=self._conv,
                configured=self._configured_agent(),
                running_default=self._configured_agent(route),
                sessions=self.sessions,
                session_key=lambda: self._session_key(route),
                prefix="/kiro ",
            )
            await self._notify(conversation_id, reply)
            return

        if sub == "spawn":
            if self.subagent_manager is None:
                await self._notify(conversation_id, "Subagents are not available on this instance.")
                return
            spawn_reply = await spawn_task_reply(
                arg, self.subagent_manager, self._rotated_session_key(route)
            )
            await self._notify(
                conversation_id,
                spawn_reply or "Usage: `/kiro spawn <task>` · `/kiro spawn list`",
            )
            if spawn_reply and arg.strip().lower() not in ("list", "bg"):
                await self._warn_if_approvals_are_elsewhere(conversation_id)
            return

        if sub == "task":
            if self.task_runner is None:
                await self._notify(
                    conversation_id, "The task runner is not available on this instance."
                )
                return
            task_reply = await task_arg_reply(
                arg, self.task_runner, session_key=self._rotated_session_key(route)
            )
            await self._notify(
                conversation_id,
                task_reply
                or "Usage: `/kiro task run <spec>` | `/kiro task status` | `/kiro task cancel`",
            )
            return

        if sub == "cron":
            if self.cron_service is None:
                await self._notify(conversation_id, "Cron is not running on this instance.")
                return
            cron_reply = await cron_command_reply(
                f"cron {arg}".strip(), self.cron_service, source="pumble", caller=user_id
            )
            await self._notify(
                conversation_id,
                cron_reply
                or "Usage: `/kiro cron list | pause <id> | resume <id> | remove <id>|all`",
            )
            return

        if sub == "yolo":
            # Reachable only by an allow-listed user: transport.authorize is
            # deny-by-default and owner-only before dispatch runs, which is what
            # makes this user id trustworthy as the audited caller.
            yolo_reply = await run_yolo_command(
                arg, source="pumble", caller=user_id, phrasing=YOLO_PHRASING_PLAIN
            )
            await self._notify(conversation_id, yolo_reply)
            return

    # -- Approvals ----------------------------------------------------------
    async def _maybe_resolve_approval(self, msg: InboundMessage, route: Route) -> bool:
        """Read this message as an approval answer; return whether it was one.

        Asks ``has_pending`` FIRST so an ordinary message that merely looks like
        an answer ("2") is not consumed when no prompt is open.

        The sender is trustworthy without further checks because
        ``transport.authorize`` is deny-by-default and owner-only before dispatch
        runs, so a typed answer needs no nonce -- there is no widget to have gone
        stale, and the only person who can reach this code is the owner.

        Scoped to *route*, i.e. to the conversation the prompt was raised in, and
        reached only after the surface gate. Pumble delivers every message the
        owner sends anywhere, so a per-PEER lookup here meant "ok" typed to a
        colleague approved a tool pending in the owner's DM with the bot.
        """
        answer = msg.text.strip().lower()
        approved = answer in _APPROVE_REPLIES
        if not approved and answer not in _DENY_REPLIES:
            return False
        session_key = self._session_key(route)
        if not _APPROVALS.has_pending(session_key):
            return False
        # The return value distinguishes "applied" from "already expired", so the
        # reply never claims a decision that did not reach the provider.
        if _APPROVALS.resolve(session_key, approved):
            await self._notify(msg.conversation_id, "✅ Approved." if approved else "🚫 Denied.")
        else:
            await self._notify(msg.conversation_id, _APPROVAL_NOT_PENDING)
        return True

    async def _warn_if_approvals_are_elsewhere(self, conversation_id: str) -> None:
        """Say so when a just-spawned subagent's approvals cannot be answered here.

        A subagent's tool approvals are brokered by the orchestrator's own
        callback, which races the dashboard against a Slack DM and has no channel
        seam -- so on Pumble (and equally on Telegram, Discord, Webex and WeCom)
        the prompt is simply never delivered. The subagent then looks hung: it is
        waiting on a decision the user was never shown and, from this room, cannot
        make.

        Warned only when a prompt would actually appear. Under ``auto`` / ``trust``,
        or while a YOLO grant is live, tools are approved before the prompt is
        reached, and a warning there would be false.

        Delete this when the shared background-approval seam lands -- at that point
        the prompt arrives here and there is nothing to warn about.
        """
        if self.approval_mode in (APPROVAL_AUTO, APPROVAL_TRUST):
            return
        if safety_override().is_active():
            return
        await self._notify(
            conversation_id,
            "⚠️ Heads up: this subagent's tool approvals **cannot be answered from "
            "Pumble** yet — they appear in the Kiro Crew dashboard only, and the "
            "subagent waits until someone answers there.\n\n"
            "If you are away from the dashboard, run `/kiro yolo on` to auto-approve "
            "for a limited window (`/kiro yolo off` ends it).",
        )

    async def handle_interaction(self, interaction: "PumbleInteraction") -> None:
        """Resolve an approval from a button press.

        The press is authorized the same way a message is -- only allow-listed
        users reach the client's dispatch -- but the NONCE is still checked,
        because authorization answers "may this person decide?" and the nonce
        answers "is this prompt still the one being decided?". A press on a
        resolved prompt is stale even from the right person.

        The session a press acts on is the ROUTE of the conversation it came from,
        the same one the turn that rendered the button ran under.
        """
        # The Stop button is a pure cancel, so it claims the same governance
        # exemption a typed ``/kiro stop`` does: a governed-off channel must still
        # be able to halt the turn it started. No other press is exempt.
        stop_press = interaction.on_action == PUMBLE_ACTION_STOP
        if not await inbound_permitted("pumble", text=STOP_COMMAND if stop_press else ""):
            return
        if interaction.on_action == PUMBLE_ACTION_OPTION:
            # Pressing an option means "send this as my next message", which is
            # exactly what the shared [OPTIONS:] contract promises. Routed through
            # handle_message rather than answered here so it takes the ordinary
            # turn path -- busy-fold, rotation and persistence included.
            if interaction.value:
                # Collapse the offer to the chosen option FIRST. The turn below
                # can run for minutes, so deferring this would leave the other
                # buttons live and pressable for the whole of it -- and clearing
                # them is what stops one offer starting two turns.
                await self._collapse_option_offer(interaction)
                await self.handle_message(
                    PumbleInboundMessage(
                        channel_type="pumble",
                        user_id=interaction.user_id,
                        conversation_id=interaction.conversation_id,
                        text=interaction.value,
                        # The press frame names the offer's message but not its
                        # thread; the ledger recorded it when the offer was posted,
                        # so the answer lands where the question was asked.
                        thread_id=self._offers.thread_of(interaction.message_id) or None,
                        # The press is the person's own click, so its turn starts
                        # FOREGROUND like a typed message (kiro_crew.start_priority).
                        person_origin=True,
                    ),
                    from_option=True,
                )
            return
        # A press names its message, not its thread; the renderer recorded it.
        thread_root = self._offers.thread_of(interaction.message_id)
        _REPLY_THREAD.set(thread_root)
        route = self._route(
            interaction.user_id,
            interaction.conversation_id,
            await self._channel_type(interaction.conversation_id),
            thread_root,
        )
        if interaction.on_action == PUMBLE_ACTION_STOP:
            await self._handle_command(
                InboundMessage(
                    channel_type="pumble",
                    user_id=interaction.user_id,
                    conversation_id=interaction.conversation_id,
                    text="",
                ),
                "stop",
                "",
                route,
            )
            return
        if interaction.on_action not in (
            PUMBLE_ACTION_APPROVE,
            PUMBLE_ACTION_DENY,
            PUMBLE_ACTION_TRUST,
        ):
            return
        trust = interaction.on_action == PUMBLE_ACTION_TRUST
        approved = interaction.on_action in (PUMBLE_ACTION_APPROVE, PUMBLE_ACTION_TRUST)
        rid, _, nonce = interaction.value.partition(":")
        session_key = self._session_key(route)
        resolved = _APPROVALS.resolve(
            session_key,
            approved,
            request_id=rid or None,
            expected_nonce=nonce,
        )
        if not resolved:
            # A stale press grants nothing, Trust included.
            await self._notify(interaction.conversation_id, _APPROVAL_NOT_PENDING)
            return
        if trust:
            # No await since the resolve, so the turn's next tool is covered.
            trust = self._grant_trust(session_key, interaction.user_id)
        if trust:
            reply = "🤝 Trusted — the rest of this thread's tools auto-approve."
        else:
            reply = "✅ Approved." if approved else "🚫 Denied."
        await self._notify(interaction.conversation_id, reply)

    def _grant_trust(self, session_key: str, user_id: str) -> bool:
        """Grant per-session Trust and audit it; whether the grant was made."""
        try:
            add_trusted_session(session_key, self.sessions, strict=True)
            granted = True
        except Exception as exc:
            logger.warning("pumble Trust grant failed: %s", type(exc).__name__)
            granted = False
        sel().log_api_access(
            caller=user_id or "unknown",
            operation="pumble.trust_session",
            outcome="allowed" if granted else "error",
            source="pumble",
            resources=f"session={session_key}",
            error="" if granted else "grant_failed",
        )
        return granted

    async def _collapse_option_offer(self, interaction: "PumbleInteraction") -> None:
        """Rewrite a pressed offer to show only the option that was chosen.

        Only for a press from a MESSAGE. An EPHEMERAL_MESSAGE is skipped rather
        than attempted: Pumble's edit needs the ``ephemeral`` envelope resent to
        address a per-user message, so a plain edit of one would fail -- and an
        ephemeral offer needs no tidying anyway, since only the presser ever saw
        it. That is also what a group-channel offer is, so this is the DM path.

        The ledger entry is dropped whether or not the edit lands, because the
        offer is decided either way: leaving it would make the NEXT offer spend a
        request retiring a message that is no longer live.

        Best-effort. A failed edit costs a stale-looking offer, while raising here
        would abandon the turn the press just asked for.
        """
        if self.client is None or not interaction.message_id:
            return
        if interaction.source_type != "MESSAGE":
            return
        self._offers.forget(
            offer_scope(
                interaction.conversation_id, self._offers.thread_of(interaction.message_id)
            ),
            interaction.message_id,
        )
        try:
            await self.client.edit_message(
                interaction.conversation_id,
                interaction.message_id,
                chosen_option_text(interaction.value),
            )
        except Exception:
            logger.debug("Pumble: chosen option not collapsed", exc_info=True)

    async def _activation_permits(self, msg: InboundMessage) -> bool:
        """Whether this conversation's activation mode allows an ordinary message.

        Two rules, split by conversation kind:

        * A DIRECT/SELF conversation must be one the bot is a MEMBER of, and then
          follows ``pumble.dm_activation`` (``always``, because such a DM is
          unambiguously addressed to the bot).
        * Anything else -- public or private channel -- defaults to ``mention``, so
          the bot stays quiet in a shared room until it is addressed. Membership is
          NOT required there: Pumble delivers a mention from a public channel whose
          member list omits the bot, and any member of the workspace can read a
          public channel.

        A conversation Pumble REFUSES to describe is refused here, and that is the
        load-bearing case rather than an edge one. A public channel, or one the bot
        is a member of, can always be read, so a refusal is a positive statement: a
        non-public conversation the bot is not in. Treating it
        as merely "type unknown" -- and an unknown type as a shared channel -- is
        what let a mention inside somebody else's DM be answered, because a shared
        channel honours a mention.

        ``pumble.channel_activation`` overrides the MODE, keyed by conversation id.
        It cannot override either gate above: a conversation the bot is not in is
        not a surface it can serve, so there is nothing for an operator to opt into.

        A refusal is AUDITED rather than silent: "the bot ignored me" and "the bot
        never received it" look identical from Pumble, and only the audit trail
        tells them apart.
        """
        channel_type = await self._channel_type(msg.conversation_id)
        return self._surface_permits(msg, channel_type) and self._mode_permits(msg, channel_type)

    def _surface_permits(self, msg: InboundMessage, channel_type: str) -> bool:
        """Whether this conversation is one the bot may act in AT ALL.

        The half of the activation gate that no mode, override or explicit
        addressing can lift, and so the half that ALSO guards the command
        intercept, the typed approval answer and an option press: a conversation
        Pumble refuses to describe, or a DM the bot is not a member of, is
        somebody else's conversation, delivered only because an authorizing user
        is a recipient. Reading a ``/new`` or an "ok" typed there as addressed to
        the bot is how a message to a colleague reset a session or approved a tool.
        """
        if channel_type == CHANNEL_TYPE_FORBIDDEN:
            if not self._warned_forbidden_conversation:
                self._warned_forbidden_conversation = True
                logger.warning(
                    "pumble: Pumble refused to describe a conversation, so it is "
                    "treated as one the bot is not in and the message is not "
                    "answered. That is correct for somebody else's DM. If the bot "
                    "stops answering EVERYWHERE, the likely cause is the "
                    "channels:read scope not being granted -- without it every "
                    "channel read is refused and so is every message."
                )
            return self._refuse(
                msg, "conversation is not visible to the bot, so it is not a member"
            )

        if channel_type in DIRECT_CHANNEL_TYPES and not self._bot_is_member(msg):
            # Pumble delivers a message event to an app because an AUTHORIZING USER
            # is among the recipients -- NOT because the bot is in the channel. So
            # the operator's own DMs with colleagues, and their notes-to-self,
            # arrive here as genuine DIRECT conversations.
            return self._refuse(msg, "direct conversation the bot is not a member of")
        return True

    def _mode_permits(
        self, msg: InboundMessage, channel_type: str, *, addressed: bool = False
    ) -> bool:
        """Whether the conversation's activation MODE lets this message through.

        *addressed* marks a message the bot was explicitly given -- a press on an
        option it offered -- which carries no mention block to find. It satisfies
        ``mention`` but not ``off``: a conversation switched off stays off.
        """
        conversation_id = msg.conversation_id
        is_direct = channel_type in DIRECT_CHANNEL_TYPES
        section = self._live_cfg().pumble
        override = section.channel_activation.get(conversation_id)
        if override is not None:
            activation = override
        elif is_direct:
            activation = section.dm_activation
        else:
            # Includes CHANNEL_TYPE_UNKNOWN: an incomplete read says nothing about
            # the conversation, and refusing on it would let one API blip silence
            # the channel. It lands on the shared-channel rules, so a mention is
            # still required -- the FORBIDDEN case is the one that is refused.
            activation = ACTIVATION_MENTION

        if activation == ACTIVATION_ALWAYS:
            return True
        if activation == ACTIVATION_MENTION:
            if addressed:
                return True
            if not is_direct and msg.thread_id and self._is_engaged(conversation_id, msg.thread_id):
                return True  # a follow-up in a thread the bot answered; `off` stays off
            if not (getattr(self.client, "bot_user_id", "") or ""):
                # In `mention` mode an unknown bot id makes the conversation
                # UNREACHABLE: nothing can match, so every message is refused and
                # the channel looks broken rather than quiet. Warned once and
                # audited distinctly, because this is a configuration fault and
                # must not read as "nobody addressed the bot".
                if not self._warned_missing_bot_id:
                    self._warned_missing_bot_id = True
                    logger.warning(
                        "pumble: own bot user id is unknown, so no mention can be "
                        "matched and every message in a mention-gated conversation "
                        "is refused. The id comes from the access token's "
                        "workspaceUser claim -- reissue the app access token."
                    )
                return self._refuse(msg, "activation=mention, own bot user id unknown")
            if self._mentions_bot(msg):
                return True
        return self._refuse(msg, f"activation={activation}, bot not addressed")

    def _refuse(self, msg: InboundMessage, reason: str) -> bool:
        """Audit a refusal and return ``False``, so each reason stays distinguishable.

        Every refusal carries its OWN reason rather than a shared "not addressed":
        from Pumble's side an ignored message and an undelivered one look identical,
        and the reasons here are not interchangeable -- "not a member" is a correct
        refusal, while "own bot user id unknown" is a fault to go and fix.
        """
        sel().log_api_access(
            caller=msg.user_id or "unknown",
            operation="pumble_dispatch.activation",
            outcome="denied",
            source="pumble",
            resources=msg.conversation_id,
            error=reason,
        )
        logger.debug(
            "pumble: message not dispatched (%s, conversation=%s)",
            reason,
            msg.conversation_id,
        )
        return False

    async def _channel_type(self, conversation_id: str) -> str:
        """This conversation's channel type, or why it is not known.

        Distinguishes a REFUSED read (a non-public conversation the bot is not in)
        from an INCOMPLETE one, because the gate treats them oppositely. An
        exception is the incomplete case: it says nothing about the conversation, so
        it must not be reported as a refusal, which would silence the channel on one
        API blip.
        """
        if self.client is None:
            return CHANNEL_TYPE_UNKNOWN
        try:
            return await self.client.channel_type(conversation_id)
        except Exception:
            logger.debug("pumble: channel type unresolved", exc_info=True)
            return CHANNEL_TYPE_UNKNOWN

    def _bot_is_member(self, msg: InboundMessage) -> bool:
        """Whether the bot is a member of this conversation.

        Read off the inbound frame's own member list (wire ``u``). A bot is a
        workspace user, added as a participant when its DM is created, so it
        appears there. No request is needed, and none would help: the
        channel-details response carries no participant list.

        Fails toward the CURRENT behaviour, not toward silence, in the two cases
        where the frame cannot answer: an empty member list (a shape this channel
        has not observed) and an unresolved bot id. Both are already-diagnosed
        conditions, and the caller only consults this for a DIRECT conversation,
        where refusing on a missing list would silence the bot's own DMs -- a
        regression in the path the operator uses most.
        """
        bot_user_id = getattr(self.client, "bot_user_id", "") or ""
        members = getattr(msg, "member_ids", ()) or ()
        if not bot_user_id or not members:
            return True
        return bot_user_id in members

    def _bot_is_confirmed_member(self, msg: InboundMessage) -> bool:
        """The STRICT form of ``_bot_is_member``: true only on positive evidence.

        ``_bot_is_member`` fails open on a missing member list or bot id so a DM is
        not silenced. Learning a peer's proactive-send conversation must not: a
        wrong pairing sends a cron result into somebody else's conversation, while
        a missing one only costs a direct-channel lookup at send time.
        """
        bot_user_id = getattr(self.client, "bot_user_id", "") or ""
        members = getattr(msg, "member_ids", ()) or ()
        return bool(bot_user_id) and bot_user_id in members

    @staticmethod
    def _route(
        user_id: str, conversation_id: str, channel_type: str, thread_root: str = ""
    ) -> Route:
        """The session namespace for a message, as ``(chat_type, scope)``.

        With *thread_root* each thread is its own session: ``(direct_topic,
        "{user}:{root}")`` in a DM, ``(forum, "{conversation}:{root}")`` elsewhere.

        A DIRECT/SELF conversation keys on the PEER under ``direct``, which is the
        shape ``may_send_to`` reads its principal from. Every other conversation --
        public, private, or of a type the read could not establish -- keys on the
        CONVERSATION under ``forum``, so an allow-listed user writing in a room
        never resumes their private DM session: otherwise prior DM content becomes
        model context for a reply every member reads. A ``forum`` key keeps its full
        bucket under ``dm_scope="unified"`` too, so room traffic cannot collapse
        into the cross-channel DM bucket either.
        """
        if channel_type in DIRECT_CHANNEL_TYPES:
            if thread_root:
                return CHAT_TYPE_PRIVATE_TOPIC, f"{user_id}:{thread_root}"
            return CHAT_TYPE_DIRECT, user_id
        if thread_root:
            return CHAT_TYPE_FORUM, f"{conversation_id}:{thread_root}"
        return CHAT_TYPE_FORUM, conversation_id

    @staticmethod
    def _reply_root(msg: InboundMessage) -> str:
        """The thread *msg* is answered in: its own, else a new one under it."""
        return msg.thread_id or str(getattr(msg, "message_id", "") or "")

    @staticmethod
    def _remember_bounded(store: OrderedDict[str, Any], key: str, value: Any) -> None:
        store.pop(key, None)
        store[key] = value
        while len(store) > _THREAD_MAP_LIMIT:
            store.popitem(last=False)

    def _is_engaged(self, conversation_id: str, thread_root: str) -> bool:
        return f"{conversation_id}:{thread_root}" in self._engaged_threads

    def _mark_engaged(self, conversation_id: str, thread_root: str) -> None:
        self._remember_bounded(self._engaged_threads, f"{conversation_id}:{thread_root}", None)

    def _mentions_bot(self, msg: InboundMessage) -> bool:
        """Whether this message addresses the bot directly.

        ONE signal: the block tree. Pumble encodes a mention as
        ``{"type": "user", "user_id": ...}`` nested at arbitrary depth in a
        ``rich_text`` tree, and that is the only place it reliably appears -- the
        wire's ``md`` direct-mention list can be EMPTY on a message that does
        mention a user, so reading it would look authoritative while never
        matching.

        ``@channel`` / ``@here`` are not mentions of the bot. They address a room,
        and counting them would wake the agent on broadcast traffic -- which is what
        the activation gate exists to prevent.

        Caller guarantees a non-empty ``bot_user_id``; without one this check would
        be vacuous, which is why that case is refused (loudly) upstream.
        """
        bot_user_id = getattr(self.client, "bot_user_id", "") or ""
        if not bot_user_id:
            return False
        return _blocks_mention_user(getattr(msg, "blocks", None), bot_user_id)

    # -- Turn dispatch (transport's dispatch callback) ----------------------
    async def handle_message(self, msg: InboundMessage, *, from_option: bool = False) -> None:
        """Drive one authorized inbound Pumble message through TurnDriver.

        *from_option* marks a press on an ``[OPTIONS:]`` button re-entering as the
        user's next message. The option text is AGENT-authored, so it is never
        read as a command or as a typed approval -- one click on a label the model
        wrote must not run ``/kiro yolo on`` or answer a pending tool prompt -- and
        it counts as addressing the bot, since the bot offered it: it carries no
        mention block, so a mention-gated channel would otherwise drop every press.
        """
        user_id = msg.user_id
        conversation_id = msg.conversation_id
        text = msg.text
        # Recheck per message so a host-profile deny added after connect stops
        # dispatch without a restart (the startup gate only blocks CONNECTING).
        # Only Pumble's own ``/kiro stop`` claims the pure-cancel exemption, so a
        # denied channel can still halt its own turn: a cancel word another
        # channel spells (``/stop``) is no stop here and would otherwise pass the
        # gate into an ordinary turn. An option press is agent-authored text, so
        # it never claims it. Matched exactly rather than through
        # ``parse_command``, which runs only after the callback reservation below.
        is_stop = not from_option and text.strip().lower() == STOP_COMMAND
        if not await inbound_permitted("pumble", text=text if is_stop else ""):
            return
        logger.info("Pumble inbound: %d chars", len(text or ""))

        # The surface gate runs FIRST, ahead of the command intercept and the
        # approval read: Pumble delivers every message the owner sends, including
        # into DMs with colleagues, and neither a "/new" nor an "ok" typed there
        # is addressed to the bot. Only the MODE half of the gate is skipped for
        # those two, below.
        channel_type = await self._channel_type(conversation_id)
        if not self._surface_permits(msg, channel_type):
            return
        thread_root = self._reply_root(msg)
        _REPLY_THREAD.set(thread_root)
        route = self._route(user_id, conversation_id, channel_type, thread_root)
        if (
            channel_type in DIRECT_CHANNEL_TYPES
            and self.transport is not None
            and self._bot_is_confirmed_member(msg)
        ):
            # The one place a peer's DM is learned: the conversation is DIRECT and
            # the bot is positively in it. See remember_direct_conversation.
            self.transport.remember_direct_conversation(user_id, conversation_id)

        # Reserve the handler BEFORE any command or turn effect, so a gateway that
        # is shutting down refuses this message durably instead of dropping it
        # mid-flight. After the surface gate on purpose: somebody else's DM must
        # never reach the spool, whose restart notice quotes the message back.
        inbound_route = self._inbound_route(msg)
        if not await admit_inbound_callback(
            self.sessions,
            channel_type="pumble",
            route=self._refusal_route(msg, channel_type, inbound_route),
        ):
            return

        if not from_option:
            parsed = parse_command(text)
            if parsed is not None:
                target = route
                if not msg.thread_id:
                    # Answered where it was typed; acts on the user's newest thread.
                    _REPLY_THREAD.set("")
                    target = self._last_turns.get(f"{conversation_id}:{user_id}", route)
                await self._handle_command(msg, *parsed, target)
                return

            # An approval answer MUST be read before resolve_pre_turn. The session
            # is busy for the whole time a prompt is open, so the busy path would
            # fold "1" into the running turn as steering: the decision would never
            # reach the registry and the tool would deny itself on timeout instead.
            if await self._maybe_resolve_approval(msg, route):
                return

        # Mode gate. Deliberately AFTER the command intercept and the approval
        # read: `/kiro …` is explicit addressing and an open prompt was raised by a
        # turn the user already started in this conversation, so neither should be
        # silenced by a channel's activation mode. Only an ORDINARY message is gated.
        if not self._mode_permits(msg, channel_type, addressed=from_option):
            return
        if channel_type not in DIRECT_CHANNEL_TYPES and thread_root:
            self._mark_engaged(conversation_id, thread_root)
        if thread_root:
            self._remember_bounded(self._last_turns, f"{conversation_id}:{user_id}", route)

        # Busy check, then rotation, then a re-derived key -- the ordering and
        # the reasons it matters live in messaging.pre_turn.
        messaging = self._live_cfg().messaging
        session_key = await resolve_pre_turn(
            conv=self._conv,
            sessions=self.sessions,
            key=route,
            session_key_for=self._session_key,
            idle_minutes=messaging.idle_reset_minutes,
            daily_reset_hour=messaging.daily_reset_hour,
            on_busy=lambda sk: self._handle_busy(msg, sk, from_option=from_option),
        )
        if session_key is None:
            return  # folded into the running turn
        agent = self._resolve_agent(route)
        thread_root_id = thread_root or None

        if self.client is None:
            logger.error("pumble: dispatcher has no client; dropping turn")
            return
        renderer = PumbleRenderer(
            self.client,
            conversation_id,
            PUMBLE_CAPABILITIES,
            thread_root_id=thread_root_id,
            user_id=user_id,
            # Pumble-local field: the neutral InboundMessage does not declare a
            # message id, so read it off the concrete type without assuming it.
            trigger_message_id=str(getattr(msg, "message_id", "") or ""),
            reserve_approval=lambda rid: _APPROVALS.reserve(session_key, rid),
            offers=self._offers,
        )

        async def _surface_new_session() -> None:
            # Circular import -- dashboard boot imports channel packages -- so
            # this is deliberately lazy.
            from kiro_crew.dashboard.channel_slots import surface_dispatcher_session

            await surface_dispatcher_session(self)

        await drive_turn(
            ChannelTurn(
                # A person's message starts FOREGROUND; an option press is the
                # user's own click, so it is a person's too.
                start_priority=person_priority(bool(getattr(msg, "person_origin", False))),
                channel_type="pumble",
                session_key=session_key,
                directive_consumer=build_directive_consumer(
                    session_key=session_key, sessions=self.sessions, dispatcher=self
                ),
                conversation_id=conversation_id,
                agent=agent,
                user_text=text,
                renderer=renderer,
                approval_mode=self.approval_mode,
                decider=SessionApprovalDecider(_APPROVALS, session_key=session_key),
                auto_approve_session=lambda: (
                    safety_override().is_active() or is_session_trusted(session_key)
                ),
                persist=lambda user_text, reply, is_new: self._persist_turn(
                    session_key, user_text, reply, is_new, agent
                ),
                notice=lambda sk, provider: self._maybe_notice(msg, sk, provider, route),
                origin_conversation=self._origin_mirror_link(
                    conversation_id, route, thread_root, user_id
                ),
                audit_caller=f"pumble:{user_id}",
                # Private context is withheld whenever the SESSION is shared: a
                # channel turn's memory, lessons and skills would otherwise be
                # assembled into a reply everyone in the channel reads. A DM keeps
                # the full context.
                minimal_context=route[0] not in _DM_CHAT_TYPES,
                inbound_route=inbound_route,
                after_persist=_surface_new_session,
            ),
            sessions=self.sessions,
            ctx_builder=self.ctx_builder,
        )

    async def _handle_busy(
        self, msg: InboundMessage, session_key: str, *, from_option: bool = False
    ) -> None:
        """Mid-turn message: fold into the running turn via steer.

        ``is_busy`` stays True through post-turn bookkeeping, so it alone cannot
        tell a live turn from one that just finished. Gate steer on
        ``has_active_turn``: steering a prompt that already ended would falsely
        acknowledge a merge. If the turn already finished, run the message as a
        fresh turn (safe -- is_busy is now False, so no re-entry loop); if a turn
        is in flight but steer is impossible, ask for a resend rather than
        silently dropping the message.
        """
        if not self.sessions.is_busy(session_key):
            await self.handle_message(msg, from_option=from_option)
            return
        provider = self.sessions.get_provider(session_key)
        steer = getattr(provider, "steer", None)
        has_active = getattr(provider, "has_active_turn", None)
        live = has_active is None or bool(has_active())
        steered = bool(
            live
            and getattr(provider, "supports_steer", False)
            and steer is not None
            and await steer(msg.text)
        )
        if steered:
            await self._notify(msg.conversation_id, "⏳ Folded into the reply in progress.")
        else:
            await self._notify(
                msg.conversation_id,
                "⏳ Still working on the previous message — please resend in a moment.",
            )

    # -- Helpers ------------------------------------------------------------
    @staticmethod
    def _inbound_route(msg: InboundMessage) -> InboundRoute:
        """Where a restart notice for *msg* would go, should its turn be refused.

        The principal the notice is re-authorized against is the sender, and only
        on an unthreaded route: a threaded one is passed no principal, so
        ``may_send_to`` refuses it -- a notice is never posted into a thread.
        """
        return InboundRoute(
            conversation_id=msg.conversation_id,
            text=msg.text,
            user_id=msg.user_id,
            thread_id=msg.thread_id or "",
            message_id=str(getattr(msg, "message_id", "") or ""),
        )

    def _refusal_route(
        self, msg: InboundMessage, channel_type: str, route: InboundRoute
    ) -> InboundRoute | None:
        """The route to spool if ADMISSION refuses *msg*, or ``None`` for none.

        Admission runs before the mode gate (it must precede the command
        intercept), so it cannot know yet whether a room message addressed the bot.
        Spooling one that did not would make the next start answer a message that
        was never meant for it, quoted back into the room. So only the bot's own DM
        in ``always`` mode is spooled from here. A message that got as far as a
        turn carries the full route on its ``ChannelTurn`` either way, because by
        then it has passed the gate.
        """
        if channel_type not in DIRECT_CHANNEL_TYPES:
            return None
        section = self._live_cfg().pumble
        mode = section.channel_activation.get(msg.conversation_id, section.dm_activation)
        return route if mode == ACTIVATION_ALWAYS else None

    def _configured_agent(self, route: Route | None = None) -> str:
        """The agent *route*'s current conversation runs with no ``/kiro agent`` pick.

        ``agent.default_agent`` is read LIVE and pinned per conversation, so a
        settings change reaches the next conversation without a restart while a
        running one keeps the key it started under.
        """
        return self.agent or self._default_agent.for_route(
            self._conv, route, self.cfg, self._live_cfg
        )

    def _resolve_agent(self, route: Route | None = None) -> str:
        """The agent *route* runs: its ``/kiro agent`` pick, else the configured one."""
        return self._agent_picks.resolve(route, self._configured_agent(route))

    @staticmethod
    def _origin_mirror_link(
        conversation_id: str, route: Route, thread_root: str, user_id: str
    ) -> ChannelLink:
        """This conversation thread as a link, for the origin + outbound-mirror bind.

        Defined once and reused so a release can match it by value. A DM thread's
        key names no principal, so the link carries the peer (signed with the
        bind); a room link names nobody, so ``may_send_to`` keeps refusing it.
        """
        principal = user_id if route[0] in _DM_CHAT_TYPES and user_id else None
        return ChannelLink(
            "pumble",
            channel_id=conversation_id,
            thread_id=thread_root or None,
            principal=principal,
        )

    def _rotated_session_key(self, route: Route) -> str:
        """Settle idle/daily rotation for *route*, then return its session key.

        Used by every path that attaches a LATER side effect to the key -- a
        subagent completion, a task-runner approval notice. Rotation itself is
        delegated to ``messaging.pre_turn``, which owns the only ``maybe_rotate``
        call in the package: a dispatcher that made its own would be a second,
        unreviewed copy of the ordering contract, which is what
        ``test_messaging_pre_turn`` exists to prevent.

        Deliberately NOT used by the mid-turn busy check, which must ask about the
        CURRENT generation -- rotating there could mint a new key, miss the running
        turn, and let a second concurrent turn bypass steer/queue.
        """
        messaging = self._live_cfg().messaging
        return settled_session_key(
            conv=self._conv,
            key=route,
            session_key_for=self._session_key,
            idle_minutes=messaging.idle_reset_minutes,
            daily_reset_hour=messaging.daily_reset_hour,
        )

    def _session_key(self, route: Route) -> str:
        chat_type, scope = route
        return build_dm_session_key(
            "pumble",
            self._resolve_agent(route),
            scope,
            gen=self._conv.current_gen(route),
            dm_scope=self.cfg.messaging.dm_scope,
            chat_type=chat_type,
        )

    def _seed_gen(self, route: Route) -> int:
        chat_type, scope = route
        return seed_generation(
            self.sessions,
            channel="pumble",
            agent=self._resolve_agent(route),
            user_id=scope,
            dm_scope=self.cfg.messaging.dm_scope,
            chat_type=chat_type,
        )

    def _persist_turn(
        self,
        session_key: str,
        user_text: str,
        reply_text: str,
        is_new: bool,
        agent: str | None = None,
    ) -> None:
        """Record the turn to conversation_log (dashboard visibility + restart)."""
        if self.conv_log is None:
            return
        self.conv_log.append(session_key, "user", user_text, agent=agent, mid=mint_row_mid())
        if reply_text:
            self.conv_log.append(
                session_key, "assistant", reply_text, agent=agent, mid=mint_row_mid()
            )
        if is_new:
            title = (user_text or "").strip().replace("\n", " ")[:40] or "Pumble"
            self.conv_log.set_title(session_key, title)

    async def _maybe_notice(
        self, msg: InboundMessage, session_key: str, provider: Any, route: Route
    ) -> None:
        """Context-length handling, surfaced as its own message post-turn.

        Notices go out separately and are kept out of the persisted turn so they
        are never replayed as assistant speech.
        """
        conversation_id = msg.conversation_id
        pct = self.sessions.check_context_usage(session_key, provider)
        soft, hard = self._thresholds()
        if recycle_backend(provider):
            # Crew restarts this backend's session at the threshold; warn once
            # before it, offering a fresh start instead of a compaction.
            if recycle_warning_should_send(self.sessions, self._conv, route, session_key, pct):
                await self._notify(conversation_id, context_recycle_warning("`/kiro new`"))
            return
        if pct >= soft:
            # No forced compaction to run and the soft nudge's /compact advice
            # cannot work -- the backend compacts on its own as context fills.
            unsupported = compact_unsupported_backend(provider)
            if unsupported:
                logger.debug("pumble: context notice skipped — %s compacts itself", unsupported)
                return
        if pct >= hard:
            self._conv.clear_awaiting(route)
            try:
                await provider.compact()
                # A failed or timed-out compaction is a RETURNED result, not an
                # exception, so the notice is posted only for a completed one.
                cr = await provider.wait_for_compaction(
                    timeout=self.sessions.compact_wait_budget_secs()
                )
                if cr["type"] == "completed":
                    await self._notify(
                        conversation_id,
                        "🗜️ Context was near its limit, so it was compacted automatically.",
                    )
                else:
                    logger.warning("pumble hard-threshold compaction reported %s", cr["type"])
            except Exception:
                logger.debug("pumble hard-threshold compaction failed", exc_info=True)
        elif pct >= soft and not self._conv.is_awaiting(route):
            self._conv.set_awaiting(route)
            await self._notify(
                conversation_id,
                "⚠️ This conversation's context is getting long — reply "
                "`/kiro compact` to compress it, or `/kiro new` to start fresh.",
            )

    async def _handle_compact(self, msg: InboundMessage, route: Route) -> None:
        """In-place ACP ``/compact`` on this conversation's current session."""
        conversation_id = msg.conversation_id
        session_key = self._session_key(route)
        # Serialize compaction against the turn semaphore: compacting while a
        # turn is mutating the same session races the transcript. Distinguish a
        # busy session from an absent one, and always release what was acquired.
        if not await self.sessions.try_acquire(session_key):
            if self.sessions.is_retiring(session_key):
                # The Kiro account changed: the next message restarts this
                # conversation, so waiting for the "busy" session would not help.
                await self._notify(conversation_id, f"ℹ️ {COMPACT_ACCOUNT_CHANGED_TEXT}")
            elif self.sessions.has_session(session_key):
                await self._notify(
                    conversation_id,
                    "⏳ Still working on the previous message — try `/kiro compact` "
                    "again shortly.",
                )
            else:
                await self._notify(conversation_id, "ℹ️ There's no conversation to compact yet.")
            return
        try:
            provider = self.sessions.get_provider(session_key)
            if provider is None:
                await self._notify(conversation_id, "ℹ️ There's no conversation to compact yet.")
                return
            # A backend that cannot serve a manual /compact treats the prompt as
            # ordinary text and never answers, which would strand the wait below.
            unsupported = compact_unsupported_backend(provider)
            if unsupported:
                await self._notify(
                    conversation_id,
                    "ℹ️ This backend manages compaction automatically — it summarizes "
                    "the conversation on its own as context fills, so manual "
                    "`/kiro compact` isn't needed (and isn't supported) here.",
                )
                return
            await provider.compact()
            # Failure and timeout come back as the result's ``type``, not as an
            # exception, so the receipt is read off it rather than assumed.
            cr = await provider.wait_for_compaction(
                timeout=self.sessions.compact_wait_budget_secs()
            )
            if cr["type"] == "completed":
                await self._notify(conversation_id, "🗜️ Context compacted.")
            elif cr["type"] == "failed":
                await self._notify(conversation_id, "⚠️ Compaction failed — please try again.")
            else:
                await self._notify(conversation_id, "⚠️ Compaction timed out.")
        except Exception:
            logger.exception("pumble /compact failed for %s", session_key)
            await self._notify(conversation_id, "⚠️ Compaction failed — please try again.")
        finally:
            self.sessions.release(session_key)
