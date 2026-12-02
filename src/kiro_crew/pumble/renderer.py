"""Layer 2b -- Pumble ``Renderer``.

Maps the channel-neutral ``OutputEvent`` stream onto Pumble REST messages in the
originating conversation:

* ``on_turn_start``    -- posts the ephemeral "thinking" indicator (with a Stop
  button) and the 👀 status reaction; idempotent, because the pipeline calls it
  twice on purpose.
* ``on_text_chunk``    -- buffers text; a trailing ``[OPTIONS:]`` trailer is
  left in the buffer here and split out at ``on_done`` (see ``text()``).
* ``on_thinking``      -- dropped; reasoning is not surfaced inline.
* ``on_tool_call``     -- recorded only, never pushed mid-turn.
* ``on_prompt_choice`` -- posts an ephemeral Approve/Deny prompt: the driver runs
  INTERACTIVE with a real decider, so this hook fires and must render buttons.
* ``on_compaction``    -- logged; threshold notices are sent post-turn so they
  cannot corrupt the answer.
* ``on_done``          -- sends the accumulated answer, split at Pumble's cap,
  then offers any ``[OPTIONS:]`` choices as buttons in a message of their own.
* ``close``            -- idempotent finalisation.

The answer itself is still single-shot: the transport declares
``streaming=False`` and ``edit=False``, so nothing downstream tries to stream it
or rewrite it. The message-edit endpoint IS used, but only for surfaces this
renderer owns end to end -- retiring a superseded option offer and collapsing a
pressed one -- which is a different thing from the shared edit-streaming contract
those capability flags describe.

Dependency direction is ``pumble -> messaging`` (allowed).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from kiro_crew.messaging.renderer import (
    Renderer,
    apply_options_cap,
    split_options_trailer,
)
from kiro_crew.messaging.session_trust import trust_permitted
from kiro_crew.messaging.split import split_markdown_safe
from kiro_crew.messaging.transport import TransportCapabilities

#: Button ``onAction`` ids. Shared with the dispatcher, which routes a press by
#: them, so they live in one place rather than being spelled twice.
PUMBLE_ACTION_APPROVE = "kirocrew_tool_approve"
PUMBLE_ACTION_DENY = "kirocrew_tool_deny"
PUMBLE_ACTION_TRUST = "kirocrew_tool_trust"
PUMBLE_ACTION_STOP = "kirocrew_stop_turn"
PUMBLE_ACTION_OPTION = "kirocrew_option"

#: Status reactions on the message that started the turn.
REACTION_WORKING = ":eyes:"
REACTION_DONE = ":white_check_mark:"

if TYPE_CHECKING:
    from kiro_crew.pumble.client import PumbleClient

logger = logging.getLogger(__name__)

# Shown while the turn runs and removed before the answer lands. Ephemeral, so
# only the asking user sees it and Pumble never persists it -- a turn can take
# minutes, and without any acknowledgement the channel looks dead.
THINKING_TEXT = "Kiro is thinking..."
# Heads the choice message. Its own message rather than part of the answer, so
# that pressing a button can rewrite the offer without touching the answer.
OPTIONS_TEXT = "Pick an option:"
# Replaces the heading once an offer is no longer the live one, so a persisted
# offer reads as a record of what was asked rather than as a live control.
OPTIONS_SUPERSEDED_TEXT = "Options from an earlier answer (no longer current):"


def _superseded_text(choices: list[str]) -> str:
    """What a retired offer reads as once its buttons are gone.

    The choices are kept as a numbered list -- the same shape the channel already
    uses when there are more choices than buttons -- so retiring an offer removes
    the dead control without erasing what was asked.
    """
    lines = "\n".join(f"{index}. {choice}" for index, choice in enumerate(choices, start=1))
    return f"{OPTIONS_SUPERSEDED_TEXT}\n{lines}" if lines else OPTIONS_SUPERSEDED_TEXT


def chosen_option_text(choice: str) -> str:
    """What a decided offer reads as: the option that was picked, and nothing else.

    Lives here rather than in the dispatcher because it is the other half of what
    ``_offer_choices`` renders, and the two should be read together.
    """
    return f"✅ {choice}"


def offer_scope(conversation_id: str, thread_root_id: str | None) -> str:
    """The ledger key for a live offer: one per conversation THREAD."""
    return f"{conversation_id}:{thread_root_id or ''}"


class PumbleOfferLedger:
    """The newest live option offer per conversation thread (:func:`offer_scope`).

    A renderer is built per turn, so "which offer is currently live here" cannot
    live on it -- the dispatcher owns one ledger for the channel's lifetime.

    Only the NEWEST offer per conversation is tracked, deliberately. The problem
    being solved is a decided or stale offer whose buttons stay clickable: an
    unpressed offer from three turns ago would otherwise still inject its text as
    a fresh turn. Retiring the previous one as the next is posted keeps at most
    one live offer per conversation, which makes the invariant checkable rather
    than a matter of how many ids were remembered.

    Bounded like the client's DM map, for the same reason: a long-lived gateway
    must not accumulate one entry per conversation it has ever answered in.
    """

    def __init__(self, limit: int = 256) -> None:
        self._limit = limit
        # conversation id -> (message id, text to leave behind when retired)
        self._offers: OrderedDict[str, tuple[str, str]] = OrderedDict()
        # offer message id -> the thread root it was posted in ("" = top level).
        # A press frame carries the message the button lives on but NOT its
        # thread, so without this the turn a press starts answered at the top
        # level of a conversation whose question was asked inside a thread.
        # Tracks EVERY offer, ephemeral ones included, because the ephemeral
        # offers are exactly the shared-channel ones where threads are used.
        self._threads: OrderedDict[str, str] = OrderedDict()

    def note_thread(self, message_id: str, thread_root_id: str | None) -> None:
        """Remember which thread the offer *message_id* was posted into."""
        if not message_id:
            return
        self._threads.pop(message_id, None)
        self._threads[message_id] = thread_root_id or ""
        while len(self._threads) > self._limit:
            self._threads.popitem(last=False)

    def thread_of(self, message_id: str) -> str:
        """The thread root the offer *message_id* lives in, or ``""``."""
        return self._threads.get(message_id, "")

    def record(self, conversation_id: str, message_id: str, superseded_text: str) -> None:
        """Remember *message_id* as the live offer for *conversation_id*."""
        if not conversation_id or not message_id:
            return
        self._offers.pop(conversation_id, None)
        self._offers[conversation_id] = (message_id, superseded_text)
        while len(self._offers) > self._limit:
            self._offers.popitem(last=False)

    def take(self, conversation_id: str) -> tuple[str, str] | None:
        """Pop the live offer for *conversation_id*, if there is one.

        Pops rather than reads so a retired offer cannot be retired twice, which
        would spend a second request rewriting a message already rewritten.
        """
        return self._offers.pop(conversation_id, None)

    def forget(self, conversation_id: str, message_id: str) -> None:
        """Drop *message_id* if it is the live offer -- it has just been decided.

        Matched on id so a press on a stale offer cannot evict a newer live one.
        """
        current = self._offers.get(conversation_id)
        if current is not None and current[0] == message_id:
            del self._offers[conversation_id]


class PumbleRenderer(Renderer):
    """Buffers a complete turn and sends it as one or more Pumble messages."""

    channel_type = "pumble"

    def __init__(
        self,
        client: "PumbleClient",
        conversation_id: str,
        capabilities: TransportCapabilities,
        *,
        thread_root_id: str | None = None,
        user_id: str = "",
        trigger_message_id: str = "",
        reserve_approval: "Callable[[str], str] | None" = None,
        offers: "PumbleOfferLedger | None" = None,
    ) -> None:
        super().__init__(capabilities)
        self._client = client
        self._conversation_id = conversation_id
        self._thread_root_id = thread_root_id
        # Ephemeral messages are addressed per user, so the indicator needs the
        # asker's id both to post and to delete.
        self._user_id = user_id
        # The message that started the turn, for the 👀 / ✅ status reactions.
        self._trigger_message_id = trigger_message_id
        # Opens the approval decision window as the prompt renders; see
        # on_prompt_choice for why the ordering is load-bearing.
        self._reserve_approval = reserve_approval
        # Channel-lifetime ledger of the live option offer per conversation. None
        # simply means no offer is ever retired -- the surface still works, so a
        # caller that does not supply one is not broken, only untidy.
        self._offers = offers
        self._buf: list[str] = []
        self._tool = ""
        self._finalized = False
        self._thinking_id = ""
        # Guards the deliberately-duplicated on_turn_start call (see its docstring).
        self._thinking_started = False

    # -- Thinking indicator -------------------------------------------------

    async def on_turn_start(self) -> None:
        """Post the ephemeral thinking indicator. Never fails the turn.

        IDEMPOTENT by contract: the shared pipeline calls this twice on purpose --
        ``messaging.dispatch`` fires it before the potentially slow cold start,
        then ``TurnDriver`` fires it again -- and expects the second to no-op. A
        second post would both duplicate the indicator and orphan the first one,
        because only one id can be held for the delete.

        The guard is a flag rather than a set ``_thinking_id``, so a post that
        FAILED is also not retried: the contract is "no-ops", not "tries again".

        Best-effort otherwise: an indicator that cannot be posted is a cosmetic
        loss, while raising here would abort a turn the user asked for.
        """
        if self._thinking_started or not self._user_id:
            return
        self._thinking_started = True
        # 👀 on the message that asked, so the user can see the turn was picked up
        # even after the ephemeral indicator is gone. Best-effort like the rest.
        if self._trigger_message_id:
            await self._react(REACTION_WORKING, add=True)
        try:
            self._thinking_id = await self._client.send_ephemeral(
                self._conversation_id,
                THINKING_TEXT,
                self._user_id,
                # A Stop control on the indicator itself: it is already per-user
                # and already deleted when the answer lands, so the button cannot
                # outlive the turn it stops -- which is exactly the lifetime a
                # stop control should have.
                #
                # The text is repeated as a BLOCK because blocks suppress the
                # top-level ``text``: without it the indicator renders as a lone
                # Stop button with nothing saying what is being stopped.
                [
                    self._text_block(THINKING_TEXT),
                    {
                        "type": "actions",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "Stop"},
                                "onAction": PUMBLE_ACTION_STOP,
                                "value": "stop",
                                "style": "danger",
                            }
                        ],
                    },
                ],
                thread_root_id=self._thread_root_id,
            )
            self._note_offer_thread(self._thinking_id)
        except Exception:
            logger.debug("Pumble: thinking indicator not posted", exc_info=True)

    async def _clear_thinking(self) -> None:
        """Remove the indicator, once, best-effort.

        Cleared before the answer is sent so the two are never visible together,
        and idempotent because both ``on_done`` and ``close`` can reach it.
        """
        message_id, self._thinking_id = self._thinking_id, ""
        if not message_id:
            return
        try:
            await self._client.delete_ephemeral(
                self._conversation_id,
                message_id,
                self._user_id,
                thread_root_id=self._thread_root_id,
            )
        except Exception:
            logger.warning("Pumble: thinking indicator not removed", exc_info=True)

    # -- Output event handlers ----------------------------------------------

    async def on_text_chunk(self, text: str) -> None:
        self._buf.append(text)
        self._tool = ""  # text resumed -> the transient tool note is stale

    async def on_thinking(self, text: str) -> None:
        return None

    async def on_tool_call(
        self,
        tool_call_id: str,
        title: str,
        tool_kind: str = "",
        tool_purpose: str = "",
    ) -> None:
        # Recorded but not pushed: a mid-turn message would break the single
        # answer into interleaved fragments.
        self._tool = title or tool_kind or "tool"

    async def on_prompt_choice(
        self,
        options: list[dict[str, Any]],
        request_id: str | int,
        tool_title: str = "",
        tool_purpose: str = "",
        tool_input: str = "",
    ) -> None:
        """Ask the owner to approve a tool, and open the decision window first.

        Posted immediately rather than buffered with the answer: the driver is
        awaiting the decision, so a prompt that waited for ``on_done`` would
        deadlock until the approval timed out and denied itself.

        ``reserve`` is called BEFORE the prompt is sent, which is the ordering the
        registry documents: the driver dispatches this hook and only then awaits
        the decider, so an answer arriving in that gap would find nothing pending,
        fall through to the mid-turn path and be discarded -- the user would watch
        their decision do nothing and the tool deny itself minutes later.

        A typed answer carries no nonce. The BUTTONS are the advertised affordance:
        the prompt no longer tells the user to reply 1/2, because with the buttons
        rendering it was redundant. The typed vocabulary still resolves a prompt --
        the dispatcher keeps that path -- it is simply not advertised, so a user who
        knows it can still use it if an interaction frame is ever dropped.
        """
        rid = str(request_id)
        nonce = ""
        if self._reserve_approval is not None:
            nonce = self._reserve_approval(rid)
        tool = tool_title or self._tool or "this tool"
        # The tool title is AGENT-authored, so it is screened on its display form
        # before it is posted, like every other model-written byte this sends.
        text = self.redact_for_target(f"🔐 Approve `{tool}`?")
        # The nonce goes in the button value so a press on a prompt whose decision
        # already resolved cannot answer a later one -- validated inside resolve()
        # BEFORE anything is approved. A typed 1/2 still works but is no longer
        # advertised, since the buttons are now the affordance.
        blocks = [
            # Blocks suppress the top-level ``text``, so the question has to be a
            # block too or the prompt renders as a bare Approve/Deny pair.
            self._text_block(text),
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Approve"},
                        "onAction": PUMBLE_ACTION_APPROVE,
                        "value": f"{rid}:{nonce}",
                        "style": "primary",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Deny"},
                        "onAction": PUMBLE_ACTION_DENY,
                        "value": f"{rid}:{nonce}",
                        "style": "danger",
                    },
                    # Only when policy lets a session hold Trust.
                    *(
                        [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "Trust session"},
                                "onAction": PUMBLE_ACTION_TRUST,
                                "value": f"{rid}:{nonce}",
                            }
                        ]
                        if trust_permitted()
                        else []
                    ),
                ],
            },
        ]
        try:
            if self._user_id:
                # Ephemeral: the prompt is for the owner alone and Pumble does not
                # persist it, so a resolved prompt's buttons do not linger in
                # history for someone to press again.
                prompt_id = await self._client.send_ephemeral(
                    self._conversation_id,
                    text,
                    self._user_id,
                    blocks,
                    thread_root_id=self._thread_root_id,
                )
            else:
                prompt_id = await self._client.send_message(
                    self._conversation_id, text, self._thread_root_id
                )
            self._note_offer_thread(prompt_id)
        except Exception:
            # The prompt is the only way the owner can answer, so a failure to
            # deliver it must be loud: the turn will deny on timeout and the log
            # is the only place that explains why.
            logger.error("Pumble: approval prompt not delivered", exc_info=True)

    async def on_compaction(self, context_usage_pct: float) -> None:
        logger.debug("Pumble: compaction status %.0f%%", context_usage_pct)

    async def on_done(self, stop_reason: str = "") -> None:
        if self._finalized:
            return
        self._finalized = True
        # Before the answer, so the indicator and the reply are never both on
        # screen. A failed delete still leaves the answer deliverable.
        await self._clear_thinking()
        ok = stop_reason != "error"
        raw = self.text() or ("…" if ok else "⚠️ Something went wrong — please retry.")
        # Widget-channel options path: keep BOTH halves. apply_options_cap returns
        # the body plus the choices that fit max_buttons (any overflow is already
        # appended to the body as numbered text), so nothing is silently lost.
        body, choices = apply_options_cap(*split_options_trailer(raw), self.capabilities)
        # Screened at the send boundary on the DISPLAY form. Pumble renders
        # markdown, so a credential the driver's literal stream scan could not
        # match contiguously (split by emphasis, or inside a link) is reassembled
        # on screen; apply_options_cap display-redacts the overflowed choices but
        # returns the body itself unscrubbed. History is persisted separately from
        # the driver's own text, so this covers the shipped bytes only.
        content = self.redact_for_target(body or raw)
        chunks = split_markdown_safe(content, self.capabilities.max_message_chars) or [content]
        for chunk in chunks:
            # The answer carries no blocks: the choices are offered as their own
            # message below, so the answer stays plain text and pressing a choice
            # rewrites only the offer.
            delivered = await self._client.send_message(
                self._conversation_id, chunk, self._thread_root_id
            )
            if not delivered:
                # A dropped reply must NOT be recorded as a delivered turn: the
                # user sees nothing while history and the session claim success.
                # Raising routes it through the driver's failure path.
                raise RuntimeError(
                    f"Pumble message was not delivered (conversation={self._conversation_id})"
                )
        if choices:
            await self._offer_choices(choices)
        # ✅ replaces 👀 only once the answer is actually delivered, so the mark
        # never claims a turn finished that failed to send.
        if self._trigger_message_id and ok:
            await self._react(REACTION_WORKING, add=False)
            await self._react(REACTION_DONE, add=True)

    async def _react(self, code: str, *, add: bool) -> None:
        """Set or clear one status reaction on the trigger message, never raising.

        The client's reaction calls are already best-effort, but this is the seam
        that makes the renderer's promise true on its own: ``on_turn_start`` must
        not abort a turn over decoration, and ``on_done`` runs these AFTER the
        answer was delivered, where a raise would send a delivered turn down the
        driver's failure path.
        """
        try:
            if add:
                await self._client.add_reaction(self._trigger_message_id, code)
            else:
                await self._client.remove_reaction(self._trigger_message_id, code)
        except Exception:
            logger.debug("Pumble: status reaction %s not applied", code, exc_info=True)

    async def _offer_choices(self, choices: list[str]) -> None:
        """Offer the answer's choices as buttons in their own message.

        PERSISTED in a one-to-one conversation, EPHEMERAL in a channel with other
        members. The two surfaces answer different objections and neither wins
        outright. A persisted offer can rewrite itself to the chosen answer when a
        button is pressed, so the transcript records what was asked and what was
        picked. But an allow-list denies a press from anybody but the owner, so in
        a shared channel a persisted offer would show every member buttons that
        silently do nothing -- worse than not showing them controls at all. An
        unreadable channel type resolves to ephemeral, the narrower surface.

        Any previous offer here is retired first, so at most one offer per
        conversation is ever live. Without that, an offer nobody pressed stays
        clickable indefinitely and a press months later injects its text as a
        fresh turn.

        Best-effort: the choices are also still present as text in the answer the
        shared options helper produced, so a failed offer costs an affordance, not
        the information. Falls back to a plain message when no recipient is known,
        since an ephemeral message must be addressed to a user.
        """
        await self._retire_previous_offer()
        blocks = [self._text_block(OPTIONS_TEXT), *self._option_blocks(choices)]
        try:
            if not self._user_id:
                posted = await self._client.send_message(
                    self._conversation_id, OPTIONS_TEXT, self._thread_root_id, blocks
                )
                self._note_offer_thread(posted)
                return
            if await self._is_direct():
                posted = await self._client.send_message(
                    self._conversation_id, OPTIONS_TEXT, self._thread_root_id, blocks
                )
                self._note_offer_thread(posted)
                if posted and self._offers is not None:
                    self._offers.record(
                        offer_scope(self._conversation_id, self._thread_root_id),
                        posted,
                        _superseded_text(choices),
                    )
                return
            posted = await self._client.send_ephemeral(
                self._conversation_id,
                OPTIONS_TEXT,
                self._user_id,
                blocks,
                thread_root_id=self._thread_root_id,
            )
            self._note_offer_thread(posted)
        except Exception:
            logger.debug("Pumble: option buttons not offered", exc_info=True)

    def _note_offer_thread(self, message_id: str) -> None:
        """Record the offer's thread so a press answers in it (see ``note_thread``)."""
        if self._offers is not None and message_id:
            self._offers.note_thread(message_id, self._thread_root_id)

    async def _is_direct(self) -> bool:
        """Whether this conversation is one-to-one, resolving a failure to ``False``.

        Wrapped separately from the send so that failing to CLASSIFY the channel
        costs the better surface, not the offer: an exception escaping into the
        caller's handler would drop the buttons altogether, which is a worse
        outcome than posting them ephemerally.
        """
        try:
            return await self._client.is_direct_conversation(self._conversation_id)
        except Exception:
            logger.debug("Pumble: channel type unresolved, offering ephemerally", exc_info=True)
            return False

    async def _retire_previous_offer(self) -> None:
        """Strip the buttons from this conversation's previous offer, if any.

        Rewriting with text and no blocks clears them (see ``edit_message``). The
        text left behind lists what was offered, so the record survives -- the
        buttons are what must not.

        Best-effort and deliberately silent: failing to tidy a superseded offer
        must not stop the new one being posted, which is the affordance the user
        is actually waiting for.
        """
        if self._offers is None:
            return
        previous = self._offers.take(offer_scope(self._conversation_id, self._thread_root_id))
        if previous is None:
            return
        message_id, superseded_text = previous
        try:
            await self._client.edit_message(self._conversation_id, message_id, superseded_text)
        except Exception:
            logger.debug("Pumble: superseded offer not retired", exc_info=True)

    @staticmethod
    def _text_block(text: str) -> dict[str, Any]:
        """One ``rich_text`` block carrying *text*.

        Required whenever a message also carries buttons: Pumble renders ``blocks``
        when it can parse them and treats the top-level ``text`` as a FALLBACK for
        when it cannot, so a message with an actions block and its words only in
        ``text`` renders as bare buttons with no explanation. ``rich_text`` is used
        rather than ``section`` because a message supports only ``rich_text``,
        ``actions`` and ``divider`` -- ``section`` is a modal / home-view block.
        """
        return {
            "type": "rich_text",
            "elements": [
                {"type": "rich_text_section", "elements": [{"type": "text", "text": text}]}
            ],
        }

    @staticmethod
    def _option_blocks(choices: list[str]) -> list[dict[str, Any]]:
        """One actions block of choice buttons.

        The choice TEXT is the value: the shared contract is that pressing an
        option sends that option verbatim as the user's next message, so the
        dispatcher can forward it without a lookup table that could go stale
        between the render and the press.
        """
        return [
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": choice[:75]},
                        "onAction": PUMBLE_ACTION_OPTION,
                        "value": choice,
                    }
                    for choice in choices
                ],
            }
        ]

    async def close(self) -> None:
        """Idempotent teardown -- finalise if ``on_done`` was never reached.

        Runs from the driver's ``finally``, so a failed send here is logged
        rather than raised: raising would replace whatever error brought the turn
        down with a delivery error and lose the real cause.
        """
        if not self._finalized:
            try:
                await self.on_done(stop_reason="error")
            except Exception:
                logger.warning(
                    "Pumble: could not deliver the error reply to %s",
                    self._conversation_id,
                    exc_info=True,
                )
        # Belt and braces: on_done clears it, but a turn that died before
        # reaching it (or an on_done that raised on the FIRST send) would
        # otherwise strand the indicator on screen with nothing to remove it.
        await self._clear_thinking()

    # -- Helpers ------------------------------------------------------------

    def text(self) -> str:
        """The complete accumulated answer, buffer joined and stripped.

        Any ``[OPTIONS:]`` trailer is returned VERBATIM: it is ``on_done`` that
        splits it off (``split_options_trailer`` + ``apply_options_cap``) and
        posts the choices as buttons in a message of their own, so the text kept
        here is only ever the answer body plus that raw trailer.

        History is persisted separately by ``messaging.dispatch`` from the
        driver's own accumulated text, so the two need not agree byte for byte --
        a difference visible only in the transcript, never to the user.
        """
        return "".join(self._buf).strip()
