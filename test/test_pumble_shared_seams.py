"""Pumble on the shared seams main requires of every channel.

Each test pins one requirement the shared pipeline places on a channel dispatcher,
so Pumble cannot drift back to a private copy of it:

* ``/kiro stop`` (typed or pressed) goes through ``stop_running_turn`` with the
  caller's own ``owner_token`` and a ``deliver`` that reports what landed, and the
  reply is sent ONCE -- by the helper, not again by the dispatcher.
* ``/kiro stop`` is the one spelling that claims the governance pure-cancel
  exemption, so a governed-off channel can still halt the turn it started, and
  nothing else claims it.
* ``/kiro agent`` is the shared ``/agent`` command, spelled with Pumble's prefix.
* A person's message starts FOREGROUND, and a room turn withholds private context.
* The answer body is screened on its display form before it is posted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew.config.sections import ACTIVATION_ALWAYS
from kiro_crew.messaging import dispatch_admission
from kiro_crew.messaging.queue_drain import owner_token
from kiro_crew.pumble import commands
from kiro_crew.pumble import transport_dispatch as td
from kiro_crew.pumble.client import PumbleInbound, PumbleInteraction
from kiro_crew.pumble.renderer import PUMBLE_ACTION_APPROVE, PUMBLE_ACTION_STOP, PumbleRenderer
from kiro_crew.pumble.transport import PUMBLE_CAPABILITIES, PumbleInboundMessage, PumbleTransport
from kiro_crew.start_priority import StartPriority

BOT = "U-bot"
OWNER = "U-owner"
BOT_DM = "C-bot-dm"
ROOM = "C-room"
_TYPES = {BOT_DM: "DIRECT", ROOM: "PUBLIC"}


class _FakeClient:
    def __init__(self) -> None:
        self.bot_user_id = BOT
        self.sent: list[tuple[str, str]] = []

    async def channel_type(self, conversation_id: str) -> str:
        return _TYPES.get(conversation_id, "PUBLIC")

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        return await self.channel_type(conversation_id) in ("DIRECT", "SELF")

    async def send_message(self, conversation_id: str, text: str, *_: Any, **__: Any) -> str:
        self.sent.append((conversation_id, text))
        return "m-sent"

    async def edit_message(self, *_: Any, **__: Any) -> None:
        return None


class _FakeSessions:
    def is_busy(self, session_key: str) -> bool:
        return False

    def max_generation(self, bucket: str) -> int:
        return 0


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the ``text`` every governance check was asked with; always permit."""
    asked: list[str] = []

    async def _permitted(_channel: str, *, text: str = "", has_attachments: bool = False) -> bool:
        asked.append(text)
        return True

    monkeypatch.setattr(td, "inbound_permitted", _permitted)
    return asked


@pytest.fixture
def dispatcher(gate: list[str]) -> Any:
    cfg = SimpleNamespace(
        agent=SimpleNamespace(default_agent="kirocrew"),
        messaging=SimpleNamespace(idle_reset_minutes=0, daily_reset_hour=-1, dm_scope=""),
        pumble=SimpleNamespace(
            dm_activation=ACTIVATION_ALWAYS,
            channel_activation={ROOM: ACTIVATION_ALWAYS},
            soft_threshold_pct=80,
            hard_threshold_pct=95,
        ),
    )
    d = td.PumbleDispatcher(
        sessions=_FakeSessions(),  # type: ignore[arg-type]
        ctx_builder=SimpleNamespace(),  # type: ignore[arg-type]
        cfg=cfg,  # type: ignore[arg-type]
    )
    d.client = _FakeClient()  # type: ignore[assignment]
    d._live_cfg = lambda: cfg  # type: ignore[method-assign]
    d.transport = PumbleTransport(d.client, allowed_user_ids=[OWNER])  # type: ignore[arg-type]
    return d


@pytest.fixture
def turns(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    captured: list[Any] = []

    async def _drive(turn: Any, **_: Any) -> None:
        captured.append(turn)

    monkeypatch.setattr(td, "drive_turn", _drive)
    monkeypatch.setattr(td, "build_directive_consumer", lambda **_: None)
    return captured


@pytest.fixture
def stops(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture every ``stop_running_turn`` call; deliver its reply like the helper does."""
    calls: list[dict[str, Any]] = []

    async def _stop(sessions: Any, session_key: str, **kw: Any) -> str:
        calls.append({"session_key": session_key, **kw})
        await kw["deliver"]("stopped")
        return "stopped"

    monkeypatch.setattr(td, "stop_running_turn", _stop)
    return calls


def _msg(conversation_id: str, text: str, *, person: bool = True) -> Any:
    return PumbleInboundMessage(
        channel_type="pumble",
        user_id=OWNER,
        conversation_id=conversation_id,
        text=text,
        thread_id=None,
        message_id="m-in",
        member_ids=(OWNER, BOT),
        person_origin=person,
    )


class TestStop:
    @pytest.mark.asyncio
    async def test_typed_stop_runs_the_shared_helper_as_the_caller(
        self, dispatcher: Any, stops: list[dict[str, Any]]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro stop"))

        assert len(stops) == 1
        assert stops[0]["owner"] == owner_token("pumble", (OWNER,))
        assert stops[0]["session_key"] == f"pumble:kirocrew:direct_topic:{OWNER}:m-in"

    @pytest.mark.asyncio
    async def test_the_stop_reply_is_sent_once(
        self, dispatcher: Any, stops: list[dict[str, Any]]
    ) -> None:
        """The helper delivers it; a second send from the dispatcher would double it."""
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro stop"))

        assert dispatcher.client.sent == [(BOT_DM, "stopped")]

    @pytest.mark.asyncio
    async def test_deliver_reports_a_failed_send_as_not_landed(self, dispatcher: Any) -> None:
        """A swallowed failure must read False, or the escalation arms unannounced."""

        async def _refuse(*_: Any, **__: Any) -> str:
            raise RuntimeError("down")

        dispatcher.client.send_message = _refuse

        assert await dispatcher._deliver(BOT_DM, "hi") is False

    @pytest.mark.asyncio
    async def test_the_stop_button_runs_the_same_helper(
        self, dispatcher: Any, stops: list[dict[str, Any]]
    ) -> None:
        await dispatcher.handle_interaction(
            PumbleInteraction(
                conversation_id=BOT_DM, user_id=OWNER, on_action=PUMBLE_ACTION_STOP, value="stop"
            )
        )

        assert len(stops) == 1
        assert stops[0]["owner"] == owner_token("pumble", (OWNER,))


class TestGovernanceCancelExemption:
    def test_the_stop_spelling_is_discoverable_and_shared(self) -> None:
        """The shared exemption mirrors every channel's stop table by this name."""
        assert commands._STOP_ALIASES == frozenset({commands.STOP_COMMAND})
        assert commands.STOP_COMMAND in dispatch_admission._CANCEL_ALIASES
        assert dispatch_admission.is_pure_cancel("  /KIRO STOP ")

    @pytest.mark.asyncio
    async def test_a_typed_stop_claims_it(
        self, dispatcher: Any, gate: list[str], stops: list[dict[str, Any]]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro stop"))

        assert gate == ["/kiro stop"]

    @pytest.mark.asyncio
    async def test_an_ordinary_message_does_not(
        self, dispatcher: Any, gate: list[str], turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "please stop"))

        assert gate == [""]

    @pytest.mark.asyncio
    async def test_another_channels_stop_spelling_does_not(
        self, dispatcher: Any, gate: list[str], turns: list[Any]
    ) -> None:
        """``/stop`` is no stop on Pumble, so it must not pass a deny into a turn."""
        await dispatcher.handle_message(_msg(BOT_DM, "/stop"))

        assert gate == [""]

    @pytest.mark.asyncio
    async def test_the_stop_button_claims_it(
        self, dispatcher: Any, gate: list[str], stops: list[dict[str, Any]]
    ) -> None:
        await dispatcher.handle_interaction(
            PumbleInteraction(
                conversation_id=BOT_DM, user_id=OWNER, on_action=PUMBLE_ACTION_STOP, value="stop"
            )
        )

        assert gate == [commands.STOP_COMMAND]

    @pytest.mark.asyncio
    async def test_an_approval_press_does_not(self, dispatcher: Any, gate: list[str]) -> None:
        await dispatcher.handle_interaction(
            PumbleInteraction(
                conversation_id=BOT_DM, user_id=OWNER, on_action=PUMBLE_ACTION_APPROVE, value="1:n"
            )
        )

        assert gate == [""]


class TestAgentCommand:
    def test_it_parses_with_its_argument(self) -> None:
        assert commands.parse_command("/kiro agent reviewer") == ("agent", "reviewer")
        assert commands.parse_command("/kiro agent") == ("agent", "")

    def test_help_advertises_it(self) -> None:
        assert "`/kiro agent`" in commands.HELP_TEXT

    @pytest.mark.asyncio
    async def test_it_is_the_shared_command_with_pumbles_prefix(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, Any] = {}

        async def _agent_cmd(picks: Any, route: Any, arg: str, **kw: Any) -> str:
            seen.update(route=route, arg=arg, prefix=kw["prefix"])
            return "agent reply"

        monkeypatch.setattr(td, "handle_channel_agent_command", _agent_cmd)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro agent Reviewer"))

        assert seen == {
            "route": ("direct_topic", f"{OWNER}:m-in"),
            "arg": "Reviewer",
            "prefix": "/kiro ",
        }
        assert dispatcher.client.sent == [(BOT_DM, "agent reply")]


class TestTurnFields:
    @pytest.mark.asyncio
    async def test_a_persons_message_starts_foreground(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "hello"))

        assert turns[0].start_priority is StartPriority.FOREGROUND

    @pytest.mark.asyncio
    async def test_a_message_not_from_a_person_starts_background(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "hello", person=False))

        assert turns[0].start_priority is StartPriority.BACKGROUND

    @pytest.mark.asyncio
    async def test_a_dm_keeps_full_context_and_a_room_withholds_it(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "hello"))
        await dispatcher.handle_message(_msg(ROOM, "hello"))

        assert [t.minimal_context for t in turns] == [False, True]

    @pytest.mark.asyncio
    async def test_the_transport_marks_a_received_message_as_a_persons(self) -> None:
        received: list[Any] = []

        async def _dispatch(msg: Any) -> None:
            received.append(msg)

        transport = PumbleTransport(
            _FakeClient(), allowed_user_ids=[OWNER], dispatch=_dispatch  # type: ignore[arg-type]
        )
        await transport.receive(
            PumbleInbound(message_id="m1", conversation_id=BOT_DM, user_id=OWNER, text="hi")
        )

        assert [m.person_origin for m in received] == [True]


class TestAnswerScreening:
    @pytest.mark.asyncio
    async def test_a_credential_split_by_emphasis_is_redacted_before_posting(self) -> None:
        client = _FakeClient()
        renderer = PumbleRenderer(client, BOT_DM, PUMBLE_CAPABILITIES)  # type: ignore[arg-type]
        await renderer.on_text_chunk("key AKIA**IOSF**ODNN7EXAMPLE")

        await renderer.on_done()

        posted = " ".join(text for _, text in client.sent)
        assert "IOSF" not in posted
        assert "[REDACTED" in posted
