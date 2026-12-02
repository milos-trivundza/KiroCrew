"""Pumble dispatch: the ``/kiro`` subcommands, approvals, busy fold and notices.

Each test drives one branch of ``PumbleDispatcher`` against fakes and asserts what
reached the conversation (or the seam it delegates to), so a branch cannot drift
into silence -- the failure mode the dispatcher's "say so plainly" rule exists for:

* every ``/kiro`` subcommand answers, and a missing service says it is missing;
* a typed or pressed approval resolves only a live prompt, and says when it did not;
* a message arriving mid-turn is steered, re-run, or answered with "resend";
* context notices: recycle warning, hard-threshold compaction, the soft latch;
* ``/kiro compact``: busy / retiring / absent sessions, unsupported backends, and
  every result type, always releasing what it acquired.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew.config.sections import ACTIVATION_ALWAYS, ACTIVATION_MENTION
from kiro_crew.messaging.commands import COMPACT_ACCOUNT_CHANGED_TEXT
from kiro_crew.messaging.driver import APPROVAL_AUTO, APPROVAL_TRUST
from kiro_crew.pumble import transport_dispatch as td
from kiro_crew.pumble.client import CHANNEL_TYPE_FORBIDDEN, CHANNEL_TYPE_UNKNOWN, PumbleInteraction
from kiro_crew.pumble.commands import HELP_TEXT
from kiro_crew.pumble.renderer import (
    PUMBLE_ACTION_APPROVE,
    PUMBLE_ACTION_DENY,
    PUMBLE_ACTION_OPTION,
)
from kiro_crew.pumble.transport import PumbleInboundMessage, PumbleTransport

BOT = "U-bot"
OWNER = "U-owner"
BOT_DM = "C-bot-dm"
ROOM = "C-room"
_TYPES = {BOT_DM: "DIRECT", ROOM: "PUBLIC"}
# Every DM message is answered in a thread; a top-level one ("m-in") roots its own.
DM_KEY = f"pumble:kirocrew:direct_topic:{OWNER}:m-in"
DM_ROUTE = ("direct_topic", f"{OWNER}:m-in")


class _FakeClient:
    def __init__(self) -> None:
        self.bot_user_id = BOT
        self.sent: list[tuple[str, str]] = []
        self.edits: list[tuple[str, str, str]] = []

    async def channel_type(self, conversation_id: str) -> str:
        return _TYPES.get(conversation_id, "PUBLIC")

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        return await self.channel_type(conversation_id) in ("DIRECT", "SELF")

    async def send_message(self, conversation_id: str, text: str, *_: Any, **__: Any) -> str:
        self.sent.append((conversation_id, text))
        return "m-sent"

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
        self.edits.append((conversation_id, message_id, text))


class _FakeSessions:
    """A SessionManager double whose answers each test sets."""

    def __init__(self) -> None:
        self.busy: list[bool] = []
        self.provider: Any = None
        self.acquire = True
        self.retiring = False
        self.has = False
        self.released: list[str] = []
        self.reserved: list[str] = []
        self.flush_raises = False
        self.pct = 0.0

    def is_busy(self, session_key: str) -> bool:
        return self.busy.pop(0) if self.busy else False

    def max_generation(self, bucket: str) -> int:
        return 0

    def get_provider(self, session_key: str) -> Any:
        return self.provider

    def reserve_generation(self, session_key: str) -> None:
        self.reserved.append(session_key)

    async def aflush(self) -> None:
        if self.flush_raises:
            raise OSError("disk full")

    async def try_acquire(self, session_key: str) -> bool:
        return self.acquire

    def is_retiring(self, session_key: str) -> bool:
        return self.retiring

    def has_session(self, session_key: str) -> bool:
        return self.has

    def release(self, session_key: str) -> None:
        self.released.append(session_key)

    def compact_wait_budget_secs(self) -> float:
        return 0

    def check_context_usage(self, session_key: str, provider: Any) -> float:
        return self.pct


class _Provider:
    """An ACP provider double: compaction and steer, both recorded."""

    def __init__(self, result: str = "completed", *, raises: bool = False) -> None:
        self.result = result
        self.raises = raises
        self.compacted = 0
        self.waited_with: list[Any] = []

    async def compact(self) -> None:
        self.compacted += 1
        if self.raises:
            raise RuntimeError("acp went away")

    async def wait_for_compaction(self, *, timeout: Any) -> dict[str, str]:
        self.waited_with.append(timeout)
        return {"type": self.result}


class _Gate:
    def __init__(self) -> None:
        self.allow = True
        self.asked: list[str] = []

    async def __call__(
        self, _channel: str, *, text: str = "", has_attachments: bool = False
    ) -> bool:
        self.asked.append(text)
        return self.allow


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> _Gate:
    g = _Gate()
    monkeypatch.setattr(td, "inbound_permitted", g)
    return g


@pytest.fixture
def override(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The process-global YOLO grant, pinned off unless a test turns it on."""
    grant = SimpleNamespace(active=False)
    grant.is_active = lambda: grant.active
    monkeypatch.setattr(td, "safety_override", lambda: grant)
    return grant


@pytest.fixture
def cfg() -> Any:
    return SimpleNamespace(
        agent=SimpleNamespace(default_agent="kirocrew"),
        messaging=SimpleNamespace(idle_reset_minutes=0, daily_reset_hour=-1, dm_scope=""),
        pumble=SimpleNamespace(
            dm_activation=ACTIVATION_ALWAYS,
            channel_activation={},
            soft_threshold_pct=80,
            hard_threshold_pct=95,
        ),
    )


@pytest.fixture
def dispatcher(gate: _Gate, override: SimpleNamespace, cfg: Any) -> Any:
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
def approvals() -> Any:
    """The real registry, with this test's reservations dropped at teardown."""
    yield td._APPROVALS
    td._APPROVALS.discard_reservations(DM_KEY)


def _msg(conversation_id: str, text: str) -> Any:
    return PumbleInboundMessage(
        channel_type="pumble",
        user_id=OWNER,
        conversation_id=conversation_id,
        text=text,
        thread_id=None,
        message_id="m-in",
        member_ids=(OWNER, BOT),
        person_origin=True,
    )


def _sent_texts(d: Any) -> list[str]:
    return [text for _, text in d.client.sent]


class TestReceiptSurface:
    @pytest.mark.asyncio
    async def test_it_sends_and_edits_in_its_own_conversation(self) -> None:
        client = _FakeClient()
        surface = td._PumbleReceiptSurface(client, BOT_DM)  # type: ignore[arg-type]

        msg_id = await surface.send_receipt("queued")
        landed = await surface.edit_receipt(42, "queued (2)")

        assert msg_id == "m-sent"
        assert landed is True
        assert client.sent == [(BOT_DM, "queued")]
        assert client.edits == [(BOT_DM, "42", "queued (2)")]
        assert surface.address_key == td.receipt_address_key("pumble", BOT_DM)


class TestLiveConfig:
    def test_live_cfg_reads_the_shared_live_snapshot(
        self, dispatcher: Any, cfg: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[Any, str]] = []
        fresh = SimpleNamespace(marker="live")

        def _current(fallback: Any, *, log_prefix: str) -> Any:
            seen.append((fallback, log_prefix))
            return fresh

        monkeypatch.setattr(td.live, "current", _current)
        del dispatcher._live_cfg  # back to the class method

        assert dispatcher._live_cfg() is fresh
        assert seen == [(cfg, "pumble")]

    def test_an_inverted_threshold_pair_is_normalized(self, dispatcher: Any, cfg: Any) -> None:
        cfg.pumble.soft_threshold_pct = 95
        cfg.pumble.hard_threshold_pct = 50

        assert dispatcher._thresholds() == (50, 50)

    def test_missing_thresholds_fall_back_to_defaults(self, dispatcher: Any, cfg: Any) -> None:
        cfg.pumble = SimpleNamespace(dm_activation=ACTIVATION_ALWAYS, channel_activation={})

        assert dispatcher._thresholds() == (80, 95)


class TestAdvisoryDelivery:
    @pytest.mark.asyncio
    async def test_notify_without_a_client_is_logged_not_raised(
        self, dispatcher: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        dispatcher.client = None
        with caplog.at_level(logging.ERROR, logger=td.__name__):
            await dispatcher._notify(BOT_DM, "hi")

        assert "dispatcher has no client" in caplog.text

    @pytest.mark.asyncio
    async def test_a_failed_notify_is_logged_not_raised(
        self, dispatcher: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def _refuse(*_: Any, **__: Any) -> str:
            raise RuntimeError("down")

        dispatcher.client.send_message = _refuse
        with caplog.at_level(logging.ERROR, logger=td.__name__):
            await dispatcher._notify(BOT_DM, "hi")

        assert "advisory notice not delivered" in caplog.text

    @pytest.mark.asyncio
    async def test_deliver_reports_landing(self, dispatcher: Any) -> None:
        assert await dispatcher._deliver(BOT_DM, "hi") is True
        assert dispatcher.client.sent == [(BOT_DM, "hi")]

    @pytest.mark.asyncio
    async def test_deliver_without_a_client_did_not_land(self, dispatcher: Any) -> None:
        dispatcher.client = None

        assert await dispatcher._deliver(BOT_DM, "hi") is False


class TestSimpleCommands:
    @pytest.mark.asyncio
    async def test_help(self, dispatcher: Any) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro help"))

        assert dispatcher.client.sent == [(BOT_DM, HELP_TEXT)]

    @pytest.mark.asyncio
    async def test_an_unknown_subcommand_is_help(self, dispatcher: Any) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro spwan"))

        assert dispatcher.client.sent == [(BOT_DM, HELP_TEXT)]

    @pytest.mark.asyncio
    async def test_ping(self, dispatcher: Any) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "/kiro ping"))

        assert dispatcher.client.sent == [(BOT_DM, "🏓 pong")]

    @pytest.mark.asyncio
    async def test_new_bumps_the_generation_and_saves_it(self, dispatcher: Any) -> None:
        before = dispatcher._conv.current_gen(DM_ROUTE)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro new"))

        assert dispatcher._conv.current_gen(DM_ROUTE) == before + 1
        assert dispatcher.sessions.reserved == [dispatcher._session_key(DM_ROUTE)]
        assert _sent_texts(dispatcher) == ["✅ Started a fresh conversation."]

    @pytest.mark.asyncio
    async def test_new_warns_when_the_generation_could_not_be_saved(self, dispatcher: Any) -> None:
        dispatcher.sessions.flush_raises = True

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro new"))

        assert _sent_texts(dispatcher) == [
            "✅ Started a fresh conversation."
            "\n⚠️ The new conversation could not be saved for restart."
        ]

    @pytest.mark.asyncio
    async def test_compact_clears_the_soft_nudge_latch(self, dispatcher: Any) -> None:
        dispatcher._conv.set_awaiting(DM_ROUTE)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro compact"))

        assert not dispatcher._conv.is_awaiting(DM_ROUTE)
        assert _sent_texts(dispatcher) == ["ℹ️ There's no conversation to compact yet."]

    @pytest.mark.asyncio
    async def test_stop_without_a_client_is_a_no_op(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stops: list[str] = []

        async def _stop(_sessions: Any, session_key: str, **_: Any) -> str:
            stops.append(session_key)
            return ""

        monkeypatch.setattr(td, "stop_running_turn", _stop)
        dispatcher.client = None

        await dispatcher._handle_command(_msg(BOT_DM, "/kiro stop"), "stop", "", DM_ROUTE)

        assert stops == []

    @pytest.mark.asyncio
    async def test_yolo_is_audited_as_the_caller(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, dict[str, Any]]] = []

        async def _yolo(arg: str, **kw: Any) -> str:
            calls.append((arg, kw))
            return "YOLO on for 30 minutes"

        monkeypatch.setattr(td, "run_yolo_command", _yolo)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro yolo on"))

        assert calls == [
            ("on", {"source": "pumble", "caller": OWNER, "phrasing": td.YOLO_PHRASING_PLAIN})
        ]
        assert _sent_texts(dispatcher) == ["YOLO on for 30 minutes"]


class TestServiceCommands:
    """spawn / task / cron: a missing service says so; a present one is called."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("/kiro spawn do it", "Subagents are not available on this instance."),
            ("/kiro task status", "The task runner is not available on this instance."),
            ("/kiro cron list", "Cron is not running on this instance."),
        ],
    )
    async def test_a_missing_service_says_so(
        self, dispatcher: Any, text: str, expected: str
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, text))

        assert dispatcher.client.sent == [(BOT_DM, expected)]

    @pytest.mark.asyncio
    async def test_spawn_binds_the_rotated_key_and_warns_about_approvals(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = object()
        dispatcher.subagent_manager = manager
        calls: list[tuple[str, Any, str]] = []

        async def _spawn(arg: str, mgr: Any, session_key: str) -> str:
            calls.append((arg, mgr, session_key))
            return "🚀 spawned sa-1"

        monkeypatch.setattr(td, "spawn_task_reply", _spawn)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro spawn write the report"))

        assert calls == [("write the report", manager, DM_KEY)]
        sent = _sent_texts(dispatcher)
        assert sent[0] == "🚀 spawned sa-1"
        assert len(sent) == 2 and "cannot be answered from " in sent[1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arg", ["list", "bg"])
    async def test_spawn_list_does_not_warn(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch, arg: str
    ) -> None:
        dispatcher.subagent_manager = object()

        async def _spawn(*_: Any) -> str:
            return "no subagents"

        monkeypatch.setattr(td, "spawn_task_reply", _spawn)

        await dispatcher.handle_message(_msg(BOT_DM, f"/kiro spawn {arg}"))

        assert _sent_texts(dispatcher) == ["no subagents"]

    @pytest.mark.asyncio
    async def test_spawn_with_no_reply_shows_usage_and_no_warning(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatcher.subagent_manager = object()

        async def _spawn(*_: Any) -> None:
            return None

        monkeypatch.setattr(td, "spawn_task_reply", _spawn)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro spawn"))

        assert _sent_texts(dispatcher) == ["Usage: `/kiro spawn <task>` · `/kiro spawn list`"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [APPROVAL_AUTO, APPROVAL_TRUST])
    async def test_no_approval_warning_when_tools_are_preapproved(
        self, dispatcher: Any, mode: str
    ) -> None:
        dispatcher.approval_mode = mode

        await dispatcher._warn_if_approvals_are_elsewhere(BOT_DM)

        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_no_approval_warning_while_yolo_is_live(
        self, dispatcher: Any, override: SimpleNamespace
    ) -> None:
        override.active = True

        await dispatcher._warn_if_approvals_are_elsewhere(BOT_DM)

        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_task_binds_the_rotated_key(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = object()
        dispatcher.task_runner = runner
        calls: list[tuple[str, Any, str]] = []

        async def _task(arg: str, r: Any, *, session_key: str) -> str:
            calls.append((arg, r, session_key))
            return "task running"

        monkeypatch.setattr(td, "task_arg_reply", _task)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro task run spec.md"))

        assert calls == [("run spec.md", runner, DM_KEY)]
        assert _sent_texts(dispatcher) == ["task running"]

    @pytest.mark.asyncio
    async def test_task_with_no_reply_shows_usage(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatcher.task_runner = object()

        async def _task(*_: Any, **__: Any) -> None:
            return None

        monkeypatch.setattr(td, "task_arg_reply", _task)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro task"))

        assert _sent_texts(dispatcher) == [
            "Usage: `/kiro task run <spec>` | `/kiro task status` | `/kiro task cancel`"
        ]

    @pytest.mark.asyncio
    async def test_cron_is_called_as_the_caller(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = object()
        dispatcher.cron_service = service
        calls: list[tuple[str, Any, dict[str, Any]]] = []

        async def _cron(text: str, svc: Any, **kw: Any) -> str:
            calls.append((text, svc, kw))
            return "2 jobs"

        monkeypatch.setattr(td, "cron_command_reply", _cron)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro cron pause j1"))

        assert calls == [("cron pause j1", service, {"source": "pumble", "caller": OWNER})]
        assert _sent_texts(dispatcher) == ["2 jobs"]

    @pytest.mark.asyncio
    async def test_cron_with_no_reply_shows_usage(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatcher.cron_service = object()
        calls: list[str] = []

        async def _cron(text: str, *_: Any, **__: Any) -> None:
            calls.append(text)
            return None

        monkeypatch.setattr(td, "cron_command_reply", _cron)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro cron"))

        assert calls == ["cron"]
        assert _sent_texts(dispatcher) == [
            "Usage: `/kiro cron list | pause <id> | resume <id> | remove <id>|all`"
        ]


class TestTypedApproval:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("word", ["no", "2", "deny", "N"])
    async def test_a_deny_word_denies(self, dispatcher: Any, approvals: Any, word: str) -> None:
        approvals.reserve(DM_KEY, "r1")
        fut = approvals._pending[approvals.key(DM_KEY, "r1")]

        await dispatcher.handle_message(_msg(BOT_DM, word))

        assert fut.done() and fut.result() is False
        assert _sent_texts(dispatcher) == ["🚫 Denied."]

    @pytest.mark.asyncio
    async def test_an_answer_word_with_nothing_pending_is_an_ordinary_message(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "2"))

        assert [t.user_text for t in turns] == ["2"]
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_a_chatty_yes_is_not_an_answer(
        self, dispatcher: Any, approvals: Any, turns: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        approvals.reserve(DM_KEY, "r1")
        dispatcher.sessions.busy = [True]

        async def _busy(*_: Any, **__: Any) -> None:
            return None

        monkeypatch.setattr(dispatcher, "_handle_busy", _busy)

        await dispatcher.handle_message(_msg(BOT_DM, "yes, but skip the second one"))

        assert approvals.has_pending(DM_KEY)

    @pytest.mark.asyncio
    async def test_an_expired_prompt_says_nothing_was_approved(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """has_pending, then the decision closes before resolve: no false receipt."""
        resolved: list[tuple[str, bool]] = []

        class _Racing:
            def has_pending(self, session_key: str) -> bool:
                return True

            def resolve(self, session_key: str, approved: bool, **_: Any) -> bool:
                resolved.append((session_key, approved))
                return False

        monkeypatch.setattr(td, "_APPROVALS", _Racing())

        await dispatcher.handle_message(_msg(BOT_DM, "ok"))

        assert resolved == [(DM_KEY, True)]
        assert _sent_texts(dispatcher) == [td._APPROVAL_NOT_PENDING]


def _press(action: str, value: str, *, message_id: str = "e-1") -> PumbleInteraction:
    return PumbleInteraction(
        conversation_id=BOT_DM,
        user_id=OWNER,
        on_action=action,
        value=value,
        message_id=message_id,
        source_type="EPHEMERAL_MESSAGE",
    )


class TestApprovalPress:
    @pytest.fixture(autouse=True)
    def _prompt_in_thread(self, dispatcher: Any) -> None:
        # The renderer records the prompt's thread when it posts it.
        dispatcher._offers.note_thread("e-1", "m-in")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("action", "approved", "reply"),
        [(PUMBLE_ACTION_APPROVE, True, "✅ Approved."), (PUMBLE_ACTION_DENY, False, "🚫 Denied.")],
    )
    async def test_a_press_with_the_minted_nonce_resolves(
        self, dispatcher: Any, approvals: Any, action: str, approved: bool, reply: str
    ) -> None:
        nonce = approvals.reserve(DM_KEY, "r1")
        fut = approvals._pending[approvals.key(DM_KEY, "r1")]

        await dispatcher.handle_interaction(_press(action, f"r1:{nonce}"))

        assert fut.done() and fut.result() is approved
        assert _sent_texts(dispatcher) == [reply]

    @pytest.mark.asyncio
    async def test_a_stale_press_resolves_nothing(self, dispatcher: Any, approvals: Any) -> None:
        approvals.reserve(DM_KEY, "r1")

        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_APPROVE, "r1:not-the-nonce"))

        assert approvals.has_pending(DM_KEY)
        assert _sent_texts(dispatcher) == [td._APPROVAL_NOT_PENDING]

    @pytest.mark.asyncio
    async def test_an_unknown_action_is_ignored(self, dispatcher: Any, approvals: Any) -> None:
        nonce = approvals.reserve(DM_KEY, "r1")

        await dispatcher.handle_interaction(_press("some_other_action", f"r1:{nonce}"))

        assert approvals.has_pending(DM_KEY)
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_a_governed_off_channel_ignores_an_approval_press(
        self, dispatcher: Any, approvals: Any, gate: _Gate
    ) -> None:
        nonce = approvals.reserve(DM_KEY, "r1")
        gate.allow = False

        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_APPROVE, f"r1:{nonce}"))

        assert approvals.has_pending(DM_KEY)
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_an_empty_option_press_starts_nothing(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_OPTION, ""))

        assert turns == []
        assert dispatcher.client.edits == []

    @pytest.mark.asyncio
    async def test_an_option_press_without_a_message_id_is_not_collapsed(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_OPTION, "Go", message_id=""))

        assert [t.user_text for t in turns] == ["Go"]
        assert dispatcher.client.edits == []


class TestGateEdges:
    @pytest.mark.asyncio
    async def test_a_governed_off_channel_drops_a_message(
        self, dispatcher: Any, gate: _Gate, turns: list[Any]
    ) -> None:
        gate.allow = False

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro ping"))

        assert gate.asked == [""]
        assert turns == [] and dispatcher.client.sent == []

    def test_a_forbidden_conversation_warns_once(
        self, dispatcher: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=td.__name__):
            first = dispatcher._surface_permits(_msg(ROOM, "hi"), CHANNEL_TYPE_FORBIDDEN)
            second = dispatcher._surface_permits(_msg(ROOM, "hi"), CHANNEL_TYPE_FORBIDDEN)

        assert (first, second) == (False, False)
        assert caplog.text.count("refused to describe a conversation") == 1

    def test_an_unknown_bot_id_warns_once(
        self, dispatcher: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        dispatcher.client.bot_user_id = ""
        with caplog.at_level(logging.WARNING, logger=td.__name__):
            first = dispatcher._mode_permits(_msg(ROOM, "hi"), "PUBLIC")
            second = dispatcher._mode_permits(_msg(ROOM, "hi"), "PUBLIC")

        assert (first, second) == (False, False)
        assert caplog.text.count("own bot user id is unknown") == 1

    def test_no_bot_id_is_no_mention(self, dispatcher: Any) -> None:
        dispatcher.client.bot_user_id = ""
        msg = _msg(ROOM, "hi")
        msg.blocks = [{"type": "user", "user_id": ""}]

        assert dispatcher._mentions_bot(msg) is False

    @pytest.mark.asyncio
    async def test_no_client_means_an_unknown_channel_type(self, dispatcher: Any) -> None:
        dispatcher.client = None

        assert await dispatcher._channel_type(ROOM) == CHANNEL_TYPE_UNKNOWN

    @pytest.mark.asyncio
    async def test_a_turn_without_a_client_is_dropped(
        self, dispatcher: Any, cfg: Any, turns: list[Any]
    ) -> None:
        cfg.pumble.channel_activation = {ROOM: ACTIVATION_ALWAYS}
        dispatcher.client = None

        await dispatcher.handle_message(_msg(ROOM, "hello"))

        assert turns == []

    @pytest.mark.asyncio
    async def test_a_mention_gated_room_needs_the_mention(
        self, dispatcher: Any, cfg: Any, turns: list[Any]
    ) -> None:
        cfg.pumble.channel_activation = {ROOM: ACTIVATION_MENTION}
        mentioned = _msg(ROOM, "hey bot")
        mentioned.blocks = [{"type": "rich_text", "elements": [{"type": "user", "user_id": BOT}]}]

        await dispatcher.handle_message(_msg(ROOM, "chatter"))
        await dispatcher.handle_message(mentioned)

        assert [t.user_text for t in turns] == ["hey bot"]


class TestTurnWiring:
    @pytest.mark.asyncio
    async def test_after_persist_surfaces_the_session_on_the_dashboard(
        self, dispatcher: Any, turns: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kiro_crew.dashboard import channel_slots

        surfaced: list[Any] = []

        async def _surface(d: Any) -> None:
            surfaced.append(d)

        monkeypatch.setattr(channel_slots, "surface_dispatcher_session", _surface)

        await dispatcher.handle_message(_msg(BOT_DM, "hello"))
        await turns[0].after_persist()

        assert surfaced == [dispatcher]

    @pytest.mark.asyncio
    async def test_persist_and_notice_are_bound_to_the_turn(
        self, dispatcher: Any, turns: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        persisted: list[tuple[Any, ...]] = []
        noticed: list[tuple[Any, ...]] = []

        async def _notice(msg: Any, sk: str, provider: Any, route: Any) -> None:
            noticed.append((msg.text, sk, provider, route))

        monkeypatch.setattr(dispatcher, "_persist_turn", lambda *a: persisted.append(a))
        monkeypatch.setattr(dispatcher, "_maybe_notice", _notice)

        await dispatcher.handle_message(_msg(BOT_DM, "hello"))
        turns[0].persist("hello", "hi there", True)
        await turns[0].notice(DM_KEY, "prov")

        assert persisted == [(DM_KEY, "hello", "hi there", True, "kirocrew")]
        assert noticed == [("hello", DM_KEY, "prov", DM_ROUTE)]


class _Steerable:
    def __init__(self, *, active: bool = True, supports: bool = True, lands: bool = True):
        self.supports_steer = supports
        self._active = active
        self._lands = lands
        self.steered: list[str] = []

    def has_active_turn(self) -> bool:
        return self._active

    async def steer(self, text: str) -> bool:
        self.steered.append(text)
        return self._lands


class TestBusy:
    @pytest.mark.asyncio
    async def test_a_turn_that_just_finished_runs_the_message_fresh(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        # Busy at the pre-turn check, idle by the time the fold looks again.
        dispatcher.sessions.busy = [True, False]

        await dispatcher.handle_message(_msg(BOT_DM, "and another thing"))

        assert [t.user_text for t in turns] == ["and another thing"]
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_a_live_turn_is_steered(self, dispatcher: Any, turns: list[Any]) -> None:
        provider = _Steerable()
        dispatcher.sessions.provider = provider
        dispatcher.sessions.busy = [True, True]

        await dispatcher.handle_message(_msg(BOT_DM, "also check logs"))

        assert provider.steered == ["also check logs"]
        assert turns == []
        assert _sent_texts(dispatcher) == ["⏳ Folded into the reply in progress."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "provider",
        [
            _Steerable(active=False),
            _Steerable(supports=False),
            _Steerable(lands=False),
            None,
        ],
        ids=["turn-ended", "no-steer-support", "steer-refused", "no-provider"],
    )
    async def test_an_unsteerable_turn_asks_for_a_resend(
        self, dispatcher: Any, turns: list[Any], provider: Any
    ) -> None:
        dispatcher.sessions.provider = provider
        dispatcher.sessions.busy = [True, True]

        await dispatcher.handle_message(_msg(BOT_DM, "hello?"))

        assert turns == []
        assert _sent_texts(dispatcher) == [
            "⏳ Still working on the previous message — please resend in a moment."
        ]
        if isinstance(provider, _Steerable) and not provider._active:
            assert provider.steered == [], "an ended turn must not be steered"


class _ConvLog:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, Any]] = []
        self.titles: list[tuple[str, str]] = []

    def append(self, session_key: str, role: str, text: str, *, agent: Any, mid: str) -> None:
        assert isinstance(mid, str) and mid
        self.rows.append((session_key, role, text, agent))

    def set_title(self, session_key: str, title: str) -> None:
        self.titles.append((session_key, title))


class TestPersist:
    def test_no_conversation_log_is_a_no_op(self, dispatcher: Any) -> None:
        dispatcher.conv_log = None

        dispatcher._persist_turn(DM_KEY, "hi", "hello", True)

    def test_a_new_turn_records_both_sides_and_a_title(self, dispatcher: Any) -> None:
        log = _ConvLog()
        dispatcher.conv_log = log
        user = "  first line\nsecond line that makes this longer than forty chars"

        dispatcher._persist_turn(DM_KEY, user, "the answer", True, "kirocrew")

        assert log.rows == [
            (DM_KEY, "user", user, "kirocrew"),
            (DM_KEY, "assistant", "the answer", "kirocrew"),
        ]
        assert log.titles == [(DM_KEY, "first line second line that makes this l")]

    def test_an_empty_reply_records_only_the_user(self, dispatcher: Any) -> None:
        log = _ConvLog()
        dispatcher.conv_log = log

        dispatcher._persist_turn(DM_KEY, "hi", "", False)

        assert log.rows == [(DM_KEY, "user", "hi", None)]
        assert log.titles == []

    def test_a_blank_first_message_is_titled_pumble(self, dispatcher: Any) -> None:
        log = _ConvLog()
        dispatcher.conv_log = log

        dispatcher._persist_turn(DM_KEY, "   ", "ok", True)

        assert log.titles == [(DM_KEY, "Pumble")]


@pytest.fixture
def no_recycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(td, "recycle_backend", lambda _provider: None)


class TestNotice:
    @pytest.mark.asyncio
    async def test_a_recycle_backend_gets_the_recycle_warning_only(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _Provider()
        dispatcher.sessions.pct = 99
        asked: list[tuple[Any, str, float]] = []

        def _should(sessions: Any, conv: Any, route: Any, sk: str, pct: float) -> bool:
            asked.append((route, sk, pct))
            return True

        monkeypatch.setattr(td, "recycle_backend", lambda _p: "some-backend")
        monkeypatch.setattr(td, "recycle_warning_should_send", _should)

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)

        assert asked == [(DM_ROUTE, DM_KEY, 99)]
        assert _sent_texts(dispatcher) == [td.context_recycle_warning("`/kiro new`")]
        assert provider.compacted == 0, "a recycle backend is never compacted"

    @pytest.mark.asyncio
    async def test_a_recycle_warning_already_spent_is_not_repeated(
        self, dispatcher: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(td, "recycle_backend", lambda _p: "some-backend")
        monkeypatch.setattr(td, "recycle_warning_should_send", lambda *_: False)
        dispatcher.sessions.pct = 75

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, _Provider(), DM_ROUTE)

        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_a_self_compacting_backend_is_left_alone(
        self, dispatcher: Any, no_recycle: None
    ) -> None:
        provider = _Provider()
        provider.manual_compact_unsupported_backend = "self-compactor"  # type: ignore[attr-defined]
        dispatcher.sessions.pct = 99

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)

        assert provider.compacted == 0
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_below_soft_says_nothing(self, dispatcher: Any, no_recycle: None) -> None:
        dispatcher.sessions.pct = 10

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, _Provider(), DM_ROUTE)

        assert dispatcher.client.sent == []
        assert not dispatcher._conv.is_awaiting(DM_ROUTE)

    @pytest.mark.asyncio
    async def test_hard_threshold_compacts_and_says_so(
        self, dispatcher: Any, no_recycle: None
    ) -> None:
        provider = _Provider("completed")
        dispatcher.sessions.pct = 96
        dispatcher._conv.set_awaiting(DM_ROUTE)

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)

        assert provider.compacted == 1
        assert provider.waited_with == [0]
        assert not dispatcher._conv.is_awaiting(DM_ROUTE)
        assert _sent_texts(dispatcher) == [
            "🗜️ Context was near its limit, so it was compacted automatically."
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("result", ["failed", "timeout"])
    async def test_a_hard_compaction_that_did_not_complete_claims_nothing(
        self, dispatcher: Any, no_recycle: None, result: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        dispatcher.sessions.pct = 96
        with caplog.at_level(logging.WARNING, logger=td.__name__):
            await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, _Provider(result), DM_ROUTE)

        assert dispatcher.client.sent == []
        assert f"compaction reported {result}" in caplog.text

    @pytest.mark.asyncio
    async def test_a_hard_compaction_that_raises_is_contained(
        self, dispatcher: Any, no_recycle: None
    ) -> None:
        provider = _Provider(raises=True)
        dispatcher.sessions.pct = 100

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)

        assert provider.compacted == 1
        assert dispatcher.client.sent == []

    @pytest.mark.asyncio
    async def test_the_soft_nudge_is_latched_once(self, dispatcher: Any, no_recycle: None) -> None:
        dispatcher.sessions.pct = 85
        provider = _Provider()

        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)
        await dispatcher._maybe_notice(_msg(BOT_DM, "x"), DM_KEY, provider, DM_ROUTE)

        sent = _sent_texts(dispatcher)
        assert len(sent) == 1 and "`/kiro compact`" in sent[0]
        assert dispatcher._conv.is_awaiting(DM_ROUTE)
        assert provider.compacted == 0


class TestCompact:
    async def _compact(self, d: Any) -> list[str]:
        await d._handle_compact(_msg(BOT_DM, "/kiro compact"), DM_ROUTE)
        return _sent_texts(d)

    @pytest.mark.asyncio
    async def test_a_retiring_session_says_the_account_changed(self, dispatcher: Any) -> None:
        dispatcher.sessions.acquire = False
        dispatcher.sessions.retiring = True

        assert await self._compact(dispatcher) == [f"ℹ️ {COMPACT_ACCOUNT_CHANGED_TEXT}"]
        assert dispatcher.sessions.released == [], "nothing acquired, nothing released"

    @pytest.mark.asyncio
    async def test_a_busy_session_asks_to_retry(self, dispatcher: Any) -> None:
        dispatcher.sessions.acquire = False
        dispatcher.sessions.has = True

        sent = await self._compact(dispatcher)

        assert len(sent) == 1 and sent[0].startswith("⏳ Still working")
        assert dispatcher.sessions.released == []

    @pytest.mark.asyncio
    async def test_no_session_yet(self, dispatcher: Any) -> None:
        dispatcher.sessions.acquire = False

        assert await self._compact(dispatcher) == ["ℹ️ There's no conversation to compact yet."]

    @pytest.mark.asyncio
    async def test_no_provider_releases_the_session(self, dispatcher: Any) -> None:
        dispatcher.sessions.provider = None

        assert await self._compact(dispatcher) == ["ℹ️ There's no conversation to compact yet."]
        assert dispatcher.sessions.released == [DM_KEY]

    @pytest.mark.asyncio
    async def test_an_unsupported_backend_is_not_sent_compact(self, dispatcher: Any) -> None:
        provider = _Provider()
        provider.manual_compact_unsupported_backend = "self-compactor"  # type: ignore[attr-defined]
        dispatcher.sessions.provider = provider

        sent = await self._compact(dispatcher)

        assert provider.compacted == 0
        assert len(sent) == 1 and "manages compaction automatically" in sent[0]
        assert dispatcher.sessions.released == [DM_KEY]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "reply"),
        [
            ("completed", "🗜️ Context compacted."),
            ("failed", "⚠️ Compaction failed — please try again."),
            ("timeout", "⚠️ Compaction timed out."),
        ],
    )
    async def test_each_result_is_reported(self, dispatcher: Any, result: str, reply: str) -> None:
        provider = _Provider(result)
        dispatcher.sessions.provider = provider

        assert await self._compact(dispatcher) == [reply]
        assert provider.compacted == 1
        assert provider.waited_with == [0]
        assert dispatcher.sessions.released == [DM_KEY]

    @pytest.mark.asyncio
    async def test_an_exception_is_reported_and_releases(self, dispatcher: Any) -> None:
        dispatcher.sessions.provider = _Provider(raises=True)

        assert await self._compact(dispatcher) == ["⚠️ Compaction failed — please try again."]
        assert dispatcher.sessions.released == [DM_KEY]


class TestTrustPress:
    @pytest.fixture(autouse=True)
    def _clean(self, dispatcher: Any) -> Any:
        from kiro_crew.messaging import session_trust

        dispatcher._offers.note_thread("e-1", "m-in")
        dispatcher.sessions.set_approval_policy = lambda *_a, **_k: None
        yield
        session_trust._trusted_sessions.clear()

    @pytest.mark.asyncio
    async def test_trust_approves_this_tool_and_trusts_the_session(
        self, dispatcher: Any, approvals: Any
    ) -> None:
        from kiro_crew.messaging.session_trust import is_session_trusted
        from kiro_crew.pumble.renderer import PUMBLE_ACTION_TRUST

        nonce = approvals.reserve(DM_KEY, "r1")
        fut = approvals._pending[approvals.key(DM_KEY, "r1")]

        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_TRUST, f"r1:{nonce}"))

        assert fut.done() and fut.result() is True
        assert is_session_trusted(DM_KEY)
        assert _sent_texts(dispatcher) == [
            "🤝 Trusted — the rest of this thread's tools auto-approve."
        ]

    @pytest.mark.asyncio
    async def test_a_stale_trust_press_grants_nothing(
        self, dispatcher: Any, approvals: Any
    ) -> None:
        from kiro_crew.messaging.session_trust import is_session_trusted
        from kiro_crew.pumble.renderer import PUMBLE_ACTION_TRUST

        approvals.reserve(DM_KEY, "r1")

        await dispatcher.handle_interaction(_press(PUMBLE_ACTION_TRUST, "r1:not-the-nonce"))

        assert not is_session_trusted(DM_KEY)
        assert _sent_texts(dispatcher) == [td._APPROVAL_NOT_PENDING]

    @pytest.mark.asyncio
    async def test_a_trusted_session_turn_auto_approves(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        from kiro_crew.messaging.session_trust import add_trusted_session

        await dispatcher.handle_message(_msg(BOT_DM, "first"))
        assert turns[0].auto_approve_session() is False

        add_trusted_session(turns[0].session_key)

        assert turns[0].auto_approve_session() is True
