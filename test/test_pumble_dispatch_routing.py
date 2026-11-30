"""Pumble dispatch: which session a message lands in, and what it may touch.

Pumble delivers every message an AUTHORIZING USER sends -- in public channels, and
in their DMs with colleagues -- not only messages addressed to the bot. Each test
here pins one consequence of that, all found in review rather than in use:

* Sessions are keyed on the ROUTE. Keying on the peer alone made one agent context
  span the owner's DM and every channel they mentioned the bot in.
* The surface gate (not a member / not visible) runs BEFORE the command intercept
  and the typed approval read, so "ok" typed to a colleague cannot approve a tool.
* A peer's proactive-send DM is learned only from a DIRECT conversation the bot is
  positively a member of.
* An option press counts as addressing the bot, keeps its thread, and is never
  read as a command or an approval (the option text is model-authored).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest

from kiro_crew.config.sections import ACTIVATION_ALWAYS
from kiro_crew.pumble import transport_dispatch as td
from kiro_crew.pumble.client import PumbleAuthError, PumbleClient, PumbleInteraction
from kiro_crew.pumble.renderer import PUMBLE_ACTION_OPTION, PumbleRenderer
from kiro_crew.pumble.transport import (
    PUMBLE_CAPABILITIES,
    PumbleInboundMessage,
    PumbleTransport,
)

BOT = "U-bot"
OWNER = "U-owner"
COLLEAGUE = "U-colleague"
BOT_DM = "C-bot-dm"
COLLEAGUE_DM = "C-colleague-dm"
ROOM = "C-room"

_TYPES = {BOT_DM: "DIRECT", COLLEAGUE_DM: "DIRECT", ROOM: "PUBLIC"}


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
def dispatcher(monkeypatch: pytest.MonkeyPatch) -> Any:
    async def _permitted(_channel: str, *, text: str = "", has_attachments: bool = False) -> bool:
        return True

    monkeypatch.setattr(td, "inbound_permitted", _permitted)
    cfg = SimpleNamespace(
        agent=SimpleNamespace(default_agent="kirocrew"),
        messaging=SimpleNamespace(idle_reset_minutes=0, daily_reset_hour=-1, dm_scope=""),
        pumble=SimpleNamespace(
            dm_activation=ACTIVATION_ALWAYS,
            channel_activation={},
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
    # Per-turn fields are read from the LIVE config; pin it to this test's copy.
    d._live_cfg = lambda: cfg  # type: ignore[method-assign]
    d.transport = PumbleTransport(d.client, allowed_user_ids=[OWNER])  # type: ignore[arg-type]
    return d


@pytest.fixture
def turns(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Capture every turn handed to the shared driver instead of running one."""
    captured: list[Any] = []

    async def _drive(turn: Any, **_: Any) -> None:
        captured.append(turn)

    monkeypatch.setattr(td, "drive_turn", _drive)
    monkeypatch.setattr(td, "build_directive_consumer", lambda **_: None)
    return captured


def _msg(conversation_id: str, text: str, *, members: tuple[str, ...] = ()) -> Any:
    return PumbleInboundMessage(
        channel_type="pumble",
        user_id=OWNER,
        conversation_id=conversation_id,
        text=text,
        thread_id=None,
        message_id="m-in",
        member_ids=members,
    )


class TestRouteScopedSessions:
    def test_a_dm_keys_on_the_peer_and_a_room_on_the_conversation(self, dispatcher: Any) -> None:
        dm_key = dispatcher._session_key(dispatcher._route(OWNER, BOT_DM, "DIRECT"))
        room_key = dispatcher._session_key(dispatcher._route(OWNER, ROOM, "PUBLIC"))

        assert dm_key == f"pumble:kirocrew:direct:{OWNER}"
        assert room_key == f"pumble:kirocrew:forum:{ROOM}"

    def test_two_rooms_do_not_share_a_session(self, dispatcher: Any) -> None:
        a = dispatcher._session_key(dispatcher._route(OWNER, "C-a", "PUBLIC"))
        b = dispatcher._session_key(dispatcher._route(OWNER, "C-b", "PRIVATE"))

        assert a != b

    def test_an_unreadable_type_is_a_room_not_the_dm(self, dispatcher: Any) -> None:
        """Isolation fails toward the narrower audience, never into the DM."""
        route = dispatcher._route(OWNER, "C-x", td.CHANNEL_TYPE_UNKNOWN)

        assert route == (td.CHAT_TYPE_FORUM, "C-x")

    @pytest.mark.asyncio
    async def test_a_room_turn_runs_under_the_room_session(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        dispatcher.cfg.pumble.channel_activation = {ROOM: ACTIVATION_ALWAYS}

        await dispatcher.handle_message(_msg(ROOM, "summarise this"))

        assert [t.session_key for t in turns] == [f"pumble:kirocrew:forum:{ROOM}"]


class TestTypedApprovalScope:
    """The reported hazard: "ok" to a colleague approved a tool pending elsewhere."""

    @pytest.fixture
    def pending(self, dispatcher: Any) -> Any:
        key = dispatcher._session_key(dispatcher._route(OWNER, BOT_DM, "DIRECT"))
        yield key
        td._APPROVALS.discard_reservations(key)

    @pytest.mark.asyncio
    async def test_ok_in_a_colleague_dm_does_not_resolve(
        self, dispatcher: Any, pending: str
    ) -> None:
        td._APPROVALS.reserve(pending, "r1")

        await dispatcher.handle_message(_msg(COLLEAGUE_DM, "ok", members=(OWNER, COLLEAGUE)))

        assert td._APPROVALS.has_pending(pending), "the tool must still be waiting"
        assert dispatcher.client.sent == [], "nothing may be posted into their DM"

    @pytest.mark.asyncio
    async def test_ok_in_a_room_does_not_resolve_a_dm_prompt(
        self, dispatcher: Any, pending: str, turns: list[Any]
    ) -> None:
        td._APPROVALS.reserve(pending, "r1")

        await dispatcher.handle_message(_msg(ROOM, "ok"))

        assert td._APPROVALS.has_pending(pending)
        assert turns == [], "an unaddressed room message still needs a mention"

    @pytest.mark.asyncio
    async def test_ok_in_the_bot_dm_resolves(self, dispatcher: Any, pending: str) -> None:
        td._APPROVALS.reserve(pending, "r1")

        await dispatcher.handle_message(_msg(BOT_DM, "ok", members=(OWNER, BOT)))

        assert not td._APPROVALS.has_pending(pending)
        assert dispatcher.client.sent == [(BOT_DM, "✅ Approved.")]


class TestCommandsNeedAServableSurface:
    @pytest.mark.asyncio
    async def test_new_typed_in_a_colleague_dm_is_not_a_command(self, dispatcher: Any) -> None:
        route = dispatcher._route(OWNER, BOT_DM, "DIRECT")
        before = dispatcher._conv.current_gen(route)

        await dispatcher.handle_message(_msg(COLLEAGUE_DM, "/new", members=(OWNER, COLLEAGUE)))

        assert dispatcher._conv.current_gen(route) == before
        assert dispatcher.client.sent == []


class TestDirectConversationLearning:
    @pytest.mark.asyncio
    async def test_a_confirmed_bot_dm_is_learned(self, dispatcher: Any, turns: list[Any]) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "hi", members=(OWNER, BOT)))

        assert dispatcher.transport._dm_conversations == {OWNER: BOT_DM}

    @pytest.mark.asyncio
    async def test_a_room_is_never_learned_as_the_dm(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        dispatcher.cfg.pumble.channel_activation = {ROOM: ACTIVATION_ALWAYS}

        await dispatcher.handle_message(_msg(ROOM, "hi"))

        assert dispatcher.transport._dm_conversations == {}

    @pytest.mark.asyncio
    async def test_a_colleague_dm_is_never_learned(self, dispatcher: Any) -> None:
        await dispatcher.handle_message(_msg(COLLEAGUE_DM, "hi", members=(OWNER, COLLEAGUE)))

        assert dispatcher.transport._dm_conversations == {}

    @pytest.mark.asyncio
    async def test_a_dm_without_a_member_list_is_served_but_not_learned(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        """Serving fails open on a missing list; learning must not."""
        await dispatcher.handle_message(_msg(BOT_DM, "hi", members=()))

        assert len(turns) == 1
        assert dispatcher.transport._dm_conversations == {}


class TestOptionPress:
    def _press(self, value: str, message_id: str = "e-offer") -> PumbleInteraction:
        return PumbleInteraction(
            conversation_id=ROOM,
            user_id=OWNER,
            on_action=PUMBLE_ACTION_OPTION,
            value=value,
            message_id=message_id,
            source_type="EPHEMERAL_MESSAGE",
        )

    @pytest.mark.asyncio
    async def test_a_press_in_a_mention_gated_room_starts_a_turn_in_its_thread(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        """It carries no mention block, so it used to be refused silently."""
        dispatcher._offers.note_thread("e-offer", "T-root")

        await dispatcher.handle_interaction(self._press("Show the logs"))

        assert len(turns) == 1
        assert turns[0].user_text == "Show the logs"
        assert turns[0].renderer._thread_root_id == "T-root"

    @pytest.mark.asyncio
    async def test_a_press_is_never_run_as_a_command(
        self, dispatcher: Any, turns: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran: list[str] = []

        async def _yolo(arg: str, **_: Any) -> str:
            ran.append(arg)
            return "on"

        monkeypatch.setattr(td, "run_yolo_command", _yolo)

        await dispatcher.handle_interaction(self._press("/kiro yolo on"))

        assert ran == [], "a model-authored label must not arm auto-approve"
        assert [t.user_text for t in turns] == ["/kiro yolo on"]

    @pytest.mark.asyncio
    async def test_a_press_is_never_read_as_an_approval(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        key = dispatcher._session_key(dispatcher._route(OWNER, ROOM, "PUBLIC"))
        td._APPROVALS.reserve(key, "r1")
        try:
            await dispatcher.handle_interaction(self._press("yes"))

            assert td._APPROVALS.has_pending(key)
        finally:
            td._APPROVALS.discard_reservations(key)

    @pytest.mark.asyncio
    async def test_a_press_does_not_reopen_a_room_switched_off(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        dispatcher.cfg.pumble.channel_activation = {ROOM: "off"}

        await dispatcher.handle_interaction(self._press("Show the logs"))

        assert turns == []


class _RaisingReactions:
    """Reactions that raise the way a missing scope used to make them."""

    bot_user_id = ""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def add_reaction(self, *_: Any) -> None:
        raise PumbleAuthError("Pumble rejected the app credentials")

    async def remove_reaction(self, *_: Any) -> None:
        raise PumbleAuthError("Pumble rejected the app credentials")

    async def send_ephemeral(self, *_: Any, **__: Any) -> str:
        return "e-1"

    async def delete_ephemeral(self, *_: Any) -> None:
        return None

    async def send_message(self, conversation_id: str, text: str, *_: Any, **__: Any) -> str:
        self.sent.append(text)
        return "m-1"


class TestReactionsAreDecoration:
    @pytest.mark.asyncio
    async def test_a_failing_reaction_neither_aborts_nor_fails_a_turn(self) -> None:
        client = _RaisingReactions()
        renderer = PumbleRenderer(
            client,  # type: ignore[arg-type]
            BOT_DM,
            PUMBLE_CAPABILITIES,
            user_id=OWNER,
            trigger_message_id="m-in",
        )

        await renderer.on_turn_start()
        await renderer.on_text_chunk("the answer")
        await renderer.on_done()

        assert client.sent == ["the answer"]


class _Resp:
    def __init__(self, status: int) -> None:
        self.status = status

    async def __aenter__(self) -> "_Resp":
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def json(self) -> dict[str, str]:
        return {}


class _Session:
    closed = False

    def __init__(self, status: int) -> None:
        self._status = status

    def request(self, *_: Any, **__: Any) -> _Resp:
        return _Resp(self._status)

    def post(self, *_: Any, **__: Any) -> _Resp:
        return _Resp(self._status)

    def put(self, *_: Any, **__: Any) -> _Resp:
        return _Resp(self._status)


def _client(status: int) -> PumbleClient:
    client = PumbleClient(app_id="a", app_key="k", access_token="t")
    client._session = _Session(status)  # type: ignore[assignment]
    return client


class TestPerMessageStatus:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403, 500])
    async def test_a_reaction_never_raises(self, status: int) -> None:
        await _client(status).add_reaction("m-1", ":eyes:")
        await _client(status).remove_reaction("m-1", ":eyes:")

    @pytest.mark.asyncio
    async def test_a_403_on_send_is_a_per_conversation_refusal(self) -> None:
        """Not "credentials rejected": the bot is not in that conversation."""
        with pytest.raises(aiohttp.ClientError) as caught:
            await _client(403).send_message(ROOM, "hi")

        assert not isinstance(caught.value, PumbleAuthError)

    @pytest.mark.asyncio
    async def test_a_401_on_send_is_still_a_credential_failure(self) -> None:
        with pytest.raises(PumbleAuthError):
            await _client(401).send_message(ROOM, "hi")


class _ClosingSessions(_FakeSessions):
    """A gateway going down: admission refuses every new handler."""

    def reserve_inbound_callback(self) -> None:
        return None


class TestShutdownAdmission:
    """A message refused because the gateway is closing is spooled for a restart
    notice -- but only when it was addressed to the bot, and never from somebody
    else's conversation, because the notice quotes the message back."""

    @pytest.fixture
    def spooled(self, monkeypatch: pytest.MonkeyPatch, dispatcher: Any) -> list[Any]:
        import kiro_crew.messaging.dispatch as dispatch_mod

        captured: list[Any] = []

        async def _spool(*, channel_type: str, route: Any) -> None:
            captured.append((channel_type, route))

        monkeypatch.setattr(dispatch_mod, "spool_refused_turn", _spool)
        dispatcher.sessions = _ClosingSessions()
        return captured

    @pytest.mark.asyncio
    async def test_a_refused_bot_dm_is_spooled_with_its_route(
        self, dispatcher: Any, spooled: list[Any], turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "deploy status?", members=(OWNER, BOT)))

        assert turns == []
        assert len(spooled) == 1
        channel_type, route = spooled[0]
        assert channel_type == "pumble"
        assert (route.conversation_id, route.user_id, route.text) == (
            BOT_DM,
            OWNER,
            "deploy status?",
        )

    @pytest.mark.asyncio
    async def test_a_refused_room_message_is_not_spooled(
        self, dispatcher: Any, spooled: list[Any]
    ) -> None:
        """Admission precedes the mention gate, so it cannot tell yet whether a
        room message was addressed to the bot; quoting one that was not into the
        room on the next start would be worse than no notice."""
        await dispatcher.handle_message(_msg(ROOM, "unrelated chatter"))

        assert spooled == [("pumble", None)]

    @pytest.mark.asyncio
    async def test_a_colleague_dm_never_reaches_admission(
        self, dispatcher: Any, spooled: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(COLLEAGUE_DM, "hi", members=(OWNER, COLLEAGUE)))

        assert spooled == []

    @pytest.mark.asyncio
    async def test_a_refused_command_does_not_run(
        self, dispatcher: Any, spooled: list[Any]
    ) -> None:
        route = dispatcher._route(OWNER, BOT_DM, "DIRECT")
        before = dispatcher._conv.current_gen(route)

        await dispatcher.handle_message(_msg(BOT_DM, "/kiro new", members=(OWNER, BOT)))

        assert dispatcher._conv.current_gen(route) == before
        assert dispatcher.client.sent == []


class TestTurnCarriesItsInboundRoute:
    @pytest.mark.asyncio
    async def test_the_turn_declares_where_a_restart_notice_would_go(
        self, dispatcher: Any, turns: list[Any]
    ) -> None:
        await dispatcher.handle_message(_msg(BOT_DM, "hi", members=(OWNER, BOT)))

        route = turns[0].inbound_route
        assert (route.conversation_id, route.user_id, route.text, route.message_id) == (
            BOT_DM,
            OWNER,
            "hi",
            "m-in",
        )
