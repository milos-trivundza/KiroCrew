"""Pumble transport: the branches ``test_pumble_transport_authz.py`` leaves open.

That file pins the authorization gate itself; this one pins the remaining
behaviour around it -- the live-reconfigure audit and no-op, the resolver's
learned / denied / opened paths including an open that returns nothing, the
configured-target surface, the send and lifecycle pass-throughs, and the
inbound adapter's drops (non-``PumbleInbound`` envelope, empty text, no
dispatcher wired). A fake client records calls and opens no socket; SEL is
replaced at the transport module's own ``sel`` binding.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import kiro_crew.pumble.transport as transport_mod
from kiro_crew.messaging.transport import InboundMessage
from kiro_crew.pumble.client import PumbleInbound
from kiro_crew.pumble.transport import (
    PUMBLE_CAPABILITIES,
    PumbleInboundMessage,
    PumbleTransport,
)


class FakeClient:
    """Records every call the transport makes; no network."""

    def __init__(self, *, open_result: str = "conv-opened") -> None:
        self.open_result = open_result
        self.opened_for: list[str] = []
        self.sent: list[tuple[str, str, str | None]] = []
        self.started = 0
        self.closed = 0

    async def open_direct_conversation(self, user_id: str) -> str:
        self.opened_for.append(user_id)
        return self.open_result

    async def send_message(
        self, conversation_id: str, content: str, thread_root_id: str | None = None
    ) -> str:
        self.sent.append((conversation_id, content, thread_root_id))
        return "mid-1"

    async def start(self) -> None:
        self.started += 1

    async def close(self) -> None:
        self.closed += 1


@pytest.fixture
def sel_events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        transport_mod,
        "sel",
        lambda: SimpleNamespace(log_api_access=lambda **kwargs: events.append(kwargs)),
    )
    return events


def _transport(client: FakeClient | None = None, **kw: Any) -> PumbleTransport:
    return PumbleTransport(client or FakeClient(), **kw)  # type: ignore[arg-type]


class TestBasics:
    def test_client_property_and_capabilities(self) -> None:
        client = FakeClient()
        t = _transport(client)
        assert t.client is client
        assert t.capabilities is PUMBLE_CAPABILITIES
        assert t.channel_type == "pumble"

    def test_blank_ids_are_dropped_from_the_allow_list(self) -> None:
        t = _transport(allowed_user_ids=["", "u1", 5])
        assert t._allowed == frozenset({"u1", "5"})

    @pytest.mark.asyncio
    async def test_send_message_forwards_thread_and_collapses_empty(self) -> None:
        client = FakeClient()
        t = _transport(client)
        assert await t.send_message("c1", "hello", "root-1") == "mid-1"
        assert await t.send_message("c1", "again", "") == "mid-1"
        assert await t.send_message("c1", "third") == "mid-1"
        assert client.sent == [
            ("c1", "hello", "root-1"),
            ("c1", "again", None),
            ("c1", "third", None),
        ]

    @pytest.mark.asyncio
    async def test_fetch_history_is_empty(self) -> None:
        assert await _transport().fetch_history("c1", "t1") == []

    @pytest.mark.asyncio
    async def test_connect_and_disconnect_drive_the_client(self) -> None:
        client = FakeClient()
        t = _transport(client)
        await t.connect()
        await t.disconnect()
        assert (client.started, client.closed) == (1, 1)


class TestReconfigure:
    def test_unchanged_roster_is_a_silent_noop(self, sel_events: list[dict[str, Any]]) -> None:
        t = _transport(allowed_user_ids=["u1", "u2"])
        before = t._allowed
        t.reconfigure(SimpleNamespace(allowed_user_ids=["u2", "u1", ""]))
        assert t._allowed is before
        assert sel_events == []

    def test_non_list_keeps_previous_and_warns(
        self, sel_events: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
    ) -> None:
        t = _transport(allowed_user_ids=["u1"])
        with caplog.at_level("WARNING", logger=transport_mod.logger.name):
            t.reconfigure(SimpleNamespace(allowed_user_ids="u1,u2"))
            t.reconfigure(SimpleNamespace())  # attribute absent entirely
        assert t._allowed == frozenset({"u1"})
        assert sel_events == []
        assert sum("keeping the previous allow-list" in r.getMessage() for r in caplog.records) == 2

    def test_a_tuple_is_accepted(self, sel_events: list[dict[str, Any]]) -> None:
        t = _transport(allowed_user_ids=["u1"])
        t.reconfigure(SimpleNamespace(allowed_user_ids=("u1", "u2")))
        assert t._allowed == frozenset({"u1", "u2"})
        assert len(sel_events) == 1

    def test_a_change_is_audited_by_count_and_drops_revoked_dms(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        t = _transport(allowed_user_ids=["u1", "u2"])
        t.remember_direct_conversation("u1", "dm-u1")
        t.remember_direct_conversation("u2", "dm-u2")

        t.reconfigure(SimpleNamespace(allowed_user_ids=["u1", "u3", "u4"]))

        assert t._allowed == frozenset({"u1", "u3", "u4"})
        assert dict(t._dm_conversations) == {"u1": "dm-u1"}
        assert len(sel_events) == 1
        event = sel_events[0]
        assert event["operation"] == "pumble_transport.reconfigure"
        assert event["outcome"] == "allow_list_changed"
        assert event["caller"] == "config"
        assert event["source"] == "pumble"
        assert event["resources"] == "added=2 removed=1 size=3"
        # By count, never by id.
        assert "u2" not in event["resources"]

    def test_revocation_is_adopted_even_when_the_audit_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom() -> Any:
            raise RuntimeError("sel down")

        monkeypatch.setattr(transport_mod, "sel", _boom)
        t = _transport(allowed_user_ids=["u1", "u2"])
        t.remember_direct_conversation("u2", "dm-u2")
        with pytest.raises(RuntimeError):
            t.reconfigure(SimpleNamespace(allowed_user_ids=["u1"]))
        assert t._allowed == frozenset({"u1"})
        assert "u2" not in t._dm_conversations


class TestResolveConversation:
    @pytest.mark.asyncio
    async def test_learned_pairing_wins_without_a_request(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        client = FakeClient()
        t = _transport(client, allowed_user_ids=["u1"])
        t.remember_direct_conversation("u1", "dm-learned")
        assert await t.resolve_conversation("u1") == "dm-learned"
        assert client.opened_for == []
        assert sel_events == []

    @pytest.mark.asyncio
    async def test_denied_empty_id_audits_as_unknown(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        client = FakeClient()
        t = _transport(client, allowed_user_ids=["u1"])
        assert await t.resolve_conversation("") == ""
        assert client.opened_for == []
        assert [(e["caller"], e["outcome"]) for e in sel_events] == [("unknown", "denied")]

    @pytest.mark.asyncio
    async def test_opened_conversation_is_remembered(self) -> None:
        client = FakeClient(open_result="dm-new")
        t = _transport(client, allowed_user_ids=["u1"])
        assert await t.resolve_conversation("u1") == "dm-new"
        # A second resolve is served from the learned map: one open, not two.
        assert await t.resolve_conversation("u1") == "dm-new"
        assert client.opened_for == ["u1"]
        assert dict(t._dm_conversations) == {"u1": "dm-new"}

    @pytest.mark.asyncio
    async def test_an_open_that_returns_nothing_is_not_remembered(self) -> None:
        client = FakeClient(open_result="")
        t = _transport(client, allowed_user_ids=["u1"])
        assert await t.resolve_conversation("u1") == ""
        assert await t.resolve_conversation("u1") == ""
        assert client.opened_for == ["u1", "u1"]
        assert t._dm_conversations == {}


class TestConfiguredTargets:
    def test_every_allowlisted_peer_is_available_sorted(self) -> None:
        t = _transport(allowed_user_ids=["u2", "u1"])
        targets = t.configured_targets()
        assert [x.target_id for x in targets] == ["user:u1", "user:u2"]
        assert all(x.available for x in targets)
        assert targets[0].label == "Pumble DM · u1"

    def test_empty_allow_list_advertises_nothing(self) -> None:
        assert _transport().configured_targets() == []

    @pytest.mark.parametrize("target", ["channel:u1", "user", "useru1", "user:u9", "user:"])
    @pytest.mark.asyncio
    async def test_unresolvable_target_ids(self, target: str) -> None:
        client = FakeClient()
        t = _transport(client, allowed_user_ids=["u1"])
        assert await t.resolve_configured_target(target) is None
        assert client.opened_for == []

    @pytest.mark.asyncio
    async def test_allowlisted_target_resolves_to_its_dm(self) -> None:
        t = _transport(FakeClient(open_result="dm-1"), allowed_user_ids=["u1"])
        assert await t.resolve_configured_target("user:u1") == ("dm-1", None)

    @pytest.mark.asyncio
    async def test_allowlisted_target_whose_open_fails_is_none(self) -> None:
        t = _transport(FakeClient(open_result=""), allowed_user_ids=["u1"])
        assert await t.resolve_configured_target("user:u1") is None


class TestMaySendTo:
    @pytest.mark.parametrize(
        ("conversation", "principal", "expected"),
        [
            ("c1", "u1", True),
            ("c1", "u2", False),
            ("c1", "", False),
            ("", "u1", False),
        ],
    )
    def test_decision_rests_on_principal(
        self, conversation: str, principal: str, expected: bool
    ) -> None:
        t = _transport(allowed_user_ids=["u1"])
        assert t.may_send_to(conversation, "thread", principal=principal) is expected


class TestRememberDirectConversation:
    def test_blank_inputs_are_ignored(self) -> None:
        t = _transport(allowed_user_ids=["u1"])
        t.remember_direct_conversation("", "c1")
        t.remember_direct_conversation("u1", "")
        assert t._dm_conversations == {}

    def test_relearning_moves_to_newest_and_the_map_is_bounded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(transport_mod, "_DM_MAP_LIMIT", 2)
        t = _transport(allowed_user_ids=["u1", "u2", "u3"])
        t.remember_direct_conversation("u1", "c1")
        t.remember_direct_conversation("u2", "c2")
        t.remember_direct_conversation("u1", "c1b")  # refresh u1 -> newest
        t.remember_direct_conversation("u3", "c3")  # evicts u2, the oldest
        assert list(t._dm_conversations.items()) == [("u1", "c1b"), ("u3", "c3")]


class TestReceiveInteraction:
    @pytest.mark.asyncio
    async def test_no_interaction_dispatch_drops_without_auditing(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        t = _transport(allowed_user_ids=["u1"])
        await t.receive_interaction(SimpleNamespace(user_id="u2", conversation_id="c1"))
        assert sel_events == []

    @pytest.mark.asyncio
    async def test_press_without_user_id_is_denied(self, sel_events: list[dict[str, Any]]) -> None:
        pressed: list[Any] = []

        async def _idispatch(interaction: Any) -> None:
            pressed.append(interaction)

        t = _transport(allowed_user_ids=["u1"], interaction_dispatch=_idispatch)
        await t.receive_interaction(object())
        assert pressed == []
        assert [e["caller"] for e in sel_events] == ["unknown"]

    @pytest.mark.asyncio
    async def test_authorized_press_is_dispatched_verbatim(self) -> None:
        pressed: list[Any] = []

        async def _idispatch(interaction: Any) -> None:
            pressed.append(interaction)

        t = _transport(allowed_user_ids=["u1"], interaction_dispatch=_idispatch)
        press = SimpleNamespace(user_id="u1", conversation_id="c1", value="v")
        await t.receive_interaction(press)
        assert pressed == [press]


class TestReceive:
    @pytest.mark.asyncio
    async def test_non_pumble_envelope_is_dropped(self, sel_events: list[dict[str, Any]]) -> None:
        seen: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            seen.append(m)

        t = _transport(allowed_user_ids=["u1"], dispatch=_dispatch)
        await t.receive({"user_id": "u1", "text": "hi"})
        await t.receive(None)
        assert seen == []
        assert sel_events == []

    @pytest.mark.asyncio
    async def test_empty_text_is_dropped_before_authorization(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        seen: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            seen.append(m)

        t = _transport(allowed_user_ids=["u1"], dispatch=_dispatch)
        await t.receive(PumbleInbound(message_id="m", conversation_id="c", user_id="u9", text=""))
        assert seen == []
        # Dropped before the gate, so not even a denial is audited.
        assert sel_events == []

    @pytest.mark.asyncio
    async def test_authorized_message_is_normalized_and_marked_person_origin(self) -> None:
        seen: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            seen.append(m)

        t = _transport(allowed_user_ids=["u1"], dispatch=_dispatch)
        blocks = [{"type": "user", "user_id": "bot"}]
        await t.receive(
            PumbleInbound(
                message_id="m-1",
                conversation_id="c-1",
                user_id="u1",
                text="hello",
                thread_root_id="root-1",
                blocks=blocks,
                recipient_ids=("u1", "bot"),
            )
        )
        assert len(seen) == 1
        msg = seen[0]
        assert isinstance(msg, PumbleInboundMessage)
        assert (msg.channel_type, msg.user_id, msg.conversation_id, msg.text) == (
            "pumble",
            "u1",
            "c-1",
            "hello",
        )
        assert msg.thread_id == "root-1"
        assert msg.message_id == "m-1"
        assert msg.blocks == blocks and msg.blocks is not blocks
        assert msg.member_ids == ("u1", "bot")
        assert msg.person_origin is True

    @pytest.mark.asyncio
    async def test_top_level_message_has_no_thread(self) -> None:
        seen: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            seen.append(m)

        t = _transport(allowed_user_ids=["u1"], dispatch=_dispatch)
        await t.receive(PumbleInbound(message_id="m", conversation_id="c", user_id="u1", text="x"))
        assert seen[0].thread_id is None

    @pytest.mark.asyncio
    async def test_unauthorized_message_is_audited_and_not_dispatched(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        seen: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            seen.append(m)

        t = _transport(allowed_user_ids=["u1"], dispatch=_dispatch)
        await t.receive(PumbleInbound(message_id="m", conversation_id="c", user_id="u2", text="x"))
        assert seen == []
        assert [(e["caller"], e["operation"]) for e in sel_events] == [
            ("u2", "pumble_transport.authorize")
        ]

    @pytest.mark.asyncio
    async def test_authorized_without_a_dispatcher_is_a_noop(
        self, sel_events: list[dict[str, Any]]
    ) -> None:
        t = _transport(allowed_user_ids=["u1"])
        await t.receive(PumbleInbound(message_id="m", conversation_id="c", user_id="u1", text="x"))
        assert sel_events == []
        assert t._dm_conversations == {}
