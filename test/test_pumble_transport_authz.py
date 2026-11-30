"""The Pumble transport's authorization boundary — the security-critical seam.

A Pumble app is reachable by every member of the workspace it is installed in,
so this channel is deny-by-default and owner-only, and it has a network egress
side (proactive sends, DM opening) that is BROADER than inbound unless every
outbound path is gated by the same allow-list. These tests pin that gate, not
the wire format (``test_pumble_slash_command.py`` owns the frame decoding, and
this file references it rather than repeating it).

Modelled on ``test_discord.py``, the closest existing per-channel transport
test: a fake client records calls and opens no socket, and denials are pinned by
observing the SEL audit call rather than log text. ``configured_targets()``
availability semantics are deliberately NOT tested here (another worker is
changing that predicate).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew.messaging.transport import InboundMessage
from kiro_crew.pumble.client import PumbleClient, PumbleInbound, PumbleInteraction
from kiro_crew.pumble.transport import PumbleTransport

# ── Fakes ────────────────────────────────────────────────────────────────


class _FakeHttp:
    """A minimal stand-in for ``aiohttp.ClientSession`` for one GET.

    Only what ``resolve_bot_user_id`` touches: an async context manager whose
    ``status`` and ``json()`` are scripted. Injected as ``client._session`` so
    ``_ensure_session`` finds it already open and no socket is created.
    """

    def __init__(self, payload: Any, *, status: int = 200) -> None:
        self._payload = payload
        self._status = status
        self.closed = False

    def get(self, *_args: Any, **_kwargs: Any) -> "_FakeHttp":
        return self

    async def __aenter__(self) -> "_FakeHttp":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    @property
    def status(self) -> int:
        return self._status

    async def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no body")
        return self._payload


class FakeClient:
    """A stand-in ``PumbleClient`` that records calls and touches no network.

    Only the surface the transport reaches is implemented. ``open_direct_conversation``
    records every id it was asked to open so a test can assert a DENIED peer never
    reached it at all — the whole point of the ``resolve_conversation`` gate.
    """

    def __init__(self, *, bot_user_id: str = "", open_result: str = "conv-opened") -> None:
        self.bot_user_id = bot_user_id
        self.open_result = open_result
        #: Every user id passed to open_direct_conversation, in order.
        self.opened_for: list[str] = []
        self.sent: list[tuple[str, str, str | None]] = []

    async def open_direct_conversation(self, user_id: str) -> str:
        self.opened_for.append(user_id)
        return self.open_result

    async def send_message(
        self, conversation_id: str, content: str, thread_root_id: str | None = None
    ) -> str:
        self.sent.append((conversation_id, content, thread_root_id))
        return "mid-1"


def _sel_recorder(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture ``sel().log_api_access`` calls made from the transport module.

    Pinning the audit CALL (over log text) is the skill's guidance for a
    security-observability assertion.
    """
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "kiro_crew.pumble.transport.sel",
        lambda: SimpleNamespace(log_api_access=lambda **kwargs: events.append(kwargs)),
    )
    return events


def _msg(user_id: str, *, conversation_id: str = "c1", text: str = "hi") -> InboundMessage:
    return InboundMessage(
        channel_type="pumble",
        user_id=user_id,
        conversation_id=conversation_id,
        text=text,
    )


# ── 1. authorize: deny-by-default ─────────────────────────────────────────


class TestAuthorizeDenyByDefault:
    def test_empty_allowlist_denies_everyone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # An empty allow-list is "not configured", and a network-reachable app
        # must fail CLOSED there rather than admitting the whole workspace.
        events = _sel_recorder(monkeypatch)
        t = PumbleTransport(FakeClient())
        assert t.authorize(_msg("u1")) is False
        assert [e["outcome"] for e in events] == ["denied"]

    def test_allowlisted_user_is_admitted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events = _sel_recorder(monkeypatch)
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.authorize(_msg("u1")) is True
        # An admission is not a denial and must not be audited as one.
        assert events == []

    def test_unlisted_user_is_denied_and_audited(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events = _sel_recorder(monkeypatch)
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.authorize(_msg("u2")) is False
        assert len(events) == 1
        event = events[0]
        assert event["outcome"] == "denied"
        assert event["operation"] == "pumble_transport.authorize"
        assert event["caller"] == "u2"
        assert event["source"] == "pumble"

    def test_empty_user_id_is_denied_and_audited_as_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = _sel_recorder(monkeypatch)
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.authorize(_msg("")) is False
        assert [e["caller"] for e in events] == ["unknown"]


# ── 2. may_send_to: rests on principal, not conversation_id ────────────────


class TestMaySendTo:
    """The outbound re-decision. A Pumble conversation_id is a CHANNEL id and is
    unrelated to the author, so the decision must rest on ``principal``."""

    def test_allowlisted_principal_may_be_sent_to(self) -> None:
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.may_send_to("c1", principal="u1") is True

    def test_non_allowlisted_principal_may_not(self) -> None:
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.may_send_to("c1", principal="u2") is False

    def test_no_principal_fails_closed(self) -> None:
        # A route that names no principal (the ``unified`` DM bucket) cannot be
        # decided, and the correct trade at an egress boundary is to refuse.
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.may_send_to("c1", principal="") is False

    def test_decision_does_not_rest_on_conversation_id(self) -> None:
        # The allow-list holds AUTHOR ids; a conversation id that happens to
        # match one must not smuggle a non-principal past the gate. Feeding an
        # allow-listed VALUE as the conversation id while the principal is not
        # allow-listed must still be refused — proof the conversation id is not
        # consulted as the authority.
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        assert t.may_send_to("u1", principal="u2") is False
        # And an empty conversation id is refused regardless of principal.
        assert t.may_send_to("", principal="u1") is False


# ── 3. resolve_conversation: opens a DM only for an allow-listed peer ──────


class TestResolveConversation:
    """The important gate: without it this becomes a way to make the bot DM any
    supplied id, which is broader reach than inbound has."""

    @pytest.mark.asyncio
    async def test_non_allowlisted_peer_never_reaches_open(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = _sel_recorder(monkeypatch)
        client = FakeClient()
        t = PumbleTransport(client, allowed_user_ids=["u1"])

        result = await t.resolve_conversation("u2")

        assert result == ""
        # The whole guarantee: the client's DM-open endpoint was NOT called.
        assert client.opened_for == []
        assert [e["outcome"] for e in events] == ["denied"]
        assert events[0]["operation"] == "pumble_transport.resolve_conversation"
        assert events[0]["caller"] == "u2"

    @pytest.mark.asyncio
    async def test_allowlisted_peer_opens_a_dm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events = _sel_recorder(monkeypatch)
        client = FakeClient(open_result="conv-9")
        t = PumbleTransport(client, allowed_user_ids=["u1"])

        result = await t.resolve_conversation("u1")

        assert result == "conv-9"
        assert client.opened_for == ["u1"]
        # A successful open is not a denial.
        assert events == []

    @pytest.mark.asyncio
    async def test_learned_pairing_short_circuits_before_the_gate(self) -> None:
        # A peer who already messaged the bot is served from the learned map with
        # no request — but this is only reachable for a peer that was authorized
        # when it messaged, so it does not widen the gate.
        client = FakeClient()
        t = PumbleTransport(client, allowed_user_ids=["u1"])
        t.remember_direct_conversation("u1", "learned-conv")

        assert await t.resolve_conversation("u1") == "learned-conv"
        assert client.opened_for == []  # learned hit, no open call


# ── 4. remember_direct_conversation: never from receive(), allow-list only ──


class TestRememberConversation:
    """The learned map is what a proactive send to "the owner's DM" resolves
    through, so a wrong entry posts a cron result into somebody else's
    conversation. It is therefore never written by ``receive`` -- which runs
    before anyone knows whether the conversation is a DM the bot is in -- only by
    the dispatcher once it has confirmed exactly that."""

    @pytest.mark.asyncio
    async def test_authorized_inbound_does_not_seed_a_pairing(self) -> None:
        """The regression: the owner's latest message ANYWHERE became their DM.

        Pumble delivers every message an authorizing user sends, public channels
        and DMs with colleagues included, so learning here overwrote the pairing
        with whatever conversation the owner last typed in.
        """
        dispatched: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            dispatched.append(m)

        client = FakeClient()
        t = PumbleTransport(client, allowed_user_ids=["u1"], dispatch=_dispatch)

        await t.receive(
            PumbleInbound(message_id="m1", conversation_id="conv-a", user_id="u1", text="hello")
        )

        assert len(dispatched) == 1
        assert t._dm_conversations == {}

    @pytest.mark.asyncio
    async def test_unauthorized_inbound_seeds_nothing(self) -> None:
        dispatched: list[InboundMessage] = []

        async def _dispatch(m: InboundMessage) -> None:
            dispatched.append(m)

        client = FakeClient()
        t = PumbleTransport(client, allowed_user_ids=["u1"], dispatch=_dispatch)

        await t.receive(
            PumbleInbound(message_id="m1", conversation_id="conv-evil", user_id="u2", text="hello")
        )

        assert dispatched == []
        assert t._dm_conversations == {}

    def test_a_non_allowlisted_peer_is_never_recorded(self) -> None:
        """Defence-in-depth: even the dispatcher cannot seed a route for a stranger."""
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        t.remember_direct_conversation("u2", "conv-x")
        assert t._dm_conversations == {}
        assert t.may_send_to("conv-x", principal="u2") is False

    def test_an_allowlisted_peer_is_recorded(self) -> None:
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])
        t.remember_direct_conversation("u1", "conv-dm")
        assert t._dm_conversations == {"u1": "conv-dm"}


# ── 5. client dedup window ─────────────────────────────────────────────────


class TestClientDedup:
    """The same mId delivered twice dispatches ONE handler call. The slash-command
    exception (message_id="") is pinned in ``test_pumble_slash_command.py``
    (``test_slash_command_carries_no_message_id``); this pins the dedup BEHAVIOUR
    the empty id opts out of."""

    def _client(self) -> tuple[PumbleClient, list[PumbleInbound]]:
        seen: list[PumbleInbound] = []

        async def _handler(inbound: PumbleInbound) -> None:
            seen.append(inbound)

        client = PumbleClient(app_id="a", app_key="k", access_token="t", bot_user_id="bot")
        client.set_message_handler(_handler)
        return client, seen

    @pytest.mark.asyncio
    async def test_a_repeated_mid_dispatches_once(self) -> None:
        client, seen = self._client()
        frame = PumbleInbound(message_id="dup", conversation_id="c1", user_id="u1", text="hello")

        client._dispatch(frame)
        client._dispatch(frame)

        # _dispatch spawns the handler as a background task; drain them.
        tasks = tuple(client._handler_tasks)
        if tasks:
            import asyncio

            await asyncio.gather(*tasks)
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_an_empty_mid_is_never_deduped(self) -> None:
        # A slash command carries message_id="" ON PURPOSE: the dedup window keys
        # on mId, so a synthetic id would admit the first command and swallow
        # every later one. An empty id must bypass the window so each dispatches.
        client, seen = self._client()

        for _ in range(3):
            client._dispatch(
                PumbleInbound(message_id="", conversation_id="c1", user_id="u1", text="/new")
            )

        tasks = tuple(client._handler_tasks)
        if tasks:
            import asyncio

            await asyncio.gather(*tasks)
        assert len(seen) == 3


# ── 6. self-message loop guard ─────────────────────────────────────────────


class TestSelfMessageGuard:
    """The bot's own messages are dropped on BOTH dispatch paths, or the agent
    answers itself in an unbounded loop."""

    @pytest.mark.asyncio
    async def test_own_message_is_dropped(self) -> None:
        seen: list[PumbleInbound] = []

        async def _handler(inbound: PumbleInbound) -> None:
            seen.append(inbound)

        client = PumbleClient(app_id="a", app_key="k", access_token="t", bot_user_id="bot")
        client.set_message_handler(_handler)

        client._dispatch(
            PumbleInbound(message_id="m1", conversation_id="c1", user_id="bot", text="echo")
        )

        assert client._handler_tasks == set()  # no task even scheduled
        assert seen == []

    @pytest.mark.asyncio
    async def test_own_interaction_is_dropped(self) -> None:
        seen: list[PumbleInteraction] = []

        async def _handler(interaction: PumbleInteraction) -> None:
            seen.append(interaction)

        client = PumbleClient(app_id="a", app_key="k", access_token="t", bot_user_id="bot")
        client.set_interaction_handler(_handler)

        client._dispatch_interaction(
            PumbleInteraction(conversation_id="c1", user_id="bot", on_action="approve", value="v")
        )

        assert client._handler_tasks == set()
        assert seen == []

    @pytest.mark.asyncio
    async def test_a_non_bot_message_still_dispatches(self) -> None:
        # Non-vacuity: the guard keys on the bot id, so a different author is
        # still handled — otherwise a broken guard would pass the drops above.
        seen: list[PumbleInbound] = []

        async def _handler(inbound: PumbleInbound) -> None:
            seen.append(inbound)

        client = PumbleClient(app_id="a", app_key="k", access_token="t", bot_user_id="bot")
        client.set_message_handler(_handler)

        client._dispatch(
            PumbleInbound(message_id="m1", conversation_id="c1", user_id="u1", text="hi")
        )

        tasks = tuple(client._handler_tasks)
        if tasks:
            import asyncio

            await asyncio.gather(*tasks)
        assert len(seen) == 1


# ── interaction authorization (the press path) ─────────────────────────────


class TestReceiveInteractionAuthorization:
    """A button press is a DECISION (it can approve a tool), so it goes through
    the same deny-by-default gate, and the press path must NOT seed a pairing."""

    @pytest.mark.asyncio
    async def test_unauthorized_press_is_not_dispatched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = _sel_recorder(monkeypatch)
        dispatched: list[Any] = []

        async def _idispatch(interaction: Any) -> None:
            dispatched.append(interaction)

        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"], interaction_dispatch=_idispatch)
        await t.receive_interaction(SimpleNamespace(user_id="u2", conversation_id="c1"))

        assert dispatched == []
        assert [e["outcome"] for e in events] == ["denied"]

    @pytest.mark.asyncio
    async def test_authorized_press_dispatches_without_seeding_a_pairing(self) -> None:
        dispatched: list[Any] = []

        async def _idispatch(interaction: Any) -> None:
            dispatched.append(interaction)

        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"], interaction_dispatch=_idispatch)
        await t.receive_interaction(SimpleNamespace(user_id="u1", conversation_id="c-press"))

        assert len(dispatched) == 1
        # A press is not evidence the peer opened a DM, so the pairing map stays
        # empty — a press must not seed a proactive-send route.
        assert t._dm_conversations == {}


class TestResolveBotUserId:
    """The bot's own id is read from its access token, not configured or fetched.

    It is the self-message loop guard: the socket delivers every message the app
    can see, its own included, so an unknown bot id means the agent can answer
    itself. The owner allow-list refuses the bot too, so this is the second line —
    which is exactly why a failure must be loud rather than silent. It is also the
    only way a mention is matched.

    ``GET /oauth2/me`` is not used: it describes the holder of a USER token, and
    returns no user id for a bot token.
    """

    def _token(self, **claims: object) -> str:
        import base64
        import json as _json

        def seg(obj: object) -> str:
            return base64.urlsafe_b64encode(_json.dumps(obj).encode()).decode().rstrip("=")

        return f"{seg({'alg': 'RS256'})}.{seg(claims)}.{'s' * 683}"

    def test_the_workspace_user_claim_is_the_bot_id(self) -> None:
        """``createAppAccessToken`` writes ``workspaceUser`` next to ``workspace``."""
        token = self._token(workspace="w-1", workspaceUser="bot-42")
        client = PumbleClient(app_id="a", app_key="k", access_token=token)

        assert client.resolve_bot_user_id() == "bot-42"

    def test_no_request_is_made(self) -> None:
        """Reading a claim needs no I/O, so an unusable session must not matter."""
        token = self._token(workspaceUser="bot-42")
        client = PumbleClient(app_id="a", app_key="k", access_token=token)
        client._session = None  # type: ignore[assignment]

        assert client.resolve_bot_user_id() == "bot-42"

    def test_a_token_without_the_claim_yields_empty(self) -> None:
        """Unknown must read as "", never as a truthy junk id: a WRONG id silently
        stops matching the bot's own messages and breaks the loop guard."""
        client = PumbleClient(app_id="a", app_key="k", access_token=self._token(workspace="w-1"))

        assert client.resolve_bot_user_id() == ""

    def test_a_malformed_token_never_raises(self) -> None:
        """Raising here would fail channel startup over an identity lookup."""
        for bad in ("", "opaque", "a.b", "a.!!!.c", "a.b.c.d"):
            client = PumbleClient(app_id="a", app_key="k", access_token=bad)
            assert client.resolve_bot_user_id() == ""


# ── live reconfigure: a revocation is in force on the next frame ──────────


class TestReconfigure:
    """``PumbleTransport.reconfigure`` is what the config watcher calls on a
    ``pumble.*`` change, so an allow-list edit needs no restart -- and a
    REVOCATION, the case that matters, is in force before the next frame."""

    def _msg(self, user_id: str) -> InboundMessage:
        return InboundMessage(
            channel_type="pumble", user_id=user_id, conversation_id="conv", text="hi"
        )

    def test_a_revoked_user_is_denied_on_the_next_frame(self) -> None:
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1", "u2"])

        t.reconfigure(SimpleNamespace(allowed_user_ids=["u1"]))

        assert t.authorize(self._msg("u1")) is True
        assert t.authorize(self._msg("u2")) is False
        assert t.may_send_to("conv", principal="u2") is False

    def test_a_revoked_users_learned_dm_is_forgotten(self) -> None:
        """Otherwise a proactive send could still resolve a route learned while
        they were allowed."""
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1", "u2"])
        t.remember_direct_conversation("u2", "conv-u2")

        t.reconfigure(SimpleNamespace(allowed_user_ids=["u1"]))

        assert "u2" not in t._dm_conversations

    def test_an_added_user_is_admitted(self) -> None:
        t = PumbleTransport(FakeClient(), allowed_user_ids=[])

        t.reconfigure(SimpleNamespace(allowed_user_ids=["u9"]))

        assert t.authorize(self._msg("u9")) is True

    def test_a_malformed_list_keeps_the_previous_roster(self) -> None:
        """Fail closed on shape: never rebuild a roster from a value it cannot read."""
        t = PumbleTransport(FakeClient(), allowed_user_ids=["u1"])

        for junk in (None, "u1,u2", 7, {"u2": True}):
            t.reconfigure(SimpleNamespace(allowed_user_ids=junk))

        assert t._allowed == frozenset({"u1"})
