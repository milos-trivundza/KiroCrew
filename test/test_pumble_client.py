"""Wire-level tests for the Pumble app client (``kiro_crew.pumble.client``).

REST calls run against an aiohttp ``TestServer`` on an ephemeral loopback port,
passed to the client as ``api_base``. The serve loop runs against the same app:
its handshake route issues a ``ws://`` URL the app itself serves, and a per-test
script drives frames over that socket and reads the acks the client writes back.
The reconnect loop's branches are driven by replacing ``_connect_and_serve`` so
no real backoff sleep has to elapse: a test waits for the status signal, then
cancels the loop while it is parked in its sleep.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import logging
from typing import Any, AsyncIterator, Awaitable, Callable

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from kiro_crew.pumble import client as client_mod
from kiro_crew.pumble.client import (
    CHANNEL_TYPE_FORBIDDEN,
    CHANNEL_TYPE_UNKNOWN,
    PumbleAuthError,
    PumbleClient,
    PumbleInbound,
    PumbleInteraction,
    _direct_channel_id,
    _jwt_claim,
    _message_body,
    _message_status_error,
    parse_inbound_frame,
    parse_interaction_frame,
    parse_slash_command_frame,
)
from kiro_crew.testing.wait import async_wait_until, await_until, finished

APP_ID = "app-1"
APP_KEY = "key-1"
TOKEN = "tok-1"
LOGGER = "kiro_crew.pumble.client"

WsScript = Callable[[web.WebSocketResponse], Awaitable[None]]


def _jwt(payload: Any) -> str:
    seg = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"header.{seg}.sig"


def _event_frame(
    *, mid: str = "m-1", user: str = "U1", conv: str = "C1", text: str = "hi", **extra: Any
) -> str:
    body = {"mId": mid, "aId": user, "cId": conv, "tx": text, **extra}
    return json.dumps(
        {
            "payload": {
                "messageType": "PUMBLE_EVENT",
                "eventType": "NEW_MESSAGE",
                "body": json.dumps(body),
            }
        }
    )


def _slash_frame(corr: str, *, command: str = "/new", text: str = "") -> str:
    return json.dumps(
        {
            "correlation_id": corr,
            "payload": {
                "messageType": "SLASH_COMMAND",
                "slashCommand": command,
                "text": text,
                "channelId": "C1",
                "userId": "U1",
                "workspaceId": "W1",
            },
        }
    )


def _press_frame(corr: str, *, user: str = "U1") -> str:
    return json.dumps(
        {
            "correlation_id": corr,
            "payload": {
                "messageType": "BLOCK_INTERACTION",
                "sourceType": "MESSAGE",
                "sourceId": "m-src",
                "channelId": "C1",
                "userId": user,
                "onAction": "opt",
                "payload": json.dumps({"value": "7:abc"}),
            },
        }
    )


class _Fake:
    """One aiohttp app: a scripted REST catch-all plus a scripted WebSocket."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}
        self.requests: list[dict[str, Any]] = []
        self.ws_script: WsScript | None = None
        self.ws_received: list[str] = []
        self.ws_connections = 0
        self.server: TestServer | None = None

    @property
    def base(self) -> str:
        assert self.server is not None
        return str(self.server.make_url("")).rstrip("/")

    @property
    def ws_url(self) -> str:
        return self.base.replace("http://", "ws://", 1) + "/ws"

    def issue_ws(self) -> None:
        self.routes[("GET", f"/apps/{APP_ID}/websocket-connection")] = (200, {"url": self.ws_url})

    def client(self, **kwargs: Any) -> PumbleClient:
        kwargs.setdefault("access_token", TOKEN)
        return PumbleClient(app_id=APP_ID, app_key=APP_KEY, api_base=self.base + "/", **kwargs)

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/ws":
            return await self._ws(request)
        raw = await request.read()
        self.requests.append(
            {
                "method": request.method,
                "path": request.path,
                "query": dict(request.query),
                "headers": dict(request.headers),
                "json": json.loads(raw) if raw else None,
            }
        )
        status, payload = self.routes.get((request.method, request.path), (404, None))
        if callable(payload):
            return payload(status)
        if payload is None:
            return web.Response(status=status)
        if isinstance(payload, str):
            return web.Response(status=status, text=payload)
        return web.json_response(payload, status=status)

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws_connections += 1
        if self.ws_script is not None:
            await self.ws_script(ws)
        await ws.close()
        return ws


def _bad_json(status: int) -> web.Response:
    return web.Response(status=status, text="{not json", content_type="application/json")


@contextlib.asynccontextmanager
async def _serving() -> AsyncIterator[_Fake]:
    fake = _Fake()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", fake.handle)
    fake.server = TestServer(app, host="127.0.0.1", port=0)
    await fake.server.start_server()
    try:
        yield fake
    finally:
        await fake.server.close()


@contextlib.asynccontextmanager
async def _client(fake: _Fake, **kwargs: Any) -> AsyncIterator[PumbleClient]:
    client = fake.client(**kwargs)
    try:
        yield client
    finally:
        await finished(client.close(), "client.close")


async def _recv_text(ws: web.WebSocketResponse) -> str:
    msg = await ws.receive()
    assert msg.type == aiohttp.WSMsgType.TEXT, msg
    return str(msg.data)


# -- module-level helpers -------------------------------------------------


class TestApiBase:
    def test_defaults_to_the_vendor_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PUMBLE_API_URL", raising=False)
        client = PumbleClient(app_id="a", app_key="k", access_token="t")
        assert client._api_base == "https://api-ga.pumble.com"

    def test_env_override_is_trimmed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PUMBLE_API_URL", "http://127.0.0.1:9/")
        client = PumbleClient(app_id="a", app_key="k", access_token="t")
        assert client._api_base == "http://127.0.0.1:9"


class TestJwtClaim:
    def test_not_three_parts(self) -> None:
        assert _jwt_claim("a.b", "workspaceUser") == ""

    def test_undecodable_payload(self) -> None:
        assert _jwt_claim("h.!!!.s", "workspaceUser") == ""

    def test_non_dict_payload(self) -> None:
        assert _jwt_claim(_jwt([1, 2]), "workspaceUser") == ""

    def test_int_claim_is_stringified(self) -> None:
        assert _jwt_claim(_jwt({"workspaceUser": 42}), "workspaceUser") == "42"

    def test_non_scalar_claim_is_empty(self) -> None:
        assert _jwt_claim(_jwt({"workspaceUser": ["x"]}), "workspaceUser") == ""


class TestSmallHelpers:
    def test_status_error_mapping(self) -> None:
        assert isinstance(_message_status_error(401, "send"), PumbleAuthError)
        err = _message_status_error(500, "send")
        assert isinstance(err, aiohttp.ClientError)
        assert not isinstance(err, PumbleAuthError)
        assert "http=500" in str(err)
        assert _message_status_error(204, "send") is None

    def test_message_body_keeps_text_with_blocks(self) -> None:
        assert _message_body("t", None) == {"text": "t"}
        assert _message_body("t", [{"a": 1}]) == {"text": "t", "blocks": [{"a": 1}]}

    def test_direct_channel_id_shapes(self) -> None:
        assert _direct_channel_id(["x"]) == ""
        assert _direct_channel_id({"channel": {"id": "D1"}}) == "D1"
        assert _direct_channel_id({"id": "D2"}) == "D2"
        assert _direct_channel_id({"channel": {}}) == ""


class TestParseInboundFrame:
    def test_pong_is_not_an_event(self) -> None:
        assert parse_inbound_frame("pong") is None

    def test_invalid_json_raises_for_the_serve_loop_to_rate_limit(self) -> None:
        with pytest.raises(ValueError):
            parse_inbound_frame("{nope")

    @pytest.mark.parametrize(
        "raw",
        [
            "[]",
            json.dumps({"payload": "x"}),
            json.dumps({"payload": {"messageType": "OTHER"}}),
            json.dumps({"payload": {"messageType": "APP_EVENT", "eventType": "UPDATED"}}),
            json.dumps(
                {
                    "payload": {
                        "messageType": "PUMBLE_EVENT",
                        "eventType": "NEW_MESSAGE",
                        "body": "{bad",
                    }
                }
            ),
            json.dumps(
                {"payload": {"messageType": "PUMBLE_EVENT", "eventType": "NEW_MESSAGE", "body": 5}}
            ),
            json.dumps(
                {
                    "payload": {
                        "messageType": "PUMBLE_EVENT",
                        "eventType": "NEW_MESSAGE",
                        "body": "[1]",
                    }
                }
            ),
            _event_frame(user=""),
            _event_frame(conv=""),
        ],
    )
    def test_non_message_frames_are_none(self, raw: str) -> None:
        assert parse_inbound_frame(raw) is None

    def test_full_body_is_expanded(self) -> None:
        parsed = parse_inbound_frame(
            _event_frame(
                wId="W1",
                trId="T1",
                tsm="1700",
                bl=[{"type": "x"}],
                u=["U1", 7, None, {"x": 1}],
            )
        )
        assert parsed == PumbleInbound(
            message_id="m-1",
            conversation_id="C1",
            user_id="U1",
            text="hi",
            workspace_id="W1",
            thread_root_id="T1",
            timestamp_ms=1700,
            blocks=[{"type": "x"}],
            recipient_ids=("U1", "7"),
        )

    def test_bad_timestamp_and_shapes_default(self) -> None:
        parsed = parse_inbound_frame(_event_frame(tsm="soon", bl="x", u="x"))
        assert parsed is not None
        assert parsed.timestamp_ms == 0
        assert parsed.blocks == []
        assert parsed.recipient_ids == ()

    def test_a_dict_body_is_tolerated(self) -> None:
        raw = json.dumps(
            {
                "payload": {
                    "messageType": "APP_EVENT",
                    "eventType": "NEW_MESSAGE",
                    "body": {"cId": "C1", "aId": "U1"},
                }
            }
        )
        parsed = parse_inbound_frame(raw)
        assert parsed is not None
        assert (parsed.conversation_id, parsed.user_id, parsed.message_id) == ("C1", "U1", "")


class TestOtherFrameParsersRejectShapes:
    @pytest.mark.parametrize("raw", ["[]", json.dumps({"payload": []})])
    def test_slash_parser(self, raw: str) -> None:
        assert parse_slash_command_frame(raw) is None

    @pytest.mark.parametrize("raw", ["[]", json.dumps({"payload": []}), "{bad"])
    def test_interaction_parser(self, raw: str) -> None:
        assert parse_interaction_frame(raw) is None


# -- REST -----------------------------------------------------------------


class TestHandshake:
    @pytest.mark.asyncio
    async def test_issues_the_url_and_sends_both_auth_headers(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.issue_ws()
            assert await client.get_websocket_url() == fake.ws_url
            await client.verify_credentials()
        req = fake.requests[0]
        assert req["query"] == {"appKey": APP_KEY}
        assert req["headers"]["token"] == TOKEN
        assert req["headers"]["x-app-token"] == APP_KEY
        assert "Authorization" not in req["headers"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_rejected_credentials(self, status: int) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", f"/apps/{APP_ID}/websocket-connection")] = (status, None)
            with pytest.raises(PumbleAuthError):
                await client.verify_credentials()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route, match",
        [((500, None), "http=500"), ((200, {"url": ""}), "no url"), ((200, ["x"]), "no url")],
    )
    async def test_other_failures_are_client_errors(self, route: Any, match: str) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", f"/apps/{APP_ID}/websocket-connection")] = route
            with pytest.raises(aiohttp.ClientError, match=match) as caught:
                await client.get_websocket_url()
            assert not isinstance(caught.value, PumbleAuthError)

    @pytest.mark.asyncio
    async def test_a_closed_session_is_replaced(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.issue_ws()
            first = await client._ensure_session()
            await first.close()
            assert await client.get_websocket_url() == fake.ws_url
            assert client._session is not first


class TestSendMessage:
    @pytest.mark.asyncio
    async def test_top_level_post_returns_mid(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (200, {"mId": "m-9"})
            assert await client.send_message("C1", "hello", blocks=[{"b": 1}]) == "m-9"
        assert fake.requests[0]["json"] == {"text": "hello", "blocks": [{"b": 1}]}

    @pytest.mark.asyncio
    async def test_thread_reply_path_and_id_fallback(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages/T1")] = (201, {"id": "m-2"})
            assert await client.send_message("C1", "hi", thread_root_id="T1") == "m-2"
        assert fake.requests[0]["json"] == {"text": "hi"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", ["plain text", _bad_json, ["x"], {"other": 1}])
    async def test_a_response_without_an_id_is_empty(self, payload: Any) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (200, payload)
            assert await client.send_message("C1", "hi") == ""

    @pytest.mark.asyncio
    async def test_server_error_raises(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (502, None)
            with pytest.raises(aiohttp.ClientError, match="send failed: http=502"):
                await client.send_message("C1", "hi")


class TestEditMessage:
    @pytest.mark.asyncio
    async def test_put_replaces_text_only(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("PUT", "/v1/channels/C1/messages/m-1")] = (200, {})
            await client.edit_message("C1", "m-1", "new")
        assert fake.requests[0]["json"] == {"text": "new"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status, exc", [(401, PumbleAuthError), (500, aiohttp.ClientError)])
    async def test_failure_raises(self, status: int, exc: type[Exception]) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("PUT", "/v1/channels/C1/messages/m-1")] = (status, None)
            with pytest.raises(exc):
                await client.edit_message("C1", "m-1", "new")


class TestReactions:
    @pytest.mark.asyncio
    async def test_add_and_remove(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/messages/m-1/reactions")] = (200, {})
            fake.routes[("DELETE", "/v1/messages/m-1/reactions")] = (204, None)
            await client.add_reaction("m-1", ":eyes:")
            await client.remove_reaction("m-1", ":eyes:")
        # ``skinTone`` is part of the body on purpose: Pumble refuses a reaction
        # without it with a 400.
        assert [(r["method"], r["json"]) for r in fake.requests] == [
            ("POST", {"code": ":eyes:", "skinTone": 1}),
            ("DELETE", {"code": ":eyes:", "skinTone": 1}),
        ]

    @pytest.mark.asyncio
    async def test_missing_args_send_nothing(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            await client.add_reaction("", ":eyes:")
            await client.remove_reaction("m-1", "")
        assert fake.requests == []

    @pytest.mark.asyncio
    async def test_refusal_is_logged_not_raised(self, caplog: pytest.LogCaptureFixture) -> None:
        async with _serving() as fake, _client(fake) as client:
            with caplog.at_level(logging.DEBUG, logger=LOGGER):
                await client.add_reaction("m-1", ":eyes:")
        assert "reaction POST refused (http=404)" in caplog.text

    @pytest.mark.asyncio
    async def test_a_refusal_warns_once_then_drops_to_debug(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Visible the first time, so a broken reaction setup is not silent, and not
        repeated at WARNING on every turn after that."""
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/messages/m-1/reactions")] = (400, {})
            with caplog.at_level(logging.DEBUG, logger=LOGGER):
                await client.add_reaction("m-1", ":eyes:")
                await client.add_reaction("m-1", ":eyes:")
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "reaction:write" in warnings[0].getMessage()
        assert "reaction POST refused: http=400" in caplog.text

    @pytest.mark.asyncio
    async def test_transport_error_is_swallowed(self, caplog: pytest.LogCaptureFixture) -> None:
        class _Broken:
            closed = False

            def request(self, *_: Any, **__: Any) -> Any:
                raise aiohttp.ClientConnectionError("down")

        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        client._session = _Broken()  # type: ignore[assignment]
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            await client.remove_reaction("m-1", ":eyes:")
        assert "reaction DELETE failed" in caplog.text


class TestOpenDirectConversation:
    @pytest.mark.asyncio
    async def test_empty_user(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            assert await client.open_direct_conversation("") == ""
        assert fake.requests == []

    @pytest.mark.asyncio
    async def test_existing_dm_is_found_with_both_participants(self) -> None:
        async with _serving() as fake, _client(fake, bot_user_id="BOT") as client:
            fake.routes[("GET", "/v1/channels/direct")] = (200, {"channel": {"id": "D1"}})
            assert await client.open_direct_conversation("U1") == "D1"
        assert fake.requests[0]["query"] == {"participantIds": "BOT,U1"}
        assert len(fake.requests) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lookup", [(200, {}), (500, None), (200, _bad_json)])
    async def test_falls_back_to_create(self, lookup: Any) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/direct")] = lookup
            fake.routes[("POST", "/v1/channels/direct")] = (200, {"id": "D2"})
            assert await client.open_direct_conversation("U1") == "D2"
        assert fake.requests[0]["query"] == {"participantIds": "U1"}
        assert fake.requests[1]["json"] == {"participantIds": ["U1"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("create", [(500, None), (200, _bad_json)])
    async def test_failed_create_is_empty(self, create: Any) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/direct")] = (200, {})
            fake.routes[("POST", "/v1/channels/direct")] = create
            assert await client.open_direct_conversation("U1") == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["GET", "POST"])
    async def test_rejected_credentials_raise(self, method: str) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/direct")] = (200, {})
            fake.routes[(method, "/v1/channels/direct")] = (403, None)
            with pytest.raises(PumbleAuthError):
                await client.open_direct_conversation("U1")


class TestChannelType:
    @pytest.mark.asyncio
    async def test_empty_id_is_unknown_without_a_request(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            assert await client.channel_type("") == CHANNEL_TYPE_UNKNOWN
        assert fake.requests == []

    @pytest.mark.asyncio
    async def test_a_read_type_is_cached(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (200, {"channel": {"channelType": "DIRECT"}})
            assert await client.channel_type("C1") == "DIRECT"
            assert await client.is_direct_conversation("C1") is True
        assert len(fake.requests) == 1

    @pytest.mark.asyncio
    async def test_flat_body_is_tolerated(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (200, {"channelType": "PUBLIC"})
            assert await client.is_direct_conversation("C1") is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route, expected",
        [
            ((403, None), CHANNEL_TYPE_FORBIDDEN),
            ((404, None), CHANNEL_TYPE_FORBIDDEN),
            ((500, None), CHANNEL_TYPE_UNKNOWN),
            ((200, ["x"]), CHANNEL_TYPE_UNKNOWN),
            ((200, _bad_json), CHANNEL_TYPE_UNKNOWN),
            ((200, "plain"), CHANNEL_TYPE_UNKNOWN),
            ((200, {"channel": {}}), CHANNEL_TYPE_UNKNOWN),
        ],
    )
    async def test_non_answers_are_never_cached(self, route: Any, expected: str) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = route
            assert await client.channel_type("C1") == expected
            assert await client.channel_type("C1") == expected
        assert len(fake.requests) == 2
        assert "C1" not in client._channel_types

    @pytest.mark.asyncio
    async def test_401_is_a_credential_failure(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (401, None)
            with pytest.raises(PumbleAuthError):
                await client.channel_type("C1")

    @pytest.mark.asyncio
    async def test_cache_is_bounded_oldest_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_mod, "_CHANNEL_TYPE_CACHE_LIMIT", 1)
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (200, {"channelType": "PUBLIC"})
            fake.routes[("GET", "/v1/channels/C2")] = (200, {"channelType": "PRIVATE"})
            await client.channel_type("C1")
            await client.channel_type("C2")
            assert list(client._channel_types) == ["C2"]


class TestRestRefusalIsVisible:
    """A refused channel lookup must not leave a green badge and a silent bot.

    The lookup decides DM vs shared channel; when Pumble refuses it, a DM reads as
    a shared channel and is ignored as "not mentioned" while the WebSocket stays up.
    """

    @staticmethod
    def _watch(client: PumbleClient) -> list[tuple[bool, str]]:
        seen: list[tuple[bool, str]] = []
        client._last_status = True  # connected, as after a successful handshake
        client.on_status = lambda healthy, reason: seen.append((healthy, reason))
        return seen

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 401, 422])
    async def test_a_refusal_turns_the_badge_red_and_warns_once(
        self, status: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (status, None)
            seen = self._watch(client)
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                for _ in range(2):
                    try:
                        await client.channel_type("C1")
                    except PumbleAuthError:
                        assert status == 401
        assert seen and seen[0][0] is False
        assert f"http={status}" in seen[0][1]
        assert len(seen) == 1, "the badge flips once, not once per message"
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "bot token" in client.last_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 404, 429, 500, 503])
    async def test_per_channel_and_transient_statuses_stay_quiet(self, status: int) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (status, None)
            seen = self._watch(client)
            await client.channel_type("C1")
        assert seen == []
        assert client.last_error == ""

    @pytest.mark.asyncio
    async def test_a_later_success_clears_the_badge(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            seen = self._watch(client)
            fake.routes[("GET", "/v1/channels/C1")] = (400, None)
            await client.channel_type("C1")
            fake.routes[("GET", "/v1/channels/C1")] = (200, {"channelType": "DIRECT"})
            assert await client.channel_type("C1") == "DIRECT"
        assert [healthy for healthy, _ in seen] == [False, True]
        assert client.last_error == ""

    @pytest.mark.asyncio
    async def test_the_reason_carries_no_credential(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("GET", "/v1/channels/C1")] = (400, None)
            seen = self._watch(client)
            await client.channel_type("C1")
        reason = seen[0][1]
        assert client._access_token not in reason and client._app_key not in reason
        assert "/v1/" not in reason


class TestEphemeral:
    @pytest.mark.asyncio
    async def test_send_carries_the_envelope_and_blocks(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (200, {"id": "e-1"})
            assert await client.send_ephemeral("C1", "t", "U1", blocks=[{"b": 1}]) == "e-1"
        assert fake.requests[0]["json"] == {
            "ephemeral": {"sendToUsers": ["U1"]},
            "text": "t",
            "blocks": [{"b": 1}],
        }

    @pytest.mark.asyncio
    async def test_send_in_a_thread_posts_to_the_thread(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages/T1")] = (200, {"id": "e-2"})
            assert await client.send_ephemeral("C1", "t", "U1", thread_root_id="T1") == "e-2"
        assert fake.requests[0]["json"]["ephemeral"] == {"sendToUsers": ["U1"]}

    @pytest.mark.asyncio
    async def test_send_missing_args(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            assert await client.send_ephemeral("", "t", "U1") == ""
            assert await client.send_ephemeral("C1", "t", "") == ""
        assert fake.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", ["plain", ["x"]])
    async def test_send_without_an_id_is_empty(self, payload: Any) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (200, payload)
            assert await client.send_ephemeral("C1", "t", "U1") == ""
        assert "blocks" not in fake.requests[0]["json"]

    @pytest.mark.asyncio
    async def test_send_401_raises(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("POST", "/v1/channels/C1/messages")] = (401, None)
            with pytest.raises(PumbleAuthError):
                await client.send_ephemeral("C1", "t", "U1")

    @pytest.mark.asyncio
    async def test_delete(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("DELETE", "/v1/channels/C1/messages/e-1/ephemeral")] = (200, {})
            await client.delete_ephemeral("C1", "e-1", "U1")
            await client.delete_ephemeral("C1", "", "U1")
        assert [r["json"] for r in fake.requests] == [{"deleteForUsers": ["U1"]}]

    @pytest.mark.asyncio
    async def test_delete_in_a_thread_names_the_thread_root(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.routes[("DELETE", "/v1/channels/C1/messages/e-1/ephemeral")] = (200, {})
            await client.delete_ephemeral("C1", "e-1", "U1", thread_root_id="T1")
        assert fake.requests[0]["json"] == {"deleteForUsers": ["U1"], "threadRootId": "T1"}

    @pytest.mark.asyncio
    async def test_delete_failure_raises(self) -> None:
        async with _serving() as fake, _client(fake) as client:
            with pytest.raises(aiohttp.ClientError, match="ephemeral delete failed: http=404"):
                await client.delete_ephemeral("C1", "e-1", "U1")


# -- status, dispatch -----------------------------------------------------


class TestNotifyState:
    def test_transitions_are_reported_once(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        seen: list[tuple[bool, str]] = []
        client.on_status = lambda ok, why: seen.append((ok, why))
        client._notify_state(True, "")
        client._notify_state(True, "again")
        client._notify_state(False, "down")
        assert seen == [(True, ""), (False, "down")]

    def test_no_callback_still_tracks(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        client._notify_state(False, "x")
        assert client._last_status is False

    def test_a_failing_callback_is_contained(self, caplog: pytest.LogCaptureFixture) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")

        def _boom(ok: bool, why: str) -> None:
            raise RuntimeError("boom")

        client.on_status = _boom
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            client._notify_state(True, "")
        assert "status callback failed" in caplog.text


def _inbound(mid: str, user: str = "U1") -> PumbleInbound:
    return PumbleInbound(message_id=mid, conversation_id="C1", user_id=user, text="x")


class TestDispatch:
    @pytest.mark.asyncio
    async def test_no_handler_still_records_the_id(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        client._dispatch(_inbound("m-1"))
        assert "m-1" in client._seen
        assert not client._handler_tasks

    @pytest.mark.asyncio
    async def test_dedup_window_evicts_the_oldest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_mod, "_DEDUP_WINDOW", 2)
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        got: list[str] = []

        async def _handler(inbound: PumbleInbound) -> None:
            got.append(inbound.message_id)

        client.set_message_handler(_handler)
        for mid in ("m-1", "m-2", "m-2", "m-3", "m-1"):
            client._dispatch(_inbound(mid))
        await finished(asyncio.gather(*client._handler_tasks), "handlers")
        assert sorted(got) == ["m-1", "m-1", "m-2", "m-3"]
        assert client._seen == {"m-3", "m-1"}

    @pytest.mark.asyncio
    async def test_handler_failure_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")

        async def _handler(inbound: PumbleInbound) -> None:
            raise RuntimeError("boom")

        client.set_message_handler(_handler)
        client._dispatch(_inbound("m-1"))
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            await finished(asyncio.gather(*client._handler_tasks), "handler")
        assert "inbound handler failed" in caplog.text

    @pytest.mark.asyncio
    async def test_interaction_without_a_handler_is_dropped(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        client._dispatch_interaction(PumbleInteraction("C1", "U1", "opt", "v"))
        assert not client._handler_tasks

    @pytest.mark.asyncio
    async def test_interaction_handler_failure_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")

        async def _handler(interaction: PumbleInteraction) -> None:
            raise RuntimeError("boom")

        client.set_interaction_handler(_handler)
        client._dispatch_interaction(PumbleInteraction("C1", "U1", "opt", "v"))
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            await finished(asyncio.gather(*client._handler_tasks), "handler")
        assert "interaction handler failed" in caplog.text


# -- ack, ping loop -------------------------------------------------------


class _FakeWs:
    def __init__(self, *, closed: bool = False, error: Exception | None = None) -> None:
        self._closed = closed
        self.error = error
        self.sent: list[str] = []
        self.closed_after_reads: int | None = None
        self._reads = 0

    @property
    def closed(self) -> bool:
        self._reads += 1
        if self.closed_after_reads is not None and self._reads > self.closed_after_reads:
            return True
        return self._closed

    async def send_str(self, data: str) -> None:
        if self.error is not None:
            raise self.error
        self.sent.append(data)


class TestAck:
    @pytest.mark.asyncio
    async def test_no_correlation_or_socket_sends_nothing(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        await client.ack("c-1")  # no socket yet
        ws = _FakeWs(closed=True)
        client._ws = ws  # type: ignore[assignment]
        await client.ack("c-1")
        await client.ack("")
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_ack_shape(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        ws = _FakeWs()
        client._ws = ws  # type: ignore[assignment]
        await client.ack("c-1")
        assert [json.loads(s) for s in ws.sent] == [
            {"correlation_id": "c-1", "status": 200, "message": "ok"}
        ]

    @pytest.mark.asyncio
    async def test_a_failed_write_is_swallowed(self, caplog: pytest.LogCaptureFixture) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        client._ws = _FakeWs(error=RuntimeError("closing"))  # type: ignore[assignment]
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            await client.ack("c-1")
        assert "ack could not be written" in caplog.text


class TestPingLoop:
    @pytest.mark.asyncio
    async def test_stops_when_the_socket_closes_during_the_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client_mod, "_PING_INTERVAL_SECS", 0)
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        ws = _FakeWs()
        ws.closed_after_reads = 3
        await finished(client._ping_loop(ws), "ping loop")  # type: ignore[arg-type]
        assert ws.sent == ["ping"]

    @pytest.mark.asyncio
    async def test_stops_on_a_send_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_mod, "_PING_INTERVAL_SECS", 0)
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        ws = _FakeWs(error=aiohttp.ClientConnectionError("gone"))
        await finished(client._ping_loop(ws), "ping loop")  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self) -> None:
        client = PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")
        task = asyncio.ensure_future(client._ping_loop(_FakeWs()))  # type: ignore[arg-type]
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_until(task, what="ping loop cancel")


# -- the serve loop over a real socket ------------------------------------


class TestConnectAndServe:
    @pytest.mark.asyncio
    async def test_frames_are_dispatched_and_interactive_ones_acked(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(client_mod, "_monotonic", lambda: 1000.0)
        acks: list[dict[str, Any]] = []

        async def _script(ws: web.WebSocketResponse) -> None:
            await ws.send_str("pong")
            await ws.send_str(_event_frame(mid="m-1"))
            await ws.send_str(_event_frame(mid="m-1"))  # replay: deduped
            await ws.send_str(_event_frame(mid="m-own", user="BOT"))  # own: dropped
            await ws.send_str("{garbage")
            await ws.send_str("{garbage again")
            await ws.send_bytes(_event_frame(mid="m-2").encode())
            await ws.send_str(json.dumps({"payload": {"messageType": "SOMETHING"}}))
            await ws.send_str(_slash_frame("c-1", command="/compact", text="now"))
            acks.append(json.loads(await _recv_text(ws)))
            await ws.send_str(_press_frame("c-2"))
            acks.append(json.loads(await _recv_text(ws)))
            await ws.send_str(_press_frame("c-3", user="BOT"))
            acks.append(json.loads(await _recv_text(ws)))

        messages: list[PumbleInbound] = []
        presses: list[PumbleInteraction] = []
        statuses: list[tuple[bool, str]] = []

        async def _on_message(inbound: PumbleInbound) -> None:
            messages.append(inbound)

        async def _on_press(interaction: PumbleInteraction) -> None:
            presses.append(interaction)

        async with _serving() as fake:
            fake.issue_ws()
            fake.ws_script = _script
            token = _jwt({"workspaceUser": "BOT"})
            async with _client(fake, access_token=token) as client:
                client.set_message_handler(_on_message)
                client.set_interaction_handler(_on_press)
                client.on_status = lambda ok, why: statuses.append((ok, why))
                with caplog.at_level(logging.DEBUG, logger=LOGGER):
                    await finished(client._connect_and_serve(), "connect_and_serve")
                await async_wait_until(
                    lambda: len(messages) == 3 and len(presses) == 1,
                    describe=lambda: (messages, presses),
                )
                assert client._ws is None
                assert client.ready.is_set()
                assert client.bot_user_id == "BOT"

        assert sorted(m.message_id or m.text for m in messages) == ["/compact now", "m-1", "m-2"]
        assert presses[0].value == "7:abc"
        assert [a["correlation_id"] for a in acks] == ["c-1", "c-2", "c-3"]
        assert all(a["status"] == 200 for a in acks)
        assert statuses == [(True, "")]
        warnings = [r for r in caplog.records if "unparseable frame" in r.getMessage()]
        assert [r.levelno for r in warnings] == [logging.WARNING, logging.DEBUG]
        assert "garbage" not in caplog.text
        assert "resolved own bot user id BOT" in caplog.text

    @pytest.mark.asyncio
    async def test_unresolvable_bot_id_is_warned(self, caplog: pytest.LogCaptureFixture) -> None:
        async with _serving() as fake, _client(fake) as client:
            fake.issue_ws()
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                await finished(client._connect_and_serve(), "connect_and_serve")
        assert "could NOT be resolved" in caplog.text
        assert fake.ws_connections == 1

    @pytest.mark.asyncio
    async def test_configured_bot_id_is_kept(self) -> None:
        async with _serving() as fake, _client(fake, bot_user_id="CFG") as client:
            fake.issue_ws()
            await finished(client._connect_and_serve(), "connect_and_serve")
            assert client.bot_user_id == "CFG"

    @pytest.mark.asyncio
    async def test_application_ping_is_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_mod, "_PING_INTERVAL_SECS", 0)
        got: list[str] = []

        async def _script(ws: web.WebSocketResponse) -> None:
            got.append(await _recv_text(ws))

        async with _serving() as fake, _client(fake) as client:
            fake.issue_ws()
            fake.ws_script = _script
            await finished(client._connect_and_serve(), "connect_and_serve")
        assert got == ["ping"]


# -- lifecycle and reconnect loop -----------------------------------------


def _offline_client() -> PumbleClient:
    return PumbleClient(app_id="a", app_key="k", access_token="t", api_base="http://x")


class TestRunLoop:
    @pytest.mark.asyncio
    async def test_start_is_idempotent_and_close_tears_down(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client_mod, "_monotonic", lambda: 5.0)
        async with _serving() as fake:
            fake.issue_ws()
            client = fake.client()
            statuses: list[tuple[bool, str]] = []
            client.on_status = lambda ok, why: statuses.append((ok, why))
            await client.start()
            task = client._serve_task
            await client.start()
            assert client._serve_task is task
            # The fake closes at once, so the guard reports it and backs off.
            await async_wait_until(lambda: len(statuses) >= 2, describe=lambda: statuses)
            assert statuses[:2] == [(True, ""), (False, "server closed connection immediately")]
            assert client.last_error == "server closed connection immediately"
            await finished(client.close(), "close")
        assert client._serve_task is None
        assert client._session is None
        assert not client.ready.is_set()

    @pytest.mark.asyncio
    async def test_rejected_credentials_stop_the_loop(self) -> None:
        async with _serving() as fake:
            fake.routes[("GET", f"/apps/{APP_ID}/websocket-connection")] = (401, None)
            async with _client(fake) as client:
                statuses: list[tuple[bool, str]] = []
                client.on_status = lambda ok, why: statuses.append((ok, why))
                await client.start()
                assert client._serve_task is not None
                await await_until(client._serve_task, what="run loop exit")
                assert statuses == [(False, "Pumble rejected the app credentials")]
        assert fake.ws_connections == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc, reason",
        [
            (aiohttp.ClientConnectionError("x"), "ClientConnectionError"),
            (asyncio.TimeoutError(), "TimeoutError"),
            (RuntimeError("x"), "unexpected error"),
        ],
    )
    async def test_errors_back_off(
        self, exc: Exception, reason: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _offline_client()
        calls = 0

        async def _connect() -> None:
            nonlocal calls
            calls += 1
            raise exc

        client._connect_and_serve = _connect  # type: ignore[method-assign]
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await client.start()
            await async_wait_until(lambda: client.last_error != "", describe=lambda: calls)
        await finished(client.close(), "close")
        assert client.last_error == reason
        assert calls >= 1
        assert "reconnect in 1.0s" in caplog.text

    @pytest.mark.asyncio
    async def test_a_healthy_connection_resets_and_reconnects_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ticks = itertools.count(0.0, 10.0)
        monkeypatch.setattr(client_mod, "_monotonic", lambda: next(ticks))
        client = _offline_client()
        calls = 0

        async def _connect() -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                client._closed = True

        client._connect_and_serve = _connect  # type: ignore[method-assign]
        await finished(client._run_loop(), "run loop")
        assert calls == 2
        assert client.last_error == ""

    @pytest.mark.asyncio
    async def test_close_during_a_failed_attempt_skips_the_backoff(self) -> None:
        client = _offline_client()

        async def _connect() -> None:
            client._closed = True
            raise OSError("down")

        client._connect_and_serve = _connect  # type: ignore[method-assign]
        await finished(client._run_loop(), "run loop")
        assert client.last_error == ""

    @pytest.mark.asyncio
    async def test_cancellation_inside_connect_ends_the_loop(self) -> None:
        client = _offline_client()

        async def _connect() -> None:
            raise asyncio.CancelledError

        client._connect_and_serve = _connect  # type: ignore[method-assign]
        await finished(client._run_loop(), "run loop")
        assert client.last_error == ""

    @pytest.mark.asyncio
    async def test_close_cancels_pending_handlers_and_the_socket(self) -> None:
        client = _offline_client()
        started = asyncio.Event()

        async def _handler(inbound: PumbleInbound) -> None:
            started.set()
            await asyncio.Event().wait()

        client.set_message_handler(_handler)
        client._dispatch(_inbound("m-1"))
        await await_until(started, what="handler started")
        task = next(iter(client._handler_tasks))

        class _Ws:
            closed = False

            async def close(self) -> None:
                self.closed = True

        ws = _Ws()
        client._ws = ws  # type: ignore[assignment]
        await finished(client.close(), "close")
        assert task.cancelled()
        assert ws.closed
        assert client._ws is None
        assert not client._handler_tasks
