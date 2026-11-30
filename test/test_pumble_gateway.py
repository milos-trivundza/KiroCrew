"""Pumble gateway boot: ``maybe_start_pumble`` and the approval-mode resolver.

The channel's startup contract, pinned without a socket: the early returns for a
disabled or uncredentialed channel, the handshake-before-"connected" ordering,
an offline-at-boot start that still runs the serve loop, a rejected credential
that is fatal (client closed, fixed credential-free reason), and a generic
failure that surfaces only the exception class.

The dispatcher is replaced (its constructor arms the live-config watcher, which
belongs to another suite); the client and transport are the real classes with
the three network-touching client methods replaced, so the wiring between them
is what is actually asserted.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import kiro_crew.pumble.gateway as gw
from kiro_crew.messaging.driver import APPROVAL_AUTO, APPROVAL_INTERACTIVE
from kiro_crew.pumble.client import PumbleAuthError, PumbleClient
from kiro_crew.pumble.transport import PumbleTransport


class _FakeState:
    """The slice of ``DashboardState`` the boot path writes."""

    def __init__(self) -> None:
        self.registered: list[Any] = []
        self.pumble_connected: bool | None = None
        self.pumble_connect_error: str | None = None

    def register_channel_transport(self, transport: Any) -> None:
        self.registered.append(transport)


def _orch(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = dict(
        _pumble_enabled=True,
        _pumble_app_id="app-1",
        _pumble_app_key="key-1",
        _pumble_access_token="tok-1",
        _pumble_allowed_user_ids=["u-owner"],
        sessions=object(),
        ctx_builder=object(),
        conv_log=None,
        _approval_mode=None,
        _cfg=SimpleNamespace(agent=SimpleNamespace(approval_mode="interactive")),
        dashboard_state=_FakeState(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def dispatcher_cls(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    cls = MagicMock(name="PumbleDispatcher")
    cls.return_value = MagicMock(name="dispatcher")
    monkeypatch.setattr(gw, "PumbleDispatcher", cls)
    return cls


@pytest.fixture
def client_io(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace the client's network-touching methods; return the mocks."""
    mocks = SimpleNamespace(
        verify=AsyncMock(return_value=None),
        start=AsyncMock(return_value=None),
        close=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(PumbleClient, "verify_credentials", mocks.verify)
    monkeypatch.setattr(PumbleClient, "start", mocks.start)
    monkeypatch.setattr(PumbleClient, "close", mocks.close)
    return mocks


class TestResolveApprovalMode:
    def test_yolo_resolves_auto(self) -> None:
        assert gw._resolve_approval_mode(_orch(_approval_mode="yolo")) == APPROVAL_AUTO

    def test_explicit_auto_resolves_auto(self) -> None:
        assert gw._resolve_approval_mode(_orch(_approval_mode=APPROVAL_AUTO)) == APPROVAL_AUTO

    def test_interactive_resolves_interactive(self) -> None:
        orch = _orch(_approval_mode="interactive")
        assert gw._resolve_approval_mode(orch) == APPROVAL_INTERACTIVE

    def test_unknown_mode_collapses_to_interactive(self) -> None:
        orch = _orch(_approval_mode="something-else")
        assert gw._resolve_approval_mode(orch) == APPROVAL_INTERACTIVE

    def test_no_override_reads_the_config_auto(self) -> None:
        orch = _orch(_cfg=SimpleNamespace(agent=SimpleNamespace(approval_mode=APPROVAL_AUTO)))
        assert gw._resolve_approval_mode(orch) == APPROVAL_AUTO

    def test_no_override_reads_the_config_interactive(self) -> None:
        assert gw._resolve_approval_mode(_orch()) == APPROVAL_INTERACTIVE


class TestEarlyReturns:
    @pytest.mark.asyncio
    async def test_disabled_is_a_noop(self, dispatcher_cls: MagicMock, client_io) -> None:
        assert await gw.maybe_start_pumble(_orch(_pumble_enabled=False)) is None
        dispatcher_cls.assert_not_called()
        client_io.start.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_enabled_attribute_is_a_noop(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        orch = _orch()
        del orch._pumble_enabled
        assert await gw.maybe_start_pumble(orch) is None
        dispatcher_cls.assert_not_called()

    @pytest.mark.parametrize(
        "missing", ["_pumble_app_id", "_pumble_app_key", "_pumble_access_token"]
    )
    @pytest.mark.asyncio
    async def test_each_missing_credential_is_a_noop(
        self, missing: str, dispatcher_cls: MagicMock, client_io
    ) -> None:
        orch = _orch(**{missing: ""})
        assert await gw.maybe_start_pumble(orch) is None
        dispatcher_cls.assert_not_called()
        client_io.verify.assert_not_awaited()
        # Nothing was attempted, so no error is reported either.
        assert orch.dashboard_state.pumble_connect_error is None


class TestSuccessfulStart:
    @pytest.mark.asyncio
    async def test_wires_client_transport_and_dispatcher(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        orch = _orch(_approval_mode="yolo")
        client = await gw.maybe_start_pumble(orch)

        assert isinstance(client, PumbleClient)
        disp = dispatcher_cls.return_value
        kwargs = dispatcher_cls.call_args.kwargs
        assert kwargs["sessions"] is orch.sessions
        assert kwargs["ctx_builder"] is orch.ctx_builder
        assert kwargs["approval_mode"] == APPROVAL_AUTO
        assert kwargs["agent"] is None
        # The dispatcher learns both halves after construction.
        assert disp.client is client
        assert isinstance(disp.transport, PumbleTransport)
        transport = disp.transport
        assert transport.client is client
        assert transport._allowed == frozenset({"u-owner"})
        # Inbound frames and presses route through the transport's gate.
        assert client._handler == transport.receive
        assert client._interaction_handler == transport.receive_interaction
        assert transport._dispatch == disp.handle_message
        assert transport._interaction_dispatch == disp.handle_interaction

        client_io.verify.assert_awaited_once()
        client_io.start.assert_awaited_once()
        client_io.close.assert_not_awaited()

        state = orch.dashboard_state
        assert state.registered == [transport]
        assert state.pumble_connected is True
        assert state.pumble_connect_error == ""
        assert client._last_status is True
        assert client.on_status is not None

    @pytest.mark.asyncio
    async def test_on_status_keeps_the_badge_truthful(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        orch = _orch()
        client = await gw.maybe_start_pumble(orch)
        assert client is not None and client.on_status is not None
        state = orch.dashboard_state

        client.on_status(False, "revoked " + "x" * 300)
        assert state.pumble_connected is False
        assert state.pumble_connect_error.startswith("revoked ")
        assert len(state.pumble_connect_error) == 120

        client.on_status(True, "ignored when healthy")
        assert state.pumble_connected is True
        assert state.pumble_connect_error == ""

    @pytest.mark.asyncio
    async def test_no_dashboard_state_still_starts(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        client = await gw.maybe_start_pumble(_orch(dashboard_state=None))
        assert isinstance(client, PumbleClient)
        client_io.start.assert_awaited_once()
        # No dashboard -> no status callback installed.
        assert client.on_status is None

    @pytest.mark.asyncio
    async def test_empty_allow_list_warns_and_fails_closed(
        self, dispatcher_cls: MagicMock, client_io, caplog: pytest.LogCaptureFixture
    ) -> None:
        orch = _orch(_pumble_allowed_user_ids=[])
        with caplog.at_level(logging.WARNING, logger=gw.logger.name):
            client = await gw.maybe_start_pumble(orch)

        assert client is not None
        assert any("allowed_user_ids is empty" in r.getMessage() for r in caplog.records)
        assert dispatcher_cls.return_value.transport._allowed == frozenset()

    @pytest.mark.asyncio
    async def test_none_and_blank_ids_are_dropped_from_the_allow_list(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        await gw.maybe_start_pumble(_orch(_pumble_allowed_user_ids=["", "u1", 7]))
        assert dispatcher_cls.return_value.transport._allowed == frozenset({"u1", "7"})

    @pytest.mark.asyncio
    async def test_a_none_allow_list_is_treated_as_empty(
        self, dispatcher_cls: MagicMock, client_io, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=gw.logger.name):
            client = await gw.maybe_start_pumble(_orch(_pumble_allowed_user_ids=None))
        assert client is not None
        assert any("allowed_user_ids is empty" in r.getMessage() for r in caplog.records)


class TestStartupFailures:
    @pytest.mark.asyncio
    async def test_unreachable_at_boot_still_starts_the_loop(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        """Offline is not a bad credential: the loop starts and the badge says why."""
        client_io.verify.side_effect = ConnectionError("https://secret-url/ws?token=abc")
        orch = _orch()

        client = await gw.maybe_start_pumble(orch)

        assert isinstance(client, PumbleClient)
        client_io.start.assert_awaited_once()
        client_io.close.assert_not_awaited()
        state = orch.dashboard_state
        assert state.pumble_connected is False
        assert state.pumble_connect_error == "Pumble unreachable at startup (ConnectionError)"
        # Only the class name surfaces; the URL in the message never does.
        assert "secret-url" not in state.pumble_connect_error
        assert client._last_status is False
        assert len(state.registered) == 1

    @pytest.mark.asyncio
    async def test_rejected_credentials_are_fatal(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        client_io.verify.side_effect = PumbleAuthError("Pumble rejected the app credentials")
        orch = _orch()

        assert await gw.maybe_start_pumble(orch) is None

        client_io.start.assert_not_awaited()
        client_io.close.assert_awaited_once()
        state = orch.dashboard_state
        assert state.pumble_connect_error == "Pumble rejected the app credentials"
        assert state.registered == []
        assert state.pumble_connected is None

    @pytest.mark.asyncio
    async def test_auth_error_reason_is_capped(self, dispatcher_cls: MagicMock, client_io) -> None:
        client_io.verify.side_effect = PumbleAuthError("r" * 500)
        orch = _orch()
        assert await gw.maybe_start_pumble(orch) is None
        assert orch.dashboard_state.pumble_connect_error == "r" * 120

    @pytest.mark.asyncio
    async def test_generic_failure_surfaces_only_the_class_name(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        client_io.start.side_effect = RuntimeError("wss://issued-url?credential=zzz")
        orch = _orch()

        assert await gw.maybe_start_pumble(orch) is None

        client_io.close.assert_awaited_once()
        assert orch.dashboard_state.pumble_connect_error == "RuntimeError"

    @pytest.mark.asyncio
    async def test_a_failing_close_after_a_failed_start_is_swallowed(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        client_io.verify.side_effect = PumbleAuthError("rejected")
        client_io.close.side_effect = OSError("close blew up")
        orch = _orch()

        assert await gw.maybe_start_pumble(orch) is None
        client_io.close.assert_awaited_once()
        assert orch.dashboard_state.pumble_connect_error == "rejected"

    @pytest.mark.asyncio
    async def test_failure_before_the_client_exists_closes_nothing(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        dispatcher_cls.side_effect = ValueError("bad config")
        orch = _orch()

        assert await gw.maybe_start_pumble(orch) is None
        client_io.close.assert_not_awaited()
        assert orch.dashboard_state.pumble_connect_error == "ValueError"

    @pytest.mark.asyncio
    async def test_missing_sessions_is_caught_and_reported(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        orch = _orch(sessions=None)
        assert await gw.maybe_start_pumble(orch) is None
        assert orch.dashboard_state.pumble_connect_error == "AssertionError"
        dispatcher_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_failure_without_a_dashboard_does_not_crash(
        self, dispatcher_cls: MagicMock, client_io
    ) -> None:
        client_io.verify.side_effect = PumbleAuthError("rejected")
        assert await gw.maybe_start_pumble(_orch(dashboard_state=None)) is None
        client_io.close.assert_awaited_once()
