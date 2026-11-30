"""Pumble channel startup -- wired into the gateway boot via the channel registry.

``maybe_start_pumble`` is the single guarded entry point. When the channel is
enabled and credentialed it builds the :class:`PumbleDispatcher` +
:class:`PumbleTransport` + the low-level :class:`PumbleClient`, wires the
client's inbound frames into ``transport.receive`` (authorize + normalize), then
starts the socket via ``transport.connect()``. Failures are logged and swallowed
so a Pumble problem never takes down the gateway.

This uses the ordinary registry ``start`` factory rather than Slack's
host-managed lifecycle: ``start_channels`` already refuses to call a factory the
``channels`` governance scope denies, which is the property Slack hand-rolls for
historical reasons of its own.

The turn itself runs on the shared ``TurnDriver`` (credential/exfil redaction +
tool-approval ladder + SEL audit) via the dispatcher -- no hand-rolled loop.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from kiro_crew.messaging.driver import APPROVAL_AUTO, APPROVAL_INTERACTIVE
from kiro_crew.pumble.client import PumbleAuthError, PumbleClient
from kiro_crew.pumble.transport import PumbleTransport
from kiro_crew.pumble.transport_dispatch import PumbleDispatcher

if TYPE_CHECKING:
    from kiro_crew.slack.gateway import GatewayOrchestrator

logger = logging.getLogger(__name__)


def _resolve_approval_mode(orch: "GatewayOrchestrator") -> str:
    """Resolve the transport approval mode (channel-neutral, mirrors Telegram).

    YOLO -> auto-approve; otherwise the CLI ``--approval`` override or the
    configured ``agent.approval_mode`` decides, collapsing anything that is not
    ``auto`` to interactive (deny-by-default unless a decider or hook approves).
    """
    if getattr(orch, "_approval_mode", None) == "yolo":
        return APPROVAL_AUTO
    mode = getattr(orch, "_approval_mode", None) or orch._cfg.agent.approval_mode
    return APPROVAL_AUTO if mode == APPROVAL_AUTO else APPROVAL_INTERACTIVE


async def maybe_start_pumble(orch: "GatewayOrchestrator") -> "PumbleClient | None":
    """Start the Pumble channel if enabled + credentialed; else no-op.

    Returns the running client (so the gateway can ``close()`` it on shutdown) or
    None. The transport and dispatcher stay alive via the client's handler
    references.
    """
    if not getattr(orch, "_pumble_enabled", False):
        return None
    app_id = getattr(orch, "_pumble_app_id", "")
    app_key = getattr(orch, "_pumble_app_key", "")
    access_token = getattr(orch, "_pumble_access_token", "")
    if not app_id or not app_key or not access_token:
        return None

    client: "PumbleClient | None" = None
    try:
        assert orch.sessions is not None and orch.ctx_builder is not None

        allowed_ids: set[str] = {
            str(u) for u in (getattr(orch, "_pumble_allowed_user_ids", []) or []) if str(u)
        }
        if not allowed_ids:
            logger.warning(
                "Pumble: allowed_user_ids is empty — the app is reachable by the "
                "whole workspace but will REJECT all messages (fail closed). Add "
                "your Pumble user id to pumble.allowed_user_ids to enable."
            )

        dispatcher = PumbleDispatcher(
            sessions=orch.sessions,
            ctx_builder=orch.ctx_builder,
            cfg=orch._cfg,
            agent=None,
            conv_log=getattr(orch, "conv_log", None),
            cron_service=getattr(orch, "cron_svc", None),
            subagent_manager=getattr(orch, "subagent_mgr", None),
            task_runner=getattr(orch, "task_runner", None),
            approval_mode=_resolve_approval_mode(orch),
        )
        client = PumbleClient(
            app_id=app_id,
            app_key=app_key,
            access_token=access_token,
        )
        transport = PumbleTransport(
            client,
            allowed_user_ids=allowed_ids,
            dispatch=dispatcher.handle_message,
            interaction_dispatch=dispatcher.handle_interaction,
        )
        # Inbound: client socket -> transport.receive (authorize + normalize) ->
        # dispatcher.handle_message (drive the turn on the shared TurnDriver).
        # set_message_handler avoids the client<->transport construction cycle.
        client.set_message_handler(transport.receive)
        # Button presses take the SAME authorization gate, via their own seam
        # because a press is not a message and has no text to normalize.
        client.set_interaction_handler(transport.receive_interaction)
        dispatcher.client = client
        dispatcher.transport = transport

        # Prove the credentials with the handshake BEFORE reporting the channel
        # as connected: transport.connect() only schedules the serve task, so
        # without this a revoked token would show "Connected" in settings while
        # the bot receives nothing. A rejected credential (PumbleAuthError) is
        # fatal and lands in the except below; a transport error means we are
        # merely offline, which is NOT a bad credential — start the loop anyway
        # (it backs off and retries) and report not-connected until the first
        # successful handshake flips the status.
        credentials_ok = False
        startup_error = ""
        try:
            await client.verify_credentials()
            credentials_ok = True
        except PumbleAuthError:
            raise
        except Exception as exc:
            startup_error = f"Pumble unreachable at startup ({type(exc).__name__})"
            logger.warning("%s — starting the socket anyway (will retry).", startup_error)

        await transport.connect()  # starts the WebSocket serve loop
        assert client is not None  # constructed above; narrows the Optional for mypy
        if orch.dashboard_state is not None:
            orch.dashboard_state.register_channel_transport(transport)
            orch.dashboard_state.pumble_connected = credentials_ok
            orch.dashboard_state.pumble_connect_error = "" if credentials_ok else startup_error

            # Keep the badge truthful after startup: the serve loop reports
            # persistent failures (a credential revoked mid-session) and recovery
            # through this callback, deduped on state change.
            state = orch.dashboard_state

            def _on_status(healthy: bool, reason: str) -> None:
                state.pumble_connected = healthy
                state.pumble_connect_error = "" if healthy else reason[:120]

            client._last_status = credentials_ok  # transitions relative to boot
            client.on_status = _on_status
        logger.info("Pumble channel started (socket transport).")
        return client
    except Exception as exc:
        if orch.dashboard_state is not None:
            # PumbleAuthError carries a fixed, credential-free message; for
            # anything else surface only the exception class, because an aiohttp
            # error string can embed the request URL and the issued WebSocket URL
            # is itself a credential.
            reason = str(exc) if isinstance(exc, PumbleAuthError) else type(exc).__name__
            orch.dashboard_state.pumble_connect_error = reason[:120]
        # Do not leak the aiohttp session opened by the handshake when startup
        # fails — the client is not returned, so nothing else would close it.
        if client is not None:
            try:
                await client.close()
            except Exception:
                logger.debug("Pumble client close after failed start", exc_info=True)
        logger.exception("Failed to start Pumble channel; continuing without it.")
        return None
