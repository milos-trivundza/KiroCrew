"""Layer 0 -- the low-level Pumble app client: WebSocket inbound + REST outbound.

Pumble publishes no Python SDK (the official one is Node/TypeScript), so this
speaks the app protocol directly. Four properties of that protocol shape the
code and are not guessable from the outside:

* The inbound WebSocket URL is **not a constant**. It is issued per connection by
  ``GET /apps/{app_id}/websocket-connection``, and the credential lives in the
  issued URL rather than in a header or a first frame. A reconnect therefore
  re-runs the handshake instead of redialling a stale URL.
* Keepalive is **application level**: the literal text frame ``ping`` every 25s,
  answered by the literal text ``pong``. This is separate from the WebSocket
  protocol's own ping/pong (aiohttp's ``heartbeat=``), which does not satisfy
  Pumble -- a connection that stops sending the string frames is dropped.
* An event frame carries its real payload as a JSON **string** nested inside the
  JSON envelope, so decoding takes two parses.
* Events are fire-and-forget. Only interactive frames (slash commands, block
  interactions) are answered, keyed by the envelope's ``correlation_id``.

Outbound is ordinary REST with two custom auth headers, ``token`` and
``x-app-token``; Pumble does not use ``Authorization: Bearer``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, cast

import aiohttp

logger = logging.getLogger(__name__)

# Pumble's API root, matching the value Pumble's own SDK ships as its default
# (``pumble-sdk`` constants: ``PUMBLE_API_URL`` -> ``https://api-ga.pumble.com``).
# The ``-ga`` host is the accelerated endpoint the vendor's client actually uses;
# do not "simplify" it to ``api.pumble.com``, which resolves to different
# infrastructure the SDK never targets.
#
# There is deliberately NO per-install setting for this. An operator has one
# Pumble to talk to, so a configurable endpoint bought nothing and cost a field
# every user had to understand, plus a validated write path for a value that is
# wrong in every case but one. ``PUMBLE_API_URL`` remains as the single escape
# hatch -- the same env var, with the same name, that the vendor's SDK reads --
# which is what a self-hosted deployment or a local test double uses.
_DEFAULT_API_BASE = "https://api-ga.pumble.com"


def _api_base() -> str:
    return (os.environ.get("PUMBLE_API_URL") or _DEFAULT_API_BASE).rstrip("/")


# Application-level keepalive. The interval is Pumble's own; sending less often
# lets the server reap the connection as idle.
_PING_INTERVAL_SECS = 25.0
_PING_FRAME = "ping"
_PONG_FRAME = "pong"

# The skin tone sent with every reaction. Pumble validates ``skinTone`` as 1..6 and
# rejects an omitted one; 1 is the default (no modifier).
_REACTION_SKIN_TONE = 1

# What the settings badge says when Pumble refuses the bot's REST calls while the
# WebSocket is connected. Fixed and credential-free: the request URL and headers
# never reach it.
_REST_REFUSED_REASON = (
    "Pumble refused the bot's API calls (http={status}); check that the bot token "
    "comes from this Pumble deployment"
)

# A connection must live at least this long to count as "healthy" and reset the
# reconnect backoff. A connect->immediate-close (a revoked credential, a stale
# issued URL) otherwise hot-loops with zero delay. Mirrors WebexClient.
_MIN_HEALTHY_CONN_SECS = 5.0

# Ceiling on reconnect backoff; the curve is 1s doubling up to this.
_MAX_BACKOFF_SECS = 60.0

# Minimum quiet time between unparseable-frame WARNINGs on one connection.
# A peer interleaving non-JSON frames must not amplify into WARNING at socket
# rate, while a quiet period re-arms so genuine corruption later on a
# long-lived connection still surfaces.
_UNPARSEABLE_WARN_INTERVAL_SECS = 60.0

# How many recently-dispatched message ids to remember, so a reconnect that
# replays a frame the previous connection already handed off cannot start a
# SECOND turn -- or worse, land mid-turn and be folded in as a steer, steering
# the agent with an echo of the instruction it is already following. Bounded
# FIFO: only a recent window is plausibly replayable, and an unbounded set on a
# long-lived gateway is a leak.
_DEDUP_WINDOW = 512

# Channel types are immutable, so this cache never expires by age -- it is
# bounded only so a workspace with very many conversations cannot grow it
# without limit. Small: a bot answers in a handful of conversations.
_CHANNEL_TYPE_CACHE_LIMIT = 256

# Outcomes of a channel-type read that are NOT a channel type, and must not be
# collapsed into one another. FORBIDDEN is a positive statement about the
# conversation -- Pumble allows a channel read when the channel is public OR the
# reader is a member, so a refusal means a non-public conversation the bot is not
# in. UNKNOWN is the absence of a statement (network, 5xx, unparseable body).
CHANNEL_TYPE_UNKNOWN = ""
CHANNEL_TYPE_FORBIDDEN = "FORBIDDEN"
# The two one-to-one types, which have no third party who could see a surface
# addressed to somebody else.
DIRECT_CHANNEL_TYPES = frozenset(("DIRECT", "SELF"))

# Envelope discriminators. ``messageType`` says what KIND of frame this is;
# ``eventType`` says which event, when it is one.
MESSAGE_TYPE_PUMBLE_EVENT = "PUMBLE_EVENT"
MESSAGE_TYPE_APP_EVENT = "APP_EVENT"
_EVENT_MESSAGE_TYPES = frozenset((MESSAGE_TYPE_PUMBLE_EVENT, MESSAGE_TYPE_APP_EVENT))
EVENT_NEW_MESSAGE = "NEW_MESSAGE"

# A registered slash command does NOT arrive as an event: Pumble routes it as its
# own frame kind, with the command already split out and the fields inline rather
# than abbreviated inside a ``body`` JSON string. Every non-event frame also owes
# a reply on the same socket, keyed by the envelope's ``correlation_id`` -- an
# unanswered one leaves Pumble waiting and then shows the USER a failure, so the
# ack is part of receiving the frame, not an optional courtesy.
MESSAGE_TYPE_SLASH_COMMAND = "SLASH_COMMAND"
# A button press. Same second parse path as SLASH_COMMAND and the same ack debt.
# ``loadingTimeout`` is deliberately NEVER set on the buttons we render: a
# non-zero value obliges the app to call Pumble's completeProcessing endpoint
# after handling, and a press that is handled but never notified leaves the
# button spinning forever. Omitting it means the press has no spinner and no debt.
MESSAGE_TYPE_BLOCK_INTERACTION = "BLOCK_INTERACTION"
_ACK_STATUS_OK = 200

# Conservative outbound chunk floor. Pumble does not document a per-message
# character cap, and this value is ENFORCED (the renderer chunks on it), so it is
# declared as a floor known to be safe rather than as a discovered platform
# ceiling. Raise it only against a documented limit.
PUMBLE_CHUNK_LIMIT = 4000

# Seam for tests: patching time.monotonic itself would perturb asyncio's own
# loop.time() process-wide.
_monotonic = time.monotonic


def _jwt_claim(token: str, claim: str) -> str:
    """Read one claim out of a JWT's payload, or ``""`` when it is not readable.

    This DECODES, it does not VERIFY, and the distinction matters: the token is our
    OWN credential, already held, and the only thing being learned from it is our
    own identity. Its authority comes from Pumble accepting it on a request, never
    from anything this function concludes. So there is no signature to check here
    and no security decision resting on the result -- a forged token would simply
    be rejected by the server on first use.

    Deliberately dependency-free: a JWT payload is base64url JSON, and pulling in a
    verification library to read a claim we do not verify would imply a guarantee
    this does not make.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return ""
    payload = parts[1]
    # base64url without padding is legal in a JWT; restore it before decoding.
    payload += "=" * (-len(payload) % 4)
    try:
        decoded = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
    except (ValueError, binascii.Error, UnicodeDecodeError):
        return ""
    if not isinstance(decoded, dict):
        return ""
    value = decoded.get(claim)
    return str(value) if isinstance(value, (str, int)) else ""


class PumbleAuthError(RuntimeError):
    """The app credentials were rejected.

    Carries a fixed, credential-free message: an aiohttp error string can embed
    the request URL, and the issued WebSocket URL IS a credential.
    """


@dataclass
class PumbleInbound:
    """One decoded ``NEW_MESSAGE`` event, with Pumble's abbreviated keys named.

    Pumble's wire fields are two- and three-letter (``cId``, ``aId``, ``tx``);
    they are expanded here so no other layer has to know the abbreviations.
    """

    message_id: str
    conversation_id: str
    user_id: str
    text: str
    workspace_id: str = ""
    thread_root_id: str = ""
    timestamp_ms: int = 0
    blocks: list[Any] = field(default_factory=list)
    # The conversation's MEMBER ids (wire ``u``). A bot that belongs to the
    # conversation appears here. This is the only signal that says whether the
    # bot is a party to a DM: the channel-details response carries no participant
    # list, so it cannot answer that.
    recipient_ids: tuple[str, ...] = ()


def parse_inbound_frame(raw: str) -> PumbleInbound | None:
    """Decode one WebSocket text frame into a ``PumbleInbound``, or ``None``.

    ``None`` means "not a new-message event" for every non-message reason: a
    pong, an interactive frame, an event type this channel does not serve, or a
    payload missing the fields a turn needs. Pure and synchronous so the wire
    format is unit-testable without a socket.

    The double decode is the protocol, not a workaround: ``payload.body`` is a
    JSON string inside already-parsed JSON.
    """
    if raw == _PONG_FRAME:
        return None
    envelope = json.loads(raw)
    if not isinstance(envelope, dict):
        return None
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        return None
    if payload.get("messageType") not in _EVENT_MESSAGE_TYPES:
        return None
    if payload.get("eventType") != EVENT_NEW_MESSAGE:
        return None

    body_raw = payload.get("body")
    if isinstance(body_raw, str):
        try:
            body = json.loads(body_raw)
        except (ValueError, RecursionError):
            return None
    elif isinstance(body_raw, dict):
        # Tolerated because the envelope's own contract is "a JSON string", and a
        # server that ever sends the object directly should not break the channel.
        body = body_raw
    else:
        return None
    if not isinstance(body, dict):
        return None

    conversation_id = str(body.get("cId") or "")
    user_id = str(body.get("aId") or "")
    if not conversation_id or not user_id:
        # Without both, the message can neither be routed to a session nor
        # authorized against the roster, so there is nothing safe to do with it.
        return None

    try:
        timestamp_ms = int(body.get("tsm") or 0)
    except (TypeError, ValueError):
        timestamp_ms = 0
    blocks = body.get("bl")
    recipients = body.get("u")
    return PumbleInbound(
        message_id=str(body.get("mId") or ""),
        conversation_id=conversation_id,
        user_id=user_id,
        text=str(body.get("tx") or ""),
        workspace_id=str(body.get("wId") or ""),
        thread_root_id=str(body.get("trId") or ""),
        timestamp_ms=timestamp_ms,
        blocks=list(blocks) if isinstance(blocks, list) else [],
        recipient_ids=(
            tuple(str(u) for u in recipients if isinstance(u, (str, int)))
            if isinstance(recipients, list)
            else ()
        ),
    )


def parse_slash_command_frame(raw: str) -> tuple[PumbleInbound, str] | None:
    """Decode a ``SLASH_COMMAND`` frame into an inbound message + correlation id.

    Returns ``None`` for every frame that is not a slash command, so the serve
    loop can try this after the event parse without inspecting the envelope twice.

    The command is re-joined into ``text`` ("/new", "/compact foo") on purpose:
    Pumble splits it into ``slashCommand`` plus an argument string, but the
    dispatcher already parses a leading-slash command out of message text, so
    rejoining lets one intercept serve both a typed command and a registered one.
    A command this channel does not recognize then reaches the agent as an
    ordinary prompt rather than being silently swallowed.

    Unlike an event frame there is NO ``body`` to second-decode -- the fields are
    inline and spelled out (``userId``, ``channelId``), not abbreviated.
    """
    try:
        envelope = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(envelope, dict):
        return None
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        return None
    if payload.get("messageType") != MESSAGE_TYPE_SLASH_COMMAND:
        return None

    correlation_id = str(envelope.get("correlation_id") or "")
    command = str(payload.get("slashCommand") or "").strip()
    conversation_id = str(payload.get("channelId") or "")
    user_id = str(payload.get("userId") or "")
    if not command or not conversation_id or not user_id:
        # Same reasoning as the event path: unroutable or unauthorizable.
        return None

    argument = str(payload.get("text") or "").strip()
    return (
        PumbleInbound(
            # A slash command carries no message id -- it is not a message. The
            # empty id also opts it out of the dedup window, which is keyed on
            # message id and would otherwise never admit a second /new.
            message_id="",
            conversation_id=conversation_id,
            user_id=user_id,
            text=f"{command} {argument}".strip(),
            workspace_id=str(payload.get("workspaceId") or ""),
            thread_root_id=str(payload.get("threadRootId") or ""),
        ),
        correlation_id,
    )


@dataclass
class PumbleInteraction:
    """One decoded button press.

    ``value`` is whatever the button carried, opaque here on purpose: the
    dispatcher owns its meaning, and the client's job ends at decoding the frame.

    ``message_id`` is the message the pressed button LIVES ON (Pumble's
    ``sourceId``), which is what lets a press rewrite its own offer in place
    instead of the dispatcher keeping a map that could go stale between render
    and press. ``source_type`` says which surface it came from, and that decides
    whether an edit is even possible: rewriting an EPHEMERAL_MESSAGE needs the
    ``ephemeral`` envelope resent with it, so a plain edit only applies to a
    MESSAGE.
    """

    conversation_id: str
    user_id: str
    on_action: str
    value: str
    workspace_id: str = ""
    message_id: str = ""
    source_type: str = ""


def _interaction_value(raw_payload: str) -> str:
    """The element's own value, unwrapped from the envelope the client sends.

    Pumble's web client does NOT post the bare button value: it builds
    ``payloadBody = values ? {values} : {value}`` and sends
    ``payload: JSON.stringify(payloadBody)``, so a button whose value is
    ``"7:abc"`` arrives as the STRING ``'{"value":"7:abc"}'``.

    Reading that envelope as the value itself made every approval press look
    stale: ``"rid:nonce"`` was parsed out of ``'{"value"...'``, matched no pending
    prompt, and the user was told the prompt had expired while the tool sat
    waiting. ``values`` (the multi-value elements) is accepted for the same
    reason, first entry only, since nothing here renders one yet.

    Falls back to the raw string when it is not that envelope, so a caller that
    does send a bare value keeps working rather than silently reading "".
    """
    try:
        decoded = json.loads(raw_payload)
    except (TypeError, ValueError):
        return raw_payload
    if isinstance(decoded, dict):
        single = decoded.get("value")
        if isinstance(single, str):
            return single
        values = decoded.get("values")
        if isinstance(values, list) and values and isinstance(values[0], str):
            return values[0]
    return raw_payload


def parse_interaction_frame(raw: str) -> tuple[PumbleInteraction, str] | None:
    """Decode a ``BLOCK_INTERACTION`` frame into a press + correlation id.

    Returns ``None`` for anything that is not a button press. Like the slash-command
    path the fields are inline rather than inside a ``body`` JSON string.

    Only a press originating from a MESSAGE or an EPHEMERAL_MESSAGE is accepted:
    a VIEW press belongs to a modal or home view, neither of which this channel
    opens, so admitting one would mean acting on a surface we never rendered.
    """
    try:
        envelope = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(envelope, dict):
        return None
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        return None
    if payload.get("messageType") != MESSAGE_TYPE_BLOCK_INTERACTION:
        return None
    if payload.get("sourceType") not in ("MESSAGE", "EPHEMERAL_MESSAGE"):
        return None

    conversation_id = str(payload.get("channelId") or "")
    user_id = str(payload.get("userId") or "")
    if not conversation_id or not user_id:
        return None
    return (
        PumbleInteraction(
            conversation_id=conversation_id,
            user_id=user_id,
            on_action=str(payload.get("onAction") or ""),
            value=_interaction_value(str(payload.get("payload") or "")),
            workspace_id=str(payload.get("workspaceId") or ""),
            message_id=str(payload.get("sourceId") or ""),
            source_type=str(payload.get("sourceType") or ""),
        ),
        str(envelope.get("correlation_id") or ""),
    )


def _message_status_error(status: int, what: str) -> Exception | None:
    """The error a per-MESSAGE request's status maps to, or ``None`` on success.

    Only a 401 is a credential failure here. A 403 on a post, edit or ephemeral
    send is a per-CONVERSATION refusal (the bot is not a member, or a scope for
    that one operation is missing) -- the same reasoning ``_fetch_channel_type``
    applies to its 403 -- so reporting it as ``PumbleAuthError`` would tell the
    operator a healthy credential was rejected. The handshake keeps treating 403
    as a credential failure, because there it IS one: it is the credential proof.
    """
    if status == 401:
        return PumbleAuthError("Pumble rejected the app credentials")
    if not 200 <= status < 300:
        return aiohttp.ClientError(f"{what} failed: http={status}")
    return None


def _message_body(text: str, blocks: "list[dict[str, Any]] | None") -> dict[str, Any]:
    """Build a post body, keeping ``text`` populated even when blocks are sent.

    Pumble renders blocks when it can parse them and falls back to ``text`` when
    it cannot, so text is the documented fallback rather than a duplicate -- an
    unparseable block must never cost the message its content.
    """
    body: dict[str, Any] = {"text": text}
    if blocks:
        body["blocks"] = blocks
    return body


def _direct_channel_id(data: Any) -> str:
    """Pull the channel id out of a ``ChannelInfo`` response.

    Pumble nests it as ``{"channel": {"id": ...}}``. Tolerates a flat ``id`` too,
    because a wrong shape here would silently return "" and look like "no DM
    exists" rather than "the response was not what we expected".
    """
    if not isinstance(data, dict):
        return ""
    channel = data.get("channel")
    if isinstance(channel, dict):
        return str(channel.get("id") or "")
    return str(data.get("id") or "")


MessageHandler = Callable[[PumbleInbound], Awaitable[None]]
InteractionHandler = Callable[[PumbleInteraction], Awaitable[None]]
StatusCallback = Callable[[bool, str], None]


class PumbleClient:
    """WebSocket inbound + REST outbound against one Pumble app installation."""

    def __init__(
        self,
        *,
        app_id: str,
        app_key: str,
        access_token: str,
        api_base: str | None = None,
        bot_user_id: str = "",
    ) -> None:
        self._app_id = app_id
        self._app_key = app_key
        self._access_token = access_token
        self._api_base = (api_base or _api_base()).rstrip("/")
        # The self-message loop guard. A socket delivers every message visible to
        # the app, including the ones this bot just sent, so without it the agent
        # answers itself in an unbounded loop.
        self.bot_user_id = bot_user_id

        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._handler_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._handler: MessageHandler | None = None
        self._interaction_handler: InteractionHandler | None = None

        self._seen_ids: deque[str] = deque(maxlen=_DEDUP_WINDOW)
        self._seen: set[str] = set()
        # Conversation id -> Pumble channel type, so "is this a DM?" costs one
        # request per conversation for the life of the process. A channel cannot
        # change type (a DM never becomes public), so the answer never staleness-
        # expires; only the map's size is bounded.
        self._channel_types: OrderedDict[str, str] = OrderedDict()

        self.ready = asyncio.Event()
        self.last_error = ""
        self.on_status: StatusCallback | None = None
        # Tracks the last reported health so a transition is notified once
        # rather than on every reconnect attempt.
        self._last_status: bool | None = None
        # One WARNING per process for a refused reaction; see _reaction_request.
        self._reaction_refusal_warned = False
        # Whether Pumble is currently refusing the channel lookup; see
        # _report_rest_refusal.
        self._rest_refused = False

    # -- wiring ------------------------------------------------------------
    def set_interaction_handler(self, handler: InteractionHandler) -> None:
        """Install the button-press sink, for the same reason as the message sink."""
        self._interaction_handler = handler

    def set_message_handler(self, handler: MessageHandler) -> None:
        """Install the inbound sink.

        Set after construction to avoid a client<->transport construction cycle:
        the transport needs the client, and the client needs the transport's
        ``receive``.
        """
        self._handler = handler

    def _notify_state(self, healthy: bool, reason: str) -> None:
        if self._last_status == healthy:
            return
        self._last_status = healthy
        if self.on_status is not None:
            try:
                self.on_status(healthy, reason)
            except Exception:
                logger.debug("Pumble status callback failed", exc_info=True)

    def _report_rest_refusal(self, status: int) -> None:
        """Make a refused channel lookup visible: one WARNING and a red badge.

        Every inbound message asks Pumble what kind of conversation it came from.
        When that request is refused, the conversation reads as unknown and the
        gate treats it as a shared channel, so a DM is silently ignored as "not
        mentioned" while the WebSocket -- and so the badge -- still looks healthy.
        Reported once per run of refusals, so a misconfigured token does not log
        on every message.
        """
        reason = _REST_REFUSED_REASON.format(status=status)
        if not self._rest_refused:
            self._rest_refused = True
            logger.warning("pumble: %s; messages cannot be routed until it is fixed", reason)
        self.last_error = reason
        self._notify_state(False, reason)

    def _clear_rest_refusal(self) -> None:
        """A lookup succeeded again: drop the REST-refusal state and the red badge."""
        if self._rest_refused:
            self._rest_refused = False
            self.last_error = ""
            self._notify_state(True, "")

    # -- HTTP --------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        """Pumble's auth pair. Not ``Authorization: Bearer`` -- both are required."""
        return {
            "content-type": "application/json",
            "token": self._access_token,
            "x-app-token": self._app_key,
        }

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def get_websocket_url(self) -> str:
        """Run the handshake and return the issued ``wss://`` URL.

        Doubles as the credential proof: a rejected credential fails here, before
        the channel can report itself connected.
        """
        session = await self._ensure_session()
        url = f"{self._api_base}/apps/{self._app_id}/websocket-connection"
        async with session.get(
            url, headers=self._headers(), params={"appKey": self._app_key}
        ) as resp:
            if resp.status in (401, 403):
                raise PumbleAuthError("Pumble rejected the app credentials")
            if not 200 <= resp.status < 300:
                raise aiohttp.ClientError(f"websocket handshake failed: http={resp.status}")
            data = await resp.json()
        issued = str(data.get("url") or "") if isinstance(data, dict) else ""
        if not issued:
            raise aiohttp.ClientError("websocket handshake returned no url")
        return issued

    async def verify_credentials(self) -> None:
        """Prove the credentials work. Raises ``PumbleAuthError`` when they do not."""
        await self.get_websocket_url()

    def resolve_bot_user_id(self) -> str:
        """Learn the bot's OWN workspace user id from the access token, and only there.

        A Pumble bot token is a JWT whose payload carries a ``workspaceUser`` claim
        naming the bot, next to the ``workspace`` claim. That is the single source:
        no request, no configuration, and nothing to get wrong.

        ``GET /oauth2/me`` is not used: it describes the holder of a USER token,
        and called with a bot token it returns no user id.

        Why it matters that this succeeds: the id is the self-message loop guard
        (the socket delivers the bot's own messages, and Pumble's own SDK compares
        ``body.aId`` against its stored bot id) AND the only way a mention can be
        matched, so an unresolved id makes every ``activation=mention``
        conversation unreachable.

        Synchronous by design -- reading a claim needs no I/O.
        """
        return _jwt_claim(self._access_token, "workspaceUser")

    async def send_message(
        self,
        conversation_id: str,
        text: str,
        thread_root_id: str | None = None,
        blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        """Post ``text`` to a conversation, optionally as a thread reply.

        Returns Pumble's message id, or ``""`` when the response carries none --
        an empty id is how the shared send ladder detects a refused send, so it
        must never be faked.
        """
        session = await self._ensure_session()
        path = f"/v1/channels/{conversation_id}/messages"
        if thread_root_id:
            path = f"{path}/{thread_root_id}"
        async with session.post(
            f"{self._api_base}{path}", headers=self._headers(), json=_message_body(text, blocks)
        ) as resp:
            error = _message_status_error(resp.status, "send")
            if error is not None:
                raise error
            try:
                data = await resp.json()
            except (aiohttp.ContentTypeError, ValueError):
                return ""
        if isinstance(data, dict):
            return str(data.get("mId") or data.get("id") or "")
        return ""

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
        """Rewrite an already-posted message in place.

        Used by the queue-receipt surface, which rewrites one bubble rather than
        posting a new line per queued message, and by the option offer, which
        collapses itself to the chosen answer once a button is pressed.

        Sending no ``blocks`` CLEARS the ones the message had -- the edit is a
        replace, not a merge, so this is how an offer's buttons are retired. That
        is load-bearing for the option surface: leaving them would keep a decided
        offer clickable. Do not "helpfully" resend the existing blocks here.

        Raises on failure so the queue can log and continue -- a receipt that
        silently stopped updating is worse than one that reports it could not.
        Callers for whom a failed edit is cosmetic catch it themselves.
        """
        session = await self._ensure_session()
        path = f"/v1/channels/{conversation_id}/messages/{message_id}"
        async with session.put(
            f"{self._api_base}{path}", headers=self._headers(), json={"text": text}
        ) as resp:
            error = _message_status_error(resp.status, "edit")
            if error is not None:
                raise error

    async def add_reaction(self, message_id: str, code: str) -> None:
        """React to a message. *code* is colon-wrapped (``":eyes:"``).

        Pumble requires the ``:name:`` form, so the colons are part of the value
        rather than something to add here.

        Best-effort, ALL the way: a status reaction is decoration, and failing a
        turn because a decoration did not land would be the wrong trade. That
        includes a 401/403 -- a missing reactions scope answers 403 on every call,
        and raising ``PumbleAuthError`` there aborted every turn at its start while
        reporting it as rejected credentials. A genuinely revoked credential is
        still reported, by the send and the handshake, which are not decoration.
        """
        await self._reaction_request("POST", message_id, code)

    async def remove_reaction(self, message_id: str, code: str) -> None:
        """Remove a reaction previously added by this app. Best-effort, like adding."""
        await self._reaction_request("DELETE", message_id, code)

    async def _reaction_request(self, method: str, message_id: str, code: str) -> None:
        """One reaction write that never raises; see ``add_reaction`` for why."""
        if not message_id or not code:
            return
        try:
            session = await self._ensure_session()
            async with session.request(
                method,
                f"{self._api_base}/v1/messages/{message_id}/reactions",
                headers=self._headers(),
                # ``skinTone`` is REQUIRED in practice although the SDK types mark it
                # optional: a request without it is refused with a 400 asking for a
                # value of at least 1. 1 is the default tone, and is ignored for an
                # emoji that has no skin-tone variants.
                json={"code": code, "skinTone": _REACTION_SKIN_TONE},
            ) as resp:
                if not 200 <= resp.status < 300:
                    # WARNING once, then debug: a refused reaction costs the user the
                    # only visible sign their message was picked up, and the causes
                    # (a missing scope, a rejected body) repeat on every turn, so a
                    # debug-only line hid them entirely. Body text is not logged.
                    if not self._reaction_refusal_warned:
                        self._reaction_refusal_warned = True
                        logger.warning(
                            "pumble: reaction %s refused (http=%s); status reactions "
                            "will not appear. Check the reaction:write scope.",
                            method,
                            resp.status,
                        )
                    else:
                        logger.debug("pumble: reaction %s refused: http=%s", method, resp.status)
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
            logger.debug("pumble: reaction %s failed", method, exc_info=True)

    async def open_direct_conversation(self, user_id: str) -> str:
        """Return the DM conversation id for *user_id*, creating it if needed.

        Two steps because Pumble separates them: a GET that finds an existing
        direct channel, then a POST that creates one. The GET is tried first so a
        peer who already has a DM with the bot does not get a second channel.

        ``participantIds`` includes the BOT's own id when it is configured -- a
        direct channel is identified by its full participant set, so omitting one
        side asks about a different channel. When ``bot_user_id`` is unset the GET
        is still attempted with the peer alone and the POST fallback covers it.

        Returns ``""`` on failure rather than raising: the caller is a proactive
        send, and no conversation simply means the message cannot be delivered --
        which the send ladder already reports honestly.
        """
        if not user_id:
            return ""
        session = await self._ensure_session()
        participants = [p for p in (self.bot_user_id, user_id) if p]
        try:
            async with session.get(
                f"{self._api_base}/v1/channels/direct",
                headers=self._headers(),
                params={"participantIds": ",".join(participants)},
            ) as resp:
                if resp.status in (401, 403):
                    raise PumbleAuthError("Pumble rejected the app credentials")
                if 200 <= resp.status < 300:
                    found = _direct_channel_id(await resp.json())
                    if found:
                        return found
        except PumbleAuthError:
            raise
        except (aiohttp.ClientError, OSError, ValueError):
            logger.debug("pumble: direct-channel lookup failed", exc_info=True)

        try:
            async with session.post(
                f"{self._api_base}/v1/channels/direct",
                headers=self._headers(),
                json={"participantIds": [user_id]},
            ) as resp:
                if resp.status in (401, 403):
                    raise PumbleAuthError("Pumble rejected the app credentials")
                if not 200 <= resp.status < 300:
                    return ""
                return _direct_channel_id(await resp.json())
        except PumbleAuthError:
            raise
        except (aiohttp.ClientError, OSError, ValueError):
            logger.debug("pumble: direct-channel create failed", exc_info=True)
            return ""

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        """Whether *conversation_id* is a one-to-one conversation -- with ANYONE.

        Pumble's channel details carry a ``channelType`` of ``DIRECT``, ``SELF``,
        ``PUBLIC`` or ``PRIVATE``; the first two have no third party who could see
        a surface addressed to somebody else.

        This deliberately does NOT say the bot is a PARTY to that conversation, and
        it cannot: the response carries no participant list, so it cannot tell a
        DM the bot is in from one it is not. Pumble delivers a
        message event to an app on the strength of an AUTHORIZING USER being among
        the recipients, not the bot being in the channel, so an operator's private
        DM with a colleague arrives here as a perfectly genuine ``DIRECT``. A caller
        that treats "direct" as "mine" must check membership itself, against the
        inbound frame's member list.

        Answers from a bounded cache after the first call, because a channel's type
        is immutable. Best-effort: an unreadable type answers ``False``, so a caller
        choosing between a shared surface and a per-user one falls back to the
        per-user one. A caller making an ACTIVATION decision must not use this --
        it cannot distinguish "not a DM" from "a DM the bot is barred from" -- and
        should read ``channel_type`` directly.
        """
        return await self.channel_type(conversation_id) in DIRECT_CHANNEL_TYPES

    async def channel_type(self, conversation_id: str) -> str:
        """This conversation's Pumble ``channelType``, or a reason it is unknown.

        Three outcomes, and the caller MUST distinguish the last two:

        * ``DIRECT`` / ``SELF`` / ``PUBLIC`` / ``PRIVATE`` -- read from the API.
        * ``CHANNEL_TYPE_FORBIDDEN`` -- Pumble refused the read. That is an ACCESS
          DECISION, not a fault: a public channel, or one the bot is a member of,
          can be read, so a refusal means this is a non-public conversation the
          bot is not in -- somebody else's private conversation, delivered to the
          app only because an authorizing user is a recipient.
        * ``CHANNEL_TYPE_UNKNOWN`` -- the read did not complete (network, 5xx,
          unparseable body). Says nothing about the conversation.

        Collapsing the last two is what let a mention in a DM the bot was not part
        of be answered: the refusal read as "type unknown", the gate treated an
        unknown type as a shared channel, and a shared channel honours a mention.
        """
        if not conversation_id:
            return CHANNEL_TYPE_UNKNOWN
        cached = self._channel_types.get(conversation_id)
        if cached is None:
            cached = await self._fetch_channel_type(conversation_id)
            if cached in (CHANNEL_TYPE_UNKNOWN, CHANNEL_TYPE_FORBIDDEN):
                # Neither is cached. An incomplete read must not pin an answer for
                # the life of the process, and a refusal must not either: the bot
                # can be invited to a private channel later, and a cached refusal
                # would ignore it there until a restart.
                return cached
            self._channel_types[conversation_id] = cached
            while len(self._channel_types) > _CHANNEL_TYPE_CACHE_LIMIT:
                self._channel_types.popitem(last=False)
        return cached

    async def _fetch_channel_type(self, conversation_id: str) -> str:
        """Read one channel's ``channelType``, or why it could not be read.

        Returns ``CHANNEL_TYPE_FORBIDDEN`` when Pumble refuses the read and
        ``CHANNEL_TYPE_UNKNOWN`` when the read did not complete; see
        ``channel_type`` for why those must not be conflated.
        """
        session = await self._ensure_session()
        try:
            async with session.get(
                f"{self._api_base}/v1/channels/{conversation_id}", headers=self._headers()
            ) as resp:
                if resp.status == 401:
                    self._report_rest_refusal(resp.status)
                    raise PumbleAuthError("Pumble rejected the app credentials")
                if resp.status in (403, 404):
                    # NOT a credential failure: this status is per-CHANNEL. 403 is
                    # a non-public channel the bot is not a member of, and 404 a
                    # conversation it cannot see.
                    # Raising PumbleAuthError here would report a healthy app with
                    # valid credentials as having been rejected.
                    return CHANNEL_TYPE_FORBIDDEN
                if 400 <= resp.status < 500 and resp.status != 429:
                    # Any other client error is the request itself being refused,
                    # and will be refused again on the next message. A 429 or a 5xx
                    # is transient and stays quiet.
                    self._report_rest_refusal(resp.status)
                    return CHANNEL_TYPE_UNKNOWN
                if not 200 <= resp.status < 300:
                    return CHANNEL_TYPE_UNKNOWN
                data = await resp.json()
                self._clear_rest_refusal()
        except PumbleAuthError:
            raise
        except (aiohttp.ClientError, OSError, ValueError):
            logger.debug("pumble: channel details unavailable", exc_info=True)
            return CHANNEL_TYPE_UNKNOWN
        if not isinstance(data, dict):
            return CHANNEL_TYPE_UNKNOWN
        # Pumble nests the channel as ``{"channel": {...}}``; a flat body is
        # tolerated for the same reason ``_direct_channel_id`` tolerates it.
        channel = data.get("channel")
        if not isinstance(channel, dict):
            channel = data
        return str(channel.get("channelType") or CHANNEL_TYPE_UNKNOWN)

    async def send_ephemeral(
        self,
        conversation_id: str,
        text: str,
        user_id: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_root_id: str | None = None,
    ) -> str:
        """Post a message only *user_id* sees, and that Pumble does not persist.

        The URL is the same as an ordinary post (or thread reply); the
        ``ephemeral`` envelope is what makes it per-user. Returns the message id, or ``""`` when the
        response carries none -- the caller uses that id to delete it again, so an
        empty return simply means there is nothing to clean up.
        """
        if not conversation_id or not user_id:
            return ""
        session = await self._ensure_session()
        path = f"/v1/channels/{conversation_id}/messages"
        if thread_root_id:
            path = f"{path}/{thread_root_id}"
        body: dict[str, Any] = {"ephemeral": {"sendToUsers": [user_id]}, "text": text}
        if blocks:
            # ``text`` stays populated as the documented fallback: Pumble renders
            # blocks when it can parse them and falls back to text when it cannot,
            # so an unparseable block must never cost the message its content.
            body["blocks"] = blocks
        async with session.post(
            f"{self._api_base}{path}", headers=self._headers(), json=body
        ) as resp:
            error = _message_status_error(resp.status, "ephemeral send")
            if error is not None:
                raise error
            try:
                data = await resp.json()
            except (aiohttp.ContentTypeError, ValueError):
                return ""
        if isinstance(data, dict):
            return str(data.get("mId") or data.get("id") or "")
        return ""

    async def delete_ephemeral(
        self,
        conversation_id: str,
        message_id: str,
        user_id: str,
        thread_root_id: str | None = None,
    ) -> None:
        """Remove an ephemeral message from *user_id*'s view.

        ``deleteForUsers`` must be non-empty -- Pumble has no "delete for
        everyone" form for an ephemeral message, because it was only ever
        addressed to specific users. A thread reply also needs ``threadRootId``.
        """
        if not conversation_id or not message_id or not user_id:
            return
        session = await self._ensure_session()
        path = f"/v1/channels/{conversation_id}/messages/{message_id}/ephemeral"
        body: dict[str, Any] = {"deleteForUsers": [user_id]}
        if thread_root_id:
            body["threadRootId"] = thread_root_id
        async with session.delete(
            f"{self._api_base}{path}",
            headers=self._headers(),
            json=body,
        ) as resp:
            if not 200 <= resp.status < 300:
                raise aiohttp.ClientError(f"ephemeral delete failed: http={resp.status}")

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        """Begin serving inbound frames in the background."""
        if self._serve_task is not None:
            return
        self._closed = False
        self._serve_task = asyncio.create_task(self._run_loop())

    async def close(self) -> None:
        """Tear down quiescently.

        In-flight handler tasks are cancelled and AWAITED before the shared
        session closes: a task still mid-turn would otherwise reach for a closed
        session and log an unhandled error during shutdown.
        """
        self._closed = True
        self.ready.clear()
        if self._serve_task is not None:
            self._serve_task.cancel()
            await asyncio.gather(self._serve_task, return_exceptions=True)
            self._serve_task = None
        if self._handler_tasks:
            pending = list(self._handler_tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._handler_tasks.clear()
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _run_loop(self) -> None:
        """Reconnect loop with exponential backoff and a hot-loop guard."""
        attempt = 0
        while not self._closed:
            started = _monotonic()
            reason: str | None = None
            try:
                await self._connect_and_serve()
            except PumbleAuthError as exc:
                # Fatal and not worth retrying: spinning on a revoked credential
                # burns request budget and hides the cause behind churn.
                self.last_error = str(exc)[:120]
                self._notify_state(False, self.last_error)
                logger.error("Pumble WS: %s -- not retrying", exc)
                return
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                reason = type(exc).__name__
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Pumble WS unexpected error")
                reason = "unexpected error"

            self.ready.clear()
            if self._closed:
                break
            if reason is None:
                # Clean close: only reset the backoff when the connection
                # actually lived a while, else an accept-then-close edge
                # reconnects with no delay at all.
                if _monotonic() - started >= _MIN_HEALTHY_CONN_SECS:
                    attempt = 0
                    continue
                reason = "server closed connection immediately"

            attempt += 1
            delay = min(1.0 * (2 ** (attempt - 1)), _MAX_BACKOFF_SECS)
            self.last_error = reason[:120]
            self._notify_state(False, self.last_error)
            logger.warning("Pumble WS disconnected (%s), reconnect in %.1fs", reason, delay)
            await asyncio.sleep(delay)

    async def _connect_and_serve(self) -> None:
        """One connection: handshake, connect, keepalive, serve until it drops."""
        session = await self._ensure_session()
        ws_url = await self.get_websocket_url()

        # Learned once, and only when the operator did not configure it: the id is
        # stable for the installation, so re-fetching per reconnect would spend a
        # request on every backoff cycle. Placed after the handshake so a bad
        # credential is reported by the handshake -- its own job -- rather than by
        # this call.
        if not self.bot_user_id:
            self.bot_user_id = self.resolve_bot_user_id()
            if self.bot_user_id:
                # The id itself, not just the fact of success: a WRONG id fails
                # exactly like a missing one, and only the value distinguishes
                # them. Not a secret -- it is the sender id on every message the
                # bot posts.
                logger.info(
                    "Pumble: resolved own bot user id %s from the access token",
                    self.bot_user_id,
                )
            else:
                # Say so explicitly. The absence of the success line above was
                # itself a diagnosis problem: "nothing logged" is indistinguishable
                # from "never attempted", and an unknown id makes every
                # mention-gated conversation unreachable.
                logger.warning(
                    "Pumble: own bot user id could NOT be resolved; mentions cannot "
                    "be matched, so any conversation on activation=mention will "
                    "refuse every message. The id comes from the access token's "
                    "workspaceUser claim -- reissue the app access token."
                )

        # heartbeat= keeps PROTOCOL-level ping/pong flowing so a dead peer
        # surfaces as an error instead of hanging; Pumble's own string-frame
        # keepalive below is a separate requirement, not a duplicate.
        async with session.ws_connect(ws_url, heartbeat=20) as ws:
            self._ws = cast("aiohttp.ClientWebSocketResponse", ws)
            self.ready.set()
            self.last_error = ""
            self._notify_state(True, "")
            logger.info("Pumble WS connected")
            ping_task = asyncio.create_task(self._ping_loop(ws))
            last_warn = float("-inf")
            try:
                async for msg in ws:
                    if msg.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                        continue
                    raw = (
                        msg.data.decode("utf-8", "replace")
                        if isinstance(msg.data, (bytes, bytearray))
                        else msg.data
                    )
                    try:
                        inbound = parse_inbound_frame(raw)
                    except (ValueError, RecursionError):
                        # Content-free and rate-limited: never log the frame
                        # itself, which carries message text.
                        now = _monotonic()
                        size = len(raw.encode("utf-8", "replace"))
                        if now - last_warn >= _UNPARSEABLE_WARN_INTERVAL_SECS:
                            last_warn = now
                            logger.warning("Pumble WS: unparseable frame (%d bytes)", size)
                        else:
                            logger.debug("Pumble WS: unparseable frame (%d bytes)", size)
                        continue
                    if inbound is not None:
                        self._dispatch(inbound)
                        continue

                    # Not an event. A slash command is the one interactive frame
                    # this channel serves; ack it BEFORE dispatching, because the
                    # turn it starts can run for minutes and Pumble's wait is
                    # short -- acking after the work would time out every time.
                    slash = parse_slash_command_frame(raw)
                    if slash is not None:
                        command_inbound, correlation_id = slash
                        await self.ack(correlation_id)
                        self._dispatch(command_inbound)
                        continue

                    press = parse_interaction_frame(raw)
                    if press is not None:
                        interaction, correlation_id = press
                        await self.ack(correlation_id)
                        self._dispatch_interaction(interaction)
            finally:
                ping_task.cancel()
                await asyncio.gather(ping_task, return_exceptions=True)
                self._ws = None

    async def ack(self, correlation_id: str) -> None:
        """Answer an interactive frame so Pumble stops waiting on it.

        Best-effort and never raised at the caller: the ack is a courtesy to the
        far side, and a socket that died between receiving the frame and this
        write is already being reconnected by the serve loop. Failing the turn
        over a lost ack would turn a cosmetic timeout into a lost command.
        """
        if not correlation_id:
            return
        ws = self._ws
        if ws is None or ws.closed:
            return
        try:
            await ws.send_str(
                json.dumps(
                    {
                        "correlation_id": correlation_id,
                        "status": _ACK_STATUS_OK,
                        "message": "ok",
                    }
                )
            )
        except (aiohttp.ClientError, OSError, RuntimeError):
            logger.debug("pumble: ack could not be written; connection is going down")

    async def _ping_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Send Pumble's application-level ``ping`` text frame on an interval."""
        try:
            while not ws.closed:
                await asyncio.sleep(_PING_INTERVAL_SECS)
                if ws.closed:
                    return
                await ws.send_str(_PING_FRAME)
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, OSError, RuntimeError):
            # The serve loop owns reconnection; a failed ping only needs to stop
            # this task, not report or retry on its own.
            return

    def _dispatch_interaction(self, interaction: "PumbleInteraction") -> None:
        """Hand a button press to the sink as a background task.

        No dedup: a press carries no message id, and two presses on the same
        prompt are answered by the registry's nonce check, not here.
        """
        if self.bot_user_id and interaction.user_id == self.bot_user_id:
            return
        handler = self._interaction_handler
        if handler is None:
            return
        task = asyncio.create_task(self._run_interaction_handler(handler, interaction))
        self._handler_tasks.add(task)
        task.add_done_callback(self._handler_tasks.discard)

    async def _run_interaction_handler(
        self, handler: "InteractionHandler", interaction: "PumbleInteraction"
    ) -> None:
        try:
            await handler(interaction)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pumble interaction handler failed")

    def _dispatch(self, inbound: PumbleInbound) -> None:
        """Filter, dedupe, and hand a message to the sink as a background task.

        Background rather than awaited inline because a turn can run for minutes:
        awaiting it here would stall frame reading for the whole turn.
        """
        if self.bot_user_id and inbound.user_id == self.bot_user_id:
            return
        if inbound.message_id:
            if inbound.message_id in self._seen:
                return
            if len(self._seen_ids) == _DEDUP_WINDOW:
                self._seen.discard(self._seen_ids[0])
            self._seen_ids.append(inbound.message_id)
            self._seen.add(inbound.message_id)
        handler = self._handler
        if handler is None:
            return
        task = asyncio.create_task(self._run_handler(handler, inbound))
        self._handler_tasks.add(task)
        task.add_done_callback(self._handler_tasks.discard)

    async def _run_handler(self, handler: MessageHandler, inbound: PumbleInbound) -> None:
        try:
            await handler(inbound)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pumble inbound handler failed")
