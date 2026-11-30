"""Pumble's activation gate: which conversations get an ordinary message served.

The behaviour this pins was a real surprise in use: the bot answered EVERY message
in EVERY channel the app belonged to, because ``authorize()`` gates on the sender's
user id alone and nothing asked whether the bot had been addressed. Slack has had
per-channel activation for this since long before; these tests hold Pumble to the
same shape with its own defaults.

Two assumptions are load-bearing and neither is visible from the dispatcher:

* A Pumble mention is a BLOCK (``{"type": "user", "user_id": ...}``) nested in a
  rich-text tree, NOT an ``@name`` in the message text. Matching text would never
  fire, and would be spoofable if it did.
* The gate must fail toward QUIET. Every failure path here (unknown channel type,
  unknown bot id, unrecognised mode) has to end in silence rather than in a reply
  the operator never asked for.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew.config.sections import (
    ACTIVATION_ALWAYS,
    ACTIVATION_MENTION,
    ACTIVATION_OFF,
    _pumble_activation,
    _pumble_channel_activation,
)
from kiro_crew.pumble.client import (
    CHANNEL_TYPE_FORBIDDEN,
    _jwt_claim,
    parse_inbound_frame,
)
from kiro_crew.pumble.transport_dispatch import _blocks_mention_user

BOT = "bot-user-id"
PEER = "peer-user-id"
DM = "C-dm"
CHANNEL = "C-shared"


def _mention_block(user_id: str) -> dict[str, Any]:
    """A mention nested the way Pumble actually nests one."""
    return {
        "type": "rich_text",
        "elements": [
            {
                "type": "rich_text_section",
                "elements": [
                    {"type": "text", "text": "hey "},
                    {"type": "user", "user_id": user_id},
                    {"type": "text", "text": " look at this"},
                ],
            }
        ],
    }


class TestBotUserIdFromToken:
    """The bot's own id comes out of the access token, with no request and no config.

    A Pumble bot token is a JWT whose ``workspaceUser`` claim names the bot, next
    to ``workspace``. Reading it there beats ``GET /oauth2/me``, which describes a
    USER token holder and returns no user id for a bot token -- previously with no
    log either.
    """

    BOT = "b0b0b0b0b0b0b0b0b0b0b0b0"

    def _token(self, **claims: Any) -> str:
        """A JWT-shaped token: three base64url segments, unpadded like the real one."""

        def seg(obj: dict[str, Any]) -> str:
            raw = base64.urlsafe_b64encode(json.dumps(obj).encode()).decode()
            return raw.rstrip("=")

        header = seg({"alg": "RS256", "typ": "JWT"})
        payload = seg(claims)
        return f"{header}.{payload}.{'s' * 683}"

    def test_reads_the_workspace_user_claim(self) -> None:
        token = self._token(
            aud="pumble-external-app",
            workspace="e4e4e4e4e4e4e4e4e4e4e4e4",
            workspaceUser=self.BOT,
            type="external-app-access",
            **{"app-scopes": ["messages:read", "messages:write"]},
        )

        assert _jwt_claim(token, "workspaceUser") == self.BOT

    def test_reads_the_workspace_claim_too(self) -> None:
        """Both claims are present; the workspace one is available if ever needed."""
        token = self._token(workspace="W-1", workspaceUser=self.BOT)

        assert _jwt_claim(token, "workspace") == "W-1"

    def test_unpadded_base64url_decodes(self) -> None:
        """A real JWT omits ``=`` padding, which raw b64decode would reject."""
        for filler in range(1, 6):
            token = self._token(workspaceUser=self.BOT, pad="x" * filler)
            assert _jwt_claim(token, "workspaceUser") == self.BOT

    def test_a_missing_claim_yields_empty_not_junk(self) -> None:
        """A truthy WRONG id would silently stop matching the bot's own messages."""
        token = self._token(workspace="W-1")

        assert _jwt_claim(token, "workspaceUser") == ""

    def test_a_non_jwt_token_yields_empty(self) -> None:
        """An opaque token is not an error -- it just falls through to the endpoint."""
        for opaque in ("", "not-a-jwt", "only.two", "a.b.c.d", "...."):
            assert _jwt_claim(opaque, "workspaceUser") == ""

    def test_undecodable_or_non_object_payloads_yield_empty(self) -> None:
        """Never raise on a malformed credential: that would fail channel startup."""
        assert _jwt_claim("aaa.!!!!.bbb", "workspaceUser") == ""
        plain = base64.urlsafe_b64encode(b'"a string"').decode().rstrip("=")
        assert _jwt_claim(f"h.{plain}.s", "workspaceUser") == ""

    def test_resolve_reads_the_claim_and_makes_no_request(self) -> None:
        """The token is the ONLY source -- no endpoint, so resolve needs no I/O."""
        from kiro_crew.pumble.client import PumbleClient

        client = PumbleClient(
            app_id="app-1",
            app_key="key-1",
            access_token=self._token(workspace="W-1", workspaceUser=self.BOT),
        )

        assert client.resolve_bot_user_id() == self.BOT

    def test_an_opaque_token_resolves_to_empty(self) -> None:
        """No fallback exists: a token without the claim yields no id, loudly."""
        from kiro_crew.pumble.client import PumbleClient

        client = PumbleClient(app_id="app-1", app_key="key-1", access_token="opaque-token")

        assert client.resolve_bot_user_id() == ""


class TestRealCapturedFrame:
    """A REAL ``NEW_MESSAGE`` frame captured from a live Pumble workspace.

    Every id is rewritten to a synthetic value of the same 24-hex shape, mapped
    consistently, so the frame's structure is exact while it names no real
    workspace, user or message. This exists because earlier hand-written fixtures
    did not match the wire, and twice led to a confident wrong conclusion: first
    that the block tree was the only signal, then that the ``md`` list was
    authoritative. The real frame settles both -- it carries a genuine direct
    mention in ``bl`` while ``md`` is EMPTY.
    """

    RAW = json.dumps(
        {
            # The captured text was the PAYLOAD object (as a log line prints it);
            # the socket frame wraps it as {"payload": ..., "correlation_id": ...},
            # which is the envelope the working plain-message path already proves.
            "payload": {
                "body": json.dumps(
                    {
                        "aId": "a1a1a1a1a1a1a1a1a1a1a1a1",
                        "at": "WORKSPACE_USER",
                        "att": [],
                        "bl": [
                            {
                                "type": "rich_text",
                                "elements": [
                                    {
                                        "type": "rich_text_section",
                                        "elements": [
                                            {"type": "text", "text": "heey "},
                                            {
                                                "type": "user",
                                                "user_id": "b0b0b0b0b0b0b0b0b0b0b0b0",
                                            },
                                        ],
                                    }
                                ],
                            }
                        ],
                        "cId": "f5f5f5f5f5f5f5f5f5f5f5f5",
                        "mId": "0606060606060606060606aa",
                        "mc": [],
                        "md": [],
                        "mh": [],
                        "mq": [],
                        "mu": [],
                        "mpu": ["c2c2c2c2c2c2c2c2c2c2c2c2"],
                        "pu": ["c2c2c2c2c2c2c2c2c2c2c2c2"],
                        "trId": "",
                        "ts": "2026-09-11T13:07:48Z",
                        "tsm": 1789132068000,
                        "tx": "heey <<@b0b0b0b0b0b0b0b0b0b0b0b0>>",
                        "ty": "NEW_MESSAGE",
                        # The conversation's MEMBER list. Note the mentioned bot id
                        # is absent: a mention in a shared channel does not require
                        # the bot to be a member, and the app received this frame
                        # because an AUTHORIZING USER is a recipient.
                        "u": [
                            "d3d3d3d3d3d3d3d3d3d3d3d3",
                            "c2c2c2c2c2c2c2c2c2c2c2c2",
                            "a1a1a1a1a1a1a1a1a1a1a1a1",
                        ],
                        "wId": "e4e4e4e4e4e4e4e4e4e4e4e4",
                    }
                ),
                "eventType": "NEW_MESSAGE",
                "workspaceId": "e4e4e4e4e4e4e4e4e4e4e4e4",
                "workspaceUserIds": ["a1a1a1a1a1a1a1a1a1a1a1a1"],
                "messageType": "PUMBLE_EVENT",
            }
        }
    )

    MENTIONED = "b0b0b0b0b0b0b0b0b0b0b0b0"

    def test_the_frame_parses_and_the_mention_is_in_the_blocks(self) -> None:
        """The mention lives in ``bl`` -- the only place it appears on the wire."""
        parsed = parse_inbound_frame(self.RAW)

        assert parsed is not None
        assert _blocks_mention_user(parsed.blocks, self.MENTIONED) is True

    def test_the_wire_md_list_is_empty_on_this_real_mention(self) -> None:
        """Why ``md`` is not read: it was EMPTY on a genuine direct mention.

        Reading it looked authoritative while never matching, which is how mention
        detection stayed broken across two fixes.
        This pins the frame that disproves it, so nobody promotes ``md`` again.
        """
        body = json.loads(json.loads(self.RAW)["payload"]["body"])

        assert body["md"] == []
        assert body["mc"] == [] and body["mh"] == []

    def test_the_member_list_is_parsed_and_excludes_the_mentioned_bot(self) -> None:
        """``u`` is the channel's member list, and the bot is NOT in this one.

        Two things at once. It pins that ``u`` is actually read off the wire -- the
        field being silently empty is precisely how the mention bug survived a green
        suite. And it records that a shared channel serves a mention WITHOUT the bot
        being a member, so membership must not be required there.
        """
        parsed = parse_inbound_frame(self.RAW)

        assert parsed is not None
        assert parsed.recipient_ids == (
            "d3d3d3d3d3d3d3d3d3d3d3d3",
            "c2c2c2c2c2c2c2c2c2c2c2c2",
            "a1a1a1a1a1a1a1a1a1a1a1a1",
        )
        assert self.MENTIONED not in parsed.recipient_ids

    @pytest.mark.asyncio
    async def test_this_frame_would_be_refused_as_a_direct_conversation(self) -> None:
        """The same bytes, had the conversation been a DM: refused.

        The bot is absent from ``u``, so a DIRECT conversation carrying this frame
        is one the bot is not party to -- somebody else's private conversation,
        delivered only because an authorizing user is a recipient.
        """
        from kiro_crew.pumble.transport import PumbleInboundMessage

        parsed = parse_inbound_frame(self.RAW)
        assert parsed is not None
        dispatcher = _dispatcher(_FakeClient(direct=True, bot_user_id=self.MENTIONED))

        msg = PumbleInboundMessage(
            channel_type="pumble",
            user_id=parsed.user_id,
            conversation_id=parsed.conversation_id,
            text=parsed.text,
            thread_id=None,
            message_id=parsed.message_id,
            blocks=list(parsed.blocks),
            member_ids=parsed.recipient_ids,
        )

        assert await dispatcher._activation_permits(msg) is False

    @pytest.mark.asyncio
    async def test_the_gate_serves_this_frame_in_a_shared_channel(self) -> None:
        """End to end on the real bytes: parse -> normalize -> gate says yes."""
        from kiro_crew.pumble.transport import PumbleInboundMessage

        parsed = parse_inbound_frame(self.RAW)
        assert parsed is not None
        dispatcher = _dispatcher(_FakeClient(direct=False, bot_user_id=self.MENTIONED))

        msg = PumbleInboundMessage(
            channel_type="pumble",
            user_id=parsed.user_id,
            conversation_id=parsed.conversation_id,
            text=parsed.text,
            thread_id=None,
            message_id=parsed.message_id,
            blocks=list(parsed.blocks),
        )

        assert await dispatcher._activation_permits(msg) is True

    @pytest.mark.asyncio
    async def test_an_unknown_bot_id_is_refused_with_its_own_audit_reason(self) -> None:
        """The live failure mode: no bot id means NOTHING can ever match.

        This must not be reported as "nobody addressed the bot" -- it is a
        configuration fault that makes a mention-gated channel unreachable.
        """
        from kiro_crew.pumble.transport import PumbleInboundMessage

        parsed = parse_inbound_frame(self.RAW)
        assert parsed is not None
        dispatcher = _dispatcher(_FakeClient(direct=False, bot_user_id=""))

        msg = PumbleInboundMessage(
            channel_type="pumble",
            user_id=parsed.user_id,
            conversation_id=parsed.conversation_id,
            text=parsed.text,
            thread_id=None,
            message_id=parsed.message_id,
            blocks=list(parsed.blocks),
        )

        assert await dispatcher._activation_permits(msg) is False
        assert dispatcher._warned_missing_bot_id is True, "must warn, not fail silently"


class TestInboundMentionParsing:
    """The wire keys the activation gate depends on.

    Pinned at the PARSER because that is where the live bug lived: the gate logic
    was correct, but the field it read arrived empty for every message, so a
    channel @mention silently never matched.
    """

    def _event(self, **body_extra: Any) -> str:
        body: dict[str, Any] = {
            "cId": "C-conv",
            "aId": "U-peer",
            "mId": "68bd0f1e2a3b4c5d6e7f8091",
            "tx": "hey",
            "wId": "W-1",
            "tsm": 1,
        }
        body.update(body_extra)
        return json.dumps(
            {
                "payload": {
                    "messageType": "PUMBLE_EVENT",
                    "eventType": "NEW_MESSAGE",
                    "body": json.dumps(body),
                }
            }
        )

    def test_blocks_are_forwarded_from_the_frame(self) -> None:
        """The plumbing the gate depends on: ``bl`` reaches ``blocks``."""
        parsed = parse_inbound_frame(self._event(bl=[_mention_block("U-bot")]))

        assert parsed is not None
        assert _blocks_mention_user(parsed.blocks, "U-bot") is True

    def test_a_null_block_list_yields_an_empty_list(self) -> None:
        """``bl`` is NULL when a message has no blocks; that must not crash."""
        parsed = parse_inbound_frame(self._event(bl=None))

        assert parsed is not None
        assert parsed.blocks == []

    def test_a_malformed_block_list_yields_no_blocks(self) -> None:
        for junk in ("U-bot", 7, {"U-bot": True}, None):
            parsed = parse_inbound_frame(self._event(bl=junk))
            assert parsed is not None
            assert parsed.blocks == []

    def test_the_member_list_is_forwarded_from_the_frame(self) -> None:
        """The plumbing the membership check depends on: ``u`` reaches it."""
        parsed = parse_inbound_frame(self._event(u=["U-peer", "U-bot"]))

        assert parsed is not None
        assert parsed.recipient_ids == ("U-peer", "U-bot")

    def test_a_missing_or_malformed_member_list_yields_an_empty_tuple(self) -> None:
        for junk in (None, "U-bot", 7, {"U-bot": True}):
            parsed = parse_inbound_frame(self._event(u=junk))
            assert parsed is not None
            assert parsed.recipient_ids == ()

    @pytest.mark.asyncio
    async def test_the_transport_carries_the_member_list_to_the_dispatcher(self) -> None:
        """End to end through the REAL transport, not a hand-built message.

        The previous round's tests constructed the inbound object directly, which
        proved the gate while never exercising the code that fills it -- so a dead
        feature coexisted with a green suite. This drives ``receive`` instead.
        """
        from kiro_crew.pumble.transport import PumbleTransport

        parsed = parse_inbound_frame(self._event(u=["U-peer", "U-bot"]))
        assert parsed is not None

        seen: list[Any] = []
        transport = PumbleTransport.__new__(PumbleTransport)
        transport._allowed = {"U-peer"}  # type: ignore[attr-defined]
        transport._dm_conversations = {}  # type: ignore[attr-defined]

        async def _capture(msg: Any) -> None:
            seen.append(msg)

        transport._dispatch = _capture  # type: ignore[attr-defined]
        await transport.receive(parsed)

        assert len(seen) == 1, "an authorized message must reach the dispatcher"
        assert seen[0].member_ids == ("U-peer", "U-bot")


class TestMentionDetection:
    """Walking the block tree for a mention of one user."""

    def test_finds_a_mention_nested_in_a_rich_text_tree(self) -> None:
        assert _blocks_mention_user([_mention_block(BOT)], BOT) is True

    def test_a_mention_of_someone_else_is_not_a_match(self) -> None:
        assert _blocks_mention_user([_mention_block(PEER)], BOT) is False

    def test_plain_text_naming_the_bot_is_not_a_mention(self) -> None:
        """The name never appears in text, and trusting it would be spoofable."""
        blocks = [
            {
                "type": "rich_text",
                "elements": [
                    {
                        "type": "rich_text_section",
                        "elements": [{"type": "text", "text": f"hey {BOT} and @kiro"}],
                    }
                ],
            }
        ]
        assert _blocks_mention_user(blocks, BOT) is False

    def test_a_channel_or_here_mention_is_not_addressing_the_bot(self) -> None:
        """Broadcast traffic must not wake the agent -- the whole point of the gate."""
        blocks = [
            {
                "type": "rich_text",
                "elements": [
                    {
                        "type": "rich_text_section",
                        "elements": [{"type": "channel"}, {"type": "here"}],
                    }
                ],
            }
        ]
        assert _blocks_mention_user(blocks, BOT) is False

    def test_tolerates_junk_without_raising(self) -> None:
        """Inbound blocks are attacker-influenced; a malformed tree must not throw."""
        for junk in (None, "", 0, [], {}, [None, 1, "x"], {"elements": None}):
            assert _blocks_mention_user(junk, BOT) is False


class TestActivationCoercion:
    """Config coercion. Every unclear input has to land on the quiet answer."""

    def test_a_dm_mode_defaults_to_always(self) -> None:
        """A DM is unambiguously addressed to the bot."""
        assert _pumble_activation(None) == ACTIVATION_ALWAYS
        assert _pumble_activation("") == ACTIVATION_ALWAYS

    def test_supported_modes_survive(self) -> None:
        assert _pumble_activation("always") == ACTIVATION_ALWAYS
        assert _pumble_activation("mention") == ACTIVATION_MENTION
        assert _pumble_activation("off") == ACTIVATION_OFF

    def test_a_slack_only_mode_coerces_quiet_not_permissive(self) -> None:
        """``observe``/``review`` need machinery this channel lacks.

        Coercing them to the DM default would silently grant ``always``; coercing
        to ``mention`` means a config naming an unsupported mode goes quiet.
        """
        assert _pumble_activation("observe") == ACTIVATION_MENTION
        assert _pumble_activation("review") == ACTIVATION_MENTION
        assert _pumble_activation("nonsense") == ACTIVATION_MENTION

    def test_the_map_drops_unusable_keys_but_keeps_coerced_modes(self) -> None:
        raw = {"C-1": "always", "  ": "always", 7: "always", "C-2": "observe"}
        out = _pumble_channel_activation(raw)

        assert out == {"C-1": ACTIVATION_ALWAYS, "C-2": ACTIVATION_MENTION}

    def test_a_non_mapping_yields_no_overrides(self) -> None:
        for junk in (None, [], "always", 3):
            assert _pumble_channel_activation(junk) == {}


class _FakeClient:
    def __init__(
        self,
        *,
        direct: bool = False,
        bot_user_id: str = BOT,
        explode: bool = False,
        channel_type: str | None = None,
    ) -> None:
        # ``channel_type`` is the real interface; ``direct`` is kept as a shorthand
        # for the many tests that only care whether it is a DM the bot is in.
        self._channel_type = (
            channel_type if channel_type is not None else ("DIRECT" if direct else "PUBLIC")
        )
        self._explode = explode
        self.bot_user_id = bot_user_id

    async def channel_type(self, conversation_id: str) -> str:
        if self._explode:
            raise RuntimeError("channel details unavailable")
        return self._channel_type

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        return await self.channel_type(conversation_id) in ("DIRECT", "SELF")


def _dispatcher(
    client: Any, *, dm_activation: str = ACTIVATION_ALWAYS, overrides: dict[str, str] | None = None
) -> Any:
    from kiro_crew.pumble.transport_dispatch import PumbleDispatcher

    cfg = SimpleNamespace(
        pumble=SimpleNamespace(
            dm_activation=dm_activation,
            channel_activation=overrides or {},
        )
    )
    dispatcher = PumbleDispatcher(
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        ctx_builder=SimpleNamespace(),  # type: ignore[arg-type]
        cfg=cfg,  # type: ignore[arg-type]
    )
    dispatcher.client = client
    # The gate reads the LIVE config at point of use; pin it to this test's copy.
    dispatcher._live_cfg = lambda: cfg  # type: ignore[method-assign]
    return dispatcher


def _msg(
    conversation_id: str,
    blocks: list[Any] | None = None,
    member_ids: tuple[str, ...] = (),
) -> Any:
    from kiro_crew.pumble.transport import PumbleInboundMessage

    return PumbleInboundMessage(
        channel_type="pumble",
        user_id=PEER,
        conversation_id=conversation_id,
        text="hello",
        thread_id=None,
        message_id="m-1",
        blocks=blocks or [],
        member_ids=member_ids,
    )


class TestForbiddenConversation:
    """A conversation Pumble refuses to describe is refused here.

    This is the bug that survived the first membership fix. A public channel, or one
    the bot is a member of, can be read, so a DM the bot is not in answers 403 -- and the old code turned that into "channel type unknown", then treated an
    unknown type as a shared channel, where a mention is honoured. Mentioning the bot
    inside somebody else's DM therefore started a turn.
    """

    @pytest.mark.asyncio
    async def test_a_forbidden_conversation_is_refused(self) -> None:
        dispatcher = _dispatcher(_FakeClient(channel_type=CHANNEL_TYPE_FORBIDDEN))

        assert await dispatcher._activation_permits(_msg(DM)) is False

    @pytest.mark.asyncio
    async def test_a_mention_does_not_rescue_a_forbidden_conversation(self) -> None:
        """The exact reported failure: mentioning the bot in a DM it is not in."""
        dispatcher = _dispatcher(_FakeClient(channel_type=CHANNEL_TYPE_FORBIDDEN))

        msg = _msg(DM, blocks=[_mention_block(BOT)])

        assert await dispatcher._activation_permits(msg) is False

    @pytest.mark.asyncio
    async def test_an_always_override_cannot_rescue_it_either(self) -> None:
        dispatcher = _dispatcher(
            _FakeClient(channel_type=CHANNEL_TYPE_FORBIDDEN),
            overrides={DM: ACTIVATION_ALWAYS},
        )

        assert await dispatcher._activation_permits(_msg(DM)) is False

    @pytest.mark.asyncio
    async def test_an_incomplete_read_still_honours_a_mention(self) -> None:
        """UNKNOWN is not FORBIDDEN, and must not be treated as one.

        A refusal is a statement about the conversation; a network error or 5xx is
        the absence of one. Refusing on the latter would let a single API blip
        silence a channel the bot is legitimately in, so it keeps the shared-channel
        rules -- a mention is still required.
        """
        dispatcher = _dispatcher(_FakeClient(explode=True))

        assert await dispatcher._activation_permits(_msg(CHANNEL)) is False
        served = _msg(CHANNEL, blocks=[_mention_block(BOT)])
        assert await dispatcher._activation_permits(served) is True


class TestDirectConversationMembership:
    """A DM is only the bot's to answer if the bot is IN it.

    Pumble delivers a message event to an app because an AUTHORIZING USER is among
    the recipients, not because the bot is in the channel (the fan-out query joins
    on the authorization's workspace user with no membership predicate). So an
    operator's private DM with a colleague, and their own notes-to-self, arrive as
    perfectly genuine ``DIRECT`` conversations -- and ``dm_activation`` defaults to
    ``always``, which would have dispatched a full turn on them.
    """

    @pytest.mark.asyncio
    async def test_a_dm_the_bot_is_in_is_served(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=True))

        msg = _msg(DM, member_ids=(PEER, BOT))

        assert await dispatcher._activation_permits(msg) is True

    @pytest.mark.asyncio
    async def test_someone_elses_dm_is_refused(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=True))

        msg = _msg(DM, member_ids=(PEER, "third-party-user"))

        assert await dispatcher._activation_permits(msg) is False

    @pytest.mark.asyncio
    async def test_a_mention_does_not_rescue_someone_elses_dm(self) -> None:
        """Membership is checked BEFORE the mode, so a mention cannot bypass it.

        Typing the bot's name into a DM it is not part of must not summon it: it
        could not post there anyway, and the message is private to the two people
        who are in it.
        """
        dispatcher = _dispatcher(_FakeClient(direct=True))

        msg = _msg(DM, blocks=[_mention_block(BOT)], member_ids=(PEER, "third-party"))

        assert await dispatcher._activation_permits(msg) is False

    @pytest.mark.asyncio
    async def test_an_always_override_cannot_opt_into_someone_elses_dm(self) -> None:
        """The override sets the MODE, never the membership requirement."""
        dispatcher = _dispatcher(_FakeClient(direct=True), overrides={DM: ACTIVATION_ALWAYS})

        msg = _msg(DM, member_ids=(PEER, "third-party"))

        assert await dispatcher._activation_permits(msg) is False

    @pytest.mark.asyncio
    async def test_membership_is_not_required_in_a_shared_channel(self) -> None:
        """A mention is the whole rule there, and it works without membership.

        Pumble delivers a mention from a public channel whose member list does NOT
        contain the bot, and answering that is the behaviour the operator relies on. Requiring membership here would break it.
        """
        dispatcher = _dispatcher(_FakeClient(direct=False))

        msg = _msg(CHANNEL, blocks=[_mention_block(BOT)], member_ids=(PEER, "other"))

        assert await dispatcher._activation_permits(msg) is True

    @pytest.mark.asyncio
    async def test_an_absent_member_list_does_not_silence_a_dm(self) -> None:
        """Fails toward current behaviour, not toward silence.

        A frame with no ``u`` is a shape this channel has not observed; refusing on
        it would silence the bot's own DMs, which is the path used most.
        """
        dispatcher = _dispatcher(_FakeClient(direct=True))

        assert await dispatcher._activation_permits(_msg(DM, member_ids=())) is True

    @pytest.mark.asyncio
    async def test_an_unresolved_bot_id_does_not_silence_a_dm(self) -> None:
        """Already diagnosed loudly elsewhere; it must not also break DMs."""
        dispatcher = _dispatcher(_FakeClient(direct=True, bot_user_id=""))

        msg = _msg(DM, member_ids=(PEER, "third-party"))

        assert await dispatcher._activation_permits(msg) is True


class TestActivationGate:
    """The decision itself, per conversation."""

    @pytest.mark.asyncio
    async def test_a_dm_is_served_without_a_mention(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=True))

        assert await dispatcher._activation_permits(_msg(DM)) is True

    @pytest.mark.asyncio
    async def test_a_shared_channel_needs_a_mention(self) -> None:
        """The reported bug: this used to be served."""
        dispatcher = _dispatcher(_FakeClient(direct=False))

        assert await dispatcher._activation_permits(_msg(CHANNEL)) is False

    @pytest.mark.asyncio
    async def test_a_shared_channel_serves_a_mention_of_the_bot(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=False))

        permitted = await dispatcher._activation_permits(_msg(CHANNEL, [_mention_block(BOT)]))

        assert permitted is True

    @pytest.mark.asyncio
    async def test_a_message_with_no_blocks_is_not_a_mention(self) -> None:
        """No blocks means no mention: there is nowhere else a mention can live.

        An earlier attempt read the wire's ``md`` list here on the theory that it
        covered blockless messages. A real frame disproved it -- ``md`` was empty on
        a real mention -- so the block tree is the only signal.
        """
        dispatcher = _dispatcher(_FakeClient(direct=False))

        permitted = await dispatcher._activation_permits(_msg(CHANNEL, []))

        assert permitted is False

    @pytest.mark.asyncio
    async def test_a_block_mention_of_someone_else_is_not_a_match(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=False))

        permitted = await dispatcher._activation_permits(_msg(CHANNEL, [_mention_block(PEER)]))

        assert permitted is False

    @pytest.mark.asyncio
    async def test_an_override_opts_one_channel_into_always(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=False), overrides={CHANNEL: ACTIVATION_ALWAYS})

        assert await dispatcher._activation_permits(_msg(CHANNEL)) is True

    @pytest.mark.asyncio
    async def test_off_silences_even_a_mention(self) -> None:
        """``off`` means off -- otherwise it would just be ``mention``."""
        dispatcher = _dispatcher(_FakeClient(direct=False), overrides={CHANNEL: ACTIVATION_OFF})

        permitted = await dispatcher._activation_permits(_msg(CHANNEL, [_mention_block(BOT)]))

        assert permitted is False

    @pytest.mark.asyncio
    async def test_an_override_can_silence_a_dm_too(self) -> None:
        """The override is keyed by conversation id, so it outranks dm_activation."""
        dispatcher = _dispatcher(_FakeClient(direct=True), overrides={DM: ACTIVATION_OFF})

        assert await dispatcher._activation_permits(_msg(DM)) is False

    @pytest.mark.asyncio
    async def test_dm_activation_mention_makes_even_a_dm_require_addressing(self) -> None:
        dispatcher = _dispatcher(_FakeClient(direct=True), dm_activation=ACTIVATION_MENTION)

        assert await dispatcher._activation_permits(_msg(DM)) is False
        assert await dispatcher._activation_permits(_msg(DM, [_mention_block(BOT)])) is True

    @pytest.mark.asyncio
    async def test_an_unreadable_channel_type_falls_quiet(self) -> None:
        """Fail toward silence: an API hiccup must not grant a reply in a room."""
        dispatcher = _dispatcher(_FakeClient(direct=True, explode=True))

        assert await dispatcher._activation_permits(_msg(CHANNEL)) is False

    @pytest.mark.asyncio
    async def test_an_unknown_bot_id_cannot_turn_mention_into_always(self) -> None:
        """Without the bot's own id every mention would match."""
        dispatcher = _dispatcher(_FakeClient(direct=False, bot_user_id=""))

        permitted = await dispatcher._activation_permits(_msg(CHANNEL, [_mention_block(BOT)]))

        assert permitted is False
