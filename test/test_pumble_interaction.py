"""Pumble ``BLOCK_INTERACTION`` parsing.

The frame these tests describe is the one Pumble's own web client sends, which is
NOT the shape the SDK's ``payload: string`` type suggests on its own: the client
builds ``payloadBody = values ? {values} : {value}`` and posts
``payload: JSON.stringify(payloadBody)``. Reading that envelope as the button's
value made every approval press resolve nothing and report the prompt expired,
so the unwrapping is pinned here rather than left to the type.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from kiro_crew.pumble.client import PumbleInteraction, parse_interaction_frame


def _frame(payload_value: object, *, on_action: str = "kirocrew_tool_approve") -> str:
    """A BLOCK_INTERACTION envelope carrying *payload_value* verbatim."""
    return json.dumps(
        {
            "payload": {
                "messageType": "BLOCK_INTERACTION",
                "sourceType": "EPHEMERAL_MESSAGE",
                "sourceId": "68bd0f1e2a3b4c5d6e7f8091",
                "actionType": "BUTTON",
                "onAction": on_action,
                "channelId": "C-conv",
                "userId": "U-owner",
                "workspaceId": "W-1",
                "payload": payload_value,
            },
            "correlation_id": "corr-1",
        }
    )


class TestInteractionValue:
    """What the dispatcher receives as ``value``."""

    def test_unwraps_the_json_value_envelope_the_web_client_sends(self) -> None:
        """The real client shape: payload is a JSON string wrapping ``value``.

        This is the regression. ``"7:abc"`` arrived as ``'{"value":"7:abc"}'``, so
        the ``rid:nonce`` split produced ``rid='{"value"'`` -- matching no pending
        prompt, which the user saw as "that prompt already expired" on every press.
        """
        parsed = parse_interaction_frame(_frame(json.dumps({"value": "7:abc"})))
        assert parsed is not None
        interaction, correlation_id = parsed
        assert interaction.value == "7:abc"
        assert correlation_id == "corr-1"
        # The rid/nonce split the dispatcher performs must now round-trip.
        rid, _, nonce = interaction.value.partition(":")
        assert (rid, nonce) == ("7", "abc")

    def test_accepts_a_bare_value_too(self) -> None:
        """A non-JSON payload is used as-is rather than read as an empty value."""
        parsed = parse_interaction_frame(_frame("7:abc"))
        assert parsed is not None
        assert parsed[0].value == "7:abc"

    def test_unwraps_the_multi_value_envelope(self) -> None:
        """``values`` is the multi-value elements' spelling of the same field."""
        parsed = parse_interaction_frame(_frame(json.dumps({"values": ["first", "second"]})))
        assert parsed is not None
        assert parsed[0].value == "first"

    def test_a_json_payload_that_is_not_an_envelope_falls_back_to_the_raw_string(self) -> None:
        """Valid JSON that is not the envelope keeps its original text.

        A bare number is valid JSON, so decoding alone cannot decide this: an
        option button whose value is "12" must not come through as an int or "".
        """
        parsed = parse_interaction_frame(_frame("12"))
        assert parsed is not None
        assert parsed[0].value == "12"


class TestInteractionAdmission:
    """Which frames are admitted at all."""

    def test_a_view_press_is_refused(self) -> None:
        """This channel opens no modal or home view, so a VIEW press is not ours."""
        raw = json.loads(_frame(json.dumps({"value": "x"})))
        raw["payload"]["sourceType"] = "VIEW"
        assert parse_interaction_frame(json.dumps(raw)) is None

    def test_a_frame_without_a_channel_is_refused(self) -> None:
        """``channelId`` is optional on the wire; a press without one is unroutable."""
        raw = json.loads(_frame(json.dumps({"value": "x"})))
        raw["payload"]["channelId"] = ""
        assert parse_interaction_frame(json.dumps(raw)) is None

    def test_a_new_message_event_is_not_an_interaction(self) -> None:
        """The serve loop tries this parser after the event parsers, so it must
        decline an ordinary message instead of half-decoding one."""
        raw = json.dumps({"payload": {"messageType": "PUMBLE_EVENT", "body": "{}"}})
        assert parse_interaction_frame(raw) is None


class TestInteractionSource:
    """Which message the press came from, which is what makes an edit possible."""

    def test_the_source_message_and_type_are_carried_through(self) -> None:
        """``sourceId`` is the message the button lives on.

        Without it a pressed option offer could not rewrite itself, and the
        dispatcher would need a render-time map that can go stale.
        """
        parsed = parse_interaction_frame(_frame(json.dumps({"value": "First"})))
        assert parsed is not None
        interaction = parsed[0]
        assert interaction.message_id == "68bd0f1e2a3b4c5d6e7f8091"
        assert interaction.source_type == "EPHEMERAL_MESSAGE"

    def test_a_message_source_is_distinguished_from_an_ephemeral_one(self) -> None:
        """Editing an ephemeral message needs its envelope resent, so the two
        surfaces must not be told apart by guesswork."""
        raw = json.loads(_frame(json.dumps({"value": "First"})))
        raw["payload"]["sourceType"] = "MESSAGE"
        parsed = parse_interaction_frame(json.dumps(raw))
        assert parsed is not None
        assert parsed[0].source_type == "MESSAGE"


class TestPressedOfferCollapse:
    """A pressed option offer rewrites itself to the option that was chosen.

    Driven through the dispatcher's collapse step directly rather than through
    ``receive_interaction``, because the press otherwise starts a whole turn and
    what is under test is only the rewrite that must happen BEFORE it.
    """

    def _dispatcher(self, client: Any) -> Any:
        from kiro_crew.pumble.transport_dispatch import PumbleDispatcher

        dispatcher = PumbleDispatcher(
            sessions=SimpleNamespace(),  # type: ignore[arg-type]
            ctx_builder=SimpleNamespace(),  # type: ignore[arg-type]
            cfg=SimpleNamespace(),  # type: ignore[arg-type]
        )
        dispatcher.client = client
        return dispatcher

    @pytest.mark.asyncio
    async def test_a_press_on_a_persisted_offer_collapses_it(self) -> None:
        client = FakeEditClient()
        dispatcher = self._dispatcher(client)
        dispatcher._offers.record("C-conv:", "m-offer", "stale")

        await dispatcher._collapse_option_offer(
            PumbleInteraction(
                conversation_id="C-conv",
                user_id="U-owner",
                on_action="kirocrew_option",
                value="Get Belgrade weather",
                message_id="m-offer",
                source_type="MESSAGE",
            )
        )

        assert len(client.edits) == 1
        message_id, text = client.edits[0]
        assert message_id == "m-offer"
        assert "Get Belgrade weather" in text
        # Decided, so the next offer must not spend a request retiring it again.
        assert dispatcher._offers.take("C-conv:") is None

    @pytest.mark.asyncio
    async def test_a_press_on_an_ephemeral_offer_is_not_edited(self) -> None:
        """A per-user message needs its ``ephemeral`` envelope resent to be
        rewritten, and nobody else saw it, so a plain edit is neither possible
        nor needed."""
        client = FakeEditClient()
        dispatcher = self._dispatcher(client)

        await dispatcher._collapse_option_offer(
            PumbleInteraction(
                conversation_id="C-conv",
                user_id="U-owner",
                on_action="kirocrew_option",
                value="First",
                message_id="e-offer",
                source_type="EPHEMERAL_MESSAGE",
            )
        )

        assert client.edits == []

    @pytest.mark.asyncio
    async def test_a_failed_edit_does_not_raise(self) -> None:
        """The turn the press asked for must still run."""

        class Refuses(FakeEditClient):
            async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
                raise RuntimeError("edit refused")

        dispatcher = self._dispatcher(Refuses())

        await dispatcher._collapse_option_offer(
            PumbleInteraction(
                conversation_id="C-conv",
                user_id="U-owner",
                on_action="kirocrew_option",
                value="First",
                message_id="m-offer",
                source_type="MESSAGE",
            )
        )


class FakeEditClient:
    """Records edits without an HTTP call."""

    def __init__(self) -> None:
        self.edits: list[tuple[str, str]] = []

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
        self.edits.append((message_id, text))
