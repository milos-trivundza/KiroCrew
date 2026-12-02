"""Pumble renderer: what actually reaches the room.

Two properties are pinned here because both failed in the live channel and
neither is visible by reading the renderer alone:

* An ``[OPTIONS:]`` trailer must never survive into the answer text. It is
  reserved protocol, so a user seeing it means the choices were not rendered.
* Text that rides alongside buttons must be a BLOCK. Pumble renders ``blocks``
  when it can parse them and falls back to the top-level ``text`` only when it
  cannot, so words placed only in ``text`` vanish behind an actions block.
"""

from typing import Any

import pytest

from kiro_crew.pumble.renderer import (
    OPTIONS_SUPERSEDED_TEXT,
    OPTIONS_TEXT,
    THINKING_TEXT,
    PumbleOfferLedger,
    PumbleRenderer,
    chosen_option_text,
)
from kiro_crew.pumble.transport import PUMBLE_CAPABILITIES


class FakeClient:
    """Records what the renderer sent, without a socket or an HTTP call."""

    def __init__(self, *, direct: bool = True) -> None:
        self.messages: list[dict[str, Any]] = []
        self.ephemerals: list[dict[str, Any]] = []
        self.reactions: list[tuple[str, str]] = []
        self.edits: list[tuple[str, str]] = []
        self.bot_user_id = ""
        self._direct = direct
        self.next_message_id = "m-1"

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        return self._direct

    async def send_message(
        self,
        conversation_id: str,
        text: str,
        thread_root_id: str | None = None,
        blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        self.messages.append({"text": text, "blocks": blocks})
        return self.next_message_id

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
        self.edits.append((message_id, text))

    async def send_ephemeral(
        self,
        conversation_id: str,
        text: str,
        user_id: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_root_id: str | None = None,
    ) -> str:
        self.ephemerals.append(
            {"text": text, "blocks": blocks, "user_id": user_id, "thread": thread_root_id}
        )
        return "e-1"

    async def delete_ephemeral(
        self,
        conversation_id: str,
        message_id: str,
        user_id: str,
        thread_root_id: str | None = None,
    ) -> None:
        return None

    async def add_reaction(self, message_id: str, code: str) -> None:
        self.reactions.append(("add", code))

    async def remove_reaction(self, message_id: str, code: str) -> None:
        self.reactions.append(("remove", code))


def _renderer(client: FakeClient, offers: PumbleOfferLedger | None = None) -> PumbleRenderer:
    return PumbleRenderer(
        client,  # type: ignore[arg-type]
        "C-conv",
        PUMBLE_CAPABILITIES,
        user_id="U-owner",
        trigger_message_id="m-trigger",
        offers=offers,
    )


def _button_values(blocks: list[dict[str, Any]] | None) -> list[str]:
    """Every button value across the actions blocks of one message."""
    out: list[str] = []
    for block in blocks or []:
        if block.get("type") == "actions":
            out.extend(str(e.get("value", "")) for e in block.get("elements", []))
    return out


def _block_text(blocks: list[dict[str, Any]] | None) -> str:
    """All rich_text text concatenated, which is what the user actually reads."""
    parts: list[str] = []
    for block in blocks or []:
        if block.get("type") != "rich_text":
            continue
        for section in block.get("elements", []):
            for element in section.get("elements", []):
                parts.append(str(element.get("text", "")))
    return " ".join(parts)


class TestOptionsTrailer:
    """The ``[OPTIONS:]`` marker becomes buttons, never text."""

    @pytest.mark.asyncio
    async def test_the_trailer_never_survives_into_the_answer(self) -> None:
        """The regression: the raw marker was reaching the room verbatim."""
        client = FakeClient()
        renderer = _renderer(client)
        await renderer.on_text_chunk(
            "Belgrade is 21°C.\n\n[OPTIONS: Belgrade weather | Banja Luka weather | Nothing else]"
        )
        await renderer.on_done()

        assert client.messages, "the answer was not sent"
        answer = client.messages[0]["text"]
        assert "[OPTIONS:" not in answer
        assert "Belgrade is 21°C." in answer

    @pytest.mark.asyncio
    async def test_the_choices_are_buttons_in_their_own_message_in_a_dm(self) -> None:
        """A DM gets a PERSISTED offer, so pressing one can rewrite it in place."""
        client = FakeClient(direct=True)
        renderer = _renderer(client)
        await renderer.on_text_chunk("Body.\n\n[OPTIONS: First | Second | Third]")
        await renderer.on_done()

        assert client.ephemerals == [], "a DM offer should not be ephemeral"
        # Two messages: the answer, then the offer.
        assert len(client.messages) == 2
        offer = client.messages[1]
        assert _button_values(offer["blocks"]) == ["First", "Second", "Third"]
        # The heading must be a block too, else it renders as bare buttons.
        assert OPTIONS_TEXT in _block_text(offer["blocks"])

    @pytest.mark.asyncio
    async def test_a_shared_channel_gets_an_ephemeral_offer(self) -> None:
        """Others must never see buttons the allow-list would refuse them."""
        client = FakeClient(direct=False)
        renderer = _renderer(client)
        await renderer.on_text_chunk("Body.\n\n[OPTIONS: First | Second]")
        await renderer.on_done()

        assert len(client.ephemerals) == 1
        offer = client.ephemerals[0]
        assert offer["user_id"] == "U-owner"
        assert _button_values(offer["blocks"]) == ["First", "Second"]
        # Only the answer was persisted -- the buttons were not.
        assert len(client.messages) == 1
        assert _button_values(client.messages[0]["blocks"]) == []

    @pytest.mark.asyncio
    async def test_an_unclassifiable_channel_falls_back_to_ephemeral(self) -> None:
        """Failing to classify must cost the surface, never the offer itself."""

        class Unclassifiable(FakeClient):
            async def is_direct_conversation(self, conversation_id: str) -> bool:
                raise RuntimeError("channel details unavailable")

        client = Unclassifiable()
        renderer = _renderer(client)
        await renderer.on_text_chunk("Body.\n\n[OPTIONS: First | Second]")
        await renderer.on_done()

        assert len(client.ephemerals) == 1, "the offer must still be made"
        assert _button_values(client.ephemerals[0]["blocks"]) == ["First", "Second"]

    @pytest.mark.asyncio
    async def test_a_new_offer_retires_the_previous_one(self) -> None:
        """At most one live offer per conversation, or stale buttons stay pressable."""
        client = FakeClient(direct=True)
        offers = PumbleOfferLedger()

        client.next_message_id = "m-offer-1"
        first = _renderer(client, offers)
        await first.on_text_chunk("One.\n\n[OPTIONS: Alpha | Beta]")
        await first.on_done()
        assert client.edits == [], "nothing to retire on the first offer"

        client.next_message_id = "m-offer-2"
        second = _renderer(client, offers)
        await second.on_text_chunk("Two.\n\n[OPTIONS: Gamma]")
        await second.on_done()

        assert len(client.edits) == 1
        message_id, text = client.edits[0]
        assert message_id == "m-offer-1"
        # Buttons gone (a text-only edit clears blocks) but the record kept.
        assert OPTIONS_SUPERSEDED_TEXT in text
        assert "1. Alpha" in text and "2. Beta" in text

    @pytest.mark.asyncio
    async def test_a_failed_retire_still_posts_the_new_offer(self) -> None:
        """Tidying the old offer is cosmetic; the new buttons are the point."""

        class RefusesEdits(FakeClient):
            async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
                raise RuntimeError("edit refused")

        client = RefusesEdits(direct=True)
        offers = PumbleOfferLedger()
        first = _renderer(client, offers)
        await first.on_text_chunk("One.\n\n[OPTIONS: Alpha]")
        await first.on_done()
        second = _renderer(client, offers)
        await second.on_text_chunk("Two.\n\n[OPTIONS: Beta]")
        await second.on_done()

        assert _button_values(client.messages[-1]["blocks"]) == ["Beta"]

    @pytest.mark.asyncio
    async def test_the_answer_itself_carries_no_buttons(self) -> None:
        """The answer stays plain text; the choices are a message of their own."""
        client = FakeClient()
        renderer = _renderer(client)
        await renderer.on_text_chunk("Body.\n\n[OPTIONS: First | Second]")
        await renderer.on_done()

        assert _button_values(client.messages[0]["blocks"]) == []

    @pytest.mark.asyncio
    async def test_an_answer_without_a_trailer_offers_nothing(self) -> None:
        """No marker means no offer message at all, not an empty one."""
        client = FakeClient()
        renderer = _renderer(client)
        await renderer.on_text_chunk("Just an answer.")
        await renderer.on_done()

        assert client.ephemerals == []
        assert len(client.messages) == 1, "only the answer, no empty offer"


class TestOfferLedger:
    """The bookkeeping that keeps at most one offer live per conversation."""

    def test_take_pops_so_an_offer_is_never_retired_twice(self) -> None:
        ledger = PumbleOfferLedger()
        ledger.record("C-1", "m-1", "stale")

        assert ledger.take("C-1") == ("m-1", "stale")
        assert ledger.take("C-1") is None

    def test_forget_matches_on_id_so_a_stale_press_spares_a_newer_offer(self) -> None:
        """Pressing an old offer must not evict the live one behind it."""
        ledger = PumbleOfferLedger()
        ledger.record("C-1", "m-old", "old")
        ledger.record("C-1", "m-new", "new")

        ledger.forget("C-1", "m-old")

        assert ledger.take("C-1") == ("m-new", "new")

    def test_conversations_do_not_share_an_offer(self) -> None:
        ledger = PumbleOfferLedger()
        ledger.record("C-1", "m-1", "one")
        ledger.record("C-2", "m-2", "two")

        assert ledger.take("C-1") == ("m-1", "one")
        assert ledger.take("C-2") == ("m-2", "two")

    def test_the_ledger_is_bounded(self) -> None:
        """A long-lived gateway must not keep one entry per conversation forever."""
        ledger = PumbleOfferLedger(limit=2)
        ledger.record("C-1", "m-1", "one")
        ledger.record("C-2", "m-2", "two")
        ledger.record("C-3", "m-3", "three")

        assert ledger.take("C-1") is None, "the oldest should have been evicted"
        assert ledger.take("C-3") == ("m-3", "three")

    def test_chosen_text_names_only_the_picked_option(self) -> None:
        """What a decided offer collapses to -- the choice, not the whole list."""
        text = chosen_option_text("Get Belgrade weather")

        assert "Get Belgrade weather" in text
        assert OPTIONS_TEXT not in text


class TestThinkingIndicator:
    """The Stop control and the words that explain it."""

    @pytest.mark.asyncio
    async def test_the_thinking_text_rides_as_a_block_beside_stop(self) -> None:
        """The regression: Stop rendered alone, because blocks suppress ``text``."""
        client = FakeClient()
        renderer = _renderer(client)
        await renderer.on_turn_start()

        assert len(client.ephemerals) == 1
        indicator = client.ephemerals[0]
        assert THINKING_TEXT in _block_text(indicator["blocks"])
        assert _button_values(indicator["blocks"]) == ["stop"]

    @pytest.mark.asyncio
    async def test_on_turn_start_is_idempotent(self) -> None:
        """Called twice by contract -- ``dispatch`` then ``TurnDriver``.

        A second post would duplicate the indicator AND orphan the first, since
        only one id is held for the delete.
        """
        client = FakeClient()
        renderer = _renderer(client)
        await renderer.on_turn_start()
        await renderer.on_turn_start()

        assert len(client.ephemerals) == 1
