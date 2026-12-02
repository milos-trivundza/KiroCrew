"""Pumble renderer: approval prompts, delivery failures, teardown, ledger edges.

``test_pumble_renderer.py`` pins the options trailer and the thinking indicator's
shape; this file covers the rest of the renderer's contract:

* ``on_prompt_choice`` reserves the decision window BEFORE it posts, carries the
  nonce in both button values, is ephemeral to the owner when one is known and a
  plain threaded message otherwise, and logs a failed delivery loudly instead of
  raising into the driver;
* ``on_done`` refuses to record an undelivered reply as delivered, and is
  idempotent;
* ``close`` finalises a turn that never reached ``on_done`` and never raises;
* every best-effort client call (indicator post/delete, reactions, offers) is
  swallowed when it fails.

A fake client records calls; nothing touches a socket.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

import kiro_crew.pumble.renderer as renderer_mod
from kiro_crew.pumble.renderer import (
    OPTIONS_SUPERSEDED_TEXT,
    OPTIONS_TEXT,
    PUMBLE_ACTION_APPROVE,
    PUMBLE_ACTION_DENY,
    PUMBLE_ACTION_TRUST,
    REACTION_DONE,
    REACTION_WORKING,
    PumbleOfferLedger,
    PumbleRenderer,
    _superseded_text,
)
from kiro_crew.pumble.transport import PUMBLE_CAPABILITIES


class FakeClient:
    """Records what the renderer sent; each call can be made to fail."""

    def __init__(self, *, direct: bool = True, deliver: str = "m-1") -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._direct = direct
        self._deliver = deliver
        self.fail: set[str] = set()
        self.ephemeral_threads: list[str | None] = []

    def _record(self, name: str, *args: Any) -> None:
        self.calls.append((name, args))
        if name in self.fail:
            raise RuntimeError(f"{name} failed")

    def named(self, name: str) -> list[tuple[Any, ...]]:
        return [args for call, args in self.calls if call == name]

    async def is_direct_conversation(self, conversation_id: str) -> bool:
        self._record("is_direct_conversation", conversation_id)
        return self._direct

    async def send_message(
        self,
        conversation_id: str,
        text: str,
        thread_root_id: str | None = None,
        blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        self._record("send_message", conversation_id, text, thread_root_id, blocks)
        return self._deliver

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> None:
        self._record("edit_message", conversation_id, message_id, text)

    async def send_ephemeral(
        self,
        conversation_id: str,
        text: str,
        user_id: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_root_id: str | None = None,
    ) -> str:
        self._record("send_ephemeral", conversation_id, text, user_id, blocks)
        self.ephemeral_threads.append(thread_root_id)
        return "e-1"

    async def delete_ephemeral(
        self,
        conversation_id: str,
        message_id: str,
        user_id: str,
        thread_root_id: str | None = None,
    ) -> None:
        self._record("delete_ephemeral", conversation_id, message_id, user_id, thread_root_id)

    async def add_reaction(self, message_id: str, code: str) -> None:
        self._record("add_reaction", message_id, code)

    async def remove_reaction(self, message_id: str, code: str) -> None:
        self._record("remove_reaction", message_id, code)


def _renderer(
    client: FakeClient,
    *,
    user_id: str = "U-owner",
    trigger: str = "m-trigger",
    thread: str | None = None,
    reserve: Any = None,
    offers: PumbleOfferLedger | None = None,
) -> PumbleRenderer:
    return PumbleRenderer(
        client,  # type: ignore[arg-type]
        "C-conv",
        PUMBLE_CAPABILITIES,
        thread_root_id=thread,
        user_id=user_id,
        trigger_message_id=trigger,
        reserve_approval=reserve,
        offers=offers,
    )


def _actions(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("type") == "actions":
            out.extend(block["elements"])
    return out


def _block_text(blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for block in blocks:
        if block.get("type") == "rich_text":
            for section in block["elements"]:
                parts.extend(str(e.get("text", "")) for e in section["elements"])
    return " ".join(parts)


class TestPromptChoice:
    @pytest.mark.asyncio
    async def test_reserve_runs_before_the_prompt_is_posted(self) -> None:
        client = FakeClient()
        order: list[str] = []

        def _reserve(rid: str) -> str:
            # Nothing has been posted yet when the window opens.
            order.append(f"reserve:{rid}:{len(client.calls)}")
            return "nonce-7"

        r = _renderer(client, reserve=_reserve)
        await r.on_prompt_choice([], 42, tool_title="shell")

        assert order == ["reserve:42:0"]
        (args,) = client.named("send_ephemeral")
        conversation, text, user, blocks = args
        assert (conversation, user) == ("C-conv", "U-owner")
        assert "shell" in text and text.startswith("🔐 Approve")
        # The question rides as a block, since blocks suppress the top-level text.
        assert text in _block_text(blocks)
        buttons = _actions(blocks)
        assert [b["onAction"] for b in buttons] == [
            PUMBLE_ACTION_APPROVE,
            PUMBLE_ACTION_DENY,
            PUMBLE_ACTION_TRUST,
        ]
        assert [b["value"] for b in buttons] == ["42:nonce-7"] * 3
        assert client.named("send_message") == []

    @pytest.mark.asyncio
    async def test_without_a_reserver_the_nonce_is_empty(self) -> None:
        client = FakeClient()
        await _renderer(client).on_prompt_choice([], "r-1", tool_title="t")
        (args,) = client.named("send_ephemeral")
        assert [b["value"] for b in _actions(args[3])] == ["r-1:"] * 3

    @pytest.mark.asyncio
    async def test_tool_name_falls_back_to_last_tool_then_generic(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_tool_call("tc-1", "", tool_kind="edit")
        await r.on_prompt_choice([], 1)
        await r.on_text_chunk("text resets the tool note")
        await r.on_prompt_choice([], 2)
        first, second = client.named("send_ephemeral")
        assert "`edit`" in first[1]
        assert "`this tool`" in second[1]

    @pytest.mark.asyncio
    async def test_tool_call_title_wins_and_bare_call_says_tool(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_tool_call("tc-1", "Run tests", tool_kind="exec")
        await r.on_prompt_choice([], 1)
        await r.on_tool_call("tc-2", "")
        await r.on_prompt_choice([], 2)
        first, second = client.named("send_ephemeral")
        assert "`Run tests`" in first[1]
        assert "`tool`" in second[1]

    @pytest.mark.asyncio
    async def test_tool_title_is_screened_before_posting(self) -> None:
        client = FakeClient()
        secret = "AKIA" + "ABCDEFGHIJKLMNOP"
        await _renderer(client).on_prompt_choice([], 1, tool_title=f"curl {secret}")
        (args,) = client.named("send_ephemeral")
        assert secret not in args[1]
        assert secret not in _block_text(args[3])

    @pytest.mark.asyncio
    async def test_no_owner_falls_back_to_a_threaded_plain_message(self) -> None:
        client = FakeClient()
        r = _renderer(client, user_id="", thread="root-9")
        await r.on_prompt_choice([], 5, tool_title="shell")
        assert client.named("send_ephemeral") == []
        (args,) = client.named("send_message")
        conversation, text, thread, blocks = args
        assert (conversation, thread) == ("C-conv", "root-9")
        assert "shell" in text
        assert blocks is None

    @pytest.mark.asyncio
    async def test_a_failed_delivery_is_logged_loudly_not_raised(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = FakeClient()
        client.fail.add("send_ephemeral")
        with caplog.at_level(logging.ERROR, logger=renderer_mod.logger.name):
            await _renderer(client).on_prompt_choice([], 1, tool_title="shell")
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert any("approval prompt not delivered" in r.getMessage() for r in errors)

    @pytest.mark.asyncio
    async def test_a_failed_plain_delivery_is_logged_too(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = FakeClient()
        client.fail.add("send_message")
        with caplog.at_level(logging.ERROR, logger=renderer_mod.logger.name):
            await _renderer(client, user_id="").on_prompt_choice([], 1)
        assert any("approval prompt not delivered" in r.getMessage() for r in caplog.records)


class TestQuietHooks:
    @pytest.mark.asyncio
    async def test_thinking_and_compaction_send_nothing(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        assert await r.on_thinking("reasoning") is None
        await r.on_compaction(73.4)
        assert client.calls == []

    @pytest.mark.asyncio
    async def test_tool_call_is_recorded_not_pushed(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_tool_call("tc-1", "Read file")
        assert client.calls == []
        assert r._tool == "Read file"


class TestThinkingIndicator:
    @pytest.mark.asyncio
    async def test_no_owner_posts_no_indicator_and_no_reaction(self) -> None:
        client = FakeClient()
        await _renderer(client, user_id="").on_turn_start()
        assert client.calls == []

    @pytest.mark.asyncio
    async def test_no_trigger_message_skips_the_reaction(self) -> None:
        client = FakeClient()
        await _renderer(client, trigger="").on_turn_start()
        assert [c for c, _ in client.calls] == ["send_ephemeral"]

    @pytest.mark.asyncio
    async def test_failed_post_is_swallowed_and_not_retried(self) -> None:
        client = FakeClient()
        client.fail.add("send_ephemeral")
        r = _renderer(client)
        await r.on_turn_start()
        await r.on_turn_start()
        assert len(client.named("send_ephemeral")) == 1
        assert r._thinking_id == ""

    @pytest.mark.asyncio
    async def test_failed_reaction_does_not_stop_the_indicator(self) -> None:
        client = FakeClient()
        client.fail.add("add_reaction")
        r = _renderer(client)
        await r.on_turn_start()
        assert r._thinking_id == "e-1"

    @pytest.mark.asyncio
    async def test_indicator_is_cleared_before_the_answer_and_only_once(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_turn_start()
        await r.on_text_chunk("answer")
        await r.on_done()
        await r.close()
        names = [c for c, _ in client.calls]
        assert names.count("delete_ephemeral") == 1
        assert names.index("delete_ephemeral") < names.index("send_message")
        assert client.named("delete_ephemeral") == [("C-conv", "e-1", "U-owner", None)]

    @pytest.mark.asyncio
    async def test_failed_delete_still_delivers_the_answer(self) -> None:
        client = FakeClient()
        client.fail.add("delete_ephemeral")
        r = _renderer(client)
        await r.on_turn_start()
        await r.on_text_chunk("answer")
        await r.on_done()
        assert client.named("send_message")[0][1] == "answer"


class TestOnDone:
    @pytest.mark.asyncio
    async def test_reactions_swap_on_success(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_text_chunk("ok")
        await r.on_done()
        assert client.named("remove_reaction") == [("m-trigger", REACTION_WORKING)]
        assert client.named("add_reaction") == [("m-trigger", REACTION_DONE)]

    @pytest.mark.asyncio
    async def test_failed_reactions_after_delivery_do_not_raise(self) -> None:
        client = FakeClient()
        client.fail.update({"remove_reaction", "add_reaction"})
        r = _renderer(client)
        await r.on_text_chunk("ok")
        await r.on_done()
        assert client.named("send_message")[0][1] == "ok"

    @pytest.mark.asyncio
    async def test_an_empty_answer_sends_an_ellipsis(self) -> None:
        client = FakeClient()
        await _renderer(client).on_done()
        assert client.named("send_message")[0][1] == "…"

    @pytest.mark.asyncio
    async def test_an_error_stop_sends_the_retry_notice_and_no_done_mark(self) -> None:
        client = FakeClient()
        await _renderer(client).on_done(stop_reason="error")
        assert "Something went wrong" in client.named("send_message")[0][1]
        assert client.named("add_reaction") == []

    @pytest.mark.asyncio
    async def test_on_done_is_idempotent(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_text_chunk("once")
        await r.on_done()
        await r.on_done()
        assert len(client.named("send_message")) == 1

    @pytest.mark.asyncio
    async def test_an_undelivered_reply_raises(self) -> None:
        client = FakeClient(deliver="")
        r = _renderer(client)
        await r.on_text_chunk("lost")
        with pytest.raises(RuntimeError, match="not delivered"):
            await r.on_done()
        # The ✅ must never claim a turn that failed to send.
        assert client.named("add_reaction") == []

    @pytest.mark.asyncio
    async def test_answer_rides_the_thread(self) -> None:
        client = FakeClient()
        r = _renderer(client, thread="root-1")
        await r.on_text_chunk("threaded")
        await r.on_done()
        assert client.named("send_message")[0][2] == "root-1"


class TestOfferSurfaces:
    @pytest.mark.asyncio
    async def test_no_owner_posts_a_plain_offer_and_notes_its_thread(self) -> None:
        client = FakeClient(deliver="m-offer")
        offers = PumbleOfferLedger()
        r = _renderer(client, user_id="", thread="root-3", offers=offers)
        await r.on_text_chunk("Body.\n\n[OPTIONS: A | B]")
        await r.on_done()
        sends = client.named("send_message")
        assert len(sends) == 2
        assert sends[1][1] == OPTIONS_TEXT
        assert [b["value"] for b in _actions(sends[1][3])] == ["A", "B"]
        # No DM classification without an owner, and no live offer recorded.
        assert client.named("is_direct_conversation") == []
        assert offers.take("C-conv") is None
        assert offers.thread_of("m-offer") == "root-3"

    @pytest.mark.asyncio
    async def test_a_dm_offer_is_recorded_as_live(self) -> None:
        client = FakeClient(direct=True, deliver="m-offer")
        offers = PumbleOfferLedger()
        r = _renderer(client, offers=offers)
        await r.on_text_chunk("Body.\n\n[OPTIONS: A | B]")
        await r.on_done()
        assert offers.take("C-conv:") == ("m-offer", _superseded_text(["A", "B"]))
        assert offers.thread_of("m-offer") == ""

    @pytest.mark.asyncio
    async def test_an_ephemeral_offer_notes_its_thread(self) -> None:
        client = FakeClient(direct=False)
        offers = PumbleOfferLedger()
        r = _renderer(client, thread="root-5", offers=offers)
        await r.on_text_chunk("Body.\n\n[OPTIONS: A]")
        await r.on_done()
        assert offers.thread_of("e-1") == "root-5"
        assert offers.take("C-conv") is None

    @pytest.mark.asyncio
    async def test_a_failed_offer_is_swallowed(self, caplog: pytest.LogCaptureFixture) -> None:
        client = FakeClient(direct=False)
        client.fail.add("send_ephemeral")
        r = _renderer(client)
        await r.on_text_chunk("Body.\n\n[OPTIONS: A]")
        with caplog.at_level(logging.DEBUG, logger=renderer_mod.logger.name):
            await r.on_done()
        assert any("option buttons not offered" in x.getMessage() for x in caplog.records)
        # The answer still landed and the turn still completed.
        assert client.named("add_reaction") == [("m-trigger", REACTION_DONE)]

    @pytest.mark.asyncio
    async def test_long_choice_label_is_truncated_but_value_is_verbatim(self) -> None:
        client = FakeClient(direct=False)
        r = _renderer(client)
        long_choice = "x" * 90
        await r.on_text_chunk(f"Body.\n\n[OPTIONS: {long_choice}]")
        await r.on_done()
        (args,) = client.named("send_ephemeral")
        (button,) = _actions(args[3])
        assert button["text"]["text"] == "x" * 75
        assert button["value"] == long_choice


class TestClose:
    @pytest.mark.asyncio
    async def test_close_finalises_an_unfinished_turn_with_the_error_reply(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_turn_start()
        await r.close()
        sends = client.named("send_message")
        assert len(sends) == 1
        assert "Something went wrong" in sends[0][1]
        assert len(client.named("delete_ephemeral")) == 1

    @pytest.mark.asyncio
    async def test_close_logs_a_failed_error_reply_and_still_clears(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.on_turn_start()
        client.fail.add("send_message")
        with caplog.at_level(logging.WARNING, logger=renderer_mod.logger.name):
            await r.close()
        assert any("could not deliver the error reply" in x.getMessage() for x in caplog.records)
        assert len(client.named("delete_ephemeral")) == 1

    @pytest.mark.asyncio
    async def test_close_after_an_undelivered_reply_does_not_raise(self) -> None:
        client = FakeClient(deliver="")
        r = _renderer(client)
        await r.on_text_chunk("lost")
        with pytest.raises(RuntimeError):
            await r.on_done()
        await r.close()  # already finalised: no second send, no raise
        assert len(client.named("send_message")) == 1

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self) -> None:
        client = FakeClient()
        r = _renderer(client)
        await r.close()
        await r.close()
        assert len(client.named("send_message")) == 1


class TestLedgerEdges:
    def test_note_thread_ignores_an_empty_id_and_is_bounded(self) -> None:
        ledger = PumbleOfferLedger(limit=2)
        ledger.note_thread("", "root")
        assert ledger._threads == {}
        ledger.note_thread("m1", "r1")
        ledger.note_thread("m2", None)
        ledger.note_thread("m1", "r1b")  # refresh -> newest
        ledger.note_thread("m3", "r3")  # evicts m2
        assert ledger.thread_of("m2") == ""
        assert ledger.thread_of("m1") == "r1b"
        assert ledger.thread_of("m3") == "r3"
        assert ledger.thread_of("unknown") == ""

    def test_record_ignores_blank_keys(self) -> None:
        ledger = PumbleOfferLedger()
        ledger.record("", "m1", "x")
        ledger.record("C-1", "", "x")
        assert ledger.take("") is None
        assert ledger.take("C-1") is None

    def test_forget_unknown_conversation_is_a_noop(self) -> None:
        ledger = PumbleOfferLedger()
        ledger.forget("C-none", "m1")
        ledger.record("C-1", "m1", "x")
        ledger.forget("C-1", "m1")
        assert ledger.take("C-1") is None

    def test_superseded_text_with_no_choices_is_the_heading(self) -> None:
        assert _superseded_text([]) == OPTIONS_SUPERSEDED_TEXT
        assert _superseded_text(["a"]) == f"{OPTIONS_SUPERSEDED_TEXT}\n1. a"


class TestPressTargetsRecordTheirThread:
    """A press names its message, not its thread; the renderer records the thread."""

    @pytest.mark.asyncio
    async def test_the_approval_prompt_records_its_thread(self) -> None:
        offers = PumbleOfferLedger()

        await _renderer(FakeClient(), thread="T-1", offers=offers).on_prompt_choice(
            [], "r-1", tool_title="shell"
        )

        assert offers.thread_of("e-1") == "T-1"

    @pytest.mark.asyncio
    async def test_the_thinking_indicator_records_its_thread(self) -> None:
        offers = PumbleOfferLedger()

        await _renderer(FakeClient(), thread="T-1", offers=offers).on_turn_start()

        assert offers.thread_of("e-1") == "T-1"


class TestEphemeralsPostInTheThread:
    @pytest.mark.asyncio
    async def test_the_thinking_indicator_posts_in_the_thread(self) -> None:
        client = FakeClient()

        await _renderer(client, thread="T-1").on_turn_start()

        assert client.ephemeral_threads == ["T-1"]

    @pytest.mark.asyncio
    async def test_the_approval_prompt_posts_in_the_thread(self) -> None:
        client = FakeClient()

        await _renderer(client, thread="T-1").on_prompt_choice([], "r-1", tool_title="shell")

        assert client.ephemeral_threads == ["T-1"]


class TestThreadIndicatorIsRemoved:
    @pytest.mark.asyncio
    async def test_the_answer_deletes_the_indicator_in_its_thread(self) -> None:
        client = FakeClient()
        r = _renderer(client, thread="T-1")

        await r.on_turn_start()
        await r.on_text_chunk("Done.")
        await r.on_done()

        assert client.named("delete_ephemeral") == [("C-conv", "e-1", "U-owner", "T-1")]


class TestTrustButton:
    @pytest.mark.asyncio
    async def test_no_trust_button_when_policy_denies_trust(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import kiro_crew.pumble.renderer as rmod

        monkeypatch.setattr(rmod, "trust_permitted", lambda: False)
        client = FakeClient()

        await _renderer(client).on_prompt_choice([], "r-1", tool_title="t")

        (args,) = client.named("send_ephemeral")
        assert PUMBLE_ACTION_TRUST not in [b["onAction"] for b in _actions(args[3])]
