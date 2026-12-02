"""Pumble ``SLASH_COMMAND`` frame decoding.

A registered slash command is NOT delivered as a ``NEW_MESSAGE`` event: Pumble
routes it as its own frame kind, with the command split out and the fields inline
rather than abbreviated inside a ``body`` JSON string. The frames below are the
shape observed on the wire, so these tests pin the contract rather than a guess.
"""

import json

from kiro_crew.pumble.client import parse_inbound_frame, parse_slash_command_frame

# Verbatim from a live gateway log, with the ids kept structurally identical but
# rewritten so the fixture carries no real workspace identifiers.
_SLASH_FRAME = json.dumps(
    {
        "correlation_id": "7b9a5a55-e3b7-46fa-87c1-893a6b9d7c71",
        "payload": {
            "slashCommand": "/new",
            "text": "",
            "userId": "aaaa1111bbbb2222cccc3333",
            "channelId": "dddd4444eeee5555ffff6666",
            "workspaceId": "1111aaaa2222bbbb3333cccc",
            "triggerId": "f44e87e43cdc407bb1b831dc4e8e7547",
            "messageType": "SLASH_COMMAND",
        },
    }
)


def test_slash_command_frame_decodes_command_and_correlation_id() -> None:
    parsed = parse_slash_command_frame(_SLASH_FRAME)
    assert parsed is not None
    inbound, correlation_id = parsed
    # The correlation id is what the ack is keyed on; losing it leaves Pumble
    # waiting and surfaces a failure to the USER, so it is load-bearing.
    assert correlation_id == "7b9a5a55-e3b7-46fa-87c1-893a6b9d7c71"
    assert inbound.conversation_id == "dddd4444eeee5555ffff6666"
    assert inbound.user_id == "aaaa1111bbbb2222cccc3333"
    assert inbound.workspace_id == "1111aaaa2222bbbb3333cccc"


def test_slash_command_rejoins_command_and_argument_into_text() -> None:
    """The dispatcher's existing leading-slash intercept must see one string."""
    parsed_no_arg = parse_slash_command_frame(_SLASH_FRAME)
    assert parsed_no_arg is not None
    # No trailing space when the command takes no argument, or "/new " would not
    # match an exact-match alias.
    assert parsed_no_arg[0].text == "/new"

    with_arg = json.loads(_SLASH_FRAME)
    with_arg["payload"]["slashCommand"] = "/compact"
    with_arg["payload"]["text"] = "keep the design decisions"
    parsed = parse_slash_command_frame(json.dumps(with_arg))
    assert parsed is not None
    assert parsed[0].text == "/compact keep the design decisions"


def test_slash_command_carries_no_message_id() -> None:
    """An empty id opts the frame out of the message-id dedup window.

    A slash command is not a message and has no ``mId``. Were it to inherit a
    fixed or reused id, the dedup window would admit the first ``/new`` and
    silently drop every later one.
    """
    parsed = parse_slash_command_frame(_SLASH_FRAME)
    assert parsed is not None
    assert parsed[0].message_id == ""


def test_event_parser_rejects_a_slash_command_frame() -> None:
    """The two parsers must not both claim a frame.

    This is the actual regression: the event parser returned None for a slash
    command and nothing else looked at it, so the frame was dropped unacked.
    """
    assert parse_inbound_frame(_SLASH_FRAME) is None


def test_slash_command_parser_rejects_a_new_message_event() -> None:
    event = json.dumps(
        {
            "correlation_id": "c-1",
            "payload": {
                "messageType": "PUMBLE_EVENT",
                "eventType": "NEW_MESSAGE",
                "body": json.dumps(
                    {
                        "mId": "m1",
                        "cId": "dddd4444eeee5555ffff6666",
                        "aId": "aaaa1111bbbb2222cccc3333",
                        "tx": "hello",
                    }
                ),
            },
        }
    )
    assert parse_slash_command_frame(event) is None
    assert parse_inbound_frame(event) is not None


def test_slash_command_without_routable_ids_is_refused() -> None:
    """Unroutable or unauthorizable frames are dropped, as on the event path."""
    for missing in ("channelId", "userId", "slashCommand"):
        frame = json.loads(_SLASH_FRAME)
        frame["payload"][missing] = ""
        assert parse_slash_command_frame(json.dumps(frame)) is None


def test_garbage_is_refused_without_raising() -> None:
    for raw in ("", "pong", "{", "[]", '{"payload": "not-a-dict"}'):
        assert parse_slash_command_frame(raw) is None


def test_a_top_level_slash_command_has_no_thread() -> None:
    parsed = parse_slash_command_frame(_SLASH_FRAME)
    assert parsed is not None
    assert parsed[0].thread_root_id == ""


def test_a_slash_command_typed_in_a_thread_keeps_its_thread() -> None:
    frame = json.loads(_SLASH_FRAME)
    frame["payload"]["threadRootId"] = "9999aaaa9999bbbb9999cccc"
    parsed = parse_slash_command_frame(json.dumps(frame))
    assert parsed is not None
    assert parsed[0].thread_root_id == "9999aaaa9999bbbb9999cccc"
