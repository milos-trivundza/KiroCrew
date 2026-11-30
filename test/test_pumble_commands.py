"""Pumble's ``/kiro`` command namespace.

Everything is one registered slash command because Pumble's native commands
(``/help``, ``/status``, and friends) are routed by the client to its own handler
and never reach an app. These tests pin that the namespace parses, that the
deprecated bare spellings still work, and that a malformed subcommand degrades to
help rather than being handed to the agent as a prompt.
"""

import pytest

from kiro_crew.pumble.commands import HELP_TEXT, NAMESPACE, parse_command


class TestNamespaceParsing:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("/kiro help", ("help", "")),
            ("/kiro new", ("new", "")),
            ("/kiro compact", ("compact", "")),
            ("/kiro stop", ("stop", "")),
            ("/kiro ping", ("ping", "")),
            ("/kiro yolo on", ("yolo", "on")),
            ("/kiro cron list", ("cron", "list")),
            ("/kiro cron remove all", ("cron", "remove all")),
            ("/kiro spawn list", ("spawn", "list")),
            ("/kiro task status", ("task", "status")),
        ],
    )
    def test_subcommands_parse(self, text: str, expected: tuple[str, str]) -> None:
        assert parse_command(text) == expected

    def test_bare_namespace_is_help(self) -> None:
        """A user who types just the command name is asking what it does."""
        assert parse_command(NAMESPACE) == ("help", "")

    def test_unknown_subcommand_degrades_to_help(self) -> None:
        """A typo must NOT fall through to the agent as a prompt.

        Reaching the agent would have it try to answer "/kiro spwan foo" as a
        question, which is a worse outcome than showing the surface.
        """
        assert parse_command("/kiro spwan build it") == ("help", "")

    def test_case_is_insensitive_on_the_command_not_the_argument(self) -> None:
        assert parse_command("/KIRO Spawn Fix The Tests") == ("spawn", "Fix The Tests")

    def test_argument_keeps_inner_whitespace_and_case(self) -> None:
        """spawn and task take free text that must not be normalized."""
        assert parse_command("/kiro spawn fix   the  tests") == ("spawn", "fix   the  tests")

    def test_bg_is_accepted_as_spawn(self) -> None:
        assert parse_command("/kiro bg do it") == ("spawn", "do it")


class TestLegacyAliases:
    @pytest.mark.parametrize("text", ["/new", "/start", "/NEW"])
    def test_bare_new_still_works(self, text: str) -> None:
        """Already registered in existing workspaces; breaking it is worse."""
        assert parse_command(text) == ("new", "")

    def test_bare_compact_still_works(self) -> None:
        assert parse_command("/compact") == ("compact", "")

    def test_new_and_compact_swallow_a_stray_argument(self) -> None:
        """Neither takes input, so a stray word must not reach a later branch."""
        assert parse_command("/kiro new please") == ("new", "")
        assert parse_command("/compact everything") == ("compact", "")


class TestNonCommands:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "hello",
            "what does /kiro do?",
            "/help",
            "/status",
            "/shrug",
            "/someoneelse spawn",
        ],
    )
    def test_plain_text_and_foreign_commands_are_not_ours(self, text: str) -> None:
        """/help and /status are Pumble NATIVE commands.

        They never reach the app at all, which is the entire reason the namespace
        exists. Claiming them here would be a lie the parser cannot deliver on.
        """
        assert parse_command(text) is None


class TestHelpText:
    def test_help_advertises_every_implemented_subcommand(self) -> None:
        for sub in ("help", "new", "compact", "stop", "ping", "spawn", "task", "cron", "yolo"):
            assert f"/kiro {sub}" in HELP_TEXT

    def test_help_does_not_advertise_the_deprecated_aliases(self) -> None:
        """They work, but pointing new users at them would spread them."""
        assert "`/new`" not in HELP_TEXT
        assert "`/compact`" not in HELP_TEXT

    def test_help_advertises_nothing_unimplemented(self) -> None:
        """A documented command that does not exist is worse than a missing one."""
        for absent in ("/kiro status", "/kiro sessions", "/kiro model"):
            assert absent not in HELP_TEXT

    def test_every_command_line_carries_a_description(self) -> None:
        """The inconsistency this replaced: `task` and `cron` listed their forms
        with no description, while every other line explained itself."""
        for line in HELP_TEXT.splitlines():
            if not line.startswith("`/kiro "):
                continue
            assert " — " in line, f"command line without a description: {line}"

    def test_no_line_crams_several_forms_together(self) -> None:
        """One form per line. The old text packed `task` behind `·` separators and
        `cron` behind `|`, so neither could be read at a glance nor described."""
        for line in HELP_TEXT.splitlines():
            if not line.startswith("`/kiro "):
                continue
            command = line.split(" — ")[0]
            assert "·" not in command, f"several forms on one line: {line}"
            # `|` is fine inside an argument placeholder, never between commands.
            assert "`|`" not in command and "` · `" not in command

    def test_each_spelling_of_every_multi_form_command_is_listed(self) -> None:
        """A form that exists but is unlisted is a feature nobody discovers."""
        for form in (
            "/kiro spawn list",
            "/kiro task run",
            "/kiro task status",
            "/kiro task cancel",
            "/kiro cron list",
            "/kiro cron pause",
            "/kiro cron resume",
            "/kiro cron remove",
            "/kiro cron remove all",
            "/kiro yolo on",
            "/kiro yolo off",
            "/kiro yolo renew",
        ):
            assert form in HELP_TEXT, f"unlisted form: {form}"
