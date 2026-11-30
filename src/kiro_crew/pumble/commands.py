"""Pumble command parsing.

Everything is ONE registered slash command, ``/kiro <subcommand>``, because a
bare command name is not ours to take: Pumble ships native commands (``/help``,
``/status``, ``/me``, ``/shrug``, ``/invite``, ``/meet``, ``/postpone``,
``/clear-status``, ``/pumbleai``) that the client routes to its own handler and
that NEVER reach an app. ``/help`` and ``/status`` are the two most natural names
we have, and both are in that set. A namespace collides only on its first token,
so ``/kiro help`` and ``/kiro status`` are ours permanently and no future native
command can take one back. It is also the shape every bundled Pumble addon uses
(``/calendly``, ``/emailer``, ``/gdrive``, ``/polls``).

Registration matters: the workspace must declare a single ``/kiro`` slash command
in the app manifest. Without it Pumble delivers the text as an ordinary message
and it reaches the agent as a prompt rather than as a command.

``/new`` and ``/compact`` remain accepted as DEPRECATED aliases -- they were
registered before the namespace existed and silently breaking a working command
is worse than carrying two spellings. Deregistering them is a manifest change on
the workspace side; dropping them here is then a one-line edit.

Per-conversation generation + awaiting-compact state lives in the shared
``messaging.conversation.ConversationState``.
"""

from __future__ import annotations

#: The one registered slash command. Everything else is a subcommand of it.
NAMESPACE = "/kiro"

#: The one spelling that aborts the running turn. Exposed as ``_STOP_ALIASES``
#: because the shared governance exemption (``messaging.dispatch_admission``)
#: mirrors every channel's stop spellings, and its drift tripwire discovers them
#: by that name: a stop the shared set did not know would be gated on a
#: governed-off channel, leaving no way to halt a turn it already started.
STOP_COMMAND = f"{NAMESPACE} stop"
_STOP_ALIASES = frozenset((STOP_COMMAND,))

# Deprecated bare spellings, kept working because they are already registered in
# existing workspaces. Not advertised in HELP_TEXT.
_LEGACY_NEW = frozenset(("/new", "/start"))
_LEGACY_COMPACT = frozenset(("/compact",))

# Subcommand spellings -> canonical name. ``bg`` is Slack's alias for ``spawn``
# and is kept so muscle memory carries across channels.
_SUBCOMMANDS = {
    "help": "help",
    "new": "new",
    "start": "new",
    "compact": "compact",
    "stop": "stop",
    "ping": "ping",
    "spawn": "spawn",
    "bg": "spawn",
    "task": "task",
    "cron": "cron",
    "yolo": "yolo",
    "agent": "agent",
}


def parse_command(text: str) -> tuple[str, str] | None:
    """Return ``(subcommand, argument)``, or ``None`` when this is not a command.

    ``None`` means "treat it as a prompt", which is deliberately what an
    unrecognized ``/kiro`` subcommand does NOT get: a typo like ``/kiro spwan``
    returns ``("help", "")`` so the user sees the surface instead of the agent
    being asked to interpret a malformed command as a question.

    A bare ``/kiro`` with no subcommand is also help.

    The argument is returned verbatim (only outer whitespace stripped) because
    ``spawn`` and ``task run`` take free text that must not be normalized.
    """
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None

    head, _, rest = stripped.partition(" ")
    head = head.lower()
    rest = rest.strip()

    if head in _LEGACY_NEW:
        return ("new", "")
    if head in _LEGACY_COMPACT:
        return ("compact", "")
    if head != NAMESPACE:
        return None

    if not rest:
        return ("help", "")
    sub, _, arg = rest.partition(" ")
    canonical = _SUBCOMMANDS.get(sub.lower())
    if canonical is None:
        return ("help", "")
    # new/compact take no argument; swallowing one keeps a stray word from being
    # mistaken for meaningful input by a later branch.
    if canonical in ("new", "compact"):
        return (canonical, "")
    return (canonical, arg.strip())


HELP_TEXT = (
    "**Kiro Crew commands**\n\n"
    "*Conversation*\n"
    "`/kiro new` — start a fresh conversation\n"
    "`/kiro compact` — compress the context to free room\n"
    "`/kiro stop` — abort the running turn and clear anything queued\n"
    "`/kiro agent` — show the agent; `/kiro agent <name>` switches it\n\n"
    "*Background work*\n"
    "`/kiro spawn <task>` — run a task in a background subagent\n"
    "`/kiro spawn list` — list running subagents\n"
    "`/kiro task run <spec>` — start the autonomous task runner\n"
    "`/kiro task status` — report the current run\n"
    "`/kiro task cancel` — stop the current run\n\n"
    "*Scheduled jobs*\n"
    "`/kiro cron list` — list scheduled jobs\n"
    "`/kiro cron pause <id>` — pause one job\n"
    "`/kiro cron resume <id>` — resume one job\n"
    "`/kiro cron remove <id>` — delete one job\n"
    "`/kiro cron remove all` — delete every job\n\n"
    "*Approvals*\n"
    "`/kiro yolo on` — auto-approve every tool for a limited window\n"
    "`/kiro yolo off` — end the grant now\n"
    "`/kiro yolo renew` — extend the current grant\n\n"
    "*Other*\n"
    "`/kiro help` — show this help\n"
    "`/kiro ping` — check the channel is alive\n\n"
    "Anything else is sent to the agent."
)
