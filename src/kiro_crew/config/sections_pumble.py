"""The ``pumble`` section and the activation modes Pumble can honour.

An owner of the :mod:`kiro_crew.config.sections` facade; it never imports the facade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kiro_crew.config.fields import _meta
from kiro_crew.config.sections_channels import _normalize_threshold_pair
from kiro_crew.config.sections_slack import ACTIVATION_ALWAYS, ACTIVATION_MENTION, ACTIVATION_OFF

#: The subset Pumble implements, deliberately smaller than Slack's five.
#:
#: ``observe`` needs the channel-history store and ``review`` needs the ephemeral
#: draft-approval flow, neither of which this channel has. Declaring a mode it
#: cannot honour would be worse than not offering it: an operator would select
#: ``review`` and get un-reviewed replies. An unrecognised value coerces to
#: ``mention`` (the quiet answer), so a config naming a Slack-only mode goes
#: silent rather than becoming permissive.
PUMBLE_ACTIVATIONS = frozenset({ACTIVATION_ALWAYS, ACTIVATION_MENTION, ACTIVATION_OFF})


def _pumble_activation(raw: object) -> str:
    """Coerce one Pumble activation mode, defaulting to ``always``.

    Used for ``pumble.dm_activation``, where the subject is a DIRECT conversation:
    a DM is unambiguously addressed to the bot, so answering everything is the
    right default and the quiet modes are the opt-in.

    Anything unrecognised -- including a Slack-only mode like ``observe`` -- falls
    to ``mention`` rather than to the default, because a config naming a mode this
    channel cannot honour should go QUIET, never permissive.
    """
    if not isinstance(raw, str):
        return ACTIVATION_ALWAYS
    value = raw.strip()
    if not value:
        return ACTIVATION_ALWAYS
    return value if value in PUMBLE_ACTIVATIONS else ACTIVATION_MENTION


def _pumble_channel_activation(raw: object) -> dict[str, str]:
    """Coerce the per-conversation activation map, dropping unusable entries.

    A non-mapping, a non-string key, or a blank id is dropped outright: a
    malformed entry must not resolve to a permissive mode for some other
    conversation. A recognised-but-unsupported MODE is kept as an entry and
    coerced quiet by ``_pumble_activation``, so the operator's intent to say
    something about that conversation survives even when the word does not.
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        conversation_id = key.strip()
        if conversation_id:
            out[conversation_id] = _pumble_activation(value)
    return out


@dataclass
class PumbleConfig:
    enabled: bool = field(
        default=False,
        metadata=_meta(
            "Enabled",
            "Enable the Pumble channel (app WebSocket). Requires PUMBLE_APP_ID, "
            "PUMBLE_APP_KEY and PUMBLE_ACCESS_TOKEN environment variables to be set.",
            tags=["pumble"],
        ),
    )
    app_id: str = field(
        default="",
        metadata=_meta(
            "App ID",
            "Pumble app id, from the app you created in your workspace. Also "
            "readable from the PUMBLE_APP_ID environment variable, which is the "
            "recommended home.",
            tags=["pumble"],
        ),
    )
    allowed_user_ids: list[str] = field(
        default_factory=list,
        metadata=_meta(
            "Allowed User IDs",
            "Pumble user ids allowed to drive a turn (deny-by-default: an empty "
            "list authorises nobody). An installed app is reachable by everyone in "
            "the workspace, so this list is what keeps it owner-only.",
            tags=["pumble"],
        ),
    )
    dm_activation: str = field(
        default=ACTIVATION_ALWAYS,
        metadata=_meta(
            "DM Activation",
            "How a DIRECT conversation is handled. A DM is unambiguously addressed "
            "to the bot, so the default answers everything in it.",
            # sorted(), NOT list(): PUMBLE_ACTIVATIONS is a frozenset, whose
            # iteration order varies with the process hash seed. Passing it raw
            # made config-baseline.json differ between runs and its parity gate
            # fail with an identical entry count.
            enum=sorted(PUMBLE_ACTIVATIONS),
            tags=["pumble"],
        ),
    )
    channel_activation: dict[str, str] = field(
        default_factory=dict,
        metadata=_meta(
            "Channel Activation",
            "Per-conversation override, keyed by Pumble conversation id. Any "
            "conversation not listed here that is NOT a direct message defaults to "
            "'mention', so the bot stays quiet in a shared channel until it is "
            "addressed. Set 'always' to opt one channel into answering everything.",
            tags=["pumble"],
        ),
    )
    soft_threshold_pct: int = field(
        default=80,
        metadata=_meta(
            "Soft Context Threshold %",
            "When a conversation's context passes this, prompt the user to /compact "
            "or /new instead of auto-compacting.",
            tags=["pumble"],
        ),
    )
    hard_threshold_pct: int = field(
        default=95,
        metadata=_meta(
            "Hard Context Threshold %",
            "Force a compaction when context reaches this so the window never overflows.",
            tags=["pumble"],
        ),
    )
    session_folder: str = field(
        default="",
        metadata=_meta(
            "Session Folder",
            "Optional sidebar folder for sessions that start on this channel. "
            "Empty (the default) leaves them unfiled; any other value is the "
            "folder name, created when these settings are saved and marked with "
            "the channel's brand mark. A configured folder that no longer exists "
            "leaves conversations unfiled until the next save recreates it.",
            tags=["pumble"],
        ),
    )

    def __post_init__(self) -> None:
        # Shared normalization: clamp both thresholds and guarantee soft <= hard
        # so a misconfig cannot make the soft nudge unreachable.
        self.soft_threshold_pct, self.hard_threshold_pct = _normalize_threshold_pair(
            self.soft_threshold_pct, self.hard_threshold_pct
        )
