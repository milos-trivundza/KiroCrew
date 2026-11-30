"""Drift guard: every registered messaging channel must appear in the four
per-channel maps that mirror the channel roster.

Adding a channel to the registry (see ``kiro_crew.channels`` and
``test/test_channel_registry.py``) is not enough — several maps scattered across
the codebase are keyed by the channel's namespace and must gain an entry too, or
the channel silently degrades:

* ``sel`` audit source vocabulary — a ``<channel>:...`` session key otherwise
  falls through to the historical Slack default, so its tool approvals and
  permission decisions are audited as SLACK events.
* ``security_posture._AUDIT_SURFACE_DETAIL`` — an audit source with no gloss
  renders a bare row (and the sibling pinned test in ``test_security_posture``
  fails).
* ``context`` runtime display / resolution — the agent's injected context
  otherwise tells the model the turn is running on Slack.
* ``dashboard.channel_folders.CHANNEL_CONFIG_SECTIONS`` — a missing entry makes
  ``configured_folder_name`` always return ``""``, so the Session Folder the
  panel offers and persists is created but never filed into.
* ``dashboard.channel_slots._CHANNEL_LABELS`` — a missing entry displays an
  untitled session as the generic "Channel" instead of the channel's name.

The expected channel set is DERIVED FROM THE REGISTRY, never hardcoded here —
hardcoding a list is the exact bug this guard exists to prevent, because a
hardcoded list drifts in lockstep with the omission it is meant to catch. So a
future channel added to ``builtin_channel_descriptors`` (and nowhere else) makes
this test fail until the four maps are updated.

Where a map legitimately does NOT cover every channel, that gap is encoded as an
explicit, documented waiver below rather than by weakening the assertion.
"""

from __future__ import annotations

import pytest

from kiro_crew import context as context_mod
from kiro_crew import security_posture
from kiro_crew import sel as sel_mod
from kiro_crew.channels import builtin_channel_descriptors
from kiro_crew.dashboard import channel_folders, channel_slots
from kiro_crew.messaging import registry


def _registered_channels() -> frozenset[str]:
    """The messaging channels the registry actually knows about.

    Derived from ``builtin_channel_descriptors`` — the single roster every
    channel is added to — via ``governed_members``, which is the same path
    ``test_channel_registry.py`` enumerates the roster through. This is the
    authority the four maps below are checked against; nothing in this file
    restates a channel name.
    """
    return frozenset(registry.governed_members(builtin_channel_descriptors()))


# ── Documented waivers ────────────────────────────────────────────────────────
#
# A waiver is an EXPLICIT statement that one map legitimately does not cover one
# channel, with the reason. It is NOT a way to silence a genuine omission — each
# entry has to be justified against how that channel actually reaches the map.
#
# There are currently NO waivers: every registered channel carries a real
# session-key namespace (``{channel}:...`` / ``{channel}_...``), so it can be
# audited (sel), displayed (context), filed (channel_folders) and labelled
# (channel_slots), and every one of the four maps is expected to cover all of
# them. The structure is kept so a future channel that genuinely cannot appear
# in one map (e.g. a transport with no per-channel config section) is recorded
# here with its reason rather than by weakening an assertion below.
#
# Shape: {map_name: {channel: reason}}.
_WAIVERS: dict[str, dict[str, str]] = {
    "sel._AUDIT_SOURCES": {},
    "security_posture._AUDIT_SURFACE_DETAIL": {},
    "context._RUNTIME_DISPLAY": {},
    "channel_folders.CHANNEL_CONFIG_SECTIONS": {},
    "channel_slots._CHANNEL_LABELS": {},
}


def _expected(map_name: str) -> frozenset[str]:
    """Registered channels this map must cover, minus its documented waivers."""
    return _registered_channels() - set(_WAIVERS[map_name])


def test_the_registry_is_non_empty_so_this_guard_is_not_vacuous() -> None:
    """A guard that derives from an empty set proves nothing."""
    channels = _registered_channels()
    assert len(channels) >= 10, channels
    # And the channel this PR added is actually registered, so the guard is
    # exercised against a real recent addition rather than only legacy ones.
    assert "pumble" in channels


def test_sel_audit_source_vocabulary_covers_every_channel() -> None:
    """Every registered channel is an audited source, AND _infer_source maps a
    ``<channel>:`` key to it rather than to the Slack fallback."""
    audit_sources = set(sel_mod.audit_sources())
    for channel in sorted(_expected("sel._AUDIT_SOURCES")):
        assert channel in audit_sources, (
            f"{channel!r} is a registered channel but not in sel._AUDIT_SOURCES — "
            "its tool approvals would be audited as Slack events"
        )
        assert sel_mod._infer_source(f"{channel}:1") == channel, channel


def test_security_posture_gloss_covers_every_channel() -> None:
    """Every registered channel has a human gloss in the posture detail map."""
    for channel in sorted(_expected("security_posture._AUDIT_SURFACE_DETAIL")):
        assert channel in security_posture._AUDIT_SURFACE_DETAIL, (
            f"{channel!r} is a registered channel but has no _AUDIT_SURFACE_DETAIL "
            "gloss — its Settings > Security row would render bare"
        )


def test_context_runtime_display_and_resolution_cover_every_channel() -> None:
    """Every registered channel has a runtime display name AND resolves from a
    ``<channel>:`` session key rather than defaulting to Slack."""
    for channel in sorted(_expected("context._RUNTIME_DISPLAY")):
        assert channel in context_mod._RUNTIME_DISPLAY, (
            f"{channel!r} is a registered channel but not in context._RUNTIME_DISPLAY "
            "— the injected context would tell the model the turn is on Slack"
        )
        assert context_mod._resolve_runtime_source(f"{channel}:1") == channel, channel


def test_channel_config_sections_cover_every_channel() -> None:
    """Every registered channel maps to a config section, so its Session Folder
    setting resolves instead of always returning ''."""
    for channel in sorted(_expected("channel_folders.CHANNEL_CONFIG_SECTIONS")):
        assert channel in channel_folders.CHANNEL_CONFIG_SECTIONS, (
            f"{channel!r} is a registered channel but not in CHANNEL_CONFIG_SECTIONS "
            "— configured_folder_name would always return '' and its folder would "
            "stay permanently empty"
        )


def test_channel_labels_cover_every_channel() -> None:
    """Every registered channel has a display label, so an untitled session shows
    the channel name instead of the generic 'Channel'."""
    for channel in sorted(_expected("channel_slots._CHANNEL_LABELS")):
        assert channel in channel_slots._CHANNEL_LABELS, (
            f"{channel!r} is a registered channel but not in _CHANNEL_LABELS — an "
            "untitled session would display as 'Channel' instead of its name"
        )


@pytest.mark.parametrize("map_name", sorted(_WAIVERS))
def test_no_waiver_covers_an_unregistered_channel(map_name: str) -> None:
    """A waiver must name a REGISTERED channel.

    A waiver for a channel that no longer exists is dead weight that hides the
    fact the exemption is no longer needed — the same staleness this guard
    exists to catch, one level up.
    """
    channels = _registered_channels()
    for channel in _WAIVERS[map_name]:
        assert channel in channels, (
            f"waiver {map_name}:{channel!r} names a channel that is not registered — "
            "remove the stale waiver"
        )
