"""Pumble channel for Kiro Crew via the Pumble app WebSocket + REST API.

DM- and channel-focused. Inbound rides a raw WebSocket whose URL is issued per
connection by a REST handshake; outbound is ordinary REST. Reuses the existing
session machinery (SessionManager / TurnDriver) — this package only does Pumble
I/O and maps it onto the channel-neutral ``messaging`` contract.
"""

from __future__ import annotations
