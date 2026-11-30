"""Tests for the Pumble config API (loopback gate, threshold round-trip, masking).

Mirrors ``test_feishu_config_handlers.py`` — Pumble has the same two-credential
shape (a primary secret + a second secret, both env-only) plus a non-secret
``app_id`` — and adds what ITEMS C+D turned on:

* ``hard_threshold_pct`` survives a GET -> PUT round-trip (it used to be returned
  by GET but never accepted by PUT, so a client that echoed GET back on PUT
  silently dropped it);
* an inverted ``soft > hard`` pair is refused with the ``threshold_pct_inverted``
  error code (the codes are the contract; the prose is advisory);
* GET masks the two secrets, returns ``app_id`` in full, and reports
  ``read_only`` for a non-loopback request.

Isolation: these handlers write ``.env`` and ``config.json``. Every test pins
``loader.env_path`` / ``loader.config_path`` at ``tmp_path`` and stubs
``is_direct_local_request``, so nothing touches the real data home.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from aiohttp.test_utils import make_mocked_request

import kiro_crew.config.loader as loader
from kiro_crew.secrets import SecretVault


def _vault_value(env: Path, key: str) -> str | None:
    """The vault secret a channel save stored beside *env* under *key*."""
    stored = SecretVault(env.parent).get(key)
    return stored.reveal() if stored is not None else None


APP_ID = "app-abc123"
APP_KEY = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcd"  # PUMBLE_APP_KEY (secret)
ACCESS_TOKEN = "tok-ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210zyxw"  # PUMBLE_ACCESS_TOKEN (secret)
USER_ID = "user-000111"
USER_ID_2 = "user-222333"


def _client_put(mod, monkeypatch, tmp_path, body):
    """Run a save over a real TestClient with paths isolated to tmp_path."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    env = tmp_path / ".env"
    if not env.exists():
        env.write_text("", encoding="utf-8")
    monkeypatch.setattr(loader, "env_path", lambda: env)
    monkeypatch.setattr(loader, "config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(mod, "is_direct_local_request", lambda req: True)

    async def _run():
        app = web.Application()
        app["state"] = type("S", (), {})()
        app.router.add_put("/api/pumble/config", mod.api_pumble_config_save)
        async with TestClient(TestServer(app)) as client:
            resp = await client.put("/api/pumble/config", json=body)
            return resp.status, await resp.json()

    return asyncio.run(_run()), env


def _get_config(mod, monkeypatch, tmp_path, *, loopback: bool = True) -> tuple[int, dict]:
    """Run the Pumble config GET over a real TestClient."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setattr(loader, "env_path", lambda: tmp_path / ".env")
    monkeypatch.setattr(loader, "config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(mod, "is_direct_local_request", lambda req: loopback)

    async def _run():
        app = web.Application()
        app["state"] = type("S", (), {})()
        app.router.add_get("/api/pumble/config", mod.api_pumble_config_get)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/api/pumble/config")
            return resp.status, await resp.json()

    return asyncio.run(_run())


def test_save_denies_non_loopback(monkeypatch) -> None:
    """Config writes are loopback-only: remote sessions are read-only."""
    import kiro_crew.dashboard.handlers.messaging as mod

    monkeypatch.setattr(mod, "is_direct_local_request", lambda req: False)
    req = make_mocked_request(
        "PUT",
        "/api/pumble/config",
        payload=b'{"bot_token": "planted-secret-value"}',
        headers={"Content-Type": "application/json"},
    )
    resp = asyncio.run(mod.api_pumble_config_save(req))
    assert resp.status == 403
    assert json.loads(resp.body.decode())["code"] == "remote_read_only"


def test_hard_threshold_survives_get_then_put(tmp_path: Path, monkeypatch) -> None:
    """A client that echoes GET back on PUT must not silently drop hard_threshold_pct.

    Before ITEM C the PUT read soft_threshold_pct but never hard_threshold_pct, so
    a round-trip left it editable only by hand in config.json. Simulate the client
    round-trip: seed config, GET it, then PUT the values GET returned with a change
    to hard, and assert it persisted.
    """
    import kiro_crew.dashboard.handlers.messaging as mod

    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"pumble": {"soft_threshold_pct": 70, "hard_threshold_pct": 90}}),
        encoding="utf-8",
    )
    _status, got = _get_config(mod, monkeypatch, tmp_path)
    assert got["soft_threshold_pct"] == 70
    assert got["hard_threshold_pct"] == 90

    # Echo GET back, bumping only hard — the exact GET->PUT round-trip.
    status_body, _env = _client_put(
        mod,
        monkeypatch,
        tmp_path,
        {"soft_threshold_pct": got["soft_threshold_pct"], "hard_threshold_pct": 92},
    )
    status, body = status_body
    assert status == 200
    assert body["ok"] is True
    out = json.loads(cfg.read_text(encoding="utf-8"))["pumble"]
    assert out["hard_threshold_pct"] == 92
    assert out["soft_threshold_pct"] == 70


def test_save_rejects_inverted_threshold_pair(tmp_path: Path, monkeypatch) -> None:
    """soft > hard is refused with the threshold_pct_inverted code, nothing written.

    The code is the contract (copied from the Teams save); the prose is advisory.
    """
    import kiro_crew.dashboard.handlers.messaging as mod

    status_body, _env = _client_put(
        mod,
        monkeypatch,
        tmp_path,
        {"soft_threshold_pct": 95, "hard_threshold_pct": 80},
    )
    status, body = status_body
    assert status == 400
    assert body["code"] == "threshold_pct_inverted"
    # Fails before any write: the config file is never created.
    assert not (tmp_path / "config.json").exists()


def test_save_rejects_inverted_pair_against_a_stored_counterpart(
    tmp_path: Path, monkeypatch
) -> None:
    """The pair check uses the STORED counterpart when only one side is sent.

    Sending soft=97 alone, against a stored hard=90, is still an inverted pair and
    must be refused — the effective-value check, not just a both-sides-present one.
    """
    import kiro_crew.dashboard.handlers.messaging as mod

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"pumble": {"hard_threshold_pct": 90}}), encoding="utf-8")
    status_body, _env = _client_put(mod, monkeypatch, tmp_path, {"soft_threshold_pct": 97})
    status, body = status_body
    assert status == 400
    assert body["code"] == "threshold_pct_inverted"
    # Untouched — the stored hard is preserved.
    assert json.loads(cfg.read_text(encoding="utf-8"))["pumble"]["hard_threshold_pct"] == 90


def test_get_masks_secrets_returns_app_id_in_full_and_reports_state(
    tmp_path: Path, monkeypatch
) -> None:
    """GET never returns either raw secret, returns app_id in full, reports liveness."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    import kiro_crew.dashboard.handlers.messaging as mod

    env = tmp_path / ".env"
    env.write_text(
        f"PUMBLE_APP_ID={APP_ID}\n"
        f"PUMBLE_APP_KEY={APP_KEY}\n"
        f"PUMBLE_ACCESS_TOKEN={ACCESS_TOKEN}\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"pumble": {"enabled": True, "allowed_user_ids": [USER_ID]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "env_path", lambda: env)
    monkeypatch.setattr(loader, "config_path", lambda: cfg_path)
    monkeypatch.setattr(mod, "is_direct_local_request", lambda req: True)
    monkeypatch.delenv("PUMBLE_APP_ID", raising=False)
    monkeypatch.delenv("PUMBLE_APP_KEY", raising=False)
    monkeypatch.delenv("PUMBLE_ACCESS_TOKEN", raising=False)

    class _State:
        pumble_connected = False
        pumble_connect_error = "handshake refused: bad token"

    async def _run():
        app = web.Application()
        app["state"] = _State()
        app.router.add_get("/api/pumble/config", mod.api_pumble_config_get)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/api/pumble/config")
            return resp.status, await resp.json()

    status, body = asyncio.run(_run())
    assert status == 200
    serialized = json.dumps(body)
    # Both secrets MASKED and never in the clear anywhere in the response.
    assert body["bot_token_set"] is True and body["bot_id_set"] is True
    assert ACCESS_TOKEN not in serialized
    assert APP_KEY not in serialized
    # app_id is an identifier, not a secret — returned in full.
    assert body["app_id"] == APP_ID
    assert body["read_only"] is False
    assert body["connected"] is False
    assert "handshake refused" in body["connect_error"]
    assert body["allowed_user_ids"] == [USER_ID]


def test_get_reports_read_only_for_a_non_loopback_request(tmp_path: Path, monkeypatch) -> None:
    """A remote/tunneled session gets read_only=true so the UI disables editing."""
    import kiro_crew.dashboard.handlers.messaging as mod

    status, body = _get_config(mod, monkeypatch, tmp_path, loopback=False)
    assert status == 200
    assert body["read_only"] is True


def test_save_persists_thresholds_and_syncs_secrets(tmp_path: Path, monkeypatch) -> None:
    """A valid save vaults both secrets, references them from .env, and lands the
    thresholds in config.json.

    Both are channel secrets (``VAULT_CHANNEL_CREDENTIAL_KEYS``), so the ``.env``
    line is a ``secret://`` reference and the token itself sits in the vault.
    """
    import os

    import kiro_crew.dashboard.handlers.messaging as mod

    monkeypatch.delenv("PUMBLE_APP_KEY", raising=False)
    monkeypatch.delenv("PUMBLE_ACCESS_TOKEN", raising=False)
    status_body, env = _client_put(
        mod,
        monkeypatch,
        tmp_path,
        {
            "bot_token": ACCESS_TOKEN,  # primary slot = access token
            "bot_id": APP_KEY,  # second slot = app key
            "enabled": True,
            "allowed_user_ids": [USER_ID, USER_ID_2],
            "soft_threshold_pct": 75,
            "hard_threshold_pct": 90,
        },
    )
    status, body = status_body
    assert status == 200
    assert body["restart_required"] is True
    env_text = env.read_text(encoding="utf-8")
    assert "PUMBLE_ACCESS_TOKEN=secret://PUMBLE_ACCESS_TOKEN" in env_text
    assert "PUMBLE_APP_KEY=secret://PUMBLE_APP_KEY" in env_text
    assert ACCESS_TOKEN not in env_text and APP_KEY not in env_text
    assert _vault_value(env, "PUMBLE_ACCESS_TOKEN") == ACCESS_TOKEN
    assert _vault_value(env, "PUMBLE_APP_KEY") == APP_KEY
    if os.name != "nt":
        assert (env.stat().st_mode & 0o077) == 0
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))["pumble"]
    assert cfg["enabled"] is True
    assert cfg["allowed_user_ids"] == [USER_ID, USER_ID_2]
    assert cfg["soft_threshold_pct"] == 75
    assert cfg["hard_threshold_pct"] == 90


def test_save_accepts_a_realistically_long_jwt_access_token(tmp_path: Path, monkeypatch) -> None:
    """A real Pumble access token is an RSA256 JWT, and it is LONG.

    The regression: the length guard was set to 512 by analogy with the opaque
    ``xoxb-``-style tokens other channels use, and a real credential measured
    ~1100 characters -- so pasting a valid token into the panel was refused with
    "access token is implausibly long" and the channel could not be configured
    from the UI at all.

    The length is not a fixed property of the credential, which is why the bound
    has to be generous rather than merely bigger: an RSA signature alone is 342
    base64url chars at 2048-bit and 683 at 4096-bit, and the payload's
    granted-scope claim GROWS as the app is granted more scopes. This asserts a
    token comfortably past the old ceiling is accepted and lands in the vault
    intact -- not truncated, which would be a silently broken credential.
    """
    import kiro_crew.dashboard.handlers.messaging as mod

    monkeypatch.delenv("PUMBLE_ACCESS_TOKEN", raising=False)
    # Shaped like the real thing (three base64url segments), sized past the old
    # 512 cap and past the ~1100 a live token measured.
    long_jwt = f"eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.{'a' * 700}.{'b' * 683}"
    assert len(long_jwt) > 1100, "fixture must exceed a real token's measured length"

    status_body, env = _client_put(
        mod,
        monkeypatch,
        tmp_path,
        {
            "bot_token": long_jwt,
            "enabled": True,
            "allowed_user_ids": [USER_ID],
        },
    )
    status, _body = status_body
    assert status == 200, "a legitimate JWT access token must not be refused as too long"
    assert "PUMBLE_ACCESS_TOKEN=secret://PUMBLE_ACCESS_TOKEN" in env.read_text(encoding="utf-8")
    assert _vault_value(env, "PUMBLE_ACCESS_TOKEN") == long_jwt


def test_save_still_refuses_a_credential_past_the_absurdity_bound(
    tmp_path: Path, monkeypatch
) -> None:
    """The guard still exists: it is an absurdity check, not a removed check.

    Raising a bound to fix a false rejection invites deleting it outright, which
    would let a pasted file through into ``.env``. This pins that the ceiling is
    still enforced.
    """
    import kiro_crew.dashboard.handlers.messaging as mod

    monkeypatch.delenv("PUMBLE_ACCESS_TOKEN", raising=False)
    status_body, _env = _client_put(
        mod,
        monkeypatch,
        tmp_path,
        {
            "bot_token": "x" * (mod._PUMBLE_CREDENTIAL_MAX_CHARS + 1),
            "enabled": True,
            "allowed_user_ids": [USER_ID],
        },
    )
    status, body = status_body
    assert status == 400
    assert body["code"] == "credential_too_long"
