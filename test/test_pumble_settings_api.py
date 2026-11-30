"""Pumble settings API: every rejection code, the clear flags, rollback, folders.

``test_pumble_config_handlers.py`` pins the loopback gate, the threshold
round-trip and GET masking; this file covers the rest of
``dashboard/messaging_api/pumble_settings.py``, at parity with what
``test_feishu_config_handlers.py`` pins for Feishu:

* each validation rejection by its ``code`` (the contract) with nothing written;
* the set/clear contract for both secrets and the app id, the accidental
  ``KEY=value`` paste, and the legacy ``config.json`` ``pumble.app_id`` removal;
* a corrupt or non-object ``config.json`` answering ``config_corrupt``;
* a failed ``.env`` write rolling the config half back key by key, keeping a
  concurrent writer's edit, and a failed rollback being logged;
* the session folder reconciled through ``ensure_channel_folder`` only after a
  successful save;
* ``restart_required`` true only for a credential write;
* GET's ``configured`` computation and its app-id fallback.

Isolation: ``loader.env_path`` / ``loader.config_path`` point into ``tmp_path``,
the loopback check and SEL are replaced on the handler facade (whose globals the
owner module runs on), ``ensure_channel_folder`` is a recorder, and the three
credential env vars are registered with ``monkeypatch`` so the save's own
``os.environ`` update is undone at teardown.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import kiro_crew.config.loader as loader
import kiro_crew.dashboard.handlers.messaging as mod
from kiro_crew.secrets import SecretVault

APP_ID = "app-abc123"
APP_KEY = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcd"
ACCESS_TOKEN = "tok-ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210zyxw"
USER_ID = "user-000111"
_CRED_KEYS = ("PUMBLE_APP_ID", "PUMBLE_APP_KEY", "PUMBLE_ACCESS_TOKEN")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Isolate both stores and every process-global the handlers touch."""
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(loader, "env_path", lambda: env_file)
    monkeypatch.setattr(loader, "config_path", lambda: cfg_file)
    monkeypatch.setattr(mod, "is_direct_local_request", lambda req: True)
    # setenv-then-delenv RECORDS each key, so the save's own os.environ write is
    # undone at teardown (a bare delenv of an absent key records nothing).
    for key in _CRED_KEYS:
        monkeypatch.setenv(key, "placeholder")
        monkeypatch.delenv(key)

    audits: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod,
        "_sel",
        lambda: SimpleNamespace(log_api_access=lambda **kw: audits.append(kw)),
    )
    folders: list[tuple[str, str, bool]] = []

    async def _record_folder(state: Any, channel: str, name: str, relabel: bool = False) -> str:
        folders.append((channel, name, relabel))
        return "folder-id"

    monkeypatch.setattr(mod, "ensure_channel_folder", _record_folder)
    return SimpleNamespace(env=env_file, cfg=cfg_file, audits=audits, folders=folders, tmp=tmp_path)


def _seed_config(ns: SimpleNamespace, data: Any) -> None:
    ns.cfg.write_text(json.dumps(data), encoding="utf-8")


def _read_config(ns: SimpleNamespace) -> dict:
    return json.loads(ns.cfg.read_text(encoding="utf-8"))


def _vault(ns: SimpleNamespace, key: str) -> str | None:
    stored = SecretVault(ns.env.parent).get(key)
    return stored.reveal() if stored is not None else None


def _run(
    method: str,
    body: Any = None,
    *,
    raw: bytes | None = None,
    state: Any = "default",
) -> tuple[int, Any]:
    """One request over a real TestClient (loopback, port 0)."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def _go() -> tuple[int, Any]:
        app = web.Application()
        if state is not None:
            app["state"] = type("S", (), {})() if state == "default" else state
        app.router.add_get("/api/pumble/config", mod.api_pumble_config_get)
        app.router.add_put("/api/pumble/config", mod.api_pumble_config_save)
        async with TestClient(TestServer(app)) as client:
            if method == "GET":
                resp = await client.get("/api/pumble/config")
            elif raw is not None:
                resp = await client.put(
                    "/api/pumble/config",
                    data=raw,
                    headers={"Content-Type": "application/json"},
                )
            else:
                resp = await client.put("/api/pumble/config", json=body)
            try:
                payload = await resp.json()
            except Exception:
                payload = await resp.text()
            return resp.status, payload

    return asyncio.run(_go())


def _put(body: Any = None, **kw: Any) -> tuple[int, Any]:
    return _run("PUT", body, **kw)


def _get(**kw: Any) -> tuple[int, Any]:
    return _run("GET", **kw)


# ── Rejections ───────────────────────────────────────────────────────────


class TestRejections:
    def test_invalid_json(self, env: SimpleNamespace) -> None:
        status, body = _put(raw=b"{not json")
        assert (status, body["code"]) == (400, "invalid_json")
        assert [a["outcome"] for a in env.audits] == ["denied"]
        assert env.audits[0]["operation"] == "pumble.config.update"
        assert not env.cfg.exists()

    @pytest.mark.parametrize("payload", [[1, 2], "text", 7, None])
    def test_body_not_object(self, env: SimpleNamespace, payload: Any) -> None:
        status, body = _put(raw=json.dumps(payload).encode())
        assert (status, body["code"]) == (400, "body_not_object")

    @pytest.mark.parametrize(
        ("payload", "code"),
        [
            ({"bot_token_clear": "yes"}, "clear_flag_not_bool"),
            ({"bot_id_clear": 1}, "clear_flag_not_bool"),
            ({"app_id_clear": "true"}, "clear_flag_not_bool"),
            ({"bot_token": "has space"}, "credential_whitespace"),
            ({"bot_id": "tab\there"}, "credential_whitespace"),
            ({"bot_id": "k" * 4097}, "credential_too_long"),
            ({"app_id": "app id"}, "credential_whitespace"),
            ({"app_id": "a" * 257}, "credential_too_long"),
            ({"enabled": "true"}, "flag_not_bool"),
            ({"enabled": 1}, "flag_not_bool"),
            ({"allowed_user_ids": "u1,u2"}, "ids_not_list"),
            ({"allowed_user_ids": None}, "ids_not_list"),
            ({"allowed_user_ids": ["has space"]}, "invalid_id"),
            ({"allowed_user_ids": ["u" * 129]}, "invalid_id"),
            ({"soft_threshold_pct": 0}, "soft_threshold_pct_invalid"),
            ({"soft_threshold_pct": 101}, "soft_threshold_pct_invalid"),
            ({"soft_threshold_pct": True}, "soft_threshold_pct_invalid"),
            ({"soft_threshold_pct": "80"}, "soft_threshold_pct_invalid"),
            ({"hard_threshold_pct": 150}, "hard_threshold_pct_invalid"),
            ({"hard_threshold_pct": 50.5}, "hard_threshold_pct_invalid"),
            ({"soft_threshold_pct": 90, "hard_threshold_pct": 85}, "threshold_pct_inverted"),
            ({"session_folder": "a/b"}, "invalid_session_folder"),
            ({"session_folder": "a\\b"}, "invalid_session_folder"),
            ({"session_folder": 12}, "invalid_session_folder"),
            ({"session_folder": "line\nbreak"}, "invalid_session_folder"),
        ],
    )
    def test_each_rejection_code_writes_nothing(
        self, env: SimpleNamespace, payload: dict, code: str
    ) -> None:
        _seed_config(env, {"other": {"keep": True}})
        before = env.cfg.read_text(encoding="utf-8")
        status, body = _put(payload)
        assert status == 400
        assert body["code"] == code
        assert isinstance(body["error"], str) and body["error"]
        # Nothing committed to either store.
        assert env.cfg.read_text(encoding="utf-8") == before
        assert env.env.read_text(encoding="utf-8") == ""
        assert [a["outcome"] for a in env.audits] == ["denied"]
        assert env.folders == []

    def test_inverted_against_a_stored_soft(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"soft_threshold_pct": 85}})
        status, body = _put({"hard_threshold_pct": 80})
        assert (status, body["code"]) == (400, "threshold_pct_inverted")

    def test_a_rejected_field_after_a_valid_secret_writes_no_secret(
        self, env: SimpleNamespace
    ) -> None:
        status, body = _put({"bot_token": ACCESS_TOKEN, "enabled": "nope"})
        assert (status, body["code"]) == (400, "flag_not_bool")
        assert env.env.read_text(encoding="utf-8") == ""
        assert _vault(env, "PUMBLE_ACCESS_TOKEN") is None

    def test_remote_read_only_is_403_and_audited(
        self, env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mod, "is_direct_local_request", lambda req: False)
        status, body = _put({"enabled": True})
        assert (status, body["code"]) == (403, "remote_read_only")
        assert [a["outcome"] for a in env.audits] == ["denied"]
        assert not env.cfg.exists()


class TestCorruptConfig:
    def test_non_object_top_level_is_config_corrupt(self, env: SimpleNamespace) -> None:
        env.cfg.write_text("[]", encoding="utf-8")
        status, body = _put({"enabled": True})
        assert (status, body["code"]) == (500, "config_corrupt")
        assert env.cfg.read_text(encoding="utf-8") == "[]"
        assert [a["outcome"] for a in env.audits] == ["denied"]

    def test_unparseable_config_is_config_corrupt(self, env: SimpleNamespace) -> None:
        env.cfg.write_text("{broken", encoding="utf-8")
        status, body = _put({"enabled": True})
        assert (status, body["code"]) == (500, "config_corrupt")
        assert env.cfg.read_text(encoding="utf-8") == "{broken"

    def test_a_config_read_error_at_commit_is_config_corrupt(
        self, env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The file turned unreadable between validation and the locked write."""

        def _unreadable(*_a: Any, **_kw: Any) -> dict:
            raise loader.ConfigReadError("became unreadable")

        monkeypatch.setattr(loader, "update_config_locked", _unreadable)
        status, body = _put({"enabled": True, "bot_token": ACCESS_TOKEN})
        assert (status, body["code"]) == (500, "config_corrupt")
        # The credential half never ran.
        assert env.env.read_text(encoding="utf-8") == ""

    def test_a_non_object_pumble_section_is_replaced(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": "junk", "other": 1})
        status, body = _put({"enabled": True})
        assert status == 200, body
        out = _read_config(env)
        assert out["pumble"] == {"enabled": True}
        assert out["other"] == 1


# ── Secrets and the app id ───────────────────────────────────────────────


class TestCredentials:
    def test_env_line_paste_is_stripped_for_each_secret(self, env: SimpleNamespace) -> None:
        status, body = _put(
            {
                "bot_token": f"  PUMBLE_ACCESS_TOKEN= {ACCESS_TOKEN} ",
                "bot_id": f"PUMBLE_APP_KEY={APP_KEY}",
            }
        )
        assert status == 200, body
        assert _vault(env, "PUMBLE_ACCESS_TOKEN") == ACCESS_TOKEN
        assert _vault(env, "PUMBLE_APP_KEY") == APP_KEY
        assert body["restart_required"] is True

    def test_blank_and_non_string_secrets_are_ignored(self, env: SimpleNamespace) -> None:
        status, body = _put({"bot_token": "   ", "bot_id": 12345, "app_id": ""})
        assert status == 200, body
        assert env.env.read_text(encoding="utf-8") == ""
        # Nothing staged anywhere: no restart owed.
        assert body["restart_required"] is False
        assert env.audits[-1]["outcome"] == "ok"
        assert env.audits[-1]["resources"] == ""

    def test_a_paste_of_only_the_key_name_is_ignored(self, env: SimpleNamespace) -> None:
        status, body = _put({"bot_token": "PUMBLE_ACCESS_TOKEN="})
        assert status == 200, body
        assert env.env.read_text(encoding="utf-8") == ""

    @pytest.mark.parametrize(
        ("clear_key", "cred_key"),
        [("bot_token_clear", "PUMBLE_ACCESS_TOKEN"), ("bot_id_clear", "PUMBLE_APP_KEY")],
    )
    def test_clear_removes_the_secret_and_wins_over_a_value(
        self, env: SimpleNamespace, clear_key: str, cred_key: str
    ) -> None:
        status, _ = _put({"bot_token": ACCESS_TOKEN, "bot_id": APP_KEY})
        assert status == 200
        assert f"{cred_key}=" in env.env.read_text(encoding="utf-8")

        field = "bot_token" if clear_key == "bot_token_clear" else "bot_id"
        status, body = _put({clear_key: True, field: "ignored-new-value"})
        assert status == 200, body
        text = env.env.read_text(encoding="utf-8")
        assert f"{cred_key}=" not in text
        assert "ignored-new-value" not in text
        assert body["restart_required"] is True
        assert cred_key in env.audits[-1]["resources"]

    def test_clear_false_is_accepted_and_the_value_is_used(self, env: SimpleNamespace) -> None:
        status, body = _put({"bot_token_clear": False, "bot_token": ACCESS_TOKEN})
        assert status == 200, body
        assert _vault(env, "PUMBLE_ACCESS_TOKEN") == ACCESS_TOKEN

    def test_app_id_is_written_with_env_line_paste_stripped(self, env: SimpleNamespace) -> None:
        status, body = _put({"app_id": f" PUMBLE_APP_ID={APP_ID} "})
        assert status == 200, body
        assert body["restart_required"] is True
        creds = loader.KiroCrewConfig.load().load_credentials(propagate=False)
        assert creds.get("PUMBLE_APP_ID") == APP_ID

    def test_app_id_set_removes_the_legacy_config_copy(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"app_id": "legacy-id", "enabled": True}})
        status, body = _put({"app_id": APP_ID})
        assert status == 200, body
        out = _read_config(env)["pumble"]
        assert not out.get("app_id")
        assert out["enabled"] is True
        resources = env.audits[-1]["resources"].split(",")
        assert "legacy_app_id_removed" in resources
        assert "PUMBLE_APP_ID" in resources

    def test_app_id_clear_removes_env_and_legacy_copies(self, env: SimpleNamespace) -> None:
        env.env.write_text(f"PUMBLE_APP_ID={APP_ID}\n", encoding="utf-8")
        _seed_config(env, {"pumble": {"app_id": "legacy-id"}})
        status, body = _put({"app_id_clear": True, "app_id": "ignored"})
        assert status == 200, body
        assert "PUMBLE_APP_ID" not in env.env.read_text(encoding="utf-8")
        assert not _read_config(env)["pumble"].get("app_id")
        status, got = _get()
        assert got["app_id"] == ""

    def test_app_id_clear_without_a_legacy_copy_touches_no_config(
        self, env: SimpleNamespace
    ) -> None:
        env.env.write_text(f"PUMBLE_APP_ID={APP_ID}\n", encoding="utf-8")
        status, body = _put({"app_id_clear": True})
        assert status == 200, body
        assert not env.cfg.exists()
        assert env.audits[-1]["resources"] == "PUMBLE_APP_ID"


# ── Config fields and restart semantics ──────────────────────────────────


class TestConfigFields:
    def test_config_only_save_needs_no_restart(self, env: SimpleNamespace) -> None:
        status, body = _put(
            {
                "enabled": True,
                "allowed_user_ids": [USER_ID, f" {USER_ID} ", "", "user-2"],
                "soft_threshold_pct": 60,
                "hard_threshold_pct": 90,
            }
        )
        assert status == 200, body
        assert body == {"ok": True, "restart_required": False, "verify_warning": ""}
        out = _read_config(env)["pumble"]
        # Stripped, de-duplicated, blanks skipped, order kept.
        assert out["allowed_user_ids"] == [USER_ID, "user-2"]
        assert out["enabled"] is True
        assert (out["soft_threshold_pct"], out["hard_threshold_pct"]) == (60, 90)
        assert set(env.audits[-1]["resources"].split(",")) == {
            "enabled",
            "allowed_user_ids",
            "soft_threshold_pct",
            "hard_threshold_pct",
        }

    def test_unchanged_values_stage_nothing(self, env: SimpleNamespace) -> None:
        stored = {
            "pumble": {
                "enabled": True,
                "allowed_user_ids": [USER_ID],
                "soft_threshold_pct": 70,
                "hard_threshold_pct": 90,
                "session_folder": "",
            }
        }
        _seed_config(env, stored)
        status, body = _put(
            {
                "enabled": True,
                "allowed_user_ids": [USER_ID],
                "soft_threshold_pct": 70,
                "hard_threshold_pct": 90,
                "session_folder": "  ",
            }
        )
        assert status == 200, body
        assert body["restart_required"] is False
        assert env.audits[-1]["resources"] == ""
        assert _read_config(env) == stored

    def test_a_malformed_stored_list_is_repairable(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"allowed_user_ids": None}})
        status, body = _put({"allowed_user_ids": [USER_ID]})
        assert status == 200, body
        assert _read_config(env)["pumble"]["allowed_user_ids"] == [USER_ID]

    def test_an_empty_list_over_a_malformed_stored_value_is_a_noop(
        self, env: SimpleNamespace
    ) -> None:
        _seed_config(env, {"pumble": {"allowed_user_ids": "junk"}})
        status, _ = _put({"allowed_user_ids": []})
        assert status == 200
        assert _read_config(env)["pumble"]["allowed_user_ids"] == "junk"

    def test_a_stored_bool_threshold_falls_back_to_the_default(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"soft_threshold_pct": True, "hard_threshold_pct": True}})
        status, body = _put({"soft_threshold_pct": 80, "hard_threshold_pct": 95})
        assert status == 200, body
        # Both equal the defaults the guard falls back to: no change staged.
        out = _read_config(env)["pumble"]
        assert out["soft_threshold_pct"] is True and out["hard_threshold_pct"] is True

    def test_credential_plus_config_needs_a_restart(self, env: SimpleNamespace) -> None:
        status, body = _put({"enabled": True, "bot_token": ACCESS_TOKEN})
        assert status == 200, body
        assert body["restart_required"] is True


# ── Session folder ───────────────────────────────────────────────────────


class TestSessionFolder:
    def test_a_new_folder_is_created_and_relabelled(self, env: SimpleNamespace) -> None:
        status, body = _put({"session_folder": "  Pumble  "})
        assert status == 200, body
        assert _read_config(env)["pumble"]["session_folder"] == "Pumble"
        assert env.folders == [("pumble", "Pumble", True)]

    def test_an_existing_folder_is_ensured_without_relabel(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"session_folder": "Pumble"}})
        status, _ = _put({"enabled": True})
        assert status == 200
        assert env.folders == [("pumble", "Pumble", False)]

    def test_clearing_the_folder_ensures_nothing(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"session_folder": "Pumble"}})
        status, _ = _put({"session_folder": ""})
        assert status == 200
        assert _read_config(env)["pumble"]["session_folder"] == ""
        assert env.folders == []

    def test_a_non_string_stored_folder_is_not_created(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"session_folder": 123}})
        status, _ = _put({"enabled": True})
        assert status == 200
        assert env.folders == []

    def test_no_dashboard_state_skips_the_folder(self, env: SimpleNamespace) -> None:
        status, _ = _put({"session_folder": "Pumble"}, state=None)
        assert status == 200
        assert env.folders == []


# ── Rollback when the .env write fails ───────────────────────────────────


@pytest.fixture
def env_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom(_updates: dict) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(mod, "_write_env_off_loop", _boom)


class TestRollback:
    def test_failed_env_write_undoes_the_config_key_by_key(
        self, env: SimpleNamespace, env_write_fails: None
    ) -> None:
        _seed_config(
            env,
            {
                "pumble": {"enabled": False, "allowed_user_ids": ["a"], "custom": "keep"},
                "other": {"x": 1},
            },
        )
        status, _ = _put(
            {
                "enabled": True,
                "allowed_user_ids": ["a", "b"],
                "soft_threshold_pct": 70,
                "session_folder": "Pumble",
                "bot_token": ACCESS_TOKEN,
            }
        )
        assert status >= 500
        out = _read_config(env)
        # Pre-existing keys restored, newly-added keys removed, others untouched.
        assert out["pumble"] == {"enabled": False, "allowed_user_ids": ["a"], "custom": "keep"}
        assert out["other"] == {"x": 1}
        # No folder change from a save that reported failure, and no ok audit.
        assert env.folders == []
        assert all(a["outcome"] != "ok" for a in env.audits)

    def test_rollback_drops_a_section_the_save_created(
        self, env: SimpleNamespace, env_write_fails: None
    ) -> None:
        _seed_config(env, {"other": {"x": 1}})
        status, _ = _put({"enabled": True, "bot_token": ACCESS_TOKEN})
        assert status >= 500
        out = _read_config(env)
        assert "pumble" not in out
        assert out["other"] == {"x": 1}

    def test_a_credential_only_failure_has_nothing_to_roll_back(
        self, env: SimpleNamespace, env_write_fails: None
    ) -> None:
        status, _ = _put({"bot_token": ACCESS_TOKEN})
        assert status >= 500
        assert not env.cfg.exists()

    def test_rollback_keeps_a_concurrent_edit_it_does_not_own(
        self, env: SimpleNamespace, env_write_fails: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_config(env, {"pumble": {"enabled": False, "allowed_user_ids": ["a"]}})
        real_update = loader.update_config_locked
        injected: list[bool] = []

        def _foreign(data: dict) -> dict:
            data["pumble"]["allowed_user_ids"] = ["set-by-someone-else"]
            return data

        def _interleave(*a: Any, **kw: Any) -> Any:
            result = real_update(*a, **kw)
            section = result.get("pumble") if isinstance(result, dict) else None
            if (
                not injected
                and isinstance(section, dict)
                and section.get("allowed_user_ids") == ["a", "b"]
            ):
                injected.append(True)
                real_update(env.cfg, mutate=_foreign)
            return result

        monkeypatch.setattr(loader, "update_config_locked", _interleave)
        status, _ = _put(
            {"enabled": True, "allowed_user_ids": ["a", "b"], "bot_token": ACCESS_TOKEN}
        )
        assert status >= 500
        assert injected == [True]
        out = _read_config(env)["pumble"]
        assert out["enabled"] is False  # ours: reverted
        assert out["allowed_user_ids"] == ["set-by-someone-else"]  # theirs: kept

    def test_rollback_of_a_section_someone_replaced_is_a_noop(
        self, env: SimpleNamespace, env_write_fails: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_config(env, {"pumble": {"enabled": False}})
        real_update = loader.update_config_locked
        injected: list[bool] = []

        def _clobber(data: dict) -> dict:
            data["pumble"] = "replaced"
            return data

        def _interleave(*a: Any, **kw: Any) -> Any:
            result = real_update(*a, **kw)
            section = result.get("pumble") if isinstance(result, dict) else None
            if not injected and isinstance(section, dict) and section.get("enabled") is True:
                injected.append(True)
                real_update(env.cfg, mutate=_clobber)
            return result

        monkeypatch.setattr(loader, "update_config_locked", _interleave)
        status, _ = _put({"enabled": True, "bot_token": ACCESS_TOKEN})
        assert status >= 500
        assert _read_config(env)["pumble"] == "replaced"

    def test_a_failed_rollback_is_logged(
        self,
        env: SimpleNamespace,
        env_write_fails: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _seed_config(env, {"pumble": {"enabled": False}})
        real_update = loader.update_config_locked

        def _rollback_refused(*a: Any, **kw: Any) -> Any:
            if getattr(kw.get("mutate"), "__name__", "") == "_restore_pumble":
                raise OSError("disk gone")
            return real_update(*a, **kw)

        monkeypatch.setattr(loader, "update_config_locked", _rollback_refused)
        with caplog.at_level(logging.ERROR, logger=mod.logger.name):
            status, _ = _put({"enabled": True, "bot_token": ACCESS_TOKEN})
        assert status >= 500
        assert any("rollback failed" in r.getMessage() for r in caplog.records)
        # The config leads .env, which is exactly what the log line warns about.
        assert _read_config(env)["pumble"]["enabled"] is True


# ── GET ──────────────────────────────────────────────────────────────────


class TestGet:
    def _seed_creds(self, ns: SimpleNamespace, *, app_id: bool = True) -> None:
        lines = [f"PUMBLE_APP_KEY={APP_KEY}", f"PUMBLE_ACCESS_TOKEN={ACCESS_TOKEN}"]
        if app_id:
            lines.append(f"PUMBLE_APP_ID={APP_ID}")
        ns.env.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_configured_needs_every_part(self, env: SimpleNamespace) -> None:
        self._seed_creds(env)
        _seed_config(env, {"pumble": {"enabled": True, "allowed_user_ids": [USER_ID]}})
        status, body = _get()
        assert status == 200
        assert body["configured"] is True
        assert body["app_id"] == APP_ID
        assert body["bot_token_set"] is True and body["bot_id_set"] is True
        assert ACCESS_TOKEN not in json.dumps(body) and APP_KEY not in json.dumps(body)

    @pytest.mark.parametrize(
        "pumble",
        [
            {"enabled": True, "allowed_user_ids": []},
            {"enabled": False, "allowed_user_ids": [USER_ID]},
        ],
    )
    def test_not_configured_without_enabled_or_an_allow_list(
        self, env: SimpleNamespace, pumble: dict
    ) -> None:
        self._seed_creds(env)
        _seed_config(env, {"pumble": pumble})
        assert _get()[1]["configured"] is False

    def test_not_configured_without_secrets(self, env: SimpleNamespace) -> None:
        _seed_config(env, {"pumble": {"enabled": True, "allowed_user_ids": [USER_ID]}})
        body = _get()[1]
        assert body["configured"] is False
        assert body["bot_token_set"] is False and body["bot_id_set"] is False
        assert body["app_id"] == ""

    def test_app_id_falls_back_to_config_json(self, env: SimpleNamespace) -> None:
        self._seed_creds(env, app_id=False)
        _seed_config(
            env,
            {"pumble": {"enabled": True, "allowed_user_ids": [USER_ID], "app_id": "cfg-app"}},
        )
        body = _get()[1]
        assert body["app_id"] == "cfg-app"
        assert body["configured"] is True

    def test_defaults_and_state_without_pumble_attributes(self, env: SimpleNamespace) -> None:
        body = _get()[1]
        assert body["connected"] is False
        assert body["connect_error"] == ""
        assert body["enabled"] is False
        assert body["allowed_user_ids"] == []
        assert (body["soft_threshold_pct"], body["hard_threshold_pct"]) == (80, 95)
        assert body["session_folder"] == ""
        assert body["read_only"] is False

    def test_connect_state_is_reported_and_capped(self, env: SimpleNamespace) -> None:
        state = SimpleNamespace(pumble_connected=True, pumble_connect_error="e" * 300)
        body = _get(state=state)[1]
        assert body["connected"] is True
        assert body["connect_error"] == "e" * 120

    def test_get_then_put_round_trip_changes_nothing(self, env: SimpleNamespace) -> None:
        self._seed_creds(env)
        _seed_config(
            env,
            {
                "pumble": {
                    "enabled": True,
                    "allowed_user_ids": [USER_ID],
                    "soft_threshold_pct": 70,
                    "hard_threshold_pct": 90,
                    "session_folder": "Pumble",
                }
            },
        )
        got = _get()[1]
        # Read after GET: the loader's own load stamps ``meta`` into the file.
        before = env.cfg.read_text(encoding="utf-8")
        echo = {
            k: got[k]
            for k in (
                "enabled",
                "allowed_user_ids",
                "soft_threshold_pct",
                "hard_threshold_pct",
                "session_folder",
            )
        }
        status, body = _put(echo)
        assert status == 200, body
        assert body["restart_required"] is False
        assert env.cfg.read_text(encoding="utf-8") == before
