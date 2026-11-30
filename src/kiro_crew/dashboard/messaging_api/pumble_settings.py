"""The Pumble settings API: ``GET``/``PUT /api/pumble/config``.

Pumble needs three credentials. The two real secrets -- PUMBLE_ACCESS_TOKEN (the
bot access token) and PUMBLE_APP_KEY (sent as the ``x-app-token`` header) --
live in config_dir/.env (0600), and the UI maps them onto the shared panel's
primary secret ("bot_token") and its second credential field ("bot_id"). The
non-secret PUMBLE_APP_ID is env-first with a ``pumble.app_id`` config.json
fallback, and travels as a plain field. Everything else (enabled,
allowed_user_ids, thresholds, session_folder) lives in config.json under the
"pumble" key. GET returns masked previews + presence booleans; raw secret values
are write-only.
"""

from __future__ import annotations

import asyncio
import functools
from typing import TYPE_CHECKING

from aiohttp import web

if TYPE_CHECKING:
    from kiro_crew.dashboard.handlers.messaging import (
        DashboardState,
        _hot_apply_after_write,
        _mask_secret,
        _sel,
        _threshold_pct_rejection,
        _write_env_or_roll_back,
        channel_restart_required,
        clean_session_folder,
        ensure_channel_folder,
        is_direct_local_request,
        live,
        logger,
        run_to_completion,
        stored_folder_name,
    )

# Upper bound for a pasted Pumble credential. It is an absurdity guard (someone
# pasted a file into the box), NOT a format check -- so it must sit far above any
# legitimate token rather than snugly around one.
#
# 4096 rather than the 256 the opaque-bot-token channels use, because Pumble's
# access token is an RSA-signed JWT, and its length is not a property of the credential
# at all -- it scales with the app's permissions. Three things stack up: an RSA
# signature is 342 base64url chars at 2048-bit and 683 at 4096-bit, before any
# payload exists; the payload carries nine claims including workspace, user, app
# and authorization ObjectIds; and one of those claims is the granted-SCOPE LIST,
# which grows every time the app is granted another scope. A real token measured
# ~1100 chars, so the previous 512 rejected valid credentials outright -- and any
# bound picked to just clear today's token would fail again the next time a scope
# is added. 4096 keeps ~3.7x headroom over that observation while staying well
# under the ~8 KiB header budget the token has to travel in.
_PUMBLE_CREDENTIAL_MAX_CHARS = 4096

# Two secrets live in config_dir/.env by design (0600): PUMBLE_APP_KEY (the
# x-app-token header) and PUMBLE_ACCESS_TOKEN (the bot access token). The app id
# (PUMBLE_APP_ID) is env-first with a config.json fallback under the "pumble"
# key; the non-secret config (enabled, allowed_user_ids,
# thresholds, session_folder) lives in config.json under "pumble". GET returns a
# masked preview + presence boolean for each secret; raw secret values are
# write-only (rotate in the Pumble workspace app if ever needed). Mirrors the
# Feishu config API above.


async def api_pumble_config_get(request: web.Request) -> web.Response:
    """GET /api/pumble/config — read Pumble config + masked credential status."""
    from kiro_crew.config.loader import (  # noqa: F811
        CRED_PUMBLE_ACCESS_TOKEN,
        CRED_PUMBLE_APP_ID,
        CRED_PUMBLE_APP_KEY,
        KiroCrewConfig,
    )

    # Off-loop: both calls are synchronous filesystem reads (config.json, then
    # .env) and the settings panel polls this endpoint, so on slow or contended
    # storage they would stall every other task on the gateway loop rather than
    # just this request. Read as ONE unit of work so the two files are not read
    # either side of a concurrent save.
    def _read() -> "tuple[KiroCrewConfig, dict]":
        loaded = KiroCrewConfig.load()
        # propagate=False: a post-boot dashboard read must not re-seed
        # os.environ (a worker-thread setdefault could restore a credential the
        # live watcher just popped); boot owns the one propagation.
        return loaded, loaded.load_credentials(propagate=False)

    cfg, creds = await asyncio.to_thread(_read)
    # Credential resolution mirrors the boot path (slack/gateway.py) exactly: the
    # app id is env-first with a config.json fallback, the two secrets are
    # env-only, so the panel reports the identity the channel will actually run
    # as.
    app_id = creds.get(CRED_PUMBLE_APP_ID, "") or cfg.pumble.app_id
    app_key = creds.get(CRED_PUMBLE_APP_KEY, "")
    access_token = creds.get(CRED_PUMBLE_ACCESS_TOKEN, "")
    pm = cfg.pumble
    state: DashboardState = request.app["state"]
    return web.json_response(
        {
            # True only once the handshake proved the credentials this session —
            # NOT merely "credentials were present at boot". A revoked token ends
            # the serve loop, which flips this back to false via on_status.
            "connected": bool(getattr(state, "pumble_connected", False)),
            "connect_error": str(getattr(state, "pumble_connect_error", ""))[:120],
            # allowed_user_ids is part of "configured": the transport fails closed
            # and rejects every message while the allow-list is empty, so a
            # credentialed + enabled channel with no ids is not yet usable.
            "configured": bool(
                app_id and app_key and access_token and pm.enabled and pm.allowed_user_ids
            ),
            # Remote sessions get a read-only view: config edits (PUT) are
            # loopback-only, so the UI disables all inputs and hides Save.
            "read_only": not is_direct_local_request(request),
            # Primary secret slot of the shared panel = PUMBLE_ACCESS_TOKEN.
            "bot_token_set": bool(access_token),
            "bot_token_preview": _mask_secret(access_token),
            # Second credential slot = PUMBLE_APP_KEY.
            "bot_id_set": bool(app_key),
            "bot_id_preview": _mask_secret(app_key),
            "enabled": bool(pm.enabled),
            "allowed_user_ids": [str(u) for u in pm.allowed_user_ids],
            # Non-secret identifier; surfaced so the panel and the API can
            # read/save it. app_id is an identifier (not a secret), so it is
            # returned in full rather than masked.
            "app_id": app_id,
            "soft_threshold_pct": int(pm.soft_threshold_pct),
            "hard_threshold_pct": int(pm.hard_threshold_pct),
            "session_folder": pm.session_folder,
        }
    )


async def api_pumble_config_save(request: web.Request) -> web.Response:
    """PUT /api/pumble/config — persist Pumble secrets (.env) + config (config.json).

    Config fields apply without a gateway restart: ``enabled`` and ``app_id``
    reconnect the channel in process (its ``boot_keys``), and the allow-list,
    activation and thresholds are live. Only a credential write, which lands in
    ``.env`` where the watcher does not look, returns ``restart_required``.

    Serialized with every other config.json writer via the repository-wide
    ``_get_config_lock()`` — this handler read-modify-writes the shared ``.env``
    / ``config.json`` stores, so interleaving with ANY other config writer would
    silently lose writes.
    """
    # circular import: agents imports from dashboard.handlers at module load
    from kiro_crew.dashboard.handlers.agents import _get_config_lock  # noqa: F811

    async with _get_config_lock():
        # A save is a config.json + credential transaction: a cancelled request
        # (client gone, gateway shutting down) must not abandon it between its
        # phases -- see ``run_to_completion``.
        return await run_to_completion(_pumble_config_save_locked(request))


async def _pumble_config_save_locked(request: web.Request) -> web.Response:
    """Body of the Pumble save; caller holds ``_get_config_lock()``."""
    from kiro_crew.config.loader import (  # noqa: F811
        CRED_PUMBLE_ACCESS_TOKEN,
        CRED_PUMBLE_APP_ID,
        CRED_PUMBLE_APP_KEY,
        ConfigReadError,
        config_path,
        update_config_locked,
    )

    caller = request.get("user", "dashboard")

    def _audit_denial(msg: str) -> None:
        _sel().log_api_access(
            caller=caller,
            operation="pumble.config.update",
            outcome="denied",
            source="dashboard",
            error=msg,
        )

    def _deny(msg: str, *, code: str) -> web.Response:
        """Reject a bad request. ``code`` is the contract, ``msg`` is advisory.

        400 is a literal rather than a parameter, and the 403/500 replies below
        are written out at their own call sites for the same reason as the Feishu
        save: a computed status puts a response in the error-code gate's
        unverifiable ``dynamic_status`` bucket. The dashboard renders ``error``
        verbatim into a localized UI, so prose alone would be untranslatable by
        construction (RFC 9457 3.1.3).
        """
        _audit_denial(msg)
        return web.json_response({"error": msg, "code": code}, status=400)

    # Remote sessions are read-only: config writes are accepted only from the
    # machine running the gateway, so a remote or tunneled session (even with a
    # valid dashboard token) cannot widen Pumble access or plant credentials.
    if not is_direct_local_request(request):
        message = "read-only from remote sessions (local machine only)"
        _audit_denial(message)
        return web.json_response({"error": message, "code": "remote_read_only"}, status=403)

    try:
        body = await request.json()
    except Exception:
        return _deny("invalid JSON", code="invalid_json")
    if not isinstance(body, dict):
        return _deny("body must be an object", code="body_not_object")

    # ── Phase 1: validate everything and stage changes. No writes happen until
    # all validation passes, so a rejected field never leaves partial state. ──

    env_updates: dict[str, str | None] = {}
    # Two independent secret slots, each with the same set/clear contract as the
    # single-token channels (clear wins over a simultaneously-sent value). The
    # shared panel's primary slot carries the ACCESS TOKEN, the second the APP
    # KEY — both are env-only by design.
    for field_key, clear_key, cred_key, label in (
        ("bot_token", "bot_token_clear", CRED_PUMBLE_ACCESS_TOKEN, "access token"),
        ("bot_id", "bot_id_clear", CRED_PUMBLE_APP_KEY, "app key"),
    ):
        clear_flag = body.get(clear_key)
        if clear_flag is not None and not isinstance(clear_flag, bool):
            return _deny(f"{clear_key} must be a boolean", code="clear_flag_not_bool")
        if clear_flag is True:
            env_updates[cred_key] = None
            continue
        raw = body.get(field_key)
        if isinstance(raw, str):
            cred_val = raw.strip()
            if cred_val.startswith(f"{cred_key}="):  # accidental env line paste
                cred_val = cred_val[len(cred_key) + 1 :].strip()
            if cred_val:
                if any(ch.isspace() for ch in cred_val):
                    return _deny(
                        f"{label} must not contain whitespace", code="credential_whitespace"
                    )
                if len(cred_val) > _PUMBLE_CREDENTIAL_MAX_CHARS:
                    return _deny(f"{label} is implausibly long", code="credential_too_long")
                env_updates[cred_key] = cred_val

    # The app id is env-first with a config.json fallback. When the user sets it
    # here, store it in .env alongside the two secrets (the recommended home);
    # a clear removes the .env key and any legacy config.json copy below.
    app_id_clear = body.get("app_id_clear")
    if app_id_clear is not None and not isinstance(app_id_clear, bool):
        return _deny("app_id_clear must be a boolean", code="clear_flag_not_bool")
    if app_id_clear is True:
        env_updates[CRED_PUMBLE_APP_ID] = None
    elif isinstance(body.get("app_id"), str):
        app_id_val = str(body.get("app_id")).strip()
        if app_id_val.startswith(f"{CRED_PUMBLE_APP_ID}="):
            app_id_val = app_id_val[len(CRED_PUMBLE_APP_ID) + 1 :].strip()
        if app_id_val:
            if any(ch.isspace() for ch in app_id_val):
                return _deny("app id must not contain whitespace", code="credential_whitespace")
            if len(app_id_val) > 256:
                return _deny("app id is implausibly long", code="credential_too_long")
            env_updates[CRED_PUMBLE_APP_ID] = app_id_val

    # Config → config.json under "pumble" (staged, applied only after Phase 1).
    # Off-loop read: a large or slow config.json must not stall the gateway event
    # loop. Reading under _get_config_lock() keeps the snapshot current relative
    # to every other config writer.
    path = config_path()

    def _read_config() -> dict:
        # The read half of this read-modify-write starts from what the load reads.
        from kiro_crew.config.loader import read_config_for_update

        data = read_config_for_update(path)
        if not isinstance(data, dict):
            raise ValueError("config.json is not a JSON object")
        return data

    def _corrupt_config() -> web.Response:
        message = "config.json is corrupt"
        _audit_denial(message)
        return web.json_response({"error": message, "code": "config_corrupt"}, status=500)

    try:
        data = await asyncio.to_thread(_read_config)
    except Exception:
        return _corrupt_config()
    # A readable file whose TOP LEVEL is not an object (a hand-edited ``[]``) is
    # the same class of problem as an unreadable one, and gets the same answer.
    if not isinstance(data, dict):
        return _corrupt_config()
    if not isinstance(data.get("pumble"), dict):
        data["pumble"] = {}
    pm_cfg = data["pumble"]
    staged: dict[str, object] = {}
    applied: list[str] = []

    def _stored_list(key: str) -> list:
        """Stored value only when it really is a list, else empty.

        ``dict.get(key, default)`` substitutes the default only for an ABSENT
        key: a hand-edited ``"allowed_user_ids": null`` returns None and would
        reach ``list(None)``. Mirrors the loader's runtime coercion.
        """
        value = pm_cfg.get(key)
        return value if isinstance(value, list) else []

    def _stored_int(key: str, default: int) -> int:
        """Stored value only when it really is an int, else the default.

        ``bool`` is excluded deliberately: it is an ``int`` subclass, so a stored
        ``true`` would otherwise compare as the threshold 1.
        """
        value = pm_cfg.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    if "enabled" in body:
        val = body.get("enabled")
        if not isinstance(val, bool):
            return _deny("enabled must be a boolean", code="flag_not_bool")
        if val != bool(pm_cfg.get("enabled", False)):
            staged["enabled"] = val
            applied.append("enabled")

    # Pumble user ids are opaque workspace ids: non-empty, whitespace-free,
    # length-bounded. No fixed prefix to assert (unlike Feishu), so the check is
    # shape-only.
    if "allowed_user_ids" in body:
        raw_ids = body.get("allowed_user_ids")
        if not isinstance(raw_ids, list):
            return _deny("allowed_user_ids must be a list", code="ids_not_list")
        new_ids: list[str] = []
        for item in raw_ids:
            s = str(item).strip()
            if not s:
                continue
            if len(s) > 128 or any(ch.isspace() for ch in s):
                return _deny(f"invalid Pumble user id: {s}", code="invalid_id")
            if s not in new_ids:
                new_ids.append(s)
        if new_ids != _stored_list("allowed_user_ids"):
            staged["allowed_user_ids"] = new_ids
            applied.append("allowed_user_ids")

    # NOTE: there is deliberately no ``bot_user_id`` key here, and none in the
    # config schema. The bot's own id is read from the access token's
    # ``workspaceUser`` claim at startup, so it is derived rather than configured
    # and there is nothing for an operator to get wrong.

    # NOTE: there is deliberately no ``api_base`` key here. The API endpoint is
    # fixed in ``pumble/client.py`` (overridable only by the ``PUMBLE_API_URL``
    # env var, the same one the vendor's SDK reads), so there is no per-install
    # value to validate or persist. Do not re-add it as a writable field without
    # re-adding the URL validation that guarded it.

    # Context-window nudge thresholds. Range-validated on the shared helper (which
    # excludes bool), then checked as a PAIR: an inverted pair is refused rather
    # than silently pulled together by the loader's _normalize_threshold_pair.
    # hard_threshold_pct used to be readable via GET but never accepted here, so a
    # GET -> PUT round-trip silently dropped it; it is staged now, mirroring the
    # Teams save.
    for pct_key in ("soft_threshold_pct", "hard_threshold_pct"):
        bad_pct = _threshold_pct_rejection(body, pct_key)
        if bad_pct is not None:
            return _deny(bad_pct[1], code=bad_pct[0])
    # Effective values: this request's value when present, else the stored one.
    # The soft nudge is unreachable once soft >= hard (_maybe_notice tests
    # pct >= hard first), so an inverted pair is never what the operator meant.
    eff_soft = (
        int(body["soft_threshold_pct"])
        if "soft_threshold_pct" in body
        else _stored_int("soft_threshold_pct", 80)
    )
    eff_hard = (
        int(body["hard_threshold_pct"])
        if "hard_threshold_pct" in body
        else _stored_int("hard_threshold_pct", 95)
    )
    if eff_hard < eff_soft:
        return _deny(
            "hard_threshold_pct must be >= soft_threshold_pct",
            code="threshold_pct_inverted",
        )
    if "soft_threshold_pct" in body:
        pct = int(body["soft_threshold_pct"])
        if pct != _stored_int("soft_threshold_pct", 80):
            staged["soft_threshold_pct"] = pct
            applied.append("soft_threshold_pct")
    if "hard_threshold_pct" in body:
        pct = int(body["hard_threshold_pct"])
        if pct != _stored_int("hard_threshold_pct", 95):
            staged["hard_threshold_pct"] = pct
            applied.append("hard_threshold_pct")

    if "session_folder" in body:
        try:
            new_folder = clean_session_folder(body.get("session_folder"))
        except ValueError as exc:
            return _deny(str(exc), code="invalid_session_folder")
        if new_folder != str(pm_cfg.get("session_folder", "") or ""):
            staged["session_folder"] = new_folder
            applied.append("session_folder")

    # Whenever the .env app id is set or cleared, also drop the legacy
    # config.json ``pumble.app_id`` fallback so the .env copy is authoritative
    # and an explicit clear actually removes it from both stores. Staged here;
    # the write happens only in Phase 2, matching the config write path.
    if CRED_PUMBLE_APP_ID in env_updates and pm_cfg.get("app_id"):
        staged["app_id"] = ""  # write-through empty so update() clears it under the lock
        applied.append("legacy_app_id_removed")

    # No Phase 1.5 credential verification: proving the Pumble app key + access
    # token requires the same handshake the channel makes at boot, so credentials
    # are stored as given. The badge reports
    # handshake liveness after the next restart — a refused credential ends the
    # serve loop within seconds, so a wrong secret surfaces as "not connected"
    # with a reason rather than silence.

    # ── Phase 2: commit. All validation passed, so writes are safe. ──
    #
    # Through ``update_config_locked``, not ``write_config_atomically``: it holds
    # an advisory lock on the sidecar ``<path>.lock`` for the entire
    # read-modify-write, so a concurrent ``kirocrew config set`` in ANOTHER
    # PROCESS cannot land between our read and our write. ``_get_config_lock()``
    # (held by the caller) only serializes writers inside this one.
    #
    # ``staged`` is applied to the config as re-read INSIDE the lock rather than
    # to the snapshot taken during validation, so a concurrent edit to an
    # unrelated section is preserved instead of being replaced by our older copy.
    prior_pumble: dict | None = None

    def _apply_staged(fresh: dict) -> dict:
        nonlocal prior_pumble
        section = fresh.get("pumble")
        prior_pumble = dict(section) if isinstance(section, dict) else None
        if not isinstance(section, dict):
            section = {}
            fresh["pumble"] = section
        section.update(staged)
        return fresh

    def _restore_pumble(fresh: dict) -> dict:
        """Undo the keys THIS request wrote, and only where we still own them.

        Per-key comparison rather than a whole-file or whole-section restore: a
        key whose stored value is no longer the value we wrote has been changed
        by someone else since, and reverting it would destroy their edit to undo
        ours. Mirrors the Feishu rollback.
        """
        section = fresh.get("pumble")
        if not isinstance(section, dict):
            return fresh
        before = prior_pumble if isinstance(prior_pumble, dict) else {}
        for key, written in staged.items():
            if section.get(key) != written:
                continue  # not ours any more
            if key in before:
                section[key] = before[key]
            else:
                section.pop(key, None)
        if prior_pumble is None and not section:
            fresh.pop("pumble", None)
        return fresh

    async def _rollback_config() -> None:
        try:
            await asyncio.to_thread(
                functools.partial(update_config_locked, path, mutate=_restore_pumble)
            )
        except Exception:
            logger.exception("Pumble config rollback failed; config may lead .env")

    # Hold the live-config watcher for the whole config+credential transaction:
    # the two files commit separately and a failed .env write rolls the config
    # back, so nothing between here and the end of the block may be applied to
    # the running gateway -- a widened allow-list the committed state never
    # granted must not reach the transport. The release wakes the watcher on the
    # committed state.
    with live.hold():
        if staged:
            # Off-loop: the locked read-modify-write does file IO and may block on a
            # concurrent holder of the lock, neither of which belongs on the loop.
            try:
                await asyncio.to_thread(
                    functools.partial(update_config_locked, path, mutate=_apply_staged)
                )
            except ConfigReadError:
                return _corrupt_config()

        if env_updates:
            # A failed .env write undoes the config commit above, so a refused
            # save changes nothing (see _write_env_or_roll_back).
            rollback = _rollback_config if staged else None
            await _write_env_or_roll_back(env_updates, rollback)

    # Create the configured session folder now, on this user-initiated save, so
    # the reconcile path never has to write the folder store. Best-effort, and
    # AFTER the credential write so a save that reported failure leaves no
    # durable folder change behind (see the Feishu save for the ordering
    # rationale).
    _effective_folder = staged.get("session_folder", pm_cfg.get("session_folder"))
    _folder_name = stored_folder_name(_effective_folder)
    if _folder_name:
        _state = request.app.get("state")
        if _state is not None:
            await ensure_channel_folder(
                _state,
                "pumble",
                _folder_name,
                relabel="session_folder" in staged,
            )

    _sel().log_api_access(
        caller=caller,
        operation="pumble.config.update",
        outcome="ok",
        source="dashboard",
        resources=",".join(applied + list(env_updates.keys())),
    )
    # Answer only once the watcher has applied the write, so a narrowed
    # allow-list is in force before the caller sees "saved". Whether a restart
    # is still owed comes from the schema's restart marks (and any .env write,
    # which the watcher does not read) -- the same answer every channel gives.
    await _hot_apply_after_write()
    return web.json_response(
        {
            "ok": True,
            "restart_required": channel_restart_required(
                "pumble", staged.keys(), env_updates=env_updates
            ),
            "verify_warning": "",
        }
    )
