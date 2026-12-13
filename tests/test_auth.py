"""Tests for Phase 6 lightweight optional login authentication."""
from __future__ import annotations

import base64
import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from services import auth as auth_svc


@pytest.fixture(autouse=True)
def _reset_auth(monkeypatch, tmp_path):
    import config

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "authtest")
    auth_svc.reset_auth_runtime_state()
    for key in (
        "AISMART_AUTH_ENABLED",
        "AISMART_AUTH_USERNAME",
        "AISMART_AUTH_PASSWORD",
        "AISMART_AUTH_PASSWORD_HASH",
        "AISMART_AUTH_SECRET_KEY",
        "AISMART_AUTH_SESSION_TTL_HOURS",
        "AISMART_AUTH_MAX_ATTEMPTS",
        "AISMART_AUTH_WINDOW_SECONDS",
        "AISMART_ALLOW_PUBLIC_IP",
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    auth_svc.reset_auth_runtime_state()


# ── Pure-sync unit tests (safe inside Windows sandbox) ──


def test_scrypt_hash_and_verify_password():
    h1 = auth_svc.hash_password("S3cr3t!Pass")
    h2 = auth_svc.hash_password("S3cr3t!Pass")
    assert h1.startswith("scrypt$16384$8$1$")
    assert h1 != h2  # unique random salt
    assert auth_svc.verify_password("S3cr3t!Pass", h1) is True
    assert auth_svc.verify_password("wrong", h1) is False
    assert auth_svc.verify_password("", h1) is False
    assert auth_svc.verify_password("S3cr3t!Pass", "not-a-hash") is False
    assert auth_svc.verify_password("S3cr3t!Pass", "scrypt$1$8$1$aa$bb") is False
    with pytest.raises(ValueError):
        auth_svc.hash_password("")


def test_pbkdf2_sha256_fallback_when_scrypt_unavailable(monkeypatch):
    monkeypatch.setattr(auth_svc.hashlib, "scrypt", None, raising=False)
    h1 = auth_svc.hash_password("FallbackPass!2026")
    assert h1.startswith("pbkdf2_sha256$260000$")
    assert auth_svc.verify_password("FallbackPass!2026", h1) is True
    assert auth_svc.verify_password("wrong", h1) is False
    assert auth_svc.verify_password("FallbackPass!2026", "pbkdf2_sha256$100$aa$bb") is False


def test_verify_credentials_hash_plain_and_fail_closed(monkeypatch):
    # Fail closed when no password is configured
    monkeypatch.setenv("AISMART_AUTH_ENABLED", "1")
    assert auth_svc.has_configured_password() is False
    assert auth_svc.verify_credentials("admin", "anything") is False

    # Plaintext fallback
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "owner")
    monkeypatch.setenv("AISMART_AUTH_PASSWORD", "plain-pass-99")
    assert auth_svc.verify_credentials("owner", "plain-pass-99") is True
    assert auth_svc.verify_credentials("admin", "plain-pass-99") is False
    assert auth_svc.verify_credentials("owner", "wrong") is False

    # Hash takes precedence over plaintext when both set
    hashed = auth_svc.hash_password("hashed-pass-42")
    monkeypatch.setenv("AISMART_AUTH_PASSWORD_HASH", hashed)
    assert auth_svc.verify_credentials("owner", "hashed-pass-42") is True
    assert auth_svc.verify_credentials("owner", "plain-pass-99") is False


def test_session_token_roundtrip_tamper_expiry_and_revocation(monkeypatch):
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "alice")
    monkeypatch.setenv("AISMART_AUTH_SECRET_KEY", "test-secret-key-0123456789")

    tok = auth_svc.create_session_token("alice", ttl_seconds=60, now=1000.0)
    payload = auth_svc.verify_session_token(tok, now=1010.0)
    assert payload is not None
    assert payload["u"] == "alice"

    # Expired token rejected
    assert auth_svc.verify_session_token(tok, now=1061.0) is None

    # Tampered signature rejected
    body, sig = tok.split(".")
    bad_sig = ("A" if sig[0] != "A" else "B") + sig[1:]
    assert auth_svc.verify_session_token(f"{body}.{bad_sig}", now=1010.0) is None

    # Username change invalidates old sessions
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "bob")
    assert auth_svc.verify_session_token(tok, now=1010.0) is None
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "alice")

    # Revocation invalidates token immediately
    live_tok = auth_svc.create_session_token("alice", ttl_seconds=3600)
    assert auth_svc.verify_session_token(live_tok) is not None
    auth_svc.revoke_session_token(live_tok)
    assert auth_svc.verify_session_token(live_tok) is None


def test_session_secret_persists_in_database_dir(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path))
    k1 = auth_svc._get_signing_key()
    secret_file = tmp_path / ".auth_session_secret"
    assert secret_file.is_file()

    # Reset in-memory cache and verify the same key is reloaded from disk
    auth_svc.reset_auth_runtime_state()
    k2 = auth_svc._get_signing_key()
    assert k1 == k2


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, "/"),
        ("", "/"),
        ("/", "/"),
        ("/?page=2&folder=trip", "/?page=2&folder=trip"),
        ("//evil.com/phish", "/"),
        ("https://evil.com/", "/"),
        ("http://evil.com/", "/"),
        ("/\\evil.com", "/"),
        ("/foo\\bar", "/"),
        ("/login", "/"),
        ("/login?next=/", "/"),
        ("/api/auth/logout", "/"),
        ("/bad\r\nHeader: 1", "/"),
    ],
)
def test_sanitize_next_url_prevents_open_redirects(raw, expected):
    assert auth_svc.sanitize_next_url(raw) == expected


def test_rate_limiter_sliding_window_and_clear(monkeypatch):
    monkeypatch.setenv("AISMART_AUTH_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("AISMART_AUTH_WINDOW_SECONDS", "60")

    ip = "192.168.1.50"
    assert auth_svc.check_login_rate_limit(ip, now=100.0) == (True, 0)
    auth_svc.record_login_failure(ip, now=100.0)
    auth_svc.record_login_failure(ip, now=110.0)
    assert auth_svc.check_login_rate_limit(ip, now=115.0) == (True, 0)
    auth_svc.record_login_failure(ip, now=120.0)

    allowed, retry = auth_svc.check_login_rate_limit(ip, now=125.0)
    assert allowed is False
    assert retry >= 35

    # Window slides past first attempt
    assert auth_svc.check_login_rate_limit(ip, now=161.0) == (True, 0)

    # Clear resets immediately
    auth_svc.record_login_failure(ip, now=161.0)
    assert auth_svc.check_login_rate_limit(ip, now=162.0)[0] is False
    auth_svc.clear_login_failures(ip)
    assert auth_svc.check_login_rate_limit(ip, now=162.0) == (True, 0)


def test_public_paths_secure_cookie_and_private_cache_header():
    assert auth_svc.is_public_path("/health") is True
    assert auth_svc.is_public_path("/login") is True
    assert auth_svc.is_public_path("/api/auth/login") is True
    assert auth_svc.is_public_path("/api/auth/logout") is True
    assert auth_svc.is_public_path("/api/auth/status") is True
    assert auth_svc.is_public_path("/static/css/themes.css") is True
    assert auth_svc.is_public_path("/") is False
    assert auth_svc.is_public_path("/api/gallery") is False
    assert auth_svc.is_public_path("/api/file/a.jpg") is False
    assert auth_svc.is_public_path("/api/thumbnail/a.jpg") is False
    assert auth_svc.is_public_path("/api/video/a.mp4") is False
    assert auth_svc.is_public_path("/api/download/1") is False

    http_req = SimpleNamespace(url=SimpleNamespace(scheme="http"), headers={})
    https_req = SimpleNamespace(url=SimpleNamespace(scheme="https"), headers={})
    fwd_req = SimpleNamespace(url=SimpleNamespace(scheme="http"), headers={"x-forwarded-proto": "https"})
    assert auth_svc.should_set_secure_cookie(http_req) is False
    assert auth_svc.should_set_secure_cookie(https_req) is True
    assert auth_svc.should_set_secure_cookie(fwd_req) is True

    resp = JSONResponse({"ok": True}, headers={"Cache-Control": "public, max-age=604800"})
    auth_svc._harden_private_cache_header(resp)
    assert resp.headers["Cache-Control"] == "private, max-age=604800"


def test_cli_hash_password_subcommand(capsys):
    import cli

    rc = cli.main(["hash-password", "--password", "CliPass#2026"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("scrypt$")
    assert auth_svc.verify_password("CliPass#2026", out) is True


def test_startup_warning_when_0000_without_auth(caplog):
    with caplog.at_level(logging.WARNING, logger="services.auth"):
        auth_svc.log_auth_startup_status("0.0.0.0")
    assert any("AISMART_AUTH_ENABLED=1" in rec.message for rec in caplog.records)


# ── HTTP / Middleware end-to-end tests (require socketpair outside Windows sandbox) ──


def _build_auth_test_app() -> FastAPI:
    from routes.auth import auth_router
    from services.security import CSRFMiddleware, LocalOnlyMiddleware

    test_app = FastAPI()

    @test_app.get("/health")
    async def health():
        return {"status": "ok"}

    @test_app.get("/")
    async def index():
        return JSONResponse({"page": "index"})

    @test_app.get("/api/protected")
    async def protected_get():
        return JSONResponse(
            {"secret": "ok"},
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @test_app.post("/api/protected")
    async def protected_post():
        return {"mutated": True}

    test_app.add_middleware(CSRFMiddleware)
    test_app.add_middleware(auth_svc.AuthMiddleware)
    test_app.add_middleware(LocalOnlyMiddleware)
    test_app.include_router(auth_router)
    return test_app


def test_http_auth_disabled_passes_through_and_redirects_login():
    from fastapi.testclient import TestClient

    client = TestClient(_build_auth_test_app(), client=("127.0.0.1", 50000))
    assert client.get("/").status_code == 200
    assert client.get("/api/protected").status_code == 200
    status = client.get("/api/auth/status").json()
    assert status == {"enabled": False, "authenticated": True, "username": None}
    login_resp = client.get("/login", follow_redirects=False)
    assert login_resp.status_code == 302
    assert login_resp.headers["location"] == "/"

    # Public IP is still blocked outermost by LocalOnlyMiddleware
    public_client = TestClient(_build_auth_test_app(), client=("8.8.8.8", 50000))
    assert public_client.get("/health").status_code == 403


def test_http_auth_enabled_cookie_basic_logout_and_rate_limit(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("AISMART_AUTH_ENABLED", "1")
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "gallery_admin")
    monkeypatch.setenv("AISMART_AUTH_PASSWORD_HASH", auth_svc.hash_password("TopSecret!99"))
    monkeypatch.setenv("AISMART_AUTH_SECRET_KEY", "unit-test-signing-key")
    monkeypatch.setenv("AISMART_AUTH_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("AISMART_AUTH_WINDOW_SECONDS", "120")

    client = TestClient(_build_auth_test_app(), client=("127.0.0.1", 50000))

    # Health & login page are public
    assert client.get("/health").status_code == 200
    login_page = client.get("/login")
    assert login_page.status_code == 200
    assert "AISmart Gallery" in login_page.text

    # Unauthenticated HTML redirects 302 to /login?next=...
    root_resp = client.get("/?page=3", follow_redirects=False)
    assert root_resp.status_code == 302
    assert root_resp.headers["location"].startswith("/login?next=")

    # Unauthenticated /api/* MUST return 401 JSON (never 302!)
    api_resp = client.get("/api/protected", follow_redirects=False)
    assert api_resp.status_code == 401
    assert api_resp.json()["auth_required"] is True

    # Unauthenticated POST without CSRF header still gets 401 from AuthMiddleware before CSRF
    post_unauth = client.post("/api/protected")
    assert post_unauth.status_code == 401

    # Login endpoint still enforces CSRF header
    assert client.post("/api/auth/login", json={"username": "gallery_admin", "password": "wrong"}).status_code == 403

    # Wrong credentials trigger rate limit after 2 failures
    xhr = {"X-Requested-With": "XMLHttpRequest"}
    assert client.post("/api/auth/login", json={"username": "gallery_admin", "password": "bad1"}, headers=xhr).status_code == 401
    assert client.post("/api/auth/login", json={"username": "gallery_admin", "password": "bad2"}, headers=xhr).status_code == 401
    blocked = client.post("/api/auth/login", json={"username": "gallery_admin", "password": "TopSecret!99"}, headers=xhr)
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers

    # Clear rate limit and perform valid login + open-redirect sanitization
    auth_svc.clear_login_failures("127.0.0.1")
    ok_login = client.post(
        "/api/auth/login",
        json={"username": "gallery_admin", "password": "TopSecret!99", "next": "//evil.example/x"},
        headers=xhr,
    )
    assert ok_login.status_code == 200
    assert ok_login.json()["next"] == "/"
    cookie_val = ok_login.cookies.get(auth_svc.COOKIE_NAME)
    assert cookie_val

    # Authenticated requests succeed and rewrite public Cache-Control -> private
    authed_get = client.get("/api/protected")
    assert authed_get.status_code == 200
    assert authed_get.headers["cache-control"] == "private, max-age=3600"

    # Authenticated POST without CSRF gets 403; with CSRF gets 200
    assert client.post("/api/protected").status_code == 403
    assert client.post("/api/protected", headers=xhr).status_code == 200

    # Logout revokes session token immediately (replaying old cookie fails with 401!)
    assert client.post("/api/auth/logout", headers=xhr).status_code == 200
    replay = client.get("/api/protected", cookies={auth_svc.COOKIE_NAME: cookie_val})
    assert replay.status_code == 401

    # HTTP Basic Auth fallback works cleanly
    basic = base64.b64encode(b"gallery_admin:TopSecret!99").decode("ascii")
    basic_resp = client.get("/api/protected", headers={"Authorization": f"Basic {basic}"})
    assert basic_resp.status_code == 200


def test_persisted_auth_settings_lifecycle_hot_reload_and_epoch_revocation(tmp_path, monkeypatch):
    import json

    # Default off & public IP strictly blocked
    assert auth_svc.is_auth_enabled() is False
    assert auth_svc.is_public_ip_allowed() is False

    # Validation guards
    with pytest.raises(auth_svc.AuthSettingsError) as exc_req:
        auth_svc.save_auth_settings(enabled=True, username="admin", new_password="")
    assert exc_req.value.code == "password_required"

    with pytest.raises(auth_svc.AuthSettingsError) as exc_short:
        auth_svc.save_auth_settings(enabled=True, username="admin", new_password="123")
    assert exc_short.value.code == "invalid_password"

    with pytest.raises(auth_svc.AuthSettingsError) as exc_pub:
        auth_svc.save_auth_settings(enabled=False, username="admin", allow_public_ip=True)
    assert exc_pub.value.code == "public_requires_auth"

    # Enable via Web UI persistence (no env vars, no restart)
    summary = auth_svc.save_auth_settings(
        enabled=True,
        username="owner",
        new_password="InitialSecret!2026",
        session_ttl_hours=72,
        allow_public_ip=True,
    )
    assert summary["enabled"] is True
    assert summary["username"] == "owner"
    assert summary["has_password"] is True
    assert summary["allow_public_ip"] is True
    assert "password_hash" not in summary

    cfg_file = tmp_path / "authtest_auth_config.json"
    assert cfg_file.is_file()
    raw_text = cfg_file.read_text(encoding="utf-8")
    assert "InitialSecret!2026" not in raw_text  # never store plaintext
    saved = json.loads(raw_text)
    assert saved["password_hash"].startswith("scrypt$")

    # Cold-restart cache clear still loads persisted auth config
    auth_svc.reset_auth_runtime_state()
    assert auth_svc.is_auth_enabled() is True
    assert auth_svc.get_auth_username() == "owner"
    assert auth_svc.get_session_ttl_hours() == 72
    assert auth_svc.is_public_ip_allowed() is True
    assert auth_svc.verify_credentials("owner", "InitialSecret!2026") is True
    assert auth_svc.verify_credentials("owner", "wrong") is False

    # Token created under epoch 1
    tok_v1 = auth_svc.create_session_token("owner")
    assert auth_svc.verify_session_token(tok_v1) is not None

    # Sensitive changes require current_password verification
    with pytest.raises(auth_svc.AuthSettingsError) as exc_cur:
        auth_svc.save_auth_settings(
            enabled=True,
            username="owner",
            current_password="wrong-password",
            new_password="RotatedSecret!2026",
        )
    assert exc_cur.value.status_code == 403
    assert exc_cur.value.code == "invalid_current_password"

    # Password rotation bumps session_epoch and immediately invalidates old tokens
    auth_svc.save_auth_settings(
        enabled=True,
        username="owner",
        current_password="InitialSecret!2026",
        new_password="RotatedSecret!2026",
        allow_public_ip=True,
    )
    assert auth_svc.verify_session_token(tok_v1) is None
    assert auth_svc.verify_credentials("owner", "RotatedSecret!2026") is True

    # Revoke all sessions invalidates current epoch tokens too
    tok_v2 = auth_svc.create_session_token("owner")
    assert auth_svc.verify_session_token(tok_v2) is not None
    auth_svc.revoke_all_sessions()
    assert auth_svc.verify_session_token(tok_v2) is None

    # Explicit env override locks Web UI edits with 409
    monkeypatch.setenv("AISMART_AUTH_ENABLED", "1")
    with pytest.raises(auth_svc.AuthSettingsError) as exc_env:
        auth_svc.save_auth_settings(enabled=False, username="owner", current_password="RotatedSecret!2026")
    assert exc_env.value.status_code == 409
    assert exc_env.value.code == "env_locked"
    monkeypatch.delenv("AISMART_AUTH_ENABLED", raising=False)

    # Disabling auth immediately disables public-IP access (fail-closed)
    auth_svc.save_auth_settings(
        enabled=False,
        username="owner",
        current_password="RotatedSecret!2026",
        allow_public_ip=False,
    )
    assert auth_svc.is_auth_enabled() is False
    assert auth_svc.is_public_ip_allowed() is False


def test_http_auth_settings_public_ip_guard_and_remember_me(monkeypatch):
    from fastapi.testclient import TestClient

    app = _build_auth_test_app()
    local_client = TestClient(app, client=("127.0.0.1", 50000))
    public_client = TestClient(app, client=("203.0.113.10", 50001))
    xhr = {"X-Requested-With": "XMLHttpRequest"}

    # Auth off: public IP is strictly rejected 403
    assert public_client.get("/api/protected").status_code == 403
    assert public_client.get("/login").status_code == 403

    # Local operator enables login protection + public IP directly via Web API (no restart!)
    res_on = local_client.post(
        "/api/auth/settings",
        json={
            "enabled": True,
            "username": "portal_owner",
            "new_password": "PortalSecret!88",
            "session_ttl_hours": 48,
            "allow_public_ip": True,
        },
        headers=xhr,
    )
    assert res_on.status_code == 200
    assert res_on.json()["enabled"] is True
    assert res_on.json()["allow_public_ip"] is True
    owner_cookie = res_on.cookies.get(auth_svc.COOKIE_NAME)
    assert owner_cookie

    # Local operator stays authenticated immediately via issued cookie
    assert local_client.get("/api/protected").status_code == 200

    # Public IP can now reach /login and gets 401 (not 403!) on protected APIs
    assert public_client.get("/login").status_code == 200
    assert public_client.get("/api/protected", follow_redirects=False).status_code == 401
    assert public_client.get("/api/auth/settings", follow_redirects=False).status_code == 401

    # Public IP signs in with remember_me=False (session cookie, no Max-Age)
    pub_login = public_client.post(
        "/api/auth/login",
        json={"username": "portal_owner", "password": "PortalSecret!88", "remember_me": False},
        headers=xhr,
    )
    assert pub_login.status_code == 200
    assert "max-age=" not in (pub_login.headers.get("set-cookie") or "").lower()
    assert public_client.get("/api/protected").status_code == 200

    # Local operator revokes all other devices -> public client is kicked out, local stays in
    rev = local_client.post("/api/auth/revoke-all", headers=xhr)
    assert rev.status_code == 200
    assert local_client.get("/api/protected").status_code == 200
    assert public_client.get("/api/protected").status_code == 401

    # Local operator disables auth -> public IP immediately blocked 403 again
    res_off = local_client.post(
        "/api/auth/settings",
        json={
            "enabled": False,
            "username": "portal_owner",
            "current_password": "PortalSecret!88",
            "allow_public_ip": False,
        },
        headers=xhr,
    )
    assert res_off.status_code == 200
    assert public_client.get("/api/protected").status_code == 403
