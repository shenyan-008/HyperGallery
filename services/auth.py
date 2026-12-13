"""Lightweight optional login authentication for AISmart Gallery.

Default is disabled (AISMART_AUTH_ENABLED=0) so local single-user setups
remain frictionless. When enabled, protects the Web UI and all /api/* routes
with signed HttpOnly session cookies plus HTTP Basic Auth fallback, backed by
stdlib scrypt password hashing, immediate logout revocation, and per-IP
sliding-window brute-force rate limiting.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlsplit

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, RedirectResponse

logger = logging.getLogger(__name__)

COOKIE_NAME = "aismart_session"
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_PBKDF2_ITERATIONS = 260000
_PBKDF2_DKLEN = 32
_MAX_REVOKED_JTIS = 4096
_MAX_TRACKED_IPS = 4096

_PUBLIC_EXACT_PATHS = frozenset({
    "/health",
    "/login",
    "/favicon.ico",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/logout",
})
_PUBLIC_PREFIXES = ("/static/",)

_secret_lock = threading.Lock()
_cached_secret_path: Optional[str] = None
_cached_secret_bytes: Optional[bytes] = None

_config_lock = threading.Lock()
_cached_config_path: Optional[str] = None
_cached_config_mtime_ns: int = -1
_cached_config_data: dict = {}

_revoked_lock = threading.Lock()
_revoked_jtis: dict[str, float] = {}

_rate_lock = threading.Lock()
_failed_attempts: dict[str, deque[float]] = {}

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off"})


def _parse_bool_env(name: str) -> Optional[bool]:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return None
    if raw in _TRUTHY_VALUES:
        return True
    if raw in _FALSY_VALUES:
        return False
    return None


def _auth_config_file_path() -> Optional[Path]:
    try:
        import config
        db_dir = (getattr(config, "DATABASE_DIR", "") or "").strip()
        if not db_dir:
            return None
        db_profile = (getattr(config, "DATABASE_PROFILE", "") or "").strip()
        filename = f"{db_profile}_auth_config.json" if db_profile else "auth_config.json"
        return Path(db_dir) / filename
    except Exception:
        return None


def _load_persisted_config() -> dict:
    """Read profile-scoped persisted auth settings with path+mtime caching."""
    global _cached_config_path, _cached_config_mtime_ns, _cached_config_data
    path_obj = _auth_config_file_path()
    if path_obj is None:
        return {}
    path_str = str(path_obj)
    with _config_lock:
        try:
            st = path_obj.stat()
            mtime_ns = st.st_mtime_ns
        except OSError:
            _cached_config_path = path_str
            _cached_config_mtime_ns = -1
            _cached_config_data = {}
            return {}
        if _cached_config_path == path_str and _cached_config_mtime_ns == mtime_ns:
            return dict(_cached_config_data)
        try:
            raw = json.loads(path_obj.read_text(encoding="utf-8"))
            data = raw if isinstance(raw, dict) else {}
        except Exception:
            logger.warning("读取持久化认证配置失败: %s", path_str, exc_info=True)
            data = {}
        _cached_config_path = path_str
        _cached_config_mtime_ns = mtime_ns
        _cached_config_data = data
        return dict(data)


def _normalize_persisted_guests(raw_guests: object) -> list[dict]:
    """Sanitize persisted guest list without dropping valid stored hashes."""
    from services.guest_access import normalize_guest_policy_dict

    if not isinstance(raw_guests, list):
        return []
    out: list[dict] = []
    seen_ids: set[str] = set()
    for item in raw_guests:
        if not isinstance(item, dict):
            continue
        gid = str(item.get("id") or "").strip()
        uname = str(item.get("username") or "").strip()
        if not gid or not uname or gid in seen_ids:
            continue
        seen_ids.add(gid)
        try:
            policy_dict = normalize_guest_policy_dict(item.get("policy"))
        except Exception:
            policy_dict = normalize_guest_policy_dict({})
        out.append({
            "id": gid,
            "username": uname,
            "display_name": str(item.get("display_name") or "").strip()[:64],
            "password_hash": str(item.get("password_hash") or "").strip(),
            "enabled": bool(item.get("enabled", True)),
            "session_epoch": max(1, int(item.get("session_epoch", 1) or 1)),
            "created_at": int(item.get("created_at", 0) or 0),
            "updated_at": int(item.get("updated_at", 0) or 0),
            "policy": policy_dict,
        })
    return out


def _write_persisted_config(data: dict) -> None:
    """Atomically persist profile-scoped auth settings (never plaintext password)."""
    global _cached_config_path, _cached_config_mtime_ns, _cached_config_data
    path_obj = _auth_config_file_path()
    if path_obj is None:
        raise RuntimeError("DATABASE_DIR is not configured; cannot persist auth settings.")
    if "guests" in data:
        guests_list = _normalize_persisted_guests(data.get("guests"))
    else:
        guests_list = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    safe_data = {
        "enabled": bool(data.get("enabled", False)),
        "username": str(data.get("username") or "admin").strip() or "admin",
        "password_hash": str(data.get("password_hash") or "").strip(),
        "session_ttl_hours": max(1, min(int(data.get("session_ttl_hours", 168)), 8760)),
        "allow_public_ip": bool(data.get("allow_public_ip", False)) and bool(data.get("enabled", False)),
        "session_epoch": max(1, int(data.get("session_epoch", 1))),
        "guests": guests_list,
        "updated_at": int(time.time()),
    }
    payload_text = json.dumps(safe_data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with _config_lock:
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path_obj.with_suffix(".json.tmp")
        tmp_path.write_text(payload_text, encoding="utf-8")
        try:
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, path_obj)
        try:
            if os.name != "nt":
                os.chmod(path_obj, 0o600)
        except OSError:
            pass
        _cached_config_path = str(path_obj)
        try:
            _cached_config_mtime_ns = path_obj.stat().st_mtime_ns
        except OSError:
            _cached_config_mtime_ns = -1
        _cached_config_data = dict(safe_data)


def get_env_locked_fields() -> list[str]:
    """Return auth setting fields controlled by explicit environment variables."""
    locked: list[str] = []
    if (os.environ.get("AISMART_AUTH_ENABLED") or "").strip():
        locked.append("enabled")
    if (os.environ.get("AISMART_AUTH_USERNAME") or "").strip():
        locked.append("username")
    if (os.environ.get("AISMART_AUTH_PASSWORD_HASH") or "").strip() or os.environ.get("AISMART_AUTH_PASSWORD"):
        locked.append("password")
    if (os.environ.get("AISMART_AUTH_SESSION_TTL_HOURS") or "").strip():
        locked.append("session_ttl_hours")
    if (os.environ.get("AISMART_ALLOW_PUBLIC_IP") or "").strip():
        locked.append("allow_public_ip")
    return locked


def is_auth_enabled() -> bool:
    env_val = _parse_bool_env("AISMART_AUTH_ENABLED")
    if env_val is not None:
        return env_val
    return bool(_load_persisted_config().get("enabled", False))


def get_auth_username() -> str:
    env_val = (os.environ.get("AISMART_AUTH_USERNAME") or "").strip()
    if env_val:
        return env_val
    stored = (_load_persisted_config().get("username") or "").strip()
    return stored or "admin"


def get_session_ttl_hours() -> int:
    raw = (os.environ.get("AISMART_AUTH_SESSION_TTL_HOURS") or "").strip()
    if raw:
        try:
            hours = int(raw)
        except ValueError:
            hours = 168
    else:
        try:
            hours = int(_load_persisted_config().get("session_ttl_hours", 168))
        except (TypeError, ValueError):
            hours = 168
    return max(1, min(hours, 8760))


def get_session_ttl_seconds() -> int:
    return get_session_ttl_hours() * 3600


def get_session_epoch() -> int:
    try:
        return max(1, int(_load_persisted_config().get("session_epoch", 1)))
    except (TypeError, ValueError):
        return 1


def is_public_ip_allowed() -> bool:
    """Allow direct public-IP requests ONLY when login auth is enabled with a configured password AND explicitly opted in."""
    if not (is_auth_enabled() and has_configured_password()):
        return False
    env_val = _parse_bool_env("AISMART_ALLOW_PUBLIC_IP")
    if env_val is not None:
        return env_val
    return bool(_load_persisted_config().get("allow_public_ip", False))


def _get_rate_limit_config() -> tuple[int, int]:
    try:
        max_attempts = int((os.environ.get("AISMART_AUTH_MAX_ATTEMPTS") or "10").strip())
    except ValueError:
        max_attempts = 10
    try:
        window_seconds = int((os.environ.get("AISMART_AUTH_WINDOW_SECONDS") or "300").strip())
    except ValueError:
        window_seconds = 300
    return max(1, max_attempts), max(1, window_seconds)


def has_configured_password() -> bool:
    return bool(
        (os.environ.get("AISMART_AUTH_PASSWORD_HASH") or "").strip()
        or os.environ.get("AISMART_AUTH_PASSWORD")
        or (_load_persisted_config().get("password_hash") or "").strip()
    )


def hash_password(password: str, *, n: int = _SCRYPT_N, r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> str:
    """Hash a plaintext password using stdlib scrypt (with automatic PBKDF2-SHA256 fallback when OpenSSL scrypt is unavailable)."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string")
    salt = secrets.token_bytes(16)
    scrypt_fn = getattr(hashlib, "scrypt", None)
    if callable(scrypt_fn):
        dk = scrypt_fn(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=_SCRYPT_DKLEN)
        salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
        dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
        return f"scrypt${n}${r}${p}${salt_b64}${dk_b64}"
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS, dklen=_PBKDF2_DKLEN)
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt$... or pbkdf2_sha256$... hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.strip().split("$")
    if len(parts) == 4 and parts[0] == "pbkdf2_sha256":
        try:
            iterations = int(parts[1])
            if iterations < 10000 or iterations > 5_000_000:
                return False
            salt = base64.urlsafe_b64decode(parts[2].encode("ascii"))
            expected = base64.urlsafe_b64decode(parts[3].encode("ascii"))
            if not salt or not expected:
                return False
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, dklen=len(expected))
        except Exception:
            return False
        return hmac.compare_digest(actual, expected)
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    scrypt_fn = getattr(hashlib, "scrypt", None)
    if not callable(scrypt_fn):
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        if n < 1024 or n > (1 << 20) or (n & (n - 1)) != 0 or r < 1 or r > 64 or p < 1 or p > 16:
            return False
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected = base64.urlsafe_b64decode(parts[5].encode("ascii"))
        if not salt or not expected:
            return False
        # Guard memory bound (128 * n * r bytes)
        maxmem = max(64 * 1024 * 1024, 128 * n * r * 2)
        actual = scrypt_fn(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=maxmem,
            dklen=len(expected),
        )
    except Exception:
        return False
    return hmac.compare_digest(actual, expected)


def _const_eq_str(a: str, b: str) -> bool:
    da = hashlib.sha256(a.encode("utf-8")).digest()
    db = hashlib.sha256(b.encode("utf-8")).digest()
    return hmac.compare_digest(da, db)


def verify_credentials(username: str, password: str) -> bool:
    """Verify username and password against configured auth environment."""
    if not isinstance(username, str) or not isinstance(password, str) or not password:
        return False
    expected_user = get_auth_username()
    user_ok = _const_eq_str(username.strip(), expected_user)

    stored_hash = (os.environ.get("AISMART_AUTH_PASSWORD_HASH") or "").strip()
    if stored_hash:
        pw_ok = verify_password(password, stored_hash)
        return bool(user_ok and pw_ok)

    plain_pw = os.environ.get("AISMART_AUTH_PASSWORD")
    if plain_pw:
        pw_ok = _const_eq_str(password, plain_pw)
        return bool(user_ok and pw_ok)

    persisted_hash = (_load_persisted_config().get("password_hash") or "").strip()
    if persisted_hash:
        pw_ok = verify_password(password, persisted_hash)
        return bool(user_ok and pw_ok)

    # Fail closed if auth is enabled without any configured password.
    return False


def _get_signing_key() -> bytes:
    env_key = os.environ.get("AISMART_AUTH_SECRET_KEY")
    if env_key:
        return hashlib.sha256(env_key.encode("utf-8")).digest()

    db_dir = ""
    try:
        import config
        db_dir = getattr(config, "DATABASE_DIR", "") or ""
    except Exception:
        db_dir = ""

    secret_file = str(Path(db_dir) / ".auth_session_secret") if db_dir else ""
    with _secret_lock:
        global _cached_secret_path, _cached_secret_bytes
        if _cached_secret_bytes is not None and _cached_secret_path == secret_file:
            return _cached_secret_bytes

        if secret_file:
            path_obj = Path(secret_file)
            try:
                if path_obj.is_file():
                    raw = path_obj.read_text(encoding="ascii").strip()
                    if len(raw) >= 32:
                        _cached_secret_path = secret_file
                        _cached_secret_bytes = hashlib.sha256(raw.encode("ascii")).digest()
                        return _cached_secret_bytes
                path_obj.parent.mkdir(parents=True, exist_ok=True)
                generated = secrets.token_hex(32)
                tmp = path_obj.with_suffix(".tmp")
                tmp.write_text(generated, encoding="ascii")
                if os.name != "nt":
                    try:
                        os.chmod(tmp, 0o600)
                    except OSError:
                        pass
                os.replace(tmp, path_obj)
                if os.name != "nt":
                    try:
                        os.chmod(path_obj, 0o600)
                    except OSError:
                        pass
                _cached_secret_path = secret_file
                _cached_secret_bytes = hashlib.sha256(generated.encode("ascii")).digest()
                return _cached_secret_bytes
            except OSError:
                logger.warning("无法持久化会话签名密钥，将退回进程内存密钥", exc_info=True)

        _cached_secret_path = secret_file
        _cached_secret_bytes = secrets.token_bytes(32)
        return _cached_secret_bytes


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(token: str) -> bytes:
    padding = "=" * ((4 - len(token) % 4) % 4)
    return base64.urlsafe_b64decode((token + padding).encode("ascii"))


def create_session_token(
    username: str,
    *,
    ttl_seconds: Optional[int] = None,
    now: Optional[float] = None,
    role: str = "admin",
    guest_id: Optional[str] = None,
    guest_epoch: Optional[int] = None,
) -> str:
    issued_at = int(time.time() if now is None else now)
    ttl = get_session_ttl_seconds() if ttl_seconds is None else max(1, int(ttl_seconds))
    payload: dict = {
        "u": username,
        "r": "guest" if role == "guest" else "admin",
        "iat": issued_at,
        "exp": issued_at + ttl,
        "jti": secrets.token_hex(16),
        "ep": get_session_epoch(),
    }
    if role == "guest":
        if not guest_id:
            raise ValueError("guest_id is required for guest session tokens")
        payload["gid"] = str(guest_id)
        payload["gep"] = max(1, int(guest_epoch or 1))
    body = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u_encode(hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def _prune_revoked_locked(now: float) -> None:
    expired = [jti for jti, exp in _revoked_jtis.items() if exp <= now]
    for jti in expired:
        _revoked_jtis.pop(jti, None)
    if len(_revoked_jtis) > _MAX_REVOKED_JTIS:
        for jti, _ in sorted(_revoked_jtis.items(), key=lambda kv: kv[1])[: len(_revoked_jtis) - _MAX_REVOKED_JTIS]:
            _revoked_jtis.pop(jti, None)


def _find_persisted_guest_by_id(guest_id: str) -> Optional[dict]:
    if not guest_id:
        return None
    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    for rec in guests:
        if rec["id"] == guest_id:
            return rec
    return None


def verify_session_token(token: Optional[str], *, now: Optional[float] = None) -> Optional[dict]:
    if not token or not isinstance(token, str) or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    body, sig = parts
    if not body or not sig:
        return None
    expected_sig = _b64u_encode(hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        payload = json.loads(_b64u_decode(body).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    username = payload.get("u")
    exp = payload.get("exp")
    jti = payload.get("jti")
    if not isinstance(username, str) or not isinstance(exp, (int, float)) or not isinstance(jti, str):
        return None
    cur = time.time() if now is None else now
    if exp <= cur:
        return None
    token_epoch = payload.get("ep", 1)
    if not isinstance(token_epoch, int) or token_epoch != get_session_epoch():
        return None
    role = payload.get("r", "admin")
    if role == "guest":
        gid = payload.get("gid")
        gep = payload.get("gep")
        if not isinstance(gid, str) or not isinstance(gep, int):
            return None
        guest_rec = _find_persisted_guest_by_id(gid)
        if not guest_rec or not guest_rec.get("enabled") or not guest_rec.get("password_hash"):
            return None
        if not _const_eq_str(username, guest_rec["username"]):
            return None
        if gep != int(guest_rec.get("session_epoch", 1)):
            return None
    elif role == "admin":
        if not _const_eq_str(username, get_auth_username()):
            return None
    else:
        return None
    with _revoked_lock:
        _prune_revoked_locked(cur)
        if jti in _revoked_jtis:
            return None
    return payload


def revoke_session_token(token: Optional[str]) -> None:
    payload = verify_session_token(token)
    if not payload:
        return
    now = time.time()
    with _revoked_lock:
        _prune_revoked_locked(now)
        _revoked_jtis[payload["jti"]] = float(payload["exp"])


class AuthSettingsError(ValueError):
    """Structured error raised when validating or saving Web UI auth settings."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _guest_public_summary(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "username": rec["username"],
        "display_name": rec.get("display_name") or "",
        "enabled": bool(rec.get("enabled", True)),
        "has_password": bool(rec.get("password_hash")),
        "session_epoch": int(rec.get("session_epoch", 1)),
        "created_at": int(rec.get("created_at", 0)),
        "updated_at": int(rec.get("updated_at", 0)),
        "policy": dict(rec.get("policy") or {}),
    }


def list_guests() -> list[dict]:
    """Return sanitized summaries of all configured guest accounts (never includes hashes)."""
    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    return [_guest_public_summary(rec) for rec in guests]


def has_any_guests() -> bool:
    return bool(_normalize_persisted_guests(_load_persisted_config().get("guests")))


def get_guest_summary(guest_id: str) -> Optional[dict]:
    rec = _find_persisted_guest_by_id(guest_id)
    return _guest_public_summary(rec) if rec else None


def _validate_guest_username(username: str) -> str:
    clean = (username or "").strip()
    if not clean or len(clean) > 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise AuthSettingsError("invalid_username", "Guest username must be 1-64 printable characters.", status_code=400)
    return clean


def _persist_guest_list(next_guests: list[dict]) -> None:
    from services.guest_access import invalidate_guest_runtime_caches

    existing = _load_persisted_config()
    _write_persisted_config({
        "enabled": bool(existing.get("enabled", False)),
        "username": (existing.get("username") or get_auth_username()).strip() or "admin",
        "password_hash": (existing.get("password_hash") or "").strip(),
        "session_ttl_hours": int(existing.get("session_ttl_hours", get_session_ttl_hours())),
        "allow_public_ip": bool(existing.get("allow_public_ip", False)),
        "session_epoch": max(1, int(existing.get("session_epoch", 1))),
        "guests": next_guests,
    })
    invalidate_guest_runtime_caches()


def create_guest(
    *,
    username: str,
    password: str,
    display_name: str = "",
    enabled: bool = True,
    policy: Optional[dict] = None,
) -> dict:
    from services.guest_access import normalize_guest_policy_dict

    clean_user = _validate_guest_username(username)
    if clean_user.lower() == get_auth_username().lower():
        raise AuthSettingsError("username_conflict", "Guest username cannot match the admin username.", status_code=409)
    if not isinstance(password, str) or len(password) < 6 or len(password) > 256:
        raise AuthSettingsError("invalid_password", "Password length must be between 6 and 256 characters.", status_code=400)

    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    if len(guests) >= 100:
        raise AuthSettingsError("guest_limit_reached", "Maximum of 100 guest accounts reached.", status_code=400)
    if any(g["username"].lower() == clean_user.lower() for g in guests):
        raise AuthSettingsError("username_conflict", "A guest account with this username already exists.", status_code=409)

    try:
        norm_policy = normalize_guest_policy_dict(policy)
    except ValueError as exc:
        raise AuthSettingsError("invalid_policy", str(exc), status_code=400) from exc

    now_ts = int(time.time())
    record = {
        "id": f"g_{secrets.token_hex(8)}",
        "username": clean_user,
        "display_name": str(display_name or "").strip()[:64],
        "password_hash": hash_password(password),
        "enabled": bool(enabled),
        "session_epoch": 1,
        "created_at": now_ts,
        "updated_at": now_ts,
        "policy": norm_policy,
    }
    guests.append(record)
    _persist_guest_list(guests)
    return _guest_public_summary(record)


def update_guest(
    guest_id: str,
    *,
    username: Optional[str] = None,
    display_name: Optional[str] = None,
    new_password: str = "",
    enabled: Optional[bool] = None,
    policy: Optional[dict] = None,
) -> dict:
    from services.guest_access import normalize_guest_policy_dict

    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    idx = next((i for i, g in enumerate(guests) if g["id"] == guest_id), -1)
    if idx < 0:
        raise AuthSettingsError("guest_not_found", "Guest account not found.", status_code=404)

    current = dict(guests[idx])
    bump_epoch = False

    if username is not None:
        clean_user = _validate_guest_username(username)
        if clean_user.lower() == get_auth_username().lower():
            raise AuthSettingsError("username_conflict", "Guest username cannot match the admin username.", status_code=409)
        if any(i != idx and g["username"].lower() == clean_user.lower() for i, g in enumerate(guests)):
            raise AuthSettingsError("username_conflict", "A guest account with this username already exists.", status_code=409)
        if clean_user != current["username"]:
            current["username"] = clean_user
            bump_epoch = True

    if display_name is not None:
        current["display_name"] = str(display_name or "").strip()[:64]

    if new_password:
        if len(new_password) < 6 or len(new_password) > 256:
            raise AuthSettingsError("invalid_password", "Password length must be between 6 and 256 characters.", status_code=400)
        current["password_hash"] = hash_password(new_password)
        bump_epoch = True

    if enabled is not None:
        next_enabled = bool(enabled)
        if current.get("enabled", True) and not next_enabled:
            bump_epoch = True
        current["enabled"] = next_enabled

    if policy is not None:
        try:
            current["policy"] = normalize_guest_policy_dict(policy)
        except ValueError as exc:
            raise AuthSettingsError("invalid_policy", str(exc), status_code=400) from exc

    if bump_epoch:
        current["session_epoch"] = max(1, int(current.get("session_epoch", 1))) + 1
    current["updated_at"] = int(time.time())
    guests[idx] = current
    _persist_guest_list(guests)
    return _guest_public_summary(current)


def delete_guest(guest_id: str) -> bool:
    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    next_guests = [g for g in guests if g["id"] != guest_id]
    if len(next_guests) == len(guests):
        raise AuthSettingsError("guest_not_found", "Guest account not found.", status_code=404)
    _persist_guest_list(next_guests)
    return True


def revoke_guest_sessions(guest_id: str) -> int:
    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    idx = next((i for i, g in enumerate(guests) if g["id"] == guest_id), -1)
    if idx < 0:
        raise AuthSettingsError("guest_not_found", "Guest account not found.", status_code=404)
    next_epoch = max(1, int(guests[idx].get("session_epoch", 1))) + 1
    guests[idx]["session_epoch"] = next_epoch
    guests[idx]["updated_at"] = int(time.time())
    _persist_guest_list(guests)
    return next_epoch


def get_auth_settings_summary(*, current_user: Optional[str] = None) -> dict:
    """Return non-sensitive auth configuration state for Web UI display."""
    locked = get_env_locked_fields()
    enabled = is_auth_enabled()
    has_pw = has_configured_password()
    guests = list_guests()
    return {
        "enabled": enabled,
        "username": get_auth_username(),
        "has_password": has_pw,
        "session_ttl_hours": get_session_ttl_hours(),
        "allow_public_ip": is_public_ip_allowed(),
        "session_epoch": get_session_epoch(),
        "env_locked": bool(locked),
        "env_locked_fields": locked,
        "login_url": "/login",
        "authenticated": bool(current_user) if enabled else True,
        "current_user": current_user if enabled else None,
        "role": "admin",
        "guest_count": len(guests),
    }


def save_auth_settings(
    *,
    enabled: bool,
    username: str,
    current_password: str = "",
    new_password: str = "",
    session_ttl_hours: int = 168,
    allow_public_ip: bool = False,
) -> dict:
    """Validate and persist single-admin auth settings into the active profile DB directory."""
    locked = get_env_locked_fields()
    if locked:
        raise AuthSettingsError(
            "env_locked",
            "Auth settings are controlled by environment variables: " + ", ".join(locked),
            status_code=409,
        )

    clean_user = (username or "").strip()
    if not clean_user or len(clean_user) > 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_user):
        raise AuthSettingsError("invalid_username", "Username must be 1-64 printable characters.", status_code=400)

    try:
        ttl_hours = int(session_ttl_hours)
    except (TypeError, ValueError) as exc:
        raise AuthSettingsError("invalid_ttl", "Session TTL hours must be an integer between 1 and 8760.", status_code=400) from exc
    if ttl_hours < 1 or ttl_hours > 8760:
        raise AuthSettingsError("invalid_ttl", "Session TTL hours must be between 1 and 8760.", status_code=400)

    if allow_public_ip and not enabled:
        raise AuthSettingsError(
            "public_requires_auth",
            "Direct public IP access can only be enabled when login protection is turned on.",
            status_code=400,
        )

    existing = _load_persisted_config()
    existing_guests = _normalize_persisted_guests(existing.get("guests"))
    if any(g["username"].lower() == clean_user.lower() for g in existing_guests):
        raise AuthSettingsError(
            "username_conflict",
            "Admin username cannot match an existing guest username.",
            status_code=409,
        )
    was_enabled = bool(existing.get("enabled", False))
    prev_user = (existing.get("username") or "admin").strip() or "admin"
    prev_hash = (existing.get("password_hash") or "").strip()
    prev_public = bool(existing.get("allow_public_ip", False))
    prev_epoch = max(1, int(existing.get("session_epoch", 1)))

    changing_credentials = bool(new_password) or (clean_user != prev_user)
    sensitive_change = (
        changing_credentials
        or (was_enabled and not enabled)
        or (allow_public_ip and not prev_public)
    )
    if was_enabled and prev_hash and sensitive_change:
        if not current_password or not verify_password(current_password, prev_hash):
            raise AuthSettingsError(
                "invalid_current_password",
                "Current password is incorrect.",
                status_code=403,
            )

    next_hash = prev_hash
    if new_password:
        if len(new_password) < 6 or len(new_password) > 256:
            raise AuthSettingsError(
                "invalid_password",
                "Password length must be between 6 and 256 characters.",
                status_code=400,
            )
        next_hash = hash_password(new_password)

    if enabled and not next_hash:
        raise AuthSettingsError(
            "password_required",
            "Please set a password (at least 6 characters) before enabling login protection.",
            status_code=400,
        )

    bump_epoch = bool(changing_credentials or (was_enabled and not enabled))
    next_epoch = prev_epoch + 1 if bump_epoch else prev_epoch
    _write_persisted_config({
        "enabled": bool(enabled),
        "username": clean_user,
        "password_hash": next_hash,
        "session_ttl_hours": ttl_hours,
        "allow_public_ip": bool(allow_public_ip) and bool(enabled),
        "session_epoch": next_epoch,
        "guests": existing_guests,
    })
    with _rate_lock:
        _failed_attempts.clear()
    if bump_epoch:
        with _revoked_lock:
            _revoked_jtis.clear()
    return get_auth_settings_summary(current_user=clean_user if enabled else None)


def revoke_all_sessions() -> int:
    """Invalidate all issued session tokens across devices by incrementing session_epoch."""
    existing = _load_persisted_config()
    next_epoch = max(1, int(existing.get("session_epoch", 1))) + 1
    _write_persisted_config({
        "enabled": bool(existing.get("enabled", is_auth_enabled())),
        "username": (existing.get("username") or get_auth_username()).strip() or "admin",
        "password_hash": (existing.get("password_hash") or "").strip(),
        "session_ttl_hours": int(existing.get("session_ttl_hours", get_session_ttl_hours())),
        "allow_public_ip": bool(existing.get("allow_public_ip", False)),
        "session_epoch": next_epoch,
        "guests": _normalize_persisted_guests(existing.get("guests")),
    })
    with _revoked_lock:
        _revoked_jtis.clear()
    return next_epoch


def sanitize_next_url(raw: Optional[str]) -> str:
    """Restrict post-login redirect targets to safe same-origin relative paths."""
    if not raw or not isinstance(raw, str):
        return "/"
    candidate = raw.strip()
    if not candidate or len(candidate) > 2048:
        return "/"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return "/"
    if not candidate.startswith("/") or candidate.startswith("//") or candidate.startswith("/\\"):
        return "/"
    if "\\" in candidate:
        return "/"
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc:
        return "/"
    if parsed.path in {"/login", "/api/auth/login", "/api/auth/logout"}:
        return "/"
    return candidate


def _client_ip(request: Request) -> str:
    return (request.client.host if request.client and request.client.host else "unknown").strip() or "unknown"


def check_login_rate_limit(client_key: str, *, now: Optional[float] = None) -> tuple[bool, int]:
    """Return (allowed, retry_after_seconds) for the given client IP key."""
    max_attempts, window_seconds = _get_rate_limit_config()
    cur = time.monotonic() if now is None else now
    cutoff = cur - window_seconds
    with _rate_lock:
        bucket = _failed_attempts.get(client_key)
        if not bucket:
            return True, 0
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            _failed_attempts.pop(client_key, None)
            return True, 0
        if len(bucket) >= max_attempts:
            retry_after = max(1, int(window_seconds - (cur - bucket[0])) + 1)
            return False, retry_after
        return True, 0


def record_login_failure(client_key: str, *, now: Optional[float] = None) -> None:
    _, window_seconds = _get_rate_limit_config()
    cur = time.monotonic() if now is None else now
    cutoff = cur - window_seconds
    with _rate_lock:
        if len(_failed_attempts) >= _MAX_TRACKED_IPS and client_key not in _failed_attempts:
            stale = [k for k, q in _failed_attempts.items() if not q or q[-1] <= cutoff]
            for k in stale:
                _failed_attempts.pop(k, None)
            if len(_failed_attempts) >= _MAX_TRACKED_IPS:
                oldest = min(_failed_attempts.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)[0]
                _failed_attempts.pop(oldest, None)
        bucket = _failed_attempts.setdefault(client_key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        bucket.append(cur)


def clear_login_failures(client_key: str) -> None:
    with _rate_lock:
        _failed_attempts.pop(client_key, None)


def reset_auth_runtime_state() -> None:
    """Test helper to clear in-memory revocation, rate limit, secret, and config caches."""
    global _cached_secret_path, _cached_secret_bytes
    global _cached_config_path, _cached_config_mtime_ns, _cached_config_data
    with _revoked_lock:
        _revoked_jtis.clear()
    with _rate_lock:
        _failed_attempts.clear()
    with _secret_lock:
        _cached_secret_path = None
        _cached_secret_bytes = None
    with _config_lock:
        _cached_config_path = None
        _cached_config_mtime_ns = -1
        _cached_config_data = {}
    from services.guest_access import invalidate_guest_runtime_caches
    invalidate_guest_runtime_caches()


def verify_login_identity(username: str, password: str):
    """Verify login credentials against admin first, then enabled guest accounts.

    Returns an `AuthContext` on success or `None` on failure.
    """
    from services.guest_access import AuthContext, GuestPolicy, ROLE_ADMIN, ROLE_GUEST

    if not isinstance(username, str) or not isinstance(password, str) or not password:
        return None

    if verify_credentials(username, password):
        return AuthContext(role=ROLE_ADMIN, username=get_auth_username())

    clean_user = username.strip()
    if not clean_user:
        return None

    guests = _normalize_persisted_guests(_load_persisted_config().get("guests"))
    for rec in guests:
        if not rec.get("enabled") or not rec.get("password_hash"):
            continue
        if _const_eq_str(clean_user.lower(), rec["username"].lower()):
            if verify_password(password, rec["password_hash"]):
                return AuthContext(
                    role=ROLE_GUEST,
                    username=rec["username"],
                    guest_id=rec["id"],
                    display_name=rec.get("display_name") or "",
                    policy=GuestPolicy.from_record(rec),
                )
            return None
    return None


def _identity_from_session_payload(payload: dict):
    from services.guest_access import AuthContext, GuestPolicy, ROLE_ADMIN, ROLE_GUEST

    role = payload.get("r", ROLE_ADMIN)
    if role == ROLE_GUEST:
        gid = str(payload.get("gid") or "")
        rec = _find_persisted_guest_by_id(gid)
        if not rec or not rec.get("enabled"):
            return None
        return AuthContext(
            role=ROLE_GUEST,
            username=rec["username"],
            guest_id=rec["id"],
            display_name=rec.get("display_name") or "",
            policy=GuestPolicy.from_record(rec),
        )
    return AuthContext(role=ROLE_ADMIN, username=payload["u"])


def _authenticate_basic_header_identity(auth_header: str, client_key: str):
    """Verify HTTP Basic Auth header. Returns (AuthContext | None, rate_limit_retry_after)."""
    if not auth_header or not auth_header.lower().startswith("basic "):
        return None, None
    allowed, retry_after = check_login_rate_limit(client_key)
    if not allowed:
        return None, retry_after
    encoded = auth_header[6:].strip()
    try:
        decoded = base64.b64decode(encoded.encode("ascii"), validate=True).decode("utf-8")
    except Exception:
        record_login_failure(client_key)
        return None, None
    if ":" not in decoded:
        record_login_failure(client_key)
        return None, None
    username, password = decoded.split(":", 1)
    identity = verify_login_identity(username, password)
    if identity is not None:
        clear_login_failures(client_key)
        return identity, None
    record_login_failure(client_key)
    return None, None


def _authenticate_basic_header(auth_header: str, client_key: str) -> tuple[Optional[str], Optional[int]]:
    """Backward-compatible wrapper returning (username, rate_limit_retry_after)."""
    identity, retry_after = _authenticate_basic_header_identity(auth_header, client_key)
    return (identity.username if identity is not None else None), retry_after


def authenticate_identity(request: Request):
    """Authenticate a request and return (AuthContext | None, rate_limit_retry_after)."""
    cookie_token = request.cookies.get(COOKIE_NAME)
    if cookie_token:
        payload = verify_session_token(cookie_token)
        if payload:
            identity = _identity_from_session_payload(payload)
            if identity is not None:
                return identity, None

    auth_header = request.headers.get("authorization", "")
    if auth_header:
        return _authenticate_basic_header_identity(auth_header, _client_ip(request))
    return None, None


def authenticate_request(request: Request) -> tuple[Optional[str], Optional[int]]:
    """Authenticate a request via signed session cookie or HTTP Basic Auth."""
    identity, retry_after = authenticate_identity(request)
    return (identity.username if identity is not None else None), retry_after


def is_public_path(path: str) -> bool:
    if path in _PUBLIC_EXACT_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in _PUBLIC_PREFIXES)


def should_set_secure_cookie(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return forwarded_proto == "https"


def _harden_private_cache_header(response) -> None:
    cc = response.headers.get("cache-control")
    if not cc:
        return
    lower = cc.lower()
    if "public" in lower:
        parts = [part.strip() for part in cc.split(",") if part.strip()]
        rewritten = ["private" if p.lower() == "public" else p for p in parts]
        response.headers["Cache-Control"] = ", ".join(rewritten)


def log_auth_startup_status(host: str) -> None:
    if is_auth_enabled():
        if not has_configured_password():
            logger.error(
                "已启用 AISMART_AUTH_ENABLED=1，但未配置 AISMART_AUTH_PASSWORD_HASH 或 AISMART_AUTH_PASSWORD；"
                "所有受保护请求将保持拒绝状态（fail-closed）。请运行 `python cli.py hash-password` 生成密码哈希。"
            )
        elif not (os.environ.get("AISMART_AUTH_PASSWORD_HASH") or "").strip():
            logger.warning(
                "已启用登录鉴权（用户: %s），当前使用明文 AISMART_AUTH_PASSWORD；建议改用 `python cli.py hash-password` 生成的 AISMART_AUTH_PASSWORD_HASH。",
                get_auth_username(),
            )
        else:
            logger.info("已启用可选登录鉴权（用户: %s）", get_auth_username())
    elif (host or "").strip() in {"0.0.0.0", "::", "[::]"}:
        logger.warning(
            "安全提示：服务正监听 %s 且未开启登录鉴权（AISMART_AUTH_ENABLED=0）。"
            "若对局域网或公网开放，建议配置 AISMART_AUTH_ENABLED=1 与 AISMART_AUTH_PASSWORD_HASH。",
            host,
        )


def _append_vary_cookie(response) -> None:
    existing = response.headers.get("vary")
    if not existing:
        response.headers["Vary"] = "Cookie"
        return
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    if not any(p.lower() == "cookie" for p in parts):
        parts.append("Cookie")
        response.headers["Vary"] = ", ".join(parts)


class AuthMiddleware(BaseHTTPMiddleware):
    """Optional session + HTTP Basic Auth gate with Admin/Guest RBAC enforcement."""

    async def dispatch(self, request: Request, call_next):
        from services.guest_access import (
            AuthContext,
            ROLE_ADMIN,
            check_guest_request_allowed,
            reset_current_auth_context,
            set_current_auth_context,
        )

        if not is_auth_enabled():
            request.state.auth_user = None
            request.state.auth_role = ROLE_ADMIN
            request.state.auth_guest_id = None
            request.state.guest_policy = None
            token = set_current_auth_context(AuthContext(role=ROLE_ADMIN))
            try:
                return await call_next(request)
            finally:
                reset_current_auth_context(token)

        path = request.url.path or "/"
        if is_public_path(path):
            token = set_current_auth_context(AuthContext(role=ROLE_ADMIN))
            try:
                return await call_next(request)
            finally:
                reset_current_auth_context(token)

        identity, retry_after = authenticate_identity(request)
        if retry_after is not None:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many authentication attempts. Please retry later."},
                headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
            )

        if identity is not None:
            request.state.auth_user = identity.username
            request.state.auth_role = identity.role
            request.state.auth_guest_id = identity.guest_id
            request.state.guest_policy = identity.policy

            if identity.is_guest:
                allowed, reason = check_guest_request_allowed(
                    identity.policy,
                    request.method,
                    path,
                    request.query_params,
                )
                if not allowed:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": reason or "访客无权执行此操作", "code": "guest_forbidden"},
                        headers={"Cache-Control": "no-store"},
                    )

            token = set_current_auth_context(identity)
            try:
                response = await call_next(request)
            finally:
                reset_current_auth_context(token)
            _harden_private_cache_header(response)
            _append_vary_cookie(response)
            return response

        if path.startswith("/api/"):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required", "auth_required": True},
                headers={
                    "Cache-Control": "no-store",
                    "WWW-Authenticate": 'Basic realm="AISmart Gallery"',
                },
            )

        raw_target = path + (f"?{request.url.query}" if request.url.query else "")
        safe_next = sanitize_next_url(raw_target)
        redirect_url = "/login" if safe_next == "/" else f"/login?next={quote(safe_next, safe='/?=&')}"
        return RedirectResponse(url=redirect_url, status_code=302, headers={"Cache-Control": "no-store"})
