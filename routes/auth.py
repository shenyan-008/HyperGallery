"""Authentication routes: /login page, /api/auth/{status,me,login,logout,settings,guests}."""
from __future__ import annotations

import os
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from services.auth import (
    AuthSettingsError,
    COOKIE_NAME,
    _find_persisted_guest_by_id,
    authenticate_identity,
    authenticate_request,
    check_login_rate_limit,
    clear_login_failures,
    create_guest,
    create_session_token,
    delete_guest,
    get_auth_settings_summary,
    get_auth_username,
    get_session_ttl_seconds,
    has_any_guests,
    has_configured_password,
    is_auth_enabled,
    list_guests,
    record_login_failure,
    revoke_all_sessions,
    revoke_guest_sessions,
    revoke_session_token,
    sanitize_next_url,
    save_auth_settings,
    should_set_secure_cookie,
    update_guest,
    verify_login_identity,
)
from services.guest_access import ROLE_ADMIN, ROLE_GUEST, get_current_auth_context

auth_router = APIRouter()
_TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")
_templates = Jinja2Templates(directory=_TEMPLATES_DIR)


class LoginRequest(BaseModel):
    username: str = ""
    password: str = ""
    next: Optional[str] = "/"
    remember_me: bool = True


class AuthSettingsUpdate(BaseModel):
    enabled: bool = False
    username: str = "admin"
    current_password: str = ""
    new_password: str = ""
    session_ttl_hours: int = 168
    allow_public_ip: bool = False


class GuestCreateRequest(BaseModel):
    username: str = ""
    display_name: str = ""
    password: str = ""
    enabled: bool = True
    policy: Optional[dict[str, Any]] = None


class GuestUpdateRequest(BaseModel):
    username: Optional[str] = None
    display_name: Optional[str] = None
    new_password: str = ""
    enabled: Optional[bool] = None
    policy: Optional[dict[str, Any]] = None


def _client_ip(request: Request) -> str:
    return (request.client.host if request.client and request.client.host else "unknown").strip() or "unknown"


def _library_display_name() -> str:
    try:
        import config
        prof = getattr(config, "PROFILES", {}).get(getattr(config, "CURRENT_PROFILE", ""), {})
        name = (prof.get("name") or getattr(config, "CURRENT_PROFILE", "") or "").strip()
        return name
    except Exception:
        return ""


@auth_router.get("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_page(request: Request, next: Optional[str] = "/"):
    safe_next = sanitize_next_url(next)
    if not is_auth_enabled():
        return RedirectResponse(url=safe_next, status_code=302, headers={"Cache-Control": "no-store"})

    username, _ = authenticate_request(request)
    if username:
        return RedirectResponse(url=safe_next, status_code=302, headers={"Cache-Control": "no-store"})

    response = _templates.TemplateResponse(
        request,
        "login.html",
        {
            "NEXT_URL": safe_next,
            "AUTH_CONFIGURED": has_configured_password(),
            "LIBRARY_NAME": _library_display_name(),
            "HAS_GUESTS": has_any_guests(),
        },
    )
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@auth_router.get("/api/auth/status")
async def auth_status(request: Request):
    enabled = is_auth_enabled()
    if not enabled:
        return JSONResponse(
            content={"enabled": False, "authenticated": True, "username": None},
            headers={"Cache-Control": "no-store"},
        )
    identity, _ = authenticate_identity(request)
    return JSONResponse(
        content={
            "enabled": True,
            "authenticated": identity is not None,
            "username": identity.username if identity else None,
            "role": identity.role if identity else None,
            "display_name": identity.display_name if identity else None,
            "configured": has_configured_password(),
            "guest_policy": identity.policy.to_public_dict() if (identity and identity.is_guest) else None,
        },
        headers={"Cache-Control": "no-store"},
    )


@auth_router.get("/api/auth/me")
async def auth_me(request: Request):
    enabled = is_auth_enabled()
    ctx = get_current_auth_context()
    if not enabled:
        return JSONResponse(
            content={
                "auth_enabled": False,
                "authenticated": True,
                "role": ROLE_ADMIN,
                "username": None,
                "display_name": None,
                "guest_policy": None,
            },
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={
            "auth_enabled": True,
            "authenticated": True,
            "role": ctx.role,
            "username": ctx.username,
            "display_name": ctx.display_name,
            "guest_policy": ctx.policy.to_public_dict() if ctx.is_guest else None,
        },
        headers={"Cache-Control": "no-store"},
    )


@auth_router.get("/api/auth/settings")
async def auth_get_settings(request: Request):
    current_user = getattr(request.state, "auth_user", None)
    if is_auth_enabled() and not current_user:
        current_user, _ = authenticate_request(request)
    return JSONResponse(
        content=get_auth_settings_summary(current_user=current_user),
        headers={"Cache-Control": "no-store"},
    )


@auth_router.post("/api/auth/settings")
async def auth_save_settings(payload: AuthSettingsUpdate, request: Request):
    try:
        summary = save_auth_settings(
            enabled=payload.enabled,
            username=payload.username,
            current_password=payload.current_password,
            new_password=payload.new_password,
            session_ttl_hours=payload.session_ttl_hours,
            allow_public_ip=payload.allow_public_ip,
        )
    except AuthSettingsError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers={"Cache-Control": "no-store"},
        )

    response = JSONResponse(
        content={"status": "ok", **summary},
        headers={"Cache-Control": "no-store"},
    )
    secure = should_set_secure_cookie(request)
    if summary["enabled"]:
        token = create_session_token(summary["username"])
        response.set_cookie(
            key=COOKIE_NAME,
            value=token,
            max_age=get_session_ttl_seconds(),
            httponly=True,
            samesite="lax",
            secure=secure,
            path="/",
        )
    else:
        response.delete_cookie(
            key=COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="lax",
            secure=secure,
        )
    return response


@auth_router.post("/api/auth/revoke-all")
async def auth_revoke_all(request: Request):
    epoch = revoke_all_sessions()
    response = JSONResponse(
        content={"status": "ok", "session_epoch": epoch},
        headers={"Cache-Control": "no-store"},
    )
    if is_auth_enabled():
        username = getattr(request.state, "auth_user", None) or get_auth_username()
        token = create_session_token(username)
        response.set_cookie(
            key=COOKIE_NAME,
            value=token,
            max_age=get_session_ttl_seconds(),
            httponly=True,
            samesite="lax",
            secure=should_set_secure_cookie(request),
            path="/",
        )
    return response


@auth_router.get("/api/auth/guests")
async def auth_list_guests():
    if get_current_auth_context().is_guest:
        return JSONResponse(
            status_code=403,
            content={"detail": "访客账号无权访问管理接口", "code": "guest_forbidden"},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={
            "guests": list_guests(),
            "auth_enabled": is_auth_enabled(),
        },
        headers={"Cache-Control": "no-store"},
    )


@auth_router.post("/api/auth/guests", status_code=201)
async def auth_create_guest(payload: GuestCreateRequest):
    if get_current_auth_context().is_guest:
        return JSONResponse(
            status_code=403,
            content={"detail": "访客账号无权执行此操作", "code": "guest_forbidden"},
            headers={"Cache-Control": "no-store"},
        )
    try:
        guest = create_guest(
            username=payload.username,
            display_name=payload.display_name,
            password=payload.password,
            enabled=payload.enabled,
            policy=payload.policy,
        )
    except AuthSettingsError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        status_code=201,
        content={"status": "ok", "guest": guest},
        headers={"Cache-Control": "no-store"},
    )


@auth_router.put("/api/auth/guests/{guest_id}")
async def auth_update_guest(guest_id: str, payload: GuestUpdateRequest):
    if get_current_auth_context().is_guest:
        return JSONResponse(
            status_code=403,
            content={"detail": "访客账号无权执行此操作", "code": "guest_forbidden"},
            headers={"Cache-Control": "no-store"},
        )
    try:
        guest = update_guest(
            guest_id,
            username=payload.username,
            display_name=payload.display_name,
            new_password=payload.new_password,
            enabled=payload.enabled,
            policy=payload.policy,
        )
    except AuthSettingsError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={"status": "ok", "guest": guest},
        headers={"Cache-Control": "no-store"},
    )


@auth_router.delete("/api/auth/guests/{guest_id}")
async def auth_delete_guest(guest_id: str):
    if get_current_auth_context().is_guest:
        return JSONResponse(
            status_code=403,
            content={"detail": "访客账号无权执行此操作", "code": "guest_forbidden"},
            headers={"Cache-Control": "no-store"},
        )
    try:
        delete_guest(guest_id)
    except AuthSettingsError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={"status": "ok", "id": guest_id},
        headers={"Cache-Control": "no-store"},
    )


@auth_router.post("/api/auth/guests/{guest_id}/revoke")
async def auth_revoke_guest(guest_id: str):
    if get_current_auth_context().is_guest:
        return JSONResponse(
            status_code=403,
            content={"detail": "访客账号无权执行此操作", "code": "guest_forbidden"},
            headers={"Cache-Control": "no-store"},
        )
    try:
        epoch = revoke_guest_sessions(guest_id)
    except AuthSettingsError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={"status": "ok", "id": guest_id, "session_epoch": epoch},
        headers={"Cache-Control": "no-store"},
    )


@auth_router.post("/api/auth/login")
async def auth_login(payload: LoginRequest, request: Request):
    safe_next = sanitize_next_url(payload.next)
    if not is_auth_enabled():
        return JSONResponse(
            content={"status": "ok", "enabled": False, "next": safe_next},
            headers={"Cache-Control": "no-store"},
        )

    if not has_configured_password():
        return JSONResponse(
            status_code=503,
            content={"detail": "Authentication is enabled but no password is configured on the server."},
            headers={"Cache-Control": "no-store"},
        )

    client_ip = _client_ip(request)
    allowed, retry_after = check_login_rate_limit(client_ip)
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many failed login attempts. Please retry later.", "retry_after": retry_after},
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )

    identity = verify_login_identity(payload.username, payload.password)
    if identity is None:
        record_login_failure(client_ip)
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid username or password."},
            headers={"Cache-Control": "no-store"},
        )

    clear_login_failures(client_ip)
    full_ttl = get_session_ttl_seconds()
    token_ttl = full_ttl if payload.remember_me else min(full_ttl, 24 * 3600)
    if identity.is_guest:
        rec = _find_persisted_guest_by_id(identity.guest_id or "")
        guest_epoch = int(rec.get("session_epoch", 1)) if rec else 1
        token = create_session_token(
            identity.username or "",
            ttl_seconds=token_ttl,
            role=ROLE_GUEST,
            guest_id=identity.guest_id,
            guest_epoch=guest_epoch,
        )
    else:
        token = create_session_token(
            identity.username or get_auth_username(),
            ttl_seconds=token_ttl,
            role=ROLE_ADMIN,
        )

    response = JSONResponse(
        content={
            "status": "ok",
            "username": identity.username,
            "role": identity.role,
            "display_name": identity.display_name,
            "next": safe_next,
        },
        headers={"Cache-Control": "no-store"},
    )
    cookie_kwargs = dict(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=should_set_secure_cookie(request),
        path="/",
    )
    if payload.remember_me:
        cookie_kwargs["max_age"] = full_ttl
    response.set_cookie(**cookie_kwargs)
    return response


@auth_router.post("/api/auth/logout")
async def auth_logout(request: Request):
    token = request.cookies.get(COOKIE_NAME)
    if token:
        revoke_session_token(token)
    response = JSONResponse(
        content={"status": "ok"},
        headers={"Cache-Control": "no-store"},
    )
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=should_set_secure_cookie(request),
    )
    return response
