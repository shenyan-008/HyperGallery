"""Guest (visitor) RBAC policy schema, request context, and scope isolation helpers.

This module provides:
1. Canonical validation & serialization for guest access policies
   (feature area toggles, search modes, viewer capabilities, folder whitelist,
   and optional tag whitelist).
2. Request-scoped auth context (`ContextVar`) populated by `AuthMiddleware`.
3. Centralized read-only + area gate enforced in middleware.
4. Indexed SQL / path / file-ID / tag scope helpers reused across every route
   so guests can never bypass UI restrictions or pollute admin caches.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import HTTPException
from sqlalchemy import and_, or_

from services.security import db_path_sep, folder_range_pattern, normalize_db_relpath

ROLE_ADMIN = "admin"
ROLE_GUEST = "guest"

AREA_KEYS = ("folders", "favorites", "tags", "persons", "search", "timeline")
SEARCH_MODE_KEYS = ("filename", "description", "color", "image", "video_image")
CAPABILITY_KEYS = ("allow_download", "allow_description")

DEFAULT_AREAS: dict[str, bool] = {
    "folders": True,
    "favorites": False,
    "tags": True,
    "persons": False,
    "search": True,
    "timeline": True,
}
DEFAULT_SEARCH_MODES: dict[str, bool] = {
    "filename": True,
    "description": False,
    "color": True,
    "image": False,
    "video_image": False,
}
DEFAULT_CAPABILITIES: dict[str, bool] = {
    "allow_download": False,
    "allow_description": False,
}

# Read-only POST endpoints a guest may invoke (subject to area/scope checks).
_GUEST_ALLOWED_POST_PATHS = frozenset({
    "/api/thumbnails/batch",
    "/api/search/image",
    "/api/search/video-image",
    "/api/media/prewarm",
})

# Admin-only GET prefixes/exact paths always blocked for guests.
_ADMIN_ONLY_EXACT_PATHS = frozenset({
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/auth/settings",
    "/api/auth/guests",
    "/api/settings",
    "/api/impact",
    "/api/converge/status",
    "/api/search/history",
    "/api/thumbnail-cache/stats",
    "/api/tag_directory_index/status",
    "/api/tags/hidden",
    "/api/faces/stats",
    "/api/faces/config",
    "/api/media/io-status",
    "/api/description/batch-generate/status",
})
_ADMIN_ONLY_PREFIXES = (
    "/api/auth/guests/",
    "/api/cli/",
    "/api/compute/",
    "/api/llm/",
    "/api/media/ssd-cache/",
    "/api/update/",
    "/api/build/",
    "/api/rebuild/",
    "/api/settings/",
)

_TAG_IDS_CACHE_LOCK = threading.Lock()
_TAG_IDS_CACHE: dict[tuple, tuple[set[int], float]] = {}
_TAG_IDS_CACHE_TTL = 60.0
_TAG_IDS_CACHE_LIMIT = 32


def canonicalize_relpath(raw: str | None) -> str:
    """Normalize a relative folder or file path into canonical POSIX form without leading/trailing '/'."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("Path must be a string")
    text = raw.strip()
    if not text:
        return ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("Path contains invalid control characters")
    if ":" in text.split("/", 1)[0].split("\\", 1)[0]:
        raise ValueError("Absolute or drive-prefixed path is not allowed")
    cleaned = text.replace("\\", "/")
    if cleaned.startswith("/"):
        raise ValueError("Path must be relative")
    parts: list[str] = []
    for part in cleaned.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            raise ValueError("Parent directory traversal ('..') is not allowed")
        parts.append(part)
    return "/".join(parts)


def prune_nested_folders(folders: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Return deduplicated, sorted folders with redundant child subfolders removed."""
    unique = sorted({f for f in folders if f}, key=lambda item: (item.count("/"), item))
    pruned: list[str] = []
    for cand in unique:
        if any(cand == parent or cand.startswith(parent + "/") for parent in pruned):
            continue
        pruned.append(cand)
    pruned.sort()
    return tuple(pruned)


def _validate_tag_key(raw: str) -> str:
    from services.tag_store import format_tag_key, parse_tag_key

    source, tag_id = parse_tag_key(str(raw or "").strip())
    return format_tag_key(source, tag_id)


def normalize_guest_policy_dict(raw: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Validate and normalize a raw guest policy dict into canonical persisted shape."""
    src = raw if isinstance(raw, dict) else {}

    raw_areas = src.get("areas") if isinstance(src.get("areas"), dict) else {}
    areas = {k: bool(raw_areas.get(k, DEFAULT_AREAS[k])) for k in AREA_KEYS}

    raw_search = src.get("search_modes") if isinstance(src.get("search_modes"), dict) else {}
    search_modes = {k: bool(raw_search.get(k, DEFAULT_SEARCH_MODES[k])) for k in SEARCH_MODE_KEYS}

    raw_caps = src.get("capabilities") if isinstance(src.get("capabilities"), dict) else {}
    capabilities = {k: bool(raw_caps.get(k, DEFAULT_CAPABILITIES[k])) for k in CAPABILITY_KEYS}

    folder_scope = str(src.get("folder_scope") or "selected").strip().lower()
    if folder_scope not in {"selected", "all"}:
        raise ValueError("folder_scope must be 'selected' or 'all'")

    raw_folders = src.get("allowed_folders")
    if raw_folders is None:
        raw_folders = []
    if not isinstance(raw_folders, (list, tuple)):
        raise ValueError("allowed_folders must be a list of relative paths")
    if len(raw_folders) > 500:
        raise ValueError("allowed_folders cannot exceed 500 entries")
    norm_folders: list[str] = []
    seen_f: set[str] = set()
    for entry in raw_folders:
        c = canonicalize_relpath(str(entry or ""))
        if not c:
            continue
        if c not in seen_f:
            seen_f.add(c)
            norm_folders.append(c)
    norm_folders.sort()

    tag_scope = str(src.get("tag_scope") or "all").strip().lower()
    if tag_scope not in {"all", "selected"}:
        raise ValueError("tag_scope must be 'all' or 'selected'")

    raw_tags = src.get("allowed_tags")
    if raw_tags is None:
        raw_tags = []
    if not isinstance(raw_tags, (list, tuple)):
        raise ValueError("allowed_tags must be a list of tag keys")
    if len(raw_tags) > 2000:
        raise ValueError("allowed_tags cannot exceed 2000 entries")
    norm_tags: list[str] = []
    seen_t: set[str] = set()
    for entry in raw_tags:
        s = str(entry or "").strip()
        if not s:
            continue
        canon_tag = _validate_tag_key(s)
        if canon_tag not in seen_t:
            seen_t.add(canon_tag)
            norm_tags.append(canon_tag)
    norm_tags.sort()

    return {
        "areas": areas,
        "search_modes": search_modes,
        "capabilities": capabilities,
        "folder_scope": folder_scope,
        "allowed_folders": norm_folders,
        "tag_scope": tag_scope,
        "allowed_tags": norm_tags,
    }


@dataclass(frozen=True)
class GuestPolicy:
    guest_id: str
    username: str
    display_name: str
    areas: dict[str, bool]
    search_modes: dict[str, bool]
    capabilities: dict[str, bool]
    folder_scope: str
    allowed_folders: tuple[str, ...]
    tag_scope: str
    allowed_tags: tuple[str, ...]
    scope_fingerprint: str

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "GuestPolicy":
        norm = normalize_guest_policy_dict(record.get("policy"))
        areas = norm["areas"]
        search_modes = norm["search_modes"]
        capabilities = norm["capabilities"]
        folder_scope = norm["folder_scope"]
        pruned_folders = prune_nested_folders(norm["allowed_folders"])
        tag_scope = norm["tag_scope"]
        allowed_tags = tuple(norm["allowed_tags"])

        fav_only = (
            bool(areas.get("favorites"))
            and not areas.get("folders")
            and not areas.get("tags")
            and not areas.get("persons")
            and not areas.get("search")
        )
        fp_src = json.dumps(
            {
                "fs": folder_scope,
                "af": list(pruned_folders),
                "ts": tag_scope,
                "at": list(allowed_tags),
                "fo": fav_only,
                "ar": areas,
                "sm": search_modes,
                "cp": capabilities,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:16]

        return cls(
            guest_id=str(record.get("id") or ""),
            username=str(record.get("username") or ""),
            display_name=str(record.get("display_name") or ""),
            areas=areas,
            search_modes=search_modes,
            capabilities=capabilities,
            folder_scope=folder_scope,
            allowed_folders=pruned_folders,
            tag_scope=tag_scope,
            allowed_tags=allowed_tags,
            scope_fingerprint=fp,
        )

    def can_area(self, area: str) -> bool:
        return bool(self.areas.get(area, False))

    def can_search_mode(self, mode: str) -> bool:
        if not self.can_area("search"):
            return False
        key = "video_image" if mode == "video-image" else mode
        return bool(self.search_modes.get(key, False))

    def can_capability(self, cap: str) -> bool:
        return bool(self.capabilities.get(cap, False))

    @property
    def has_any_browse_area(self) -> bool:
        return any(self.can_area(k) for k in ("folders", "favorites", "tags", "persons", "search"))

    @property
    def is_favorites_only_file_scope(self) -> bool:
        return (
            self.can_area("favorites")
            and not self.can_area("folders")
            and not self.can_area("tags")
            and not self.can_area("persons")
            and not self.can_area("search")
        )

    @property
    def has_folder_restriction(self) -> bool:
        return self.folder_scope == "selected"

    @property
    def has_tag_restriction(self) -> bool:
        return self.tag_scope == "selected"

    @property
    def has_any_file_restriction(self) -> bool:
        return (
            self.has_folder_restriction
            or self.has_tag_restriction
            or self.is_favorites_only_file_scope
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "username": self.username,
            "display_name": self.display_name,
            "areas": dict(self.areas),
            "search_modes": dict(self.search_modes),
            "capabilities": dict(self.capabilities),
            "folder_scope": self.folder_scope,
            "allowed_folders": list(self.allowed_folders),
            "tag_scope": self.tag_scope,
            "allowed_tags": list(self.allowed_tags),
        }


@dataclass(frozen=True)
class AuthContext:
    role: str = ROLE_ADMIN
    username: Optional[str] = None
    guest_id: Optional[str] = None
    display_name: Optional[str] = None
    policy: Optional[GuestPolicy] = None

    @property
    def is_guest(self) -> bool:
        return self.role == ROLE_GUEST and self.policy is not None


_DEFAULT_ADMIN_CTX = AuthContext(role=ROLE_ADMIN)
_current_auth_ctx: contextvars.ContextVar[AuthContext] = contextvars.ContextVar(
    "aismart_auth_ctx",
    default=_DEFAULT_ADMIN_CTX,
)


def set_current_auth_context(ctx: AuthContext) -> contextvars.Token:
    return _current_auth_ctx.set(ctx)


def reset_current_auth_context(token: contextvars.Token) -> None:
    _current_auth_ctx.reset(token)


def get_current_auth_context() -> AuthContext:
    return _current_auth_ctx.get()


def get_current_guest_policy() -> Optional[GuestPolicy]:
    ctx = _current_auth_ctx.get()
    return ctx.policy if ctx.is_guest else None


def is_current_request_guest() -> bool:
    return _current_auth_ctx.get().is_guest


def invalidate_guest_runtime_caches() -> None:
    with _TAG_IDS_CACHE_LOCK:
        _TAG_IDS_CACHE.clear()


# ── Middleware-level centralized guest gate ──


def check_guest_request_allowed(
    policy: GuestPolicy,
    method: str,
    path: str,
    query_params: Any = None,
) -> tuple[bool, str]:
    """Return (allowed, denial_reason) for a guest HTTP request.

    Enforces strict read-only semantics plus area/capability gates BEFORE any
    route handler runs. Fine-grained folder/tag/file scope is enforced inside
    each data route.
    """
    m = (method or "GET").upper()
    p = (path or "/").rstrip("/") or "/"

    # Always allow safe landing & auth endpoints (public paths already bypassed earlier)
    if p in {"/", "/api/auth/me"} and m in {"GET", "HEAD", "OPTIONS"}:
        return True, ""

    # Block admin-only paths immediately regardless of method
    if p in _ADMIN_ONLY_EXACT_PATHS or any(p.startswith(pref) for pref in _ADMIN_ONLY_PREFIXES):
        return False, "访客账号无权访问管理接口"

    # Strict read-only HTTP method enforcement
    if m not in {"GET", "HEAD", "OPTIONS"}:
        if m == "POST" and p in _GUEST_ALLOWED_POST_PATHS:
            if p == "/api/thumbnails/batch" and not policy.has_any_browse_area:
                return False, "管理员暂未开放任何可浏览区域"
            if p == "/api/search/image" and not policy.can_search_mode("image"):
                return False, "管理员未开放以图搜图功能"
            if p == "/api/search/video-image" and not policy.can_search_mode("video_image"):
                return False, "管理员未开放以图搜视频功能"
            if p == "/api/media/prewarm" and not policy.has_any_browse_area:
                return False, "管理员未开放媒体浏览区域"
            return True, ""
        return False, "访客账号为只读权限，无权执行修改或管理操作"

    # GET/HEAD/OPTIONS feature-area gates
    if p == "/api/file_tree":
        if not policy.can_area("folders"):
            return False, "管理员未开放文件目录区域"
        return True, ""

    if p == "/api/tag_file_tree" or p == "/api/gallery/tag-total":
        if not policy.can_area("tags"):
            return False, "管理员未开放标签区域"
        return True, ""

    if p == "/api/favorites":
        if not policy.can_area("favorites"):
            return False, "管理员未开放收藏夹区域"
        return True, ""

    if p == "/api/tags" or p == "/api/tags/catalog" or p == "/api/tags/stats" or p.startswith("/api/tags/"):
        if not policy.can_area("tags"):
            return False, "管理员未开放标签区域"
        return True, ""

    if p.startswith("/api/faces/"):
        if not policy.can_area("persons"):
            return False, "管理员未开放人物区域"
        return True, ""

    if p == "/api/timeline":
        if not policy.can_area("timeline"):
            return False, "管理员未开放时间线区域"
        q = query_params or {}
        tag_val = str(q.get("tag") or "").strip()
        person_val = str(q.get("person_id") or "").strip()
        fav_val = str(q.get("favorite") or "").strip().lower()
        folder_val = str(q.get("folder") or "").strip()
        if tag_val and not policy.can_area("tags"):
            return False, "管理员未开放标签区域"
        if person_val and person_val != "0" and not policy.can_area("persons"):
            return False, "管理员未开放人物区域"
        if fav_val in {"1", "true", "yes"} and not policy.can_area("favorites"):
            return False, "管理员未开放收藏夹区域"
        if folder_val and not policy.can_area("folders"):
            return False, "管理员未开放文件目录区域"
        if (
            not tag_val
            and not (person_val and person_val != "0")
            and fav_val not in {"1", "true", "yes"}
            and not policy.can_area("folders")
            and not policy.is_favorites_only_file_scope
        ):
            return False, "管理员未开放全部图库目录浏览"
        return True, ""

    if p == "/api/search/color":
        if not policy.can_search_mode("color"):
            return False, "管理员未开放色调搜索功能"
        return True, ""

    if p == "/api/search":
        if not policy.can_area("search"):
            return False, "管理员未开放搜索功能"
        search_type = ""
        if query_params is not None:
            search_type = str(query_params.get("type") or "filename").strip().lower()
        mode = "description" if search_type == "description" else "filename"
        if not policy.can_search_mode(mode):
            return False, "管理员未开放该搜索模式"
        return True, ""

    if p.startswith("/api/description/"):
        if not policy.can_capability("allow_description"):
            return False, "管理员未开放查看 AI 描述权限"
        return True, ""

    if p.startswith("/api/download/"):
        if not policy.can_capability("allow_download"):
            return False, "管理员未开放下载权限"
        return True, ""

    if p.startswith("/api/gallery/locate/"):
        if not policy.can_area("folders"):
            return False, "管理员未开放文件目录区域"
        return True, ""

    if p == "/api/gallery":
        q = query_params or {}
        tag_val = str(q.get("tag") or "").strip()
        person_val = str(q.get("person_id") or "").strip()
        fav_val = str(q.get("favorite") or "").strip()
        tl_val = str(q.get("timeline") or "").strip()
        folder_val = str(q.get("folder") or "").strip()
        if tag_val and not policy.can_area("tags"):
            return False, "管理员未开放标签区域"
        if person_val and person_val != "0" and not policy.can_area("persons"):
            return False, "管理员未开放人物区域"
        if fav_val in {"1", "true", "yes"} and not policy.can_area("favorites"):
            return False, "管理员未开放收藏夹区域"
        if tl_val and not policy.can_area("timeline"):
            return False, "管理员未开放时间线区域"
        if folder_val and not policy.can_area("folders"):
            return False, "管理员未开放文件目录区域"
        if not tag_val and not (person_val and person_val != "0") and fav_val not in {"1", "true", "yes"}:
            if not policy.can_area("folders"):
                return False, "管理员未开放全部图库目录浏览"
        return True, ""

    # Media / viewer / stats / extensions: allowed if guest has at least one browse area
    # (individual file/folder scope is strictly verified inside each route).
    if p in {"/api/gallery/stats", "/api/gallery/extensions"}:
        if not policy.has_any_browse_area:
            return False, "管理员暂未开放任何可浏览区域"
        q = query_params or {}
        if str(q.get("folder") or "").strip() and not policy.can_area("folders"):
            return False, "管理员未开放文件目录区域"
        return True, ""

    if any(
        p.startswith(pref)
        for pref in (
            "/api/thumbnail/",
            "/api/file/",
            "/api/file-viewport/",
            "/api/file_info/",
            "/api/video/",
            "/api/video-stream/",
            "/api/video-meta/",
            "/api/video-sprite-meta/",
            "/api/video-sprite-image/",
            "/api/video-hls-playlist/",
            "/api/video-hls-seg/",
            "/api/video-subtitle-vtt/",
        )
    ):
        if not policy.has_any_browse_area:
            return False, "管理员暂未开放任何可浏览区域"
        return True, ""

    # Fail-closed for any unknown /api/* route!
    if p.startswith("/api/"):
        return False, "访客账号无权访问该接口"

    return True, ""


# ── Folder scope helpers ──


def is_relpath_in_folder_scope(policy: Optional[GuestPolicy], rel_path: str) -> bool:
    """Return True if a file relative_path is allowed by policy's folder scope."""
    if policy is None:
        return True
    try:
        canon = canonicalize_relpath(rel_path)
    except ValueError:
        return False
    if not canon:
        return False
    if not policy.has_folder_restriction:
        return True
    if not policy.allowed_folders:
        return False
    return any(canon.startswith(af + "/") for af in policy.allowed_folders)


def folder_node_visibility(policy: Optional[GuestPolicy], folder_path: str) -> tuple[bool, bool]:
    """Return (visible, fully_allowed) for a directory node in file_tree.

    - visible=True, fully_allowed=True: folder itself is allowed (or descendant of an allowed folder).
    - visible=True, fully_allowed=False: ancestor leading down to one or more allowed subfolders.
    - visible=False, fully_allowed=False: completely outside guest scope (must be hidden).
    """
    if policy is None or not policy.has_folder_restriction:
        return True, True
    if not policy.allowed_folders:
        return False, False
    try:
        norm = canonicalize_relpath(folder_path)
    except ValueError:
        return False, False
    if not norm:
        return True, False
    for af in policy.allowed_folders:
        if norm == af or norm.startswith(af + "/"):
            return True, True
    for af in policy.allowed_folders:
        if af.startswith(norm + "/"):
            return True, False
    return False, False


def effective_folder_ranges(
    policy: Optional[GuestPolicy],
    requested_folder: str = "",
    *,
    sep: Optional[str] = None,
) -> tuple[bool, list[tuple[str, str]]]:
    """Intersect optional `requested_folder` with guest's folder whitelist.

    Returns `(is_restricted, ranges)`:
      - `(False, [])`: no folder filter needed (full library).
      - `(True, [])`: empty intersection (0 matching rows).
      - `(True, [(lo, hi), ...])`: disjoint half-open relative_path ranges.
    """
    s = sep or db_path_sep()
    req_norm = ""
    if requested_folder:
        try:
            req_norm = canonicalize_relpath(requested_folder)
        except ValueError:
            return True, []

    if policy is None or not policy.has_folder_restriction:
        if not req_norm:
            return False, []
        return True, [folder_range_pattern(req_norm, sep=s)]

    afs = policy.allowed_folders
    if not afs:
        return True, []

    if not req_norm:
        return True, [folder_range_pattern(af, sep=s) for af in afs]

    # Case 1: requested folder is equal to or inside an allowed folder
    for af in afs:
        if req_norm == af or req_norm.startswith(af + "/"):
            return True, [folder_range_pattern(req_norm, sep=s)]

    # Case 2: requested folder is a strict ancestor of one or more allowed folders
    prefix = req_norm + "/"
    descendants = [af for af in afs if af.startswith(prefix)]
    if descendants:
        return True, [folder_range_pattern(af, sep=s) for af in descendants]

    # Case 3: disjoint
    return True, []


def sqlalchemy_folder_condition(
    file_model: Any,
    policy: Optional[GuestPolicy],
    requested_folder: str = "",
) -> tuple[bool, Any]:
    """Build SQLAlchemy WHERE clause for folder scope.

    Returns `(always_empty, clause_or_none)`.
    """
    restricted, ranges = effective_folder_ranges(policy, requested_folder)
    if not restricted:
        return False, None
    if not ranges:
        return True, None
    if len(ranges) == 1:
        lo, hi = ranges[0]
        return False, and_(file_model.relative_path >= lo, file_model.relative_path < hi)
    return False, or_(
        *(and_(file_model.relative_path >= lo, file_model.relative_path < hi) for lo, hi in ranges)
    )


def raw_sql_folder_condition(
    policy: Optional[GuestPolicy],
    requested_folder: str = "",
    *,
    column: str = "relative_path",
    sep: Optional[str] = None,
) -> tuple[bool, str, list[Any]]:
    """Build raw SQL AND-able clause for folder scope.

    Returns `(always_empty, sql_fragment_without_leading_AND, params)`.
    """
    restricted, ranges = effective_folder_ranges(policy, requested_folder, sep=sep)
    if not restricted:
        return False, "", []
    if not ranges:
        return True, "1=0", []
    if len(ranges) == 1:
        lo, hi = ranges[0]
        return False, f"({column}>=? AND {column}<?)", [lo, hi]
    parts = [f"({column}>=? AND {column}<?)" for _ in ranges]
    params: list[Any] = []
    for lo, hi in ranges:
        params.extend((lo, hi))
    return False, "(" + " OR ".join(parts) + ")", params


# ── Tag whitelist & hidden tag helpers ──


def _hidden_tag_keys() -> set[str]:
    try:
        from services import tag_hidden
        loaded = tag_hidden.load() or {}
        hidden_map = loaded.get("hidden") if isinstance(loaded, dict) else {}
    except Exception:
        return set()
    if not isinstance(hidden_map, dict):
        return set()
    keys: set[str] = set()
    for source, ids in hidden_map.items():
        for tid in ids or ():
            keys.add(f"{source}:{tid}")
    return keys


def get_effective_allowed_tags(policy: Optional[GuestPolicy]) -> tuple[Optional[set[str]], set[str]]:
    """Return (allowed_set_or_none, hidden_set) for a guest.

    - For admin (`policy is None`): returns `(None, set())`.
    - For guest with `tag_scope == "all"`: returns `(None, hidden_set)`.
    - For guest with `tag_scope == "selected"`: returns `(set(allowed_tags) - hidden_set, hidden_set)`.
    """
    if policy is None:
        return None, set()
    hidden = _hidden_tag_keys()
    if policy.has_tag_restriction:
        return set(policy.allowed_tags) - hidden, hidden
    return None, hidden


def is_tag_key_allowed_for_guest(policy: Optional[GuestPolicy], tag_key: str) -> bool:
    if policy is None:
        return True
    if not policy.can_area("tags"):
        return False
    try:
        canon = _validate_tag_key(tag_key)
    except Exception:
        return False
    allowed_set, hidden = get_effective_allowed_tags(policy)
    if canon in hidden:
        return False
    if allowed_set is not None:
        return canon in allowed_set
    return True


def _tag_filter_sql_for_source(source: str, alias: str = "ft") -> tuple[str, tuple[Any, ...]]:
    from services.tag_aggregate import DEFAULT_TAG_FILTER_POLICY, _source_filter_sql
    return _source_filter_sql(source, alias, DEFAULT_TAG_FILTER_POLICY)


def _group_tag_keys_by_source(tag_keys: set[str]) -> dict[str, list[int]]:
    from services.tag_store import parse_tag_key

    grouped: dict[str, list[int]] = {}
    for key in sorted(tag_keys):
        try:
            src, tid = parse_tag_key(key)
        except ValueError:
            continue
        grouped.setdefault(src, []).append(int(tid))
    return grouped


def is_file_id_in_tag_scope(policy: Optional[GuestPolicy], file_id: int) -> bool:
    """O(1) indexed check whether `file_id` carries at least one tag in `policy.allowed_tags`."""
    if policy is None or not policy.has_tag_restriction:
        return True
    allowed_set, _hidden = get_effective_allowed_tags(policy)
    if not allowed_set:
        return False
    grouped = _group_tag_keys_by_source(allowed_set)
    if not grouped:
        return False

    from services import tag_store
    from models.database import sqlite_readonly_uri

    for source, tag_ids in grouped.items():
        db_path = tag_store.tag_store_path(source)
        if not db_path or not os.path.isfile(db_path):
            continue
        pred, pred_params = _tag_filter_sql_for_source(source, "ft")
        conn = None
        try:
            conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=10)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            for start in range(0, len(tag_ids), 500):
                chunk = tag_ids[start:start + 500]
                ph = ",".join("?" * len(chunk))
                row = conn.execute(
                    f"SELECT 1 FROM file_tags ft WHERE ft.file_id=? AND ft.tag_id IN ({ph}) AND ({pred}) LIMIT 1",
                    (int(file_id), *chunk, *pred_params),
                ).fetchone()
                if row is not None:
                    return True
        except sqlite3.Error:
            continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    return False


def get_allowed_tag_file_ids(policy: Optional[GuestPolicy]) -> Optional[set[int]]:
    """Return the set of file_ids matching `policy.allowed_tags` (or None if tag_scope == 'all')."""
    if policy is None or not policy.has_tag_restriction:
        return None
    allowed_set, _hidden = get_effective_allowed_tags(policy)
    if not allowed_set:
        return set()

    from services import tag_store, view_cache
    from models.database import sqlite_readonly_uri

    try:
        tag_gen = view_cache.tag_generation()
    except Exception:
        tag_gen = ""
    cache_key = (tuple(sorted(allowed_set)), tag_gen)
    now = time.monotonic()
    with _TAG_IDS_CACHE_LOCK:
        cached = _TAG_IDS_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _TAG_IDS_CACHE_TTL:
            return cached[0]

    grouped = _group_tag_keys_by_source(allowed_set)
    result_ids: set[int] = set()
    for source, tag_ids in grouped.items():
        db_path = tag_store.tag_store_path(source)
        if not db_path or not os.path.isfile(db_path):
            continue
        pred, pred_params = _tag_filter_sql_for_source(source, "ft")
        conn = None
        try:
            conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=30)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=10000")
            for start in range(0, len(tag_ids), 500):
                chunk = tag_ids[start:start + 500]
                ph = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT DISTINCT ft.file_id FROM file_tags ft WHERE ft.tag_id IN ({ph}) AND ({pred})",
                    (*chunk, *pred_params),
                ).fetchall()
                for (fid,) in rows:
                    result_ids.add(int(fid))
        except sqlite3.Error:
            continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    with _TAG_IDS_CACHE_LOCK:
        if len(_TAG_IDS_CACHE) >= _TAG_IDS_CACHE_LIMIT:
            _TAG_IDS_CACHE.clear()
        _TAG_IDS_CACHE[cache_key] = (result_ids, time.monotonic())
    return result_ids


def filter_file_ids_by_guest_scope_sync(
    policy: Optional[GuestPolicy],
    file_ids: list[int],
    *,
    requested_folder: str = "",
) -> list[int]:
    """Filter a list of file_ids down to those visible to `policy` (preserving input order)."""
    if policy is None:
        return list(file_ids)
    if not file_ids or not policy.has_any_browse_area:
        return []

    tag_ids = get_allowed_tag_file_ids(policy)
    if tag_ids is not None:
        candidates = [int(fid) for fid in file_ids if int(fid) in tag_ids]
    else:
        candidates = [int(fid) for fid in file_ids]
    if not candidates:
        return []

    empty_folder, folder_sql, folder_params = raw_sql_folder_condition(policy, requested_folder)
    if empty_folder:
        return []

    import config
    from models.database import sqlite_readonly_uri

    where_extra = " AND is_excluded=0"
    if policy.is_favorites_only_file_scope:
        where_extra += " AND is_favorite=1"
    if folder_sql:
        where_extra += f" AND {folder_sql}"

    allowed_ids: set[int] = set()
    conn = sqlite3.connect(sqlite_readonly_uri(config.DATABASE_PATH), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        unique_cands = list(dict.fromkeys(candidates))
        for start in range(0, len(unique_cands), 500):
            chunk = unique_cands[start:start + 500]
            ph = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT id FROM files WHERE id IN ({ph}){where_extra}",
                (*chunk, *folder_params),
            ).fetchall()
            for (fid,) in rows:
                allowed_ids.add(int(fid))
    finally:
        conn.close()

    return [fid for fid in candidates if fid in allowed_ids]


# ── Unified single-file & single-path authorization ──


def _lookup_file_meta_by_relpath_sync(rel_path: str) -> Optional[tuple[int, str, int, int]]:
    """Look up (id, relative_path, is_excluded, is_favorite) by relative_path (slash-agnostic)."""
    import config
    from models.database import sqlite_readonly_uri

    try:
        canon = canonicalize_relpath(rel_path)
    except ValueError:
        return None
    if not canon:
        return None
    alt_bs = canon.replace("/", "\\")

    db_path = getattr(config, "DATABASE_PATH", "")
    if not db_path:
        return None
    conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=10)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        row = conn.execute(
            "SELECT id, relative_path, is_excluded, is_favorite FROM files "
            "WHERE relative_path = ? OR relative_path = ? LIMIT 1",
            (alt_bs, canon),
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), str(row[1]), int(row[2] or 0), int(row[3] or 0)
    finally:
        conn.close()


def _lookup_file_meta_by_id_sync(file_id: int) -> Optional[tuple[int, str, int, int]]:
    import config
    from models.database import sqlite_readonly_uri

    db_path = getattr(config, "DATABASE_PATH", "")
    if not db_path:
        return None
    conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=10)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        row = conn.execute(
            "SELECT id, relative_path, is_excluded, is_favorite FROM files WHERE id = ? LIMIT 1",
            (int(file_id),),
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), str(row[1]), int(row[2] or 0), int(row[3] or 0)
    finally:
        conn.close()


def check_guest_can_access_path_sync(policy: Optional[GuestPolicy], rel_path: str) -> bool:
    """Return True if a guest may view/read the media at `rel_path`."""
    if policy is None:
        return True
    if not policy.has_any_browse_area:
        return False
    if not is_relpath_in_folder_scope(policy, rel_path):
        return False
    meta = _lookup_file_meta_by_relpath_sync(rel_path)
    if meta is None:
        # Fail-closed: guests may only read indexed, non-excluded files!
        return False
    file_id, db_rel, is_excluded, is_favorite = meta
    if is_excluded != 0:
        return False
    if not is_relpath_in_folder_scope(policy, db_rel):
        return False
    if policy.is_favorites_only_file_scope and not is_favorite:
        return False
    if policy.has_tag_restriction and not is_file_id_in_tag_scope(policy, file_id):
        return False
    return True


def assert_guest_can_access_path_sync(policy: Optional[GuestPolicy], rel_path: str) -> None:
    if not check_guest_can_access_path_sync(policy, rel_path):
        raise HTTPException(status_code=403, detail="访客无权访问该资源")


def check_guest_can_access_file_record_sync(policy: Optional[GuestPolicy], file_record: Any) -> bool:
    if policy is None:
        return True
    if file_record is None or not policy.has_any_browse_area:
        return False
    if int(getattr(file_record, "is_excluded", 0) or 0) != 0:
        return False
    rel_path = str(getattr(file_record, "relative_path", "") or "")
    if not is_relpath_in_folder_scope(policy, rel_path):
        return False
    if policy.is_favorites_only_file_scope and not int(getattr(file_record, "is_favorite", 0) or 0):
        return False
    if policy.has_tag_restriction and not is_file_id_in_tag_scope(policy, int(file_record.id)):
        return False
    return True


def assert_guest_can_access_file_record_sync(policy: Optional[GuestPolicy], file_record: Any) -> None:
    if not check_guest_can_access_file_record_sync(policy, file_record):
        raise HTTPException(status_code=403, detail="访客无权访问该资源")


def check_guest_can_access_file_id_sync(policy: Optional[GuestPolicy], file_id: int) -> bool:
    if policy is None:
        return True
    if not policy.has_any_browse_area:
        return False
    meta = _lookup_file_meta_by_id_sync(file_id)
    if meta is None:
        return False
    fid, db_rel, is_excluded, is_favorite = meta
    if is_excluded != 0:
        return False
    if not is_relpath_in_folder_scope(policy, db_rel):
        return False
    if policy.is_favorites_only_file_scope and not is_favorite:
        return False
    if policy.has_tag_restriction and not is_file_id_in_tag_scope(policy, fid):
        return False
    return True


def assert_guest_can_access_file_id_sync(policy: Optional[GuestPolicy], file_id: int) -> None:
    if not check_guest_can_access_file_id_sync(policy, file_id):
        raise HTTPException(status_code=403, detail="访客无权访问该资源")


def filter_thumb_batch_paths_sync(policy: Optional[GuestPolicy], paths: list[str]) -> list[bool]:
    """Return a boolean mask indicating which requested batch thumbnail paths a guest may access."""
    if policy is None:
        return [True] * len(paths)
    if not policy.has_any_browse_area or not paths:
        return [False] * len(paths)

    import config
    from models.database import sqlite_readonly_uri

    # Step 1: fast folder-scope filter
    folder_ok: list[bool] = []
    lookup_keys: list[tuple[int, str, str]] = []
    for idx, raw_p in enumerate(paths):
        if not is_relpath_in_folder_scope(policy, raw_p):
            folder_ok.append(False)
            continue
        try:
            canon = canonicalize_relpath(raw_p)
        except ValueError:
            folder_ok.append(False)
            continue
        folder_ok.append(True)
        lookup_keys.append((idx, canon.replace("/", "\\"), canon))

    if not lookup_keys:
        return [False] * len(paths)

    # Step 2: batch query files.db for non-excluded + favorite + id
    mask = [False] * len(paths)
    db_path = getattr(config, "DATABASE_PATH", "")
    if not db_path:
        return mask

    all_candidates = list({p for _, bs, fs in lookup_keys for p in (bs, fs)})
    by_rel: dict[str, tuple[int, int, int]] = {}
    conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=10)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        for start in range(0, len(all_candidates), 500):
            chunk = all_candidates[start:start + 500]
            ph = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT id, relative_path, is_excluded, is_favorite FROM files WHERE relative_path IN ({ph})",
                tuple(chunk),
            ).fetchall()
            for fid, rel, excl, fav in rows:
                by_rel[str(rel)] = (int(fid), int(excl or 0), int(fav or 0))
    finally:
        conn.close()

    for idx, bs, fs in lookup_keys:
        meta = by_rel.get(bs) or by_rel.get(fs)
        if meta is None:
            continue
        fid, excl, fav = meta
        if excl != 0:
            continue
        if policy.is_favorites_only_file_scope and not fav:
            continue
        if policy.has_tag_restriction and not is_file_id_in_tag_scope(policy, fid):
            continue
        mask[idx] = True

    return mask


def guest_cache_scope_prefix(policy: Optional[GuestPolicy]) -> str:
    """Return a cache-key prefix that isolates guest caches from admin and other guests."""
    if policy is None:
        return ""
    return f"g:{policy.scope_fingerprint}|"
