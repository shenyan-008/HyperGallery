# PURPOSE: Copy selected Docker secrets into a private runtime tmpfs before dropping to Gallery's configured non-root user.
# WHEN: Published Gallery App or Worker Compose services must consume host file secrets.
# MAINTAIN: Accept only /run/secrets regular files and never print secret values.
# DO NOT: Run the Gallery application as root, follow symlinks, or copy arbitrary host paths.
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat
import sys
import uuid


SOURCE_ROOT = Path("/run/secrets")
DESTINATION_ROOT = Path("/run/gallery-secrets")
DEFAULT_UID = 10001
DEFAULT_GID = 10001
MAX_ID = 2**31 - 1
MAX_SUPPLEMENTARY_GROUPS = 64
_ENV_NAME_PATTERN = re.compile(r"^[A-Z0-9_]+$")


def _identity_id(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    if not raw.isascii() or not raw.isdigit():
        raise RuntimeError(f"{name} must be a positive integer")
    value = int(raw)
    if not 1 <= value <= MAX_ID:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


def _runtime_identity() -> tuple[int, int, list[int]]:
    uid = _identity_id("PUID", DEFAULT_UID)
    gid = _identity_id("PGID", DEFAULT_GID)
    raw_groups = os.environ.get("SUPPLEMENTARY_GIDS", "").strip()
    if not raw_groups:
        return uid, gid, []
    tokens = [token.strip() for token in raw_groups.split(",")]
    if any(not token for token in tokens):
        raise RuntimeError("SUPPLEMENTARY_GIDS must contain positive integers")
    groups = []
    for token in tokens:
        if not token.isascii() or not token.isdigit():
            raise RuntimeError("SUPPLEMENTARY_GIDS must contain positive integers")
        value = int(token)
        if not 1 <= value <= MAX_ID:
            raise RuntimeError("SUPPLEMENTARY_GIDS must contain positive integers")
        if value != gid and value not in groups:
            groups.append(value)
    if len(groups) > MAX_SUPPLEMENTARY_GROUPS:
        raise RuntimeError("SUPPLEMENTARY_GIDS contains too many groups")
    return uid, gid, groups


def _names() -> tuple[str, ...]:
    values = tuple(dict.fromkeys(value.strip() for value in os.environ.get("GALLERY_SECRET_ENV_NAMES", "").split(",") if value.strip()))
    if any(
        not _ENV_NAME_PATTERN.fullmatch(value)
        or not value.startswith("AISMART_")
        or not value.endswith("_FILE")
        for value in values
    ):
        raise RuntimeError("secret environment names are invalid")
    return values


def _source(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or path.parent != SOURCE_ROOT or path.name in {"", ".", ".."}:
        raise RuntimeError("secret source is outside /run/secrets")
    return path


def _copy_secret(source: Path, destination: Path, uid: int, gid: int) -> None:
    if stat.S_ISLNK(os.lstat(source).st_mode):
        raise RuntimeError("secret source must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(source, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError("secret source must be a regular file")
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.pending")
        target = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        try:
            with os.fdopen(descriptor, "rb", closefd=False) as input_handle, os.fdopen(target, "wb") as output_handle:
                shutil.copyfileobj(input_handle, output_handle, length=65536)
                output_handle.flush()
                os.fsync(output_handle.fileno())
            os.chown(temporary, uid, gid)
            os.chmod(temporary, 0o400)
            os.replace(temporary, destination)
        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise
    finally:
        os.close(descriptor)


def main(argv=None) -> None:
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        raise RuntimeError("container command is required")
    target_uid, target_gid, supplementary_gids = _runtime_identity()
    names = _names()
    running_as_root = os.geteuid() == 0
    if names and not running_as_root:
        raise RuntimeError("secret bootstrap requires root")
    if names:
        resolved_sources: list[tuple[str, Path]] = []
        for name in names:
            value = os.environ.get(name, "")
            if not value:
                raise RuntimeError(f"secret environment is missing: {name}")
            source = _source(value)
            if stat.S_ISLNK(os.lstat(source).st_mode):
                raise RuntimeError("secret source must be a regular file")
            resolved_sources.append((name, source))
        if os.path.lexists(DESTINATION_ROOT):
            dest_stat = os.lstat(DESTINATION_ROOT)
            if stat.S_ISLNK(dest_stat.st_mode) or not stat.S_ISDIR(dest_stat.st_mode):
                raise RuntimeError("secret destination root must not be a symlink")
        DESTINATION_ROOT.mkdir(parents=True, exist_ok=True)
        dest_stat = os.lstat(DESTINATION_ROOT)
        if stat.S_ISLNK(dest_stat.st_mode) or not stat.S_ISDIR(dest_stat.st_mode):
            raise RuntimeError("secret destination root must not be a symlink")
        os.chown(DESTINATION_ROOT, target_uid, target_gid)
        os.chmod(DESTINATION_ROOT, 0o700)
        remapped = {}
        for name, source in resolved_sources:
            destination = DESTINATION_ROOT / name
            _copy_secret(source, destination, target_uid, target_gid)
            remapped[name] = str(destination)
        os.environ.update(remapped)
    if running_as_root:
        if hasattr(os, "setgroups"):
            os.setgroups(supplementary_gids)
        elif supplementary_gids:
            raise RuntimeError("SUPPLEMENTARY_GIDS requires os.setgroups support")
        os.setgid(target_gid)
        os.setuid(target_uid)
        if os.geteuid() != target_uid or os.getegid() != target_gid:
            raise RuntimeError("secret bootstrap failed to drop privileges")
    elif os.geteuid() != target_uid or os.getegid() != target_gid:
        raise RuntimeError("runtime identity change requires root")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
