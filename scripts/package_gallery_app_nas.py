# PURPOSE: Export one verified Linux AMD64 Gallery App image for direct NAS Docker deployment.
# WHEN: The locally accepted App image is handed to another AMD64 NAS without a registry.
# MAINTAIN: Pin the image in Compose and hash every delivered file.
# DO NOT: Build images, include Workers or credentials, overwrite output, or contact a NAS.
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import uuid

from services.profile_snapshot import ProfileSnapshotError, verify_profile_snapshot


SCHEMA = "gallery-app-nas-bundle"
SCHEMA_VERSION = 4
IMAGE_MARKER = "${GALLERY_APP_IMAGE:?set Gallery App image reference}"
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class NasPackageError(RuntimeError):
    pass


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evidence(path: Path) -> dict:
    return {"sha256": _hash(path), "size": path.stat().st_size}


def _regular_file(value, label: str) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_file():
        raise NasPackageError(f"{label} must be a regular file")
    return path.resolve()


def _json_file(value, label: str) -> Path:
    path = _regular_file(value, label)
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NasPackageError(f"{label} must contain valid JSON") from error
    return path


def _validate_compose(compose: str) -> None:
    lowered = compose.lower()
    if "build:" in lowered or "worker_token" in lowered or "\n  worker:" in lowered:
        raise NasPackageError("NAS App Compose must not build or depend on a Worker")
    if compose.count(IMAGE_MARKER) != 1 or "pull_policy: missing" not in compose:
        raise NasPackageError("NAS App Compose image contract is invalid")
    if ":/library:ro" not in compose or ":/data:rw" not in compose:
        raise NasPackageError("NAS App Compose mount contract is invalid")
    if (
        'entrypoint: ["python", "/app/scripts/container_secret_entrypoint.py"]' not in compose
        or 'command: ["python", "-m", "deploy.nas.nas_existing_data_bootstrap", "python", "cli.py"'
        not in compose
    ):
        raise NasPackageError("NAS App Compose bootstrap contract is invalid")


def _posix_path(value, label: str) -> str:
    text = str(value or "").rstrip("/")
    path = PurePosixPath(text)
    if not text.startswith("/") or ".." in path.parts or any(
        character in text for character in ("\n", "\r", ":")
    ):
        raise NasPackageError(f"{label} must be an absolute POSIX path")
    return text


def _runtime_id(value, label: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise NasPackageError(f"{label} must be a positive integer") from error
    if not 1 <= parsed <= 2**31 - 1:
        raise NasPackageError(f"{label} must be a positive integer")
    return parsed


def _supplementary_gids(value, primary_gid: int) -> tuple[int, ...]:
    tokens = value.split(",") if isinstance(value, str) else list(value or ())
    groups = []
    for token in tokens:
        if isinstance(token, str) and not token.strip():
            continue
        parsed = _runtime_id(token, "Supplementary GID")
        if parsed != primary_gid and parsed not in groups:
            groups.append(parsed)
    return tuple(groups)


def _inspect_image(image: str, runner) -> dict:
    result = runner(
        ["docker", "image", "inspect", image],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise NasPackageError("Gallery App image is unavailable")
    try:
        records = json.loads(result.stdout)
        record = records[0]
    except (json.JSONDecodeError, IndexError, KeyError, TypeError) as error:
        raise NasPackageError("Docker image inspection output is invalid") from error
    if record.get("Os") != "linux" or record.get("Architecture") != "amd64":
        raise NasPackageError("Gallery App NAS image must be linux/amd64")
    user = str(record.get("Config", {}).get("User", "")).strip().lower()
    if user in {"", "0", "0:0", "root"}:
        raise NasPackageError("Gallery App image must default to a non-root user")
    image_id = str(record.get("Id", ""))
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise NasPackageError("Gallery App image ID is invalid")
    return record


def package_nas_bundle(*, image: str, compose_template, destination, revision: str,
                       library_host, data_host, deployment_root, database_profile,
                       profile_bundle, windows_tool, ubuntu_tool, sbom, evidence_dir,
                       host_port=37423, runtime_uid=10001, runtime_gid=10001,
                       supplementary_gids=(), runner=subprocess.run) -> dict:
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise NasPackageError("NAS bundle destination already exists")
    if not REVISION_PATTERN.fullmatch(str(revision)):
        raise NasPackageError("Git revision must be a full commit hash")
    record = _inspect_image(image, runner)
    compose = Path(compose_template)
    if compose.is_symlink() or not compose.is_file():
        raise NasPackageError("Compose template must be a regular file")
    compose_text = compose.read_text(encoding="utf-8")
    _validate_compose(compose_text)
    library_host = _posix_path(library_host, "Library host")
    data_host = _posix_path(data_host, "Data host")
    deployment_root = _posix_path(deployment_root, "Deployment root")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", str(database_profile or "")):
        raise NasPackageError("Database profile is invalid")
    if not 1 <= int(host_port) <= 65535:
        raise NasPackageError("NAS host port is invalid")
    runtime_uid = _runtime_id(runtime_uid, "Runtime UID")
    runtime_gid = _runtime_id(runtime_gid, "Runtime GID")
    supplementary_gids = _supplementary_gids(supplementary_gids, runtime_gid)
    if any(character.isspace() for character in str(image)) or "=" in str(image):
        raise NasPackageError("Gallery App image reference is invalid")
    profile_bundle = Path(profile_bundle).resolve()
    try:
        profile_manifest = verify_profile_snapshot(profile_bundle)
    except ProfileSnapshotError as error:
        raise NasPackageError("Gallery profile snapshot is invalid") from error
    if profile_manifest.get("profile") != str(database_profile):
        raise NasPackageError("Gallery profile snapshot does not match the deployment profile")
    windows_tool = _regular_file(windows_tool, "Windows galleryctl")
    ubuntu_tool = _regular_file(ubuntu_tool, "Ubuntu galleryctl")
    sbom = _json_file(sbom, "Gallery App SBOM")
    evidence_dir = Path(evidence_dir).resolve()
    if evidence_dir.is_symlink() or not evidence_dir.is_dir():
        raise NasPackageError("Gallery App acceptance evidence directory is invalid")
    evidence_names = (
        "cli-oracle.json", "docker-acceptance.json", "restart-acceptance.json",
    )
    evidence_files = {
        name: _json_file(evidence_dir / name, f"Gallery App {name}")
        for name in evidence_names
    }

    pending = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.pending"
    )
    if pending.exists() or pending.is_symlink():
        raise NasPackageError("NAS bundle pending destination already exists")
    pending.mkdir(parents=True, mode=0o700)
    (pending / "images").mkdir()
    (pending / "profile").mkdir()
    shutil.copytree(profile_bundle, pending / "profile" / "Photos_TEST")
    (pending / "tools").mkdir()
    shutil.copyfile(windows_tool, pending / "tools" / "galleryctl.exe")
    shutil.copyfile(ubuntu_tool, pending / "tools" / "galleryctl")
    (pending / "sbom").mkdir()
    shutil.copyfile(sbom, pending / "sbom" / "gallery-app.spdx.json")
    (pending / "evidence").mkdir()
    for name, source in evidence_files.items():
        shutil.copyfile(source, pending / "evidence" / name)
    archive = pending / "images" / "gallery-app-amd64.tar"
    saved = runner(
        ["docker", "image", "save", "--output", str(archive), image],
        capture_output=True, text=True, check=False,
    )
    if saved.returncode != 0 or not archive.is_file():
        raise NasPackageError("Docker image export failed")
    shutil.copyfile(compose, pending / "docker-compose.yml")
    example = compose.parent / ".env.example"
    if example.is_symlink() or not example.is_file():
        raise NasPackageError("NAS environment example must be a regular file")
    shutil.copyfile(example, pending / ".env.example")
    (pending / ".env").write_text(
        f"GALLERY_APP_IMAGE={image}\n"
        f"GALLERY_SOURCE_DIR={library_host}\n"
        f"GALLERY_DATA_DIR={data_host}\n"
        f"GALLERY_DATABASE_PROFILE={database_profile}\n"
        f"GALLERY_APP_PORT={int(host_port)}\n"
        "GALLERY_EXPECTED_FILE_COUNT=3977\n"
        "GALLERY_EXPECTED_IMAGE_COUNT=3967\n"
        "GALLERY_EXPECTED_DATABASE_COUNT=8\n"
        f"PUID={runtime_uid}\n"
        f"PGID={runtime_gid}\n"
        f"SUPPLEMENTARY_GIDS={','.join(str(value) for value in supplementary_gids)}\n",
        encoding="utf-8",
        newline="\n",
    )
    (pending / "README-NAS.txt").write_text(
        "Gallery App NAS deployment bundle (Linux AMD64 only)\n\n"
        "Upload this complete folder to the NAS. Do not rename or omit files.\n\n"
        "Synology Container Manager GUI:\n"
        "  1. Import images/gallery-app-amd64.tar in Image.\n"
        "  2. Create a Project from this folder and docker-compose.yml.\n"
        f"  3. Confirm the source exists: {library_host} (mounted read-only).\n"
        f"  4. Confirm the existing database directory exists: {data_host}.\n"
        f"  5. Runtime identity is UID/GID {runtime_uid}/{runtime_gid}"
        f" with supplementary groups {','.join(str(value) for value in supplementary_gids) or 'none'}.\n"
        "  6. Ensure that identity can read the library and write the database directory.\n"
        "  7. First start validates paths, counts, and SQLite after dropping privileges.\n"
        f"  8. Open: http://NAS_IP:{int(host_port)}/\n\n"
        "Docker Compose CLI:\n"
        "  1. Run: docker image load --input images/gallery-app-amd64.tar\n"
        "  2. Run: docker compose -p gallery-app -f docker-compose.yml up -d\n\n"
        "Data contract:\n"
        f"  {library_host} is mounted read-only at /library; media is never copied.\n"
        f"  {data_host} is mounted read-write at /data using database profile {database_profile}.\n"
        "  If migrating from this bundle, copy the contents of profile/Photos_TEST/payload into an empty data directory.\n"
        "  Do not point GALLERY_DATA_DIR at the snapshot envelope and never merge it over existing files.\n"
        "  Existing file IDs, stored paths, tags, faces, vectors, and settings are preserved.\n"
        "  Startup stops before Gallery if a database is corrupt or a recorded source file is missing.\n",
        encoding="utf-8",
        newline="\n",
    )
    checksum_names = tuple(sorted(
        relative
        for path in pending.rglob("*")
        if path.is_file()
        for relative in (path.relative_to(pending).as_posix(),)
        if relative not in {"SHA256SUMS", "manifest.json"}
    ))
    (pending / "SHA256SUMS").write_text(
        "".join(
            f"{_hash(pending / Path(*name.split('/')))}  {name}\n"
            for name in checksum_names
        ),
        encoding="ascii",
        newline="\n",
    )
    files = {
        name: _evidence(pending / Path(*name.split('/')))
        for name in (*checksum_names, "SHA256SUMS")
    }
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "revision": revision,
        "image": {
            "reference": image,
            "id": record["Id"],
            "os": record["Os"],
            "architecture": record["Architecture"],
        },
        "deployment": {
            "host_port": int(host_port),
            "library_host": str(library_host),
            "data_host": str(data_host),
            "deployment_root": str(deployment_root),
            "database_profile": str(database_profile),
            "runtime_identity": {
                "uid": runtime_uid,
                "gid": runtime_gid,
                "supplementary_gids": list(supplementary_gids),
            },
        },
        "files": files,
    }
    (pending / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    os.replace(pending, destination)
    return manifest


def verify_nas_bundle(root) -> dict:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise NasPackageError("NAS bundle root is invalid")
    paths = list(root.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise NasPackageError("NAS bundle must not contain symlinks")
    required = {
        "images/gallery-app-amd64.tar", "docker-compose.yml", ".env",
        ".env.example", "README-NAS.txt", "SHA256SUMS",
        "profile/Photos_TEST/profile-manifest.json",
        "tools/galleryctl.exe", "tools/galleryctl",
        "sbom/gallery-app.spdx.json",
        "evidence/cli-oracle.json", "evidence/docker-acceptance.json",
        "evidence/restart-acceptance.json",
    }
    actual = {
        path.relative_to(root).as_posix() for path in paths if path.is_file()
    }
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NasPackageError("NAS bundle manifest is invalid") from error
    if manifest.get("schema") != SCHEMA or manifest.get("schema_version") != SCHEMA_VERSION:
        raise NasPackageError("NAS bundle manifest schema is unsupported")
    manifest_files = set(manifest.get("files", {}))
    if not required <= manifest_files or actual != manifest_files | {"manifest.json"}:
        raise NasPackageError("NAS bundle file set is invalid")
    for name, evidence in manifest.get("files", {}).items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise NasPackageError("NAS bundle manifest path is invalid")
        path = root.joinpath(*relative.parts)
        if (
            not path.is_file()
            or evidence.get("size") != path.stat().st_size
            or evidence.get("sha256") != _hash(path)
        ):
            raise NasPackageError("NAS bundle file hash does not match")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    _validate_compose(compose)
    environment = {}
    for line in (root / ".env").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            environment[key] = value
    if environment.get("GALLERY_APP_IMAGE") != manifest["image"]["reference"]:
        raise NasPackageError("NAS bundle environment image does not match")
    deployment = manifest["deployment"]
    expected_environment = {
        "GALLERY_SOURCE_DIR": deployment["library_host"],
        "GALLERY_DATA_DIR": deployment["data_host"],
        "GALLERY_DATABASE_PROFILE": deployment["database_profile"],
        "GALLERY_APP_PORT": str(deployment["host_port"]),
        "PUID": str(deployment["runtime_identity"]["uid"]),
        "PGID": str(deployment["runtime_identity"]["gid"]),
        "SUPPLEMENTARY_GIDS": ",".join(
            str(value) for value in deployment["runtime_identity"]["supplementary_gids"]
        ),
    }
    if any(environment.get(key) != value for key, value in expected_environment.items()):
        raise NasPackageError("NAS bundle environment deployment does not match")
    try:
        profile = verify_profile_snapshot(root / "profile" / "Photos_TEST")
    except ProfileSnapshotError as error:
        raise NasPackageError("NAS bundle profile snapshot is invalid") from error
    if profile.get("profile") != deployment["database_profile"]:
        raise NasPackageError("NAS bundle profile does not match deployment")
    _json_file(root / "sbom" / "gallery-app.spdx.json", "Gallery App SBOM")
    for name in ("cli-oracle.json", "docker-acceptance.json", "restart-acceptance.json"):
        _json_file(root / "evidence" / name, f"Gallery App {name}")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    package = subparsers.add_parser("package")
    package.add_argument("--image", required=True)
    package.add_argument("--compose", type=Path, required=True)
    package.add_argument("--destination", type=Path, required=True)
    package.add_argument("--revision", required=True)
    package.add_argument("--library-host", required=True)
    package.add_argument("--data-host", required=True)
    package.add_argument("--deployment-root", required=True)
    package.add_argument("--database-profile", required=True)
    package.add_argument("--profile-bundle", type=Path, required=True)
    package.add_argument("--windows-tool", type=Path, required=True)
    package.add_argument("--ubuntu-tool", type=Path, required=True)
    package.add_argument("--sbom", type=Path, required=True)
    package.add_argument("--evidence-dir", type=Path, required=True)
    package.add_argument("--host-port", type=int, default=37423)
    package.add_argument("--runtime-uid", type=int, default=10001)
    package.add_argument("--runtime-gid", type=int, default=10001)
    package.add_argument("--supplementary-gids", default="")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    result = (
        package_nas_bundle(
            image=args.image, compose_template=args.compose,
            destination=args.destination, revision=args.revision,
            library_host=args.library_host, data_host=args.data_host,
            deployment_root=args.deployment_root, database_profile=args.database_profile,
            profile_bundle=args.profile_bundle, windows_tool=args.windows_tool,
            ubuntu_tool=args.ubuntu_tool, sbom=args.sbom, evidence_dir=args.evidence_dir,
            host_port=args.host_port, runtime_uid=args.runtime_uid,
            runtime_gid=args.runtime_gid, supplementary_gids=args.supplementary_gids,
        )
        if args.command == "package" else verify_nas_bundle(args.root)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
