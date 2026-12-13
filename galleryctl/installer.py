# PURPOSE: Create local Gallery controller and Worker installation contracts.
# WHEN: galleryctl plans an install, upgrade, rollback, or status read.
# MAINTAIN: Persist only versioned state, exact image digests, and secret references.
# DO NOT: Run Docker, winget, sudo, restart, read secret values, restore databases, or delete releases.
from __future__ import annotations

import getpass
import json
import os
import platform as host_platform
import re
import sqlite3
from pathlib import Path
import subprocess
import sys
import time
import uuid
import webbrowser
from contextlib import contextmanager
from functools import wraps
from urllib.parse import urlsplit


IMAGE_ID_PATTERN = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
STATE_FILE = "galleryctl-state.json"
HOST_STATE_FILE = "galleryctl-host-state.json"
SECRET_PERMISSION_CONTRACT = "owner-readable-only: POSIX mode 0400 or equivalent Windows owner-only ACL"


class SubprocessRunner:
    def __init__(self, *, health_attempts=30, health_interval=2, sleep=time.sleep):
        self.last_command = None
        self.health_attempts = int(health_attempts)
        self.health_interval = float(health_interval)
        self.sleep = sleep

    def run(self, command, *, secret_values=()):
        arguments = [str(value) for value in command]
        secrets = {str(value) for value in secret_values if value is not None}
        self.last_command = tuple(
            "<hidden>" if value in secrets else value for value in arguments
        )
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            arguments,
            check=False,
            creationflags=creationflags,
        )
        return int(completed.returncode)

    def health(self, project_name, *, expected_services, docker_sudo=False):
        prefix = ["sudo"] if docker_sudo else []
        expected_names = tuple(str(name) for name in expected_services)
        if not expected_names or len(set(expected_names)) != len(expected_names):
            raise ValueError("expected services must be unique and non-empty")
        for attempt in range(self.health_attempts):
            completed = subprocess.run(
                prefix + [
                    "docker", "compose", "-p", project_name,
                    "ps", "--format", "json",
                ],
                check=False,
                capture_output=True,
                text=True,
                creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0),
            )
            services = []
            if completed.returncode == 0 and completed.stdout.strip():
                try:
                    parsed = json.loads(completed.stdout)
                    services = parsed if isinstance(parsed, list) else [parsed]
                except json.JSONDecodeError:
                    services = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
            service_names = [str(service.get("Service", "")) for service in services]
            if (
                len(services) == len(expected_names)
                and len(set(service_names)) == len(service_names)
                and set(service_names) == set(expected_names)
                and all(
                    str(service.get("State", "")).lower() == "running"
                    and str(service.get("Health", "")).lower() == "healthy"
                    for service in services
                )
            ):
                return True
            if services and any(
                str(service.get("Health", "")).lower() not in {"", "starting", "healthy"}
                for service in services
            ):
                return False
            if attempt + 1 < self.health_attempts:
                self.sleep(self.health_interval)
        return False

    def open_url(self, url):
        return bool(webbrowser.open(str(url)))


def _root(value) -> Path:
    return Path(value).expanduser().resolve()


def _version(value: str) -> str:
    value = str(value)
    if not VERSION_PATTERN.fullmatch(value):
        raise ValueError("version must be a compact release identifier")
    return value


def _image_id(value: str) -> str:
    value = str(value)
    if not IMAGE_ID_PATTERN.fullmatch(value):
        raise ValueError("image ID must be an exact digest")
    return value


def _project_name(role: str, version: str) -> str:
    return f"gallery-{role}-" + re.sub(r"[^a-z0-9]+", "-", version.lower()).strip("-")


def _secret_ref(value) -> str:
    path = _root(value)
    if not path.is_file():
        raise FileNotFoundError(f"secret reference does not exist: {path}")
    if os.name != "nt" and path.stat().st_mode & 0o077:
        raise PermissionError(f"secret reference must satisfy {SECRET_PERMISSION_CONTRACT}")
    return str(path)


def _state_path(root: Path) -> Path:
    return root / STATE_FILE


def _load(root: Path) -> dict:
    path = _state_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"Gallery installation is not initialized: {root}")
    return json.loads(path.read_text(encoding="utf-8"))


def _restrict_owner_only(path: Path, *, acl_runner=None) -> None:
    path = Path(path)
    if os.name != "nt":
        path.chmod(0o400)
        return
    identity = os.environ.get("USERDOMAIN", "").strip()
    username = os.environ.get("USERNAME", "").strip() or getpass.getuser()
    principal = f"{identity}\\{username}" if identity else username
    command = ["icacls", str(path), "/inheritance:r", "/grant:r", f"{principal}:(F)"]
    if acl_runner is None:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        returncode = completed.returncode
    else:
        returncode = acl_runner.run(command)
    if returncode != 0:
        raise RuntimeError(f"failed to restrict state file ACL: {path}")


def _save(root: Path, state: dict) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    target = _state_path(root)
    pending = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    pending.touch(mode=0o600, exist_ok=False)
    _restrict_owner_only(pending)
    if os.name != "nt":
        pending.chmod(0o600)
    try:
        pending.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if os.name != "nt":
            pending.chmod(0o400)
        pending.replace(target)
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    return state


def _host_state_path(root: Path) -> Path:
    return root / HOST_STATE_FILE


def _load_host_state(root: Path) -> dict:
    path = _host_state_path(root)
    if not path.is_file():
        return {"schema_version": 1, "install_state": "detecting_docker"}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_host_state(root: Path, state: dict) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    target = _host_state_path(root)
    pending = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.pending")
    pending.touch(mode=0o600, exist_ok=False)
    _restrict_owner_only(pending)
    if os.name != "nt":
        pending.chmod(0o600)
    try:
        pending.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if os.name != "nt":
            pending.chmod(0o400)
        pending.replace(target)
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    return state


@contextmanager
def _installation_lock(root):
    root = _root(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".galleryctl.lock"
    created = not path.exists()
    handle = path.open("a+b")
    try:
        if created:
            if os.name == "nt":
                _restrict_owner_only(path)
            else:
                path.chmod(0o600)
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("another galleryctl operation is already in progress") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _locked_operation(function):
    @wraps(function)
    def locked(root, *args, **kwargs):
        with _installation_lock(root):
            return function(root, *args, **kwargs)
    return locked


def _run_host_step(root: Path, state: dict, runner, step: str, command) -> None:
    completed = set(state.get("completed_steps") or [])
    if step in completed:
        return
    state["install_state"] = "installing_host"
    state["retry_step"] = step
    _save_host_state(root, state)
    if runner.run(list(command)) != 0:
        raise RuntimeError(f"host installation command failed at {step}")
    state.setdefault("completed_steps", []).append(step)
    state["completed_step_index"] = len(state["completed_steps"]) - 1
    state["retry_step"] = None
    _save_host_state(root, state)


def _windows_install_commands(root: Path, resume_command: list[str]):
    runonce = " ".join(f'"{value}"' if " " in value else value for value in resume_command)
    return [
        (
            "windows_docker_desktop",
            [
                "winget", "install", "--exact", "--id", "Docker.DockerDesktop",
                "--accept-package-agreements", "--accept-source-agreements",
                "--disable-interactivity",
            ],
        ),
        (
            "windows_runonce",
            [
                "reg", "add", r"HKCU\Software\Microsoft\Windows\CurrentVersion\RunOnce",
                "/v", "GalleryctlResume", "/t", "REG_SZ", "/d", runonce, "/f",
            ],
        ),
    ]


def _resume_command(role: str, root: Path) -> list[str]:
    executable = Path(sys.executable)
    if getattr(sys, "frozen", False):
        if executable.stem.lower() == "galleryctl-gui":
            executable = executable.with_name("galleryctl.exe")
        command = [str(executable)]
    else:
        command = [str(executable)]
        command.extend(("-m", "galleryctl"))
    command.extend((role, "install" if role == "controller" else "install-from-pair"))
    command.extend(("--resume", "--root", str(root)))
    return command


def _ubuntu_install_commands(root: Path):
    cache = root / "host-cache"
    cache.mkdir(parents=True, exist_ok=True)
    docker_key = cache / "docker.asc"
    nvidia_key = cache / "nvidia-container-toolkit.asc"
    docker_source = cache / "docker.sources"
    nvidia_source = cache / "nvidia-container-toolkit.list"
    codename = "noble"
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(encoding="utf-8").splitlines():
            if line.startswith("VERSION_CODENAME="):
                codename = line.split("=", 1)[1].strip().strip('"') or codename
                break
    architecture = {
        "x86_64": "amd64", "aarch64": "arm64",
    }.get(host_platform.machine().lower(), "amd64")
    docker_source.write_text(
        "Types: deb\n"
        "URIs: https://download.docker.com/linux/ubuntu\n"
        f"Suites: {codename}\n"
        "Components: stable\n"
        f"Architectures: {architecture}\n"
        "Signed-By: /etc/apt/keyrings/docker.asc\n",
        encoding="utf-8",
    )
    nvidia_source.write_text(
        "deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.asc] "
        "https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /\n",
        encoding="utf-8",
    )
    return [
        ("ubuntu_apt_update", ["sudo", "apt-get", "update"]),
        ("ubuntu_prerequisites", [
            "sudo", "apt-get", "install", "-y", "ca-certificates", "curl", "gnupg",
        ]),
        ("ubuntu_keyring_dir", ["sudo", "install", "-m", "0755", "-d", "/etc/apt/keyrings"]),
        ("ubuntu_docker_key_download", [
            "curl", "--fail", "--location", "--output", str(docker_key),
            "https://download.docker.com/linux/ubuntu/gpg",
        ]),
        ("ubuntu_docker_key_install", [
            "sudo", "install", "-m", "0644", str(docker_key),
            "/etc/apt/keyrings/docker.asc",
        ]),
        ("ubuntu_docker_source_install", [
            "sudo", "install", "-m", "0644", str(docker_source),
            "/etc/apt/sources.list.d/docker.sources",
        ]),
        ("ubuntu_docker_apt_update", ["sudo", "apt-get", "update"]),
        ("ubuntu_docker_packages", [
            "sudo", "apt-get", "install", "-y", "docker-ce", "docker-ce-cli",
            "containerd.io", "docker-buildx-plugin", "docker-compose-plugin",
        ]),
        ("ubuntu_nvidia_key_download", [
            "curl", "--fail", "--location", "--output", str(nvidia_key),
            "https://nvidia.github.io/libnvidia-container/gpgkey",
        ]),
        ("ubuntu_nvidia_key_install", [
            "sudo", "install", "-m", "0644", str(nvidia_key),
            "/etc/apt/keyrings/nvidia-container-toolkit.asc",
        ]),
        ("ubuntu_nvidia_source_install", [
            "sudo", "install", "-m", "0644", str(nvidia_source),
            "/etc/apt/sources.list.d/nvidia-container-toolkit.list",
        ]),
        ("ubuntu_nvidia_apt_update", ["sudo", "apt-get", "update"]),
        ("ubuntu_nvidia_toolkit", [
            "sudo", "apt-get", "install", "-y", "nvidia-container-toolkit",
        ]),
        ("ubuntu_nvidia_runtime", [
            "sudo", "nvidia-ctk", "runtime", "configure", "--runtime=docker",
        ]),
        ("ubuntu_docker_restart", ["sudo", "systemctl", "restart", "docker"]),
    ]


def _ensure_docker(
    root: Path,
    *,
    runner,
    platform: str,
    confirmed: bool,
    accept_license: bool,
    admin_approved: bool,
    sudo_approved: bool,
    pending: dict,
    resume_command: list[str],
):
    state = _load_host_state(root)
    state["platform"] = platform
    state["pending"] = pending
    state["confirmations"] = {
        "confirmed": bool(confirmed),
        "accept_license": bool(accept_license),
        "admin_approved": bool(admin_approved),
        "sudo_approved": bool(sudo_approved),
    }
    if runner.run(["docker", "version", "--format", "{{.Server.Version}}"] ) == 0:
        state.update({"install_state": "docker_ready", "retry_step": None})
        return _save_host_state(root, state)
    authorized = (
        confirmed and accept_license
        and ((platform == "windows" and admin_approved) or (platform == "ubuntu" and sudo_approved))
    )
    if not authorized:
        state.update({
            "install_state": "awaiting_confirmation",
            "retry_step": "windows_docker_desktop" if platform == "windows" else "ubuntu_apt_update",
        })
        return _save_host_state(root, state)
    commands = (
        _windows_install_commands(root, resume_command)
        if platform == "windows" else _ubuntu_install_commands(root)
    )
    for step, command in commands:
        _run_host_step(root, state, runner, step, command)
    ready = False
    for attempt in range(5):
        docker_command = ["docker", "version", "--format", "{{.Server.Version}}"]
        compose_command = ["docker", "compose", "version"]
        if platform == "ubuntu":
            docker_command.insert(0, "sudo")
            compose_command.insert(0, "sudo")
        if runner.run(docker_command) == 0 and runner.run(compose_command) == 0:
            ready = True
            break
        if attempt + 1 < 5:
            sleep_fn = getattr(runner, "sleep", None)
            if callable(sleep_fn):
                sleep_fn(1.0)
            else:
                time.sleep(0.05)
    if not ready:
        state.update({"install_state": "awaiting_reboot", "retry_step": "docker_version"})
        return _save_host_state(root, state)
    state.update({"install_state": "docker_ready", "retry_step": None})
    return _save_host_state(root, state)


def _release_path(root: Path, version: str) -> Path:
    return root / "releases" / version


def _secret_block(secret_ref: str, name: str = "worker_token") -> list[str]:
    return [
        "    secrets:",
        f"      - source: {name}",
        f"        target: {name}",
        "        mode: 0400",
        "secrets:",
        f"  {name}:",
        f"    file: {secret_ref}",
    ]


def _controller_compose(project_name: str, image_id: str, secret_ref: str, library_dir=None, data_dir=None,
                        *, controller_url=None, worker_image_id=None, model_version=None, controller_tls=None) -> str:
    if controller_tls is None:
        lines = [
            "# Generated by galleryctl. This is an offline deployment contract; it does not start Docker.",
            f"name: {project_name}", "services:", "  controller:", f"    image: {image_id}",
            "    security_opt:", "      - no-new-privileges:true",
        ]
        lines.extend(_secret_block(secret_ref, "controller_token"))
        return "\n".join(lines) + "\n"
    parsed = urlsplit(str(controller_url))
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    lines = [
        "# Generated by galleryctl. This is an offline deployment contract; it does not start Docker.",
        f"name: {project_name}",
        "services:",
        "  controller:",
        f"    image: {image_id}",
        '    user: "0:0"',
        "    environment:",
        "      AISMART_APP_CPU_ONLY: \"1\"",
        "      AISMART_DEFAULT_PROFILE: container",
        "      AISMART_LIBRARY_1_PROFILE: container",
        "      AISMART_LIBRARY_1_NAME: Container library",
        "      AISMART_LIBRARY_1_SOURCE_DIR: /library",
        "      AISMART_LIBRARY_1_DATABASE_DIR: /data",
        "      AISMART_LIBRARY_1_PORT: \"37423\"",
        f"      AISMART_GALLERY_RELEASE: {controller_tls['release']}",
        f"      AISMART_GALLERY_WORKER_IMAGE_ID: {worker_image_id}",
        f"      AISMART_GALLERY_MODEL_VERSION: {model_version}",
        f"      AISMART_CONTROLLER_URL: {controller_url}",
        "      AISMART_COMPUTE_STATE_DIR: /data/compute",
        "      AISMART_WORKER_REGISTRY_DIR: /data",
        "      AISMART_APP_TLS_CERT_FILE: /run/secrets/controller_tls_certificate",
        "      AISMART_APP_TLS_KEY_FILE: /run/secrets/controller_tls_key",
        "      AISMART_APP_TLS_CA_FILE: /run/secrets/controller_ca",
        "      AISMART_OFFLINE: \"1\"",
        "      HF_HUB_OFFLINE: \"1\"",
        "      TRANSFORMERS_OFFLINE: \"1\"",
        "      GALLERY_SECRET_ENV_NAMES: AISMART_APP_TLS_CERT_FILE,AISMART_APP_TLS_KEY_FILE,AISMART_APP_TLS_CA_FILE",
        "    ports:",
        f"      - \"{port}:37423\"",
        "    security_opt:",
        "      - no-new-privileges:true",
    ]
    if library_dir is not None and data_dir is not None:
        lines.extend([
            "    volumes:",
            f"      - {library_dir}:/library:ro",
            f"      - {data_dir}:/data:rw",
        ])
    lines.extend(["    tmpfs:", "      - /run/gallery-secrets:uid=0,gid=0,mode=0700"])
    lines.extend([
        "    secrets:",
        "      - source: controller_token", "        target: controller_token", "        mode: 0400",
        "      - source: controller_tls_certificate", "        target: controller_tls_certificate", "        mode: 0400",
        "      - source: controller_tls_key", "        target: controller_tls_key", "        mode: 0400",
        "      - source: controller_ca", "        target: controller_ca", "        mode: 0400",
        "secrets:", "  controller_token:", f"    file: {secret_ref}",
        "  controller_tls_certificate:", f"    file: {controller_tls['certificate_ref']}",
        "  controller_tls_key:", f"    file: {controller_tls['private_key_ref']}",
        "  controller_ca:", f"    file: {controller_tls['ca_ref']}",
    ])
    return "\n".join(lines) + "\n"


def _worker_compose(project_name: str, image_id: str, credential_refs: dict, gpu_ids: list[int], tls_ca_ref=None) -> str:
    lines = [
        "# Generated by galleryctl. This is an offline deployment contract; it does not start Docker.",
        f"name: {project_name}",
        "services:",
    ]
    for gpu_id in gpu_ids:
        lines.extend([
            f"  worker-gpu{gpu_id}:",
            f"    image: {image_id}",
            '    user: "0:0"',
            "    environment:",
            '      CUDA_VISIBLE_DEVICES: "0"',
            f'      GALLERY_WORKER_PHYSICAL_GPU_ID: "{gpu_id}"',
            f"      GALLERY_WORKER_ID: {project_name}-gpu{gpu_id}",
            "      AISMART_WORKER_TOKEN_FILE: /run/secrets/worker_token",
            "      AISMART_WORKER_TLS_CERT_FILE: /run/secrets/worker_certificate",
            "      AISMART_WORKER_TLS_KEY_FILE: /run/secrets/worker_key",
            "      AISMART_WORKER_CONTROLLER_CA_FILE: /run/secrets/controller_ca",
            "      GALLERY_SECRET_ENV_NAMES: AISMART_WORKER_TOKEN_FILE,AISMART_WORKER_TLS_CERT_FILE,AISMART_WORKER_TLS_KEY_FILE,AISMART_WORKER_CONTROLLER_CA_FILE",
            "    secrets:",
            "      - source: worker_token",
            "        target: worker_token",
            "        mode: 0400",
            "      - source: worker_certificate",
            "        target: worker_certificate",
            "        mode: 0400",
            "      - source: worker_key",
            "        target: worker_key",
            "        mode: 0400",
            "      - source: controller_ca",
            "        target: controller_ca",
            "        mode: 0400",
            "    security_opt:",
            "      - no-new-privileges:true",
            "    tmpfs:",
            "      - /run/gallery-secrets:uid=0,gid=0,mode=0700",
            "    deploy:",
            "      resources:",
            "        reservations:",
            "          devices:",
            "            - driver: nvidia",
            f'              device_ids: ["{gpu_id}"]',
            "              capabilities: [gpu]",
        ])
    lines.extend([
        "secrets:",
        "  worker_token:",
        f"    file: {credential_refs['token']}",
        "  worker_certificate:",
        f"    file: {credential_refs['certificate']}",
        "  worker_key:",
        f"    file: {credential_refs['key']}",
        "  controller_ca:",
        f"    file: {tls_ca_ref or '${GALLERY_WORKER_CA_REF:?set GALLERY_WORKER_CA_REF}'}",
    ])
    return "\n".join(lines) + "\n"


def _write_release(root: Path, release: dict) -> None:
    release_path = _release_path(root, release["version"])
    release_path.mkdir(parents=True, exist_ok=True)
    compose_path = release_path / release["compose_file"]
    if release["role"] == "controller":
        compose = _controller_compose(
            release["project_name"], release["image_id"], release["secret_ref"],
            release.get("library_dir"), release.get("data_dir"),
            controller_url=release.get("controller_url"), worker_image_id=release.get("worker_image_id"),
            model_version=release.get("model_version"),
            controller_tls=(
                {**release["controller_tls"], "release": release["version"]}
                if release.get("controller_tls") else None
            ),
        )
    else:
        compose = _worker_compose(
            release["project_name"], release["image_id"], release["credential_refs"], release["gpu_ids"],
            release.get("tls_ca_ref"),
        )
    compose_path.write_text(compose, encoding="utf-8")


def _credential_refs(credential_dir=None, credential_refs=None) -> dict:
    if credential_dir is not None and credential_refs is not None:
        raise ValueError("use credential_dir or credential_refs, not both")
    if credential_refs is None and credential_dir is None:
        return {
            "token": "${GALLERY_WORKER_TOKEN_REF:?set GALLERY_WORKER_TOKEN_REF}",
            "certificate": "${GALLERY_WORKER_CERTIFICATE_REF:?set GALLERY_WORKER_CERTIFICATE_REF}",
            "key": "${GALLERY_WORKER_KEY_REF:?set GALLERY_WORKER_KEY_REF}",
        }
    if credential_dir is not None:
        directory = _root(credential_dir)
        return {
            "token": str(directory / "worker_token.txt"),
            "certificate": str(directory / "worker.crt"),
            "key": str(directory / "worker.key"),
        }
    required = {"token", "certificate", "key"}
    if set(credential_refs) != required or any(not str(credential_refs[key]).strip() for key in required):
        raise ValueError("credential_refs must contain token, certificate, and key references")
    return {key: str(credential_refs[key]) for key in required}


def _new_release(role: str, version: str, image_id: str, *, secret_ref=None, credential_refs=None, gpu_ids=None) -> dict:
    release = {
        "version": _version(version),
        "role": role,
        "image_id": _image_id(image_id),
        "project_name": _project_name(role, version),
        "compose_file": "controller.compose.yaml" if role == "controller" else "worker.compose.yaml",
    }
    if role == "controller":
        release["service_count"] = 1
        release["expected_services"] = ["controller"]
        release["secret_ref"] = _secret_ref(secret_ref)
        release["secret_permission_contract"] = SECRET_PERMISSION_CONTRACT
    else:
        normalized_gpu_ids = _gpu_ids(gpu_ids)
        release["service_count"] = len(normalized_gpu_ids)
        release["expected_services"] = [f"worker-gpu{gpu_id}" for gpu_id in normalized_gpu_ids]
        release["credential_refs"] = _credential_refs(credential_refs=credential_refs)
        release["credential_permission_contract"] = SECRET_PERMISSION_CONTRACT
        release["gpu_ids"] = normalized_gpu_ids
    return release


def _gpu_ids(values) -> list[int]:
    normalized = [int(value) for value in values]
    if not normalized or any(value < 0 for value in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("GPU IDs must be unique non-negative integers")
    return normalized


def _pair_value(value, label: str) -> str:
    value = str(value).strip()
    if not value:
        raise ValueError(f"{label} is required")
    return value


def _fingerprint(value) -> str:
    value = _pair_value(value, "CA fingerprint").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("CA fingerprint must be a SHA-256 hex value")
    return value


def install_controller(root, *, version: str, image_id: str, secret_ref) -> dict:
    root = _root(root)
    if _state_path(root).exists():
        raise FileExistsError("Gallery installation already exists; use upgrade")
    release = _new_release("controller", version, image_id, secret_ref=secret_ref)
    _write_release(root, release)
    state = {
        "schema_version": 1,
        "role": "controller",
        "active_version": release["version"],
        "releases": {release["version"]: release},
        "history": [{"event": "install", "version": release["version"], "external_actions": "not_executed"}],
    }
    return _save(root, state)


def _worker_release_from_pair(
    root, pair_path, *, worker_image_id: str, gpu_ids,
    credential_dir=None, credential_refs=None,
):
    root = _root(root)
    pair = json.loads(_root(pair_path).read_text(encoding="utf-8"))
    if pair.get("schema_version") != 1:
        raise ValueError("pair file schema is unsupported")
    required_pair = {"schema_version", "release", "version", "controller_url", "ca_fingerprint", "pairing_code", "expires_at"}
    if set(pair) != required_pair or pair["release"] != pair["version"]:
        raise ValueError("pair file must contain only release connection metadata")
    _pair_value(pair["controller_url"], "controller URL")
    _fingerprint(pair["ca_fingerprint"])
    _pair_value(pair["pairing_code"], "pairing code")
    _pair_value(pair["expires_at"], "pair expiry")
    release = _new_release(
        "worker", pair["version"], worker_image_id,
        credential_refs=_credential_refs(credential_dir, credential_refs), gpu_ids=gpu_ids,
    )
    release["pair"] = pair
    _write_release(root, release)
    release["compose_path"] = str(
        _release_path(root, release["version"]) / release["compose_file"]
    )
    return release


def install_worker_from_pair(root, pair_path, *, worker_image_id: str, gpu_ids,
                             credential_dir=None, credential_refs=None) -> dict:
    raise RuntimeError(
        "legacy Worker installation is disabled; use secure .gallerypair enrollment"
    )


def _online_backup(source: Path, destination: Path) -> str:
    source = _root(source)
    if not source.is_file():
        raise FileNotFoundError(f"SQLite source does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"SQLite backup already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    reader = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=30)
    writer = sqlite3.connect(destination, timeout=30)
    try:
        reader.backup(writer)
        result = writer.execute("PRAGMA quick_check").fetchone()[0]
        if result != "ok":
            raise RuntimeError(f"SQLite backup quick_check failed: {result}")
    finally:
        writer.close()
        reader.close()
    return str(destination)


def _upgraded_worker_release(root: Path, previous: dict, *, version: str, image_id: str) -> dict:
    release = _new_release(
        "worker",
        version,
        image_id,
        credential_refs=previous.get("credential_refs"),
        gpu_ids=previous["gpu_ids"],
    )
    for field in (
        "docker_sudo", "tls_ca_ref", "worker_credentials", "firewall_plan",
        "pair_release", "model_version", "credential_permission_contract",
    ):
        if field in previous:
            release[field] = previous[field]
    release_path = _release_path(root, release["version"])
    release["compose_path"] = str(release_path / release["compose_file"])
    if release.get("worker_credentials"):
        from .worker_enrollment import _write_compose as write_worker_compose

        write_worker_compose(release)
    else:
        _write_release(root, release)
    return release


def upgrade(root, *, version: str, image_id: str, database=None) -> dict:
    root = _root(root)
    state = _load(root)
    version = _version(version)
    if version in state["releases"]:
        raise FileExistsError("release version already exists")
    previous = state["releases"][state["active_version"]]
    role = state["role"]
    if role == "controller" and database is None:
        raise ValueError("controller upgrade requires a SQLite database backup path")
    if role == "worker":
        release = _upgraded_worker_release(root, previous, version=version, image_id=image_id)
    else:
        release = _new_release(
            role, version, image_id, secret_ref=previous.get("secret_ref"),
            credential_refs=previous.get("credential_refs"), gpu_ids=previous.get("gpu_ids"),
        )
        for field in (
            "library_dir", "data_dir", "docker_sudo", "controller_url",
            "worker_image_id", "model_version", "controller_tls",
        ):
            if field in previous:
                release[field] = previous[field]
        release["compose_path"] = str(_release_path(root, version) / release["compose_file"])
        _write_release(root, release)
    if database is not None:
        backup = root / "backups" / f"{version}-pre-upgrade.sqlite"
        release["database_backup"] = _online_backup(Path(database), backup)
    state["releases"][version] = release
    state["active_version"] = version
    state["history"].append({"event": "upgrade", "from_version": previous["version"], "version": version,
                             "database_backup": release.get("database_backup"), "external_actions": "not_executed"})
    return _save(root, state)


def rollback(root, *, to_version: str) -> dict:
    root = _root(root)
    state = _load(root)
    to_version = _version(to_version)
    if to_version not in state["releases"]:
        raise ValueError("rollback release is unavailable")
    previous = state["active_version"]
    state["active_version"] = to_version
    state["history"].append({
        "event": "rollback", "from_version": previous, "version": to_version,
        "database_restore": "not_performed", "release_deletion": "not_performed",
        "external_actions": "not_executed",
    })
    return _save(root, state)


def status(root) -> dict:
    root = _root(root)
    if not _state_path(root).is_file():
        return {"installed": False, "root": str(root), "external_actions": "not_executed"}
    result = _load(root).copy()
    result["installed"] = True
    result["root"] = str(root)
    result["external_actions"] = "not_executed"
    return result


def run_status(root, *, runner=None) -> dict:
    root = _root(root)
    result = status(root)
    host_path = _host_state_path(root)
    if host_path.is_file():
        result["host"] = _load_host_state(root)
    return result


def _compose_command(release: dict, action: str) -> list[str]:
    command = (["sudo"] if release.get("docker_sudo") else []) + [
        "docker", "compose", "-p", release["project_name"],
        "-f", release["compose_path"], action,
    ]
    if action == "up":
        command.append("-d")
    return command


def _confirmation_plan(platform: str) -> dict:
    actions = ("winget", "license", "admin", "reboot", "RunOnce") if platform == "windows" else (
        "sudo", "Docker", "NVIDIA toolkit",
    )
    return {"requires_confirmation": True, "confirmation_actions": list(actions), "external_actions": "not_executed"}


def _ready(runner, release: dict) -> None:
    if (
        runner.run(_compose_command(release, "up")) != 0
        or runner.health(
            release["project_name"], expected_services=tuple(release["expected_services"]),
            docker_sudo=bool(release.get("docker_sudo")),
        ) is not True
    ):
        raise RuntimeError("versioned compose health did not pass")


def _controller_release(
    root: Path, *, version, image_id, secret_ref, library_dir, data_dir,
    docker_sudo=False, controller_url=None, worker_image_id=None, model_version=None,
    controller_tls=None,
) -> dict:
    release = _new_release("controller", version, image_id, secret_ref=secret_ref)
    release["library_dir"] = str(_root(library_dir))
    release["data_dir"] = str(_root(data_dir))
    release["docker_sudo"] = bool(docker_sudo)
    release["controller_url"] = str(controller_url or "https://localhost:37423")
    release["worker_image_id"] = _image_id(worker_image_id or image_id)
    release["model_version"] = str(model_version or "legacy").strip()
    if not release["model_version"]:
        raise ValueError("model version is required")
    if controller_tls is None:
        from services.compute_pairing import ComputeAuthority

        compute_dir = _root(data_dir) / "compute"
        authority = ComputeAuthority(
            compute_dir, release["version"], worker_image_digest=release["worker_image_id"],
            registry_dir=_root(data_dir),
        )
        controller_tls = authority.ensure_controller_tls(release["controller_url"])
    release["controller_tls"] = dict(controller_tls)
    release_path = _release_path(root, release["version"])
    release["compose_path"] = str(release_path / release["compose_file"])
    _write_release(root, release)
    return release


@_locked_operation
def run_controller_install(root, *, version, image_id, secret_ref, library_dir, data_dir, runner,
                           confirmed: bool, platform="ubuntu", accept_license=False,
                           admin_approved=False, sudo_approved=False, controller_url=None,
                           worker_image_id=None, model_version=None, open_url=None) -> dict:
    root = _root(root)
    pending = {
        "version": str(version), "image_id": str(image_id),
        "secret_ref": str(_root(secret_ref)), "library_dir": str(_root(library_dir)),
        "data_dir": str(_root(data_dir)), "platform": platform,
        "controller_url": str(controller_url or "https://localhost:37423"),
        "worker_image_id": str(worker_image_id or image_id),
        "model_version": str(model_version or "legacy"),
    }
    host = _ensure_docker(
        root,
        runner=runner,
        platform=platform,
        confirmed=confirmed,
        accept_license=accept_license,
        admin_approved=admin_approved,
        sudo_approved=sudo_approved,
        pending=pending,
        resume_command=_resume_command("controller", root),
    )
    if host["install_state"] != "docker_ready":
        return host
    if not confirmed:
        return _confirmation_plan(platform)
    if _state_path(root).exists():
        raise FileExistsError("Gallery installation already exists; use upgrade")
    release = _controller_release(
        root, version=version, image_id=image_id, secret_ref=secret_ref,
        library_dir=library_dir, data_dir=data_dir, docker_sudo=platform == "ubuntu",
        controller_url=controller_url, worker_image_id=worker_image_id, model_version=model_version,
    )
    _ready(runner, release)
    if open_url is not None:
        open_url(release["controller_url"])
    elif isinstance(runner, SubprocessRunner):
        runner.open_url(release["controller_url"])
    state = {
        "schema_version": 1, "role": "controller", "active_version": release["version"],
        "releases": {release["version"]: release},
        "history": [{"event": "install", "version": release["version"], "external_actions": "executed"}],
    }
    result = _save(root, state)
    host.update({"install_state": "active", "active_version": release["version"]})
    _save_host_state(root, host)
    return result


def resume_controller_install(root, *, runner) -> dict:
    root = _root(root)
    if _state_path(root).is_file():
        return _load(root)
    host = _load_host_state(root)
    pending = host.get("pending")
    if not isinstance(pending, dict):
        raise RuntimeError("controller resume state is unavailable")
    confirmations = host.get("confirmations") or {}
    return run_controller_install(
        root,
        version=pending["version"],
        image_id=pending["image_id"],
        secret_ref=pending["secret_ref"],
        library_dir=pending["library_dir"],
        data_dir=pending["data_dir"],
        runner=runner,
        confirmed=bool(confirmations.get("confirmed")),
        platform=pending["platform"],
        accept_license=bool(confirmations.get("accept_license")),
        admin_approved=bool(confirmations.get("admin_approved")),
        sudo_approved=bool(confirmations.get("sudo_approved")),
        controller_url=pending.get("controller_url"),
        worker_image_id=pending.get("worker_image_id"),
        model_version=pending.get("model_version"),
    )


@_locked_operation
def run_worker_install_from_pair(
    root,
    pair_path,
    *,
    worker_image_id,
    gpu_ids,
    runner,
    confirmed,
    platform="ubuntu",
    accept_license=False,
    admin_approved=False,
    sudo_approved=False,
    credential_dir=None,
    credential_refs=None,
):
    raise RuntimeError(
        "legacy Worker installation is disabled; use secure .gallerypair enrollment"
    )


def resume_worker_install(root, *, runner) -> dict:
    root = _root(root)
    if _state_path(root).is_file():
        return _load(root)
    host = _load_host_state(root)
    pending = host.get("pending")
    if not isinstance(pending, dict):
        raise RuntimeError("worker resume state is unavailable")
    confirmations = host.get("confirmations") or {}
    return run_worker_install_from_gallerypair(
        root,
        pending["pair_path"],
        worker_image_id=pending["worker_image_id"],
        gpu_ids=pending["gpu_ids"],
        endpoint_host=pending["endpoint_host"],
        runner=runner,
        confirmed=bool(confirmations.get("confirmed")),
        platform=pending["platform"],
        accept_license=bool(confirmations.get("accept_license")),
        admin_approved=bool(confirmations.get("admin_approved")),
        sudo_approved=bool(confirmations.get("sudo_approved")),
    )


def _config_snapshot(root: Path, release: dict, version: str) -> str:
    destination = root / "backups" / f"{version}-config-snapshot.json"
    if destination.exists():
        raise FileExistsError(f"config snapshot already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(release, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return str(destination)


def _verified_sqlite_backup(path) -> str:
    path = _root(path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite backup does not exist: {path}")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        result = connection.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        connection.close()
    if result != "ok":
        raise RuntimeError(f"SQLite backup quick_check failed: {result}")
    return str(path)


def _record_failed_release(root: Path, state: dict, release: dict, error: Exception) -> None:
    failed = dict(release)
    failed["failure"] = str(error)
    state.setdefault("failed_releases", {})[release["version"]] = failed
    _save(root, state)


def _recover_previous(root: Path, state: dict, runner, failed: dict, previous: dict, error: Exception) -> None:
    _record_failed_release(root, state, failed, error)
    if runner.run(_compose_command(failed, "stop")) != 0:
        raise RuntimeError("failed target stop failed; previous release was not restarted") from error
    try:
        _ready(runner, previous)
    except Exception as recovery_error:
        raise RuntimeError("previous release recovery failed") from recovery_error


def _resolve_platform(root: Path, platform: str | None = None) -> str:
    if platform in {"windows", "ubuntu"}:
        return platform
    host = _load_host_state(root)
    persisted = host.get("platform")
    if persisted in {"windows", "ubuntu"}:
        return persisted
    return "windows" if os.name == "nt" else "ubuntu"


@_locked_operation
def run_upgrade(root, *, version, image_id, database=None, runner, confirmed: bool, platform: str | None = None) -> dict:
    root = _root(root)
    if not confirmed:
        return _confirmation_plan(_resolve_platform(root, platform))
    version = _version(version)
    state = _load(root)
    role = state.get("role", "controller")
    previous = state["releases"][state["active_version"]]
    if version in state["releases"]:
        raise FileExistsError("release version already exists")
    failed_release = state.get("failed_releases", {}).get(version)
    if failed_release is not None:
        if failed_release["image_id"] != _image_id(image_id):
            raise ValueError("retry image ID differs from preserved failed release")
        release = {key: value for key, value in failed_release.items() if key != "failure"}
        if release.get("database_backup") is not None:
            _verified_sqlite_backup(release["database_backup"])
        elif role == "controller":
            raise ValueError("controller upgrade requires a SQLite database backup path")
        if not _root(release["config_snapshot"]).is_file():
            raise FileNotFoundError("preserved config snapshot is unavailable")
        if not _root(release["compose_path"]).is_file():
            raise FileNotFoundError("preserved release compose configuration is unavailable")
    else:
        if role == "controller" and database is None:
            raise ValueError("controller upgrade requires a SQLite database backup path")
        database_backup = None
        if database is not None:
            backup = root / "backups" / f"{version}-pre-upgrade.sqlite"
            database_backup = _online_backup(Path(database), backup)
        config_snapshot = _config_snapshot(root, previous, version)
        if role == "worker":
            release = _upgraded_worker_release(root, previous, version=version, image_id=image_id)
        else:
            release = _controller_release(
                root, version=version, image_id=image_id, secret_ref=previous["secret_ref"],
                library_dir=previous["library_dir"], data_dir=previous["data_dir"],
                docker_sudo=bool(previous.get("docker_sudo")),
                controller_url=previous.get("controller_url", "https://localhost:37423"),
                worker_image_id=previous.get("worker_image_id", previous["image_id"]),
                model_version=previous.get("model_version", "legacy"),
                controller_tls=previous.get("controller_tls"),
            )
        if database_backup is not None:
            release["database_backup"] = database_backup
        release["config_snapshot"] = config_snapshot
    previous_stopped = False
    try:
        if runner.run(_compose_command(previous, "stop")) != 0:
            raise RuntimeError("old versioned compose stop failed")
        previous_stopped = True
        _ready(runner, release)
    except Exception as error:
        if not previous_stopped:
            _record_failed_release(root, state, release, error)
            raise
        _recover_previous(root, state, runner, release, previous, error)
        raise
    state["releases"][release["version"]] = release
    state.get("failed_releases", {}).pop(release["version"], None)
    state["active_version"] = release["version"]
    state["history"].append({"event": "upgrade", "from_version": previous["version"], "version": release["version"],
                             "database_restore": "not_performed", "release_deletion": "not_performed"})
    return _save(root, state)


@_locked_operation
def run_rollback(root, *, to_version, runner, confirmed: bool, platform: str | None = None) -> dict:
    root = _root(root)
    if not confirmed:
        return _confirmation_plan(_resolve_platform(root, platform))
    state = _load(root)
    previous = state["releases"][state["active_version"]]
    target = state["releases"].get(_version(to_version))
    if target is None:
        raise ValueError("rollback release is unavailable")
    previous_stopped = False
    try:
        if runner.run(_compose_command(previous, "stop")) != 0:
            raise RuntimeError("current versioned compose stop failed")
        previous_stopped = True
        _ready(runner, target)
    except Exception as error:
        if not previous_stopped:
            _record_failed_release(root, state, target, error)
            raise
        _recover_previous(root, state, runner, target, previous, error)
        raise
    state.get("failed_releases", {}).pop(target["version"], None)
    state["active_version"] = target["version"]
    state["history"].append({"event": "rollback", "from_version": previous["version"], "version": target["version"],
                             "database_restore": "not_performed", "release_deletion": "not_performed"})
    return _save(root, state)


def write_gallerypair(authority, destination, controller_url: str) -> dict:
    destination = _root(destination)
    if destination.suffix != ".gallerypair":
        raise ValueError("pairing package must use the .gallerypair extension")
    package = authority.create_pairing(controller_url)
    destination.write_text(json.dumps(package, sort_keys=True) + "\n", encoding="utf-8")
    return package


def install_worker_from_gallerypair(root, pair_path, *, worker_image_id, gpu_ids, endpoint_host,
                                    tls_enroll=None, firewall_resolver=None, platform="ubuntu", save_state=True) -> dict:
    from .worker_enrollment import enroll_workers, install_worker_from_gallerypair as install

    return install(
        root, pair_path, worker_image_id=worker_image_id, gpu_ids=gpu_ids,
        endpoint_host=endpoint_host, tls_enroll=tls_enroll or enroll_workers,
        firewall_resolver=firewall_resolver, platform=platform, save_state=save_state,
    )


def _configure_worker_firewall(runner, firewall_plan: dict) -> None:
    controller_ip = str(firewall_plan["controller_ip"])
    for port in firewall_plan["ports"]:
        command = ["sudo", "ufw", "allow", "proto", "tcp", "from", controller_ip, "to", "any", "port", str(port)]
        if runner.run(command) != 0 or runner.run(["sudo", "ufw", "status", "numbered"]) != 0:
            raise RuntimeError("Controller-only Worker firewall verification failed")


@_locked_operation
def run_worker_install_from_gallerypair(root, pair_path, *, worker_image_id, gpu_ids, endpoint_host,
                                        runner, confirmed, platform="ubuntu", accept_license=False,
                                        admin_approved=False, sudo_approved=False, tls_enroll=None,
                                        firewall_resolver=None) -> dict:
    root = _root(root)
    if platform != "ubuntu":
        raise ValueError("remote TLS Worker installation is supported on Ubuntu only")
    pending = {
        "pair_path": str(_root(pair_path)), "worker_image_id": str(worker_image_id),
        "gpu_ids": [int(value) for value in gpu_ids], "endpoint_host": str(endpoint_host), "platform": platform,
    }
    host = _ensure_docker(
        root, runner=runner, platform=platform, confirmed=confirmed,
        accept_license=accept_license, admin_approved=admin_approved, sudo_approved=sudo_approved,
        pending=pending, resume_command=_resume_command("worker", root),
    )
    if host["install_state"] != "docker_ready":
        return host
    if not confirmed:
        return _confirmation_plan(platform)
    state = install_worker_from_gallerypair(
        root, pair_path, worker_image_id=worker_image_id, gpu_ids=gpu_ids,
        endpoint_host=endpoint_host, tls_enroll=tls_enroll, firewall_resolver=firewall_resolver,
        platform=platform, save_state=False,
    )
    release = state["releases"][state["active_version"]]
    try:
        _configure_worker_firewall(runner, release["firewall_plan"])
        release["docker_sudo"] = True
        _ready(runner, release)
    except Exception:
        raise
    _save(root, state)
    host.update({"install_state": "active", "active_version": release["version"]})
    _save_host_state(root, host)
    return state
