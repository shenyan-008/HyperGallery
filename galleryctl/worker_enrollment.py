# PURPOSE: Enroll isolated GPU Workers from a one-time Gallery pairing package.
# WHEN: galleryctl installs a remote Ubuntu Worker from a .gallerypair file.
# MAINTAIN: Keep pairing codes in the TLS request only and write one credential set per GPU.
# DO NOT: Persist pairing codes, accept plain HTTP, mount Gallery data, or configure Windows Workers.
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import ssl
import time
import urllib.request
from urllib.parse import urlsplit


_NODE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_IMAGE_ID = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_PAIR_FIELDS = {
    "version", "controller_url", "ca_cert", "ca_fingerprint", "pairing_code", "expiry", "release",
    "worker_image_digest", "model_version",
}


def _root(value) -> Path:
    return Path(value).expanduser().resolve()


def _validate_pair(package: dict) -> dict:
    if not isinstance(package, dict) or not _PAIR_FIELDS.issubset(package):
        raise ValueError("pairing package fields are incomplete")
    if set(package) - _PAIR_FIELDS:
        raise ValueError("pairing package contains unsupported fields")
    if int(package["version"]) != 1:
        raise ValueError("pairing package version is unsupported")
    parsed = urlsplit(str(package["controller_url"]))
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Controller URL must use HTTPS")
    ca_cert = str(package["ca_cert"])
    if not ca_cert or hashlib.sha256(ca_cert.encode("utf-8")).hexdigest() != str(package["ca_fingerprint"]).lower():
        raise ValueError("pairing CA fingerprint does not match the included CA")
    if not str(package["pairing_code"]).strip() or float(package["expiry"]) <= time.time():
        raise ValueError("pairing package is expired or invalid")
    if not _IMAGE_ID.fullmatch(str(package["worker_image_digest"])):
        raise ValueError("pairing Worker image digest is invalid")
    if not str(package["model_version"]).strip() or len(str(package["model_version"])) > 128:
        raise ValueError("pairing model version is invalid")
    if not str(package["release"]).strip():
        raise ValueError("pairing package release is missing")
    return package


def _load_pair(pair_path) -> dict:
    path = _root(pair_path)
    if path.suffix != ".gallerypair":
        raise ValueError("pairing package must use the .gallerypair extension")
    return _validate_pair(json.loads(path.read_text(encoding="utf-8")))


def _endpoint_host(value) -> str:
    host = str(value).strip().lower()
    if not host or "://" in host or "/" in host or "@" in host:
        raise ValueError("endpoint host is required and must not include a URL")
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", host):
            raise ValueError("endpoint host is invalid")
    return host


def _worker_node_id(endpoint_host: str, gpu_id: int) -> str:
    try:
        ip_obj = ipaddress.ip_address(endpoint_host)
    except ValueError:
        ip_obj = None
    if isinstance(ip_obj, ipaddress.IPv6Address):
        sanitized = re.sub(r"[^a-z0-9]+", "-", endpoint_host.lower()).strip("-")
        node_id = f"ipv6-{sanitized}-gpu{gpu_id}"
        if not _NODE_ID.fullmatch(node_id):
            digest = hashlib.sha256(endpoint_host.encode("ascii")).hexdigest()[:16]
            node_id = f"ipv6-{digest}-gpu{gpu_id}"
        return node_id
    return f"{endpoint_host}-gpu{gpu_id}"


def _url_host(endpoint_host: str) -> str:
    try:
        ip_obj = ipaddress.ip_address(endpoint_host)
    except ValueError:
        return endpoint_host
    return f"[{endpoint_host}]" if isinstance(ip_obj, ipaddress.IPv6Address) else endpoint_host


def _resolve_controller_ip(controller_url: str) -> str:
    hostname = urlsplit(str(controller_url)).hostname or ""
    if not hostname:
        raise ValueError("Controller firewall source must resolve to one fixed IP")
    try:
        return str(ipaddress.ip_address(hostname))
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("Controller firewall source must resolve to one fixed IP") from exc
    addresses = sorted({info[4][0] for info in infos if info and info[4]})
    if len(addresses) != 1:
        raise ValueError("Controller firewall source must resolve to one fixed IP")
    return addresses[0]


def _private_csr(node_id: str, endpoint_host: str) -> tuple[bytes, str]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    try:
        san_name = x509.IPAddress(ipaddress.ip_address(endpoint_host))
    except ValueError:
        san_name = x509.DNSName(endpoint_host)
    csr = (
        x509.CertificateSigningRequestBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, node_id)]))
        .add_extension(x509.SubjectAlternativeName([san_name]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return (
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        csr.public_bytes(serialization.Encoding.PEM).decode("ascii"),
    )


def _workers(endpoint_host: str, gpu_ids) -> list[dict]:
    values = [int(value) for value in gpu_ids]
    if not values or any(value < 0 for value in values) or len(set(values)) != len(values):
        raise ValueError("GPU IDs must be unique non-negative integers")
    workers = []
    formatted_host = _url_host(endpoint_host)
    for ordinal, gpu_id in enumerate(values):
        node_id = _worker_node_id(endpoint_host, gpu_id)
        if not _NODE_ID.fullmatch(node_id):
            raise ValueError("endpoint host produces an invalid Worker node ID")
        private_key, csr_pem = _private_csr(node_id, endpoint_host)
        workers.append({
            "gpu_id": gpu_id, "node_id": node_id,
            "endpoint": f"https://{formatted_host}:{8787 + ordinal}",
            "private_key": private_key, "csr": csr_pem,
        })
    return workers


def enroll_workers(controller_url: str, *, pairing: dict, workers: list[dict]) -> dict:
    context = ssl.create_default_context(cadata=str(pairing["ca_cert"]))
    payload = {
        "pairing": pairing,
        "workers": [{"node_id": item["node_id"], "endpoint": item["endpoint"], "csr_pem": item["csr"]} for item in workers],
    }
    request = urllib.request.Request(
        controller_url.rstrip("/") + "/api/compute/enroll",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Requested-With": "XMLHttpRequest"}, method="POST",
    )
    with urllib.request.urlopen(request, context=context, timeout=30) as response:
        body = json.loads(response.read())
    return body.get("workers", body)


def _credential_directory(root: Path, release_version: str, gpu_id: int) -> Path:
    return root / "credentials" / release_version / f"worker-gpu{gpu_id}"


def _write_private(path: Path, value, *, binary=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        path.parent.chmod(0o700)
    with path.open("xb") as handle:
        if os.name != "nt":
            path.chmod(0o600)
        handle.write(value if binary else str(value).encode("utf-8"))
    from .installer import _restrict_owner_only

    _restrict_owner_only(path)


def _release_version(package: dict) -> str:
    return "worker-" + hashlib.sha256(str(package["release"]).encode("utf-8")).hexdigest()[:16]


def _write_compose(release: dict) -> None:
    path = Path(release["compose_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Generated by galleryctl. Pairing codes are never written here.", f"name: {release['project_name']}", "services:"]
    for gpu_id in release["gpu_ids"]:
        credential = release["worker_credentials"][str(gpu_id)]
        port = credential["port"]
        prefix = f"worker_gpu{gpu_id}"
        lines.extend([
            f"  worker-gpu{gpu_id}:", f"    image: {release['image_id']}",
            '    user: "0:0"',
            "    environment:", '      CUDA_VISIBLE_DEVICES: "0"', "      AISMART_WORKER_ROLE: gpu-only",
            f"      AISMART_WORKER_ID: {credential['node_id']}",
            "      AISMART_WORKER_TOKEN_FILE: /run/secrets/worker_token",
            "      AISMART_WORKER_TLS_CERT_FILE: /run/secrets/worker_certificate",
            "      AISMART_WORKER_TLS_KEY_FILE: /run/secrets/worker_key",
            "      AISMART_WORKER_CONTROLLER_CA_FILE: /run/secrets/controller_ca",
            "      GALLERY_SECRET_ENV_NAMES: AISMART_WORKER_TOKEN_FILE,AISMART_WORKER_TLS_CERT_FILE,AISMART_WORKER_TLS_KEY_FILE,AISMART_WORKER_CONTROLLER_CA_FILE",
            f"      AISMART_WORKER_RELEASE: {release['pair_release']}",
            f"      AISMART_WORKER_IMAGE_DIGEST: {release['image_id']}",
            f"      AISMART_WORKER_MODEL_VERSION: {release['model_version']}",
            "    ports:", f"      - \"{port}:8787\"", "    secrets:",
        ])
        for source, target in (("token", "worker_token"), ("certificate", "worker_certificate"), ("key", "worker_key"), ("ca", "controller_ca")):
            lines.extend([f"      - source: {prefix}_{source}", f"        target: {target}", "        mode: 0400"])
        lines.extend([
            "    volumes:",
            "      - ${GALLERY_MODEL_DIR:-./models}:/data/models:ro",
            f"      - {prefix}_jobs:/data/jobs",
            "    security_opt:", "      - no-new-privileges:true",
            "    tmpfs:", "      - /run/gallery-secrets:uid=0,gid=0,mode=0700",
            "    deploy:", "      resources:",
            "        reservations:", "          devices:", "            - driver: nvidia",
            f"              device_ids: [\"{gpu_id}\"]", "              capabilities: [gpu]",
            "    healthcheck:", "      test: [\"CMD\", \"python\", \"-c\", \"import os,ssl,urllib.request; c=ssl.create_default_context(cafile=os.environ['AISMART_WORKER_CONTROLLER_CA_FILE']); c.check_hostname=False; urllib.request.urlopen('https://127.0.0.1:8787/ready', context=c, timeout=3)\"]",
            "      interval: 10s",
            "      timeout: 5s",
            "      retries: 18",
            "      start_period: 30s",
        ])
    lines.append("secrets:")
    for gpu_id in release["gpu_ids"]:
        credential = release["worker_credentials"][str(gpu_id)]
        prefix = f"worker_gpu{gpu_id}"
        for source, key in (("token", "token"), ("certificate", "certificate"), ("key", "key"), ("ca", "ca")):
            lines.extend([f"  {prefix}_{source}:", f"    file: {credential[key]}"])
    lines.append("volumes:")
    for gpu_id in release["gpu_ids"]:
        lines.append(f"  worker_gpu{gpu_id}_jobs:")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _credential_response(enrolled, node_id: str) -> dict:
    value = enrolled.get(node_id) if isinstance(enrolled, dict) else None
    if value is None and isinstance(enrolled, list):
        value = next((item for item in enrolled if item.get("node_id") == node_id), None)
    if not isinstance(value, dict) or not all(str(value.get(name, "")).strip() for name in ("certificate", "token", "ca_cert")):
        raise RuntimeError("enrollment response is incomplete")
    return value


def install_worker_from_gallerypair(root, pair_path, *, worker_image_id, gpu_ids, endpoint_host, tls_enroll=enroll_workers, firewall_resolver=None, platform="ubuntu", save_state=True) -> dict:
    if platform != "ubuntu":
        raise ValueError("remote TLS Worker installation is supported on Ubuntu only")
    root = _root(root)
    from .installer import _state_path, _save

    if _state_path(root).exists():
        raise FileExistsError("Gallery installation already exists; use upgrade")
    package = _load_pair(pair_path)
    image_id = str(worker_image_id)
    if not _IMAGE_ID.fullmatch(image_id):
        raise ValueError("Worker image digest is invalid")
    if image_id != package["worker_image_digest"]:
        raise ValueError("Worker image digest does not match pairing package")
    endpoint_host = _endpoint_host(endpoint_host)
    resolver = firewall_resolver or _resolve_controller_ip
    controller_ip = str(resolver(package["controller_url"]))
    try:
        ipaddress.ip_address(controller_ip)
    except ValueError as exc:
        raise ValueError("Controller firewall source must resolve to one fixed IP") from exc
    workers = _workers(endpoint_host, gpu_ids)
    try:
        enrolled = (
            tls_enroll(package["controller_url"], pairing=package, workers=workers)
            if tls_enroll is enroll_workers else tls_enroll(
                package["controller_url"], controller_ca=package["ca_cert"],
                pairing_code=package["pairing_code"], workers=workers,
            )
        )
    except Exception as exc:
        raise RuntimeError("Worker enrollment failed") from exc
    version = _release_version(package)
    credentials = {}
    for worker in workers:
        response = _credential_response(enrolled, worker["node_id"])
        directory = _credential_directory(root, version, worker["gpu_id"])
        files = {"token": directory / "worker.token", "certificate": directory / "worker.crt", "key": directory / "worker.key", "ca": directory / "controller-ca.crt"}
        _write_private(files["token"], str(response["token"]) + "\n")
        _write_private(files["certificate"], response["certificate"])
        _write_private(files["key"], worker["private_key"], binary=True)
        _write_private(files["ca"], response["ca_cert"])
        credentials[str(worker["gpu_id"])] = {
            **{key: str(value) for key, value in files.items()}, "node_id": worker["node_id"],
            "endpoint": worker["endpoint"], "port": int(urlsplit(worker["endpoint"]).port),
        }
    release = {
        "version": version, "role": "worker", "image_id": image_id,
        "project_name": "gallery-worker-" + version, "compose_file": "worker.compose.yaml",
        "compose_path": str(root / "releases" / version / "worker.compose.yaml"),
        "gpu_ids": [worker["gpu_id"] for worker in workers],
        "expected_services": [f"worker-gpu{worker['gpu_id']}" for worker in workers],
        "service_count": len(workers), "pair_release": package["release"],
        "model_version": str(package["model_version"]), "worker_credentials": credentials,
        "firewall_plan": {"controller_ip": controller_ip, "ports": [item["port"] for item in credentials.values()]},
        "credential_permission_contract": "owner-readable-only: POSIX mode 0400 or equivalent Windows owner-only ACL",
    }
    _write_compose(release)
    state = {"schema_version": 1, "role": "worker", "active_version": version, "releases": {version: release}, "history": [{"event": "enroll", "version": version}]}
    return _save(root, state) if save_state else state
