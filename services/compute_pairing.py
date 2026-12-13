# PURPOSE: Issue short-lived compute pairing packages and persist sanitized enrolled-node state.
# WHEN: A Controller pairs, enables, disables, or lists isolated compute Workers.
# MAINTAIN: Keep pairing codes single-use, store credentials only in restricted files, and fail closed.
# DO NOT: Log tokens, persist private keys in packages, bypass TLS verification, or contact nodes implicitly.
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import ssl
import subprocess
import time
import urllib.request
from urllib.parse import urlencode, urlsplit


PAIRING_VERSION = 1
PAIRING_TTL_SECONDS = 600
_NODE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_IMAGE_DIGEST = re.compile(r"^[^\s@]+@sha256:[a-f0-9]{64}$")
_MODEL_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
_SCOPES = ("face", "wd", "ram", "search", "scene", "faiss")
_WORKER_SCOPE = {"faiss": "cluster"}


class PairingError(RuntimeError):
    pass


def _restrict(path: Path) -> None:
    if os.name == "nt":
        owner = os.environ.get("USERNAME", "")
        if not owner:
            raise PairingError("credential owner is unavailable")
        result = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{owner}:(F)",
             "/remove:g", "Users", "Authenticated Users", "Everyone"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode != 0:
            raise PairingError("credential ACL restriction failed")
        return
    path.chmod(0o600)


def _restrict_directory(path: Path) -> None:
    if os.name != "nt":
        path.chmod(0o700)


class ComputeAuthority:
    SCOPES = _SCOPES

    def __init__(self, state_dir, release, *, worker_image_digest=None, model_version=None, registry_dir=None):
        self.state_dir = Path(state_dir).resolve()
        self.release = str(release)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._secrets = self.state_dir / "secrets"
        self._secrets.mkdir(exist_ok=True)
        _restrict_directory(self._secrets)
        self._database = self.state_dir / "compute_nodes.db"
        self._ca_key = self._secrets / "controller-ca.key"
        self._ca_cert = self.state_dir / "controller-ca.crt"
        self.worker_image_digest = str(
            worker_image_digest if worker_image_digest is not None
            else os.environ.get("AISMART_GALLERY_WORKER_IMAGE_ID", self.release)
        ).strip()
        self.model_version = str(
            model_version if model_version is not None
            else os.environ.get("AISMART_GALLERY_MODEL_VERSION", "legacy")
        ).strip()
        self.registry_dir = Path(
            registry_dir if registry_dir is not None
            else os.environ.get("AISMART_WORKER_REGISTRY_DIR", self.state_dir.parent)
        ).resolve()
        self._journals = self._secrets / "enrollment-journals"
        self._journals.mkdir(exist_ok=True)
        _restrict_directory(self._journals)
        self._ensure_ca()
        self._ensure_schema()
        self._reconcile_registry()

    def _connect(self):
        connection = sqlite3.connect(self._database, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def _ensure_schema(self):
        connection = self._connect()
        try:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS compute_pairings ("
                "code_hash TEXT PRIMARY KEY, expires_at REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0, "
                "release TEXT NOT NULL, created_at REAL NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS compute_nodes ("
                "node_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, release TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 0, "
                "certificate_ref TEXT NOT NULL, token_ref TEXT NOT NULL, capabilities_json TEXT, load INTEGER NOT NULL DEFAULT 0, "
                "last_error TEXT, updated_at REAL NOT NULL)"
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(compute_nodes)")
            }
            if "image_digest" not in columns:
                connection.execute("ALTER TABLE compute_nodes ADD COLUMN image_digest TEXT NOT NULL DEFAULT ''")
            if "model_version" not in columns:
                connection.execute("ALTER TABLE compute_nodes ADD COLUMN model_version TEXT NOT NULL DEFAULT ''")
            if "registry_sync_state" not in columns:
                connection.execute(
                    "ALTER TABLE compute_nodes ADD COLUMN registry_sync_state TEXT NOT NULL DEFAULT 'disabled'"
                )
            connection.commit()
        finally:
            connection.close()

    def _reconcile_registry(self):
        """Restore only Controller-enabled registrations; runtime handshakes still gate scheduling."""
        from services.worker_registry import disable_tls_node, enable_tls_node, upsert_tls_node

        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT node_id,endpoint,enabled,registry_sync_state,certificate_ref,token_ref,capabilities_json,load FROM compute_nodes"
            ).fetchall()
        finally:
            connection.close()
        for node_id, endpoint, enabled, sync_state, _certificate_ref, token_ref, capabilities_json, load in rows:
            try:
                if not enabled or sync_state != "synced":
                    try:
                        disable_tls_node(self.registry_dir, node_id)
                    except RuntimeError:
                        pass
                    continue
                capabilities = json.loads(capabilities_json) if capabilities_json else {}
                upsert_tls_node(
                    self.registry_dir, node_id, endpoint, f"file:{token_ref}", str(self._ca_cert),
                    capabilities, load, enabled=False,
                )
                enable_tls_node(self.registry_dir, node_id)
            except Exception:
                failed = self._connect()
                try:
                    failed.execute(
                        "UPDATE compute_nodes SET enabled=0,registry_sync_state='disabled',last_error='registry_reconcile_failed',updated_at=? WHERE node_id=?",
                        (time.time(), node_id),
                    )
                    failed.commit()
                finally:
                    failed.close()

    def _ensure_ca(self):
        if self._ca_key.is_file() and self._ca_cert.is_file():
            _restrict(self._ca_key)
            return
        if self._ca_key.exists() or self._ca_cert.exists():
            raise PairingError("Controller CA material is incomplete")
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        now = datetime.now(timezone.utc)
        certificate = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Gallery Compute CA")]))
            .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Gallery Compute CA")]))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=1), critical=True)
            .sign(key, hashes.SHA256())
        )
        transaction_id = secrets.token_hex(16)
        private_key = key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        try:
            self._write_credential(self._ca_key, private_key, transaction_id)
        except Exception:
            if self._ca_key.exists():
                self._ca_key.unlink()
            raise
        try:
            self._ca_cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        except Exception:
            if self._ca_key.exists():
                self._ca_key.unlink()
            raise

    def _ca_fingerprint(self):
        return hashlib.sha256(self._ca_cert.read_bytes()).hexdigest()

    def _controller_tls_identity(self, controller_url):
        parsed = urlsplit(str(controller_url))
        try:
            port = parsed.port
        except ValueError as exc:
            raise PairingError("Controller URL port is invalid") from exc
        if (
            parsed.scheme != "https" or not parsed.hostname or port is None
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise PairingError("Controller URL must be an HTTPS origin with an explicit port")
        if not 1 <= int(port) <= 65535:
            raise PairingError("Controller URL port is invalid")
        host = parsed.hostname.lower()
        try:
            return host, ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", host):
                raise PairingError("Controller URL host is invalid")
            return host, None

    def _validate_controller_tls(self, certificate_path, private_key_path, host, expected_ip):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding

        try:
            certificate = x509.load_pem_x509_certificate(certificate_path.read_bytes())
            private_key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
            ca = x509.load_pem_x509_certificate(self._ca_cert.read_bytes())
            ca.public_key().verify(
                certificate.signature, certificate.tbs_certificate_bytes,
                padding.PKCS1v15(), certificate.signature_hash_algorithm,
            )
            if certificate.issuer != ca.subject:
                raise ValueError("issuer")
            public = private_key.public_key().public_bytes(
                serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            if public != certificate.public_key().public_bytes(
                serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
            ):
                raise ValueError("key")
            san = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            dns_names = san.get_values_for_type(x509.DNSName)
            ip_names = san.get_values_for_type(x509.IPAddress)
            if expected_ip is None:
                if [value.lower() for value in dns_names] != [host] or ip_names:
                    raise ValueError("san")
            elif dns_names or ip_names != [expected_ip]:
                raise ValueError("san")
            usages = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
            if x509.oid.ExtendedKeyUsageOID.SERVER_AUTH not in usages:
                raise ValueError("usage")
            if not isinstance(certificate.signature_hash_algorithm, hashes.SHA256):
                raise ValueError("signature")
        except Exception as exc:
            raise PairingError("Controller TLS material does not match the configured URL") from exc

    def ensure_controller_tls(self, controller_url):
        host, expected_ip = self._controller_tls_identity(controller_url)
        certificate_path = self.state_dir / "controller-server.crt"
        private_key_path = self._secrets / "controller-server.key"
        if certificate_path.is_file() and private_key_path.is_file():
            _restrict(private_key_path)
            self._validate_controller_tls(certificate_path, private_key_path, host, expected_ip)
        elif certificate_path.exists() or private_key_path.exists():
            raise PairingError("Controller TLS material is incomplete")
        else:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
            from cryptography.x509.oid import NameOID

            key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
            ca_key = serialization.load_pem_private_key(self._ca_key.read_bytes(), password=None)
            ca = x509.load_pem_x509_certificate(self._ca_cert.read_bytes())
            now = datetime.now(timezone.utc)
            san_name = x509.IPAddress(expected_ip) if expected_ip is not None else x509.DNSName(host)
            certificate = (
                x509.CertificateBuilder()
                .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
                .issuer_name(ca.subject).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(days=825))
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.SubjectAlternativeName([san_name]), critical=False)
                .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(ca_key, hashes.SHA256())
            )
            transaction_id = secrets.token_hex(16)
            self._write_credential(
                private_key_path,
                key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
                transaction_id,
            )
            try:
                self._write_credential(
                    certificate_path, certificate.public_bytes(serialization.Encoding.PEM), transaction_id,
                )
            except Exception:
                if private_key_path.exists():
                    private_key_path.unlink()
                raise
        return {
            "ca_ref": str(self._ca_cert), "certificate_ref": str(certificate_path),
            "private_key_ref": str(private_key_path),
        }

    def create_pairing(self, controller_url, now=None, ttl_seconds=PAIRING_TTL_SECONDS):
        worker_image_digest = self._expected_worker_image()
        if not _MODEL_VERSION.fullmatch(self.model_version):
            raise PairingError("Controller model version is not configured")
        current = time.time() if now is None else float(now)
        code = secrets.token_hex(32)
        expires_at = current + int(ttl_seconds)
        connection = self._connect()
        try:
            connection.execute(
                "INSERT INTO compute_pairings(code_hash,expires_at,used,release,created_at) VALUES (?,?,0,?,?)",
                (hashlib.sha256(code.encode("ascii")).hexdigest(), expires_at, self.release, current),
            )
            connection.commit()
        finally:
            connection.close()
        return {
            "version": PAIRING_VERSION,
            "controller_url": str(controller_url),
            "ca_cert": self._ca_cert.read_text(encoding="utf-8"),
            "ca_fingerprint": self._ca_fingerprint(),
            "pairing_code": code,
            "expiry": expires_at,
            "release": self.release,
            "worker_image_digest": worker_image_digest,
            "model_version": self.model_version,
        }

    def _validate_pairing_package(self, package):
        if int(package.get("version", -1)) != PAIRING_VERSION:
            raise PairingError("pairing version is unsupported")
        if str(package.get("ca_fingerprint", "")) != self._ca_fingerprint():
            raise PairingError("pairing CA fingerprint does not match Controller")
        if str(package.get("release", "")) != self.release:
            raise PairingError("pairing release does not match Controller")
        if str(package.get("worker_image_digest", "")) != self._expected_worker_image():
            raise PairingError("pairing Worker image digest does not match Controller")
        if str(package.get("model_version", "")) != self.model_version:
            raise PairingError("pairing model version does not match Controller")

    def _consume_pairing(self, connection, package, now):
        self._validate_pairing_package(package)
        try:
            code = str(package.get("pairing_code", "")).encode("ascii")
        except UnicodeEncodeError as exc:
            raise PairingError("pairing code is invalid") from exc
        code_hash = hashlib.sha256(code).hexdigest()
        row = connection.execute(
            "SELECT expires_at,used,release FROM compute_pairings WHERE code_hash=?", (code_hash,)
        ).fetchone()
        if row is None:
            raise PairingError("pairing code is invalid")
        if row[1]:
            raise PairingError("pairing code has already been used")
        if float(row[0]) < now or float(package.get("expiry", 0)) < now:
            raise PairingError("pairing code has expired")
        if row[2] != self.release:
            raise PairingError("pairing release does not match Controller")
        cursor = connection.execute(
            "UPDATE compute_pairings SET used=1 WHERE code_hash=? AND used=0", (code_hash,)
        )
        if cursor.rowcount != 1:
            raise PairingError("pairing code has already been used")

    def _pairing_was_used(self, connection, package):
        self._validate_pairing_package(package)
        try:
            code = str(package.get("pairing_code", "")).encode("ascii")
        except UnicodeEncodeError as exc:
            raise PairingError("pairing code is invalid") from exc
        row = connection.execute(
            "SELECT used FROM compute_pairings WHERE code_hash=?", (hashlib.sha256(code).hexdigest(),)
        ).fetchone()
        if row is not None and row[0]:
            raise PairingError("pairing code has already been used")

    def _validate_csr(self, csr_pem, node_id, endpoint):
        from cryptography import x509
        from cryptography.hazmat.primitives.asymmetric import rsa

        csr = x509.load_pem_x509_csr(str(csr_pem).encode("ascii"))
        if not csr.is_signature_valid:
            raise PairingError("CSR signature is invalid")
        if not isinstance(csr.public_key(), rsa.RSAPublicKey) or csr.public_key().key_size < 2048:
            raise PairingError("CSR key is unsupported")
        names = csr.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)
        if len(names) != 1 or names[0].value != str(node_id):
            raise PairingError("CSR subject does not match node id")
        parsed = urlsplit(str(endpoint))
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise PairingError("node endpoint must use a valid HTTPS origin")
        host = parsed.hostname
        try:
            san = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        except x509.ExtensionNotFound as exc:
            raise PairingError("CSR SAN is required") from exc
        try:
            expected_ip = ipaddress.ip_address(host)
        except ValueError:
            names = [name.lower() for name in san.get_values_for_type(x509.DNSName)]
            if names != [host.lower()] or san.get_values_for_type(x509.IPAddress):
                raise PairingError("CSR SAN does not match endpoint")
        else:
            if san.get_values_for_type(x509.DNSName) or san.get_values_for_type(x509.IPAddress) != [expected_ip]:
                raise PairingError("CSR SAN does not match endpoint")
        return csr

    def _sign_csr(self, csr):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization

        key = serialization.load_pem_private_key(self._ca_key.read_bytes(), password=None)
        ca = x509.load_pem_x509_certificate(self._ca_cert.read_bytes())
        san = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        now = datetime.now(timezone.utc)
        certificate = (
            x509.CertificateBuilder().subject_name(csr.subject).issuer_name(ca.subject)
            .public_key(csr.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(san.value, critical=san.critical)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.KeyUsage(True, False, False, False, False, True, False, False, False), critical=True)
            .sign(key, hashes.SHA256())
        )
        return certificate.public_bytes(serialization.Encoding.PEM).decode("ascii")

    def _recover_enrollment_journals(self, connection):
        """Remove only abandoned credential files while holding the pairing write lock."""
        for journal in self._journals.glob("*.json"):
            try:
                record = json.loads(journal.read_text(encoding="utf-8"))
                node_ids = [str(value) for value in record.get("node_ids", ())]
                rows = connection.execute(
                    "SELECT node_id FROM compute_nodes WHERE node_id IN ({})".format(
                        ",".join("?" for _ in node_ids) or "''"
                    ), node_ids,
                ).fetchall()
                committed = {row[0] for row in rows} == set(node_ids)
                if not committed:
                    for value in (*record.get("paths", ()), *record.get("temporary_paths", ())):
                        path = Path(value).resolve()
                        if path.parent == self._secrets and path.exists():
                            path.unlink()
                else:
                    for value in record.get("temporary_paths", ()):
                        path = Path(value).resolve()
                        if path.parent == self._secrets and path.exists():
                            path.unlink()
                journal.unlink()
            except (OSError, ValueError, json.JSONDecodeError):
                raise PairingError("enrollment recovery state is invalid")
        for pending in self._secrets.glob(".*.pending"):
            if pending.is_file() and pending.parent == self._secrets:
                pending.unlink()

    def _write_credential(self, final_path, data, transaction_id):
        temporary = final_path.with_name(f".{final_path.name}.{transaction_id}.pending")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise
        try:
            _restrict(temporary)
            os.replace(temporary, final_path)
            _restrict(final_path)
        except Exception:
            for path in (temporary, final_path):
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass
            raise
        return temporary

    def enroll_many(self, package, workers, now=None):
        """Enroll 1..64 GPU Worker endpoints under one single-use pairing code."""
        self._validate_pairing_package(package)
        if not isinstance(workers, list) or not 1 <= len(workers) <= 64:
            raise PairingError("workers must contain between one and 64 entries")
        prepared = []
        node_ids, endpoints = set(), set()
        for item in workers:
            if not isinstance(item, dict):
                raise PairingError("worker entry is invalid")
            node_id, endpoint = str(item.get("node_id", "")), str(item.get("endpoint", ""))
            if not _NODE_ID.fullmatch(node_id) or node_id in node_ids or endpoint in endpoints:
                raise PairingError("worker node id or endpoint is invalid or duplicated")
            csr = self._validate_csr(item.get("csr_pem", ""), node_id, endpoint)
            prepared.append({
                "node_id": node_id, "endpoint": endpoint, "certificate": self._sign_csr(csr),
                "token": secrets.token_hex(32), "cert_path": self._secrets / f"{node_id}.crt",
                "token_path": self._secrets / f"{node_id}.token",
            })
            node_ids.add(node_id)
            endpoints.add(endpoint)
        transaction_id = secrets.token_hex(16)
        journal = self._journals / f"{transaction_id}.json"
        connection = self._connect()
        temporary_paths = []
        owned_paths = []
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._recover_enrollment_journals(connection)
            self._pairing_was_used(connection, package)
            existing = connection.execute(
                "SELECT node_id,endpoint FROM compute_nodes WHERE node_id IN ({}) OR endpoint IN ({})".format(
                    ",".join("?" for _ in prepared), ",".join("?" for _ in prepared)
                ), tuple(node_ids) + tuple(endpoints),
            ).fetchall()
            if existing or any(entry["cert_path"].exists() or entry["token_path"].exists() for entry in prepared):
                raise PairingError("node credential references already exist")
            count = int(connection.execute("SELECT COUNT(*) FROM compute_nodes").fetchone()[0])
            if count + len(prepared) > 64:
                raise PairingError("compute node registry is limited to 64 nodes")
            self._consume_pairing(connection, package, time.time() if now is None else float(now))
            temporary_paths = [
                path.with_name(f".{path.name}.{transaction_id}.pending")
                for entry in prepared for path in (entry["cert_path"], entry["token_path"])
            ]
            owned_paths = [path for entry in prepared for path in (entry["cert_path"], entry["token_path"])]
            journal.write_text(json.dumps({
                "node_ids": [entry["node_id"] for entry in prepared],
                "paths": [str(path) for path in owned_paths],
                "temporary_paths": [str(path) for path in temporary_paths],
            }, sort_keys=True), encoding="utf-8")
            _restrict(journal)
            for entry in prepared:
                temporary_paths.append(self._write_credential(
                    entry["cert_path"], entry["certificate"].encode("utf-8"), transaction_id
                ))
                temporary_paths.append(self._write_credential(
                    entry["token_path"], (entry["token"] + "\n").encode("ascii"), transaction_id
                ))
                connection.execute(
                    "INSERT INTO compute_nodes(node_id,endpoint,release,enabled,certificate_ref,token_ref,updated_at) VALUES (?,?,?,0,?,?,?)",
                    (entry["node_id"], entry["endpoint"], self.release, str(entry["cert_path"]), str(entry["token_path"]), time.time()),
                )
            connection.commit()
            journal.unlink()
        except Exception:
            connection.rollback()
            for path in (*owned_paths, *temporary_paths):
                if path.exists():
                    path.unlink()
            if journal.exists():
                journal.unlink()
            raise
        finally:
            connection.close()
        ca_cert = self._ca_cert.read_text(encoding="utf-8")
        return [{"node_id": entry["node_id"], "certificate": entry["certificate"], "token": entry["token"], "ca_cert": ca_cert} for entry in prepared]

    def enroll(self, package, node_id, csr_pem, endpoint="https://worker.invalid", now=None):
        return self.enroll_many(package, [{"node_id": node_id, "csr_pem": csr_pem, "endpoint": endpoint}], now=now)[0]

    def _node(self, node_id):
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT node_id,endpoint,release,enabled,certificate_ref,token_ref,capabilities_json,load,last_error FROM compute_nodes WHERE node_id=?",
                (node_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise PairingError("compute node does not exist")
        return {"node_id": row[0], "endpoint": row[1], "release": row[2], "enabled": bool(row[3]), "certificate_ref": row[4], "token_ref": row[5], "capabilities": json.loads(row[6]) if row[6] else {}, "load": row[7], "last_error": row[8]}

    def _tls_handshake(self, node):
        import httpx

        context = ssl.create_default_context(cafile=str(self._ca_cert))
        token = Path(node["token_ref"]).read_text(encoding="utf-8").strip()
        responses = {}
        with httpx.Client(verify=context, timeout=10.0, follow_redirects=False) as client:
            for scope in _SCOPES:
                url = node["endpoint"] + "/v1/handshake?" + urlencode({"workloads": _WORKER_SCOPE.get(scope, scope)})
                response = client.get(url, headers={"Authorization": f"Bearer {token}"})
                if 300 <= response.status_code < 400:
                    raise PairingError("Worker handshake redirect is not allowed")
                response.raise_for_status()
                responses[scope] = response.json()
        return {"scopes": responses}

    def _expected_worker_image(self):
        if not _IMAGE_DIGEST.fullmatch(self.worker_image_digest):
            raise PairingError("Controller worker image digest is not configured")
        return self.worker_image_digest

    def _validate_scoped_handshake(self, node, payload):
        scoped = payload.get("scopes") if isinstance(payload, dict) else None
        if not isinstance(scoped, dict) or set(scoped) != set(_SCOPES):
            raise PairingError("Worker scoped capabilities are incomplete")
        expected_image = self._expected_worker_image()
        gpu_ids, loads, model_versions = set(), [], set()
        for scope, response in scoped.items():
            if not isinstance(response, dict) or str(response.get("protocol", "")).split(".")[0] != "1":
                raise PairingError(f"Worker protocol is incompatible for {scope}")
            if response.get("worker_id") != node["node_id"]:
                raise PairingError(f"Worker identity does not match node for {scope}")
            if response.get("worker_role") != "gpu-only" or response.get("ready") is not True:
                raise PairingError(f"Worker is not ready for GPU-only execution for {scope}")
            if response.get("release") != self.release:
                raise PairingError(f"Worker release does not match Controller for {scope}")
            if response.get("image_digest") != expected_image:
                raise PairingError(f"Worker image digest does not match Controller for {scope}")
            model_version = str(response.get("model_version", "")).strip()
            caps = response.get("capabilities")
            if not model_version or not isinstance(caps, dict):
                raise PairingError(f"Worker capability metadata is invalid for {scope}")
            try:
                scoped_gpu_ids = {int(value) for value in self._scope_gpu_ids(caps, scope)}
                load = max(0, int(response.get("running_jobs", 0)))
            except (TypeError, ValueError) as exc:
                raise PairingError(f"Worker capability metadata is invalid for {scope}") from exc
            if not scoped_gpu_ids:
                raise PairingError(f"Worker has no GPU capability for {scope}")
            gpu_ids.update(scoped_gpu_ids)
            loads.append(load)
            model_versions.add(model_version)
        if len(model_versions) != 1:
            raise PairingError("Worker model version differs across scoped handshakes")
        return {
            "scopes": list(_SCOPES), "gpu_ids": sorted(gpu_ids),
            "release": self.release, "image_digest": expected_image, "model_version": model_versions.pop(),
        }, max(loads)

    @staticmethod
    def _scope_gpu_ids(capabilities, scope):
        if scope == "face":
            face = capabilities.get("face_inference", {})
            return face.get("gpu_ids", ()) if face.get("available") else ()
        if scope in {"wd", "ram", "search", "scene"}:
            media = capabilities.get("gpu_workloads", {})
            workload = media.get("workloads", {}).get(scope, {})
            return workload.get("gpu_ids", ()) if media.get("available") else ()
        ids = capabilities.get("faiss_gpu_ids", ())
        if ids:
            return ids
        return [key for key, value in capabilities.get("faiss_gpu_smoke_by_id", {}).items() if value is True]

    def _record_disabled_error(self, node_id, exc):
        from services.worker_registry import disable_tls_node

        try:
            disable_tls_node(self.registry_dir, node_id)
        except RuntimeError:
            pass
        connection = self._connect()
        try:
            connection.execute(
                "UPDATE compute_nodes SET enabled=0,registry_sync_state='disabled',last_error=?,updated_at=? WHERE node_id=?",
                (type(exc).__name__, time.time(), node_id),
            )
            connection.commit()
        finally:
            connection.close()

    def enable_node(self, node_id, handshake=None):
        node = self._node(node_id)
        try:
            payload = (handshake or self._tls_handshake)(node)
            capabilities, load = self._validate_scoped_handshake(node, payload)
        except Exception as exc:
            self._record_disabled_error(node_id, exc)
            if isinstance(exc, PairingError):
                raise
            raise PairingError("TLS scoped handshake did not pass") from exc
        from services.worker_registry import upsert_tls_node

        try:
            upsert_tls_node(
                self.registry_dir, node["node_id"], node["endpoint"], f"file:{node['token_ref']}",
                str(self._ca_cert), capabilities, load, enabled=False,
            )
        except Exception as exc:
            self._record_disabled_error(node_id, exc)
            raise PairingError("TLS worker registry publication did not pass") from exc
        connection = self._connect()
        try:
            connection.execute(
                "UPDATE compute_nodes SET enabled=1,registry_sync_state='synced',capabilities_json=?,image_digest=?,model_version=?,load=?,last_error=NULL,updated_at=? WHERE node_id=?",
                (json.dumps(capabilities, sort_keys=True), capabilities["image_digest"], capabilities["model_version"], load, time.time(), node_id),
            )
            connection.commit()
        finally:
            connection.close()
        from services.worker_registry import enable_tls_node
        try:
            enable_tls_node(self.registry_dir, node_id)
        except Exception as exc:
            self._record_disabled_error(node_id, exc)
            raise PairingError("TLS worker registry activation did not pass") from exc
        return self._node(node_id)

    def disable_node(self, node_id):
        self._node(node_id)
        from services.worker_registry import disable_tls_node

        connection = self._connect()
        try:
            connection.execute(
                "UPDATE compute_nodes SET enabled=0,registry_sync_state='disabling',updated_at=? WHERE node_id=?",
                (time.time(), node_id),
            )
            connection.commit()
        finally:
            connection.close()
        try:
            disable_tls_node(self.registry_dir, node_id)
        except RuntimeError as exc:
            raise PairingError("TLS worker registry disable did not pass") from exc
        connection = self._connect()
        try:
            connection.execute("UPDATE compute_nodes SET enabled=0,registry_sync_state='disabled',updated_at=? WHERE node_id=?", (time.time(), node_id))
            connection.commit()
        finally:
            connection.close()

    def list_nodes(self):
        connection = self._connect()
        try:
            rows = connection.execute("SELECT node_id,endpoint,release,enabled,capabilities_json,load,last_error FROM compute_nodes ORDER BY node_id").fetchall()
        finally:
            connection.close()
        return [{"node_id": row[0], "endpoint": row[1], "release": row[2], "enabled": bool(row[3]), "capabilities": json.loads(row[4]) if row[4] else {}, "load": row[5], "last_error": row[6]} for row in rows]

    def active_nodes(self):
        return [node for node in self.list_nodes() if node["enabled"]]
