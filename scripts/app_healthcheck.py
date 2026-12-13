# PURPOSE: Probe the lightweight Gallery App health endpoint inside its container.
# WHEN: Docker evaluates gallery-app health for HTTP or configured TLS serving.
# MAINTAIN: Verify the configured Controller CA chain without loading Gallery models.
# DO NOT: Disable certificate-chain verification or contact external hosts.
from __future__ import annotations

import os
import ssl
import urllib.request


def _configured_port() -> int:
    for name in ("PORT", "AISMART_LIBRARY_1_PORT"):
        raw = os.environ.get(name, "").strip()
        if raw:
            try:
                port = int(raw)
            except ValueError as exc:
                raise RuntimeError(f"{name} must be an integer TCP port") from exc
            if not 1 <= port <= 65535:
                raise RuntimeError(f"{name} must be between 1 and 65535")
            return port
    return 37423


def main() -> int:
    tls = bool(os.environ.get("AISMART_APP_TLS_CERT_FILE", "").strip())
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    scheme = "http"
    if tls:
        ca_file = os.environ.get("AISMART_APP_TLS_CA_FILE", "").strip()
        if not ca_file:
            raise RuntimeError("TLS health check requires the Controller CA file")
        context = ssl.create_default_context(cafile=ca_file)
        context.check_hostname = False
        handlers.append(urllib.request.HTTPSHandler(context=context))
        scheme = "https"
    opener = urllib.request.build_opener(*handlers)
    port = _configured_port()
    with opener.open(f"{scheme}://127.0.0.1:{port}/health", timeout=3) as response:
        if response.status != 200:
            raise RuntimeError(f"Gallery health returned HTTP {response.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
