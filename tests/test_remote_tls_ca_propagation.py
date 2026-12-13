# PURPOSE: Prove registered Worker CA references reach every remote data-plane request.
# WHEN: Worker registry candidates or remote inference routing changes.
# MAINTAIN: Use synthetic routes and mocked TLS contexts only.
# DO NOT: Open sockets, load models, or read media files.
import json


class _Response:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_face_route_and_request_preserve_ca_ref(monkeypatch):
    from services import face_remote_inference as remote
    from services import face_worker_client

    route = remote._routes({"targets": [{
        "endpoint": "https://worker.example", "token": "secret",
        "ca_ref": "controller-ca.crt", "gpu_ids": [0],
    }]})[0]
    assert route["ca_ref"] == "controller-ca.crt"
    contexts = []
    monkeypatch.setattr(face_worker_client, "tls_context", lambda value: ("context", value))
    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *_args, **kwargs: (
        contexts.append(kwargs["context"]),
        _Response({"input_hash": remote.hashlib.sha256(b"image").hexdigest(), "config_hash": "a" * 64}),
    )[1])
    remote._post_image(route["endpoint"], route["token"], b"image", 0, "a" * 64, route["ca_ref"])
    assert contexts == [("context", "controller-ca.crt")]


def test_gpu_route_and_request_preserve_ca_ref(monkeypatch):
    from services import face_worker_client
    from services import gpu_remote_inference as remote

    route = remote._routes({"targets": [{
        "endpoint": "https://worker.example", "token": "secret",
        "ca_ref": "controller-ca.crt", "gpu_ids": [0],
    }]})[0]
    assert route["ca_ref"] == "controller-ca.crt"
    contexts = []
    monkeypatch.setattr(face_worker_client, "tls_context", lambda value: ("context", value))
    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *_args, **kwargs: (
        contexts.append(kwargs["context"]),
        _Response({
            "input_hash": remote.input_hash(["wd"], [b"image"]),
            "config_hash": "b" * 64, "execution_provider": "CUDAExecutionProvider",
            "gpu_id": 0, "items": [{}],
        }),
    )[1])
    remote._post(route, {"config_hash": "b" * 64}, "image", ["wd"], [b"image"])
    assert contexts == [("context", "controller-ca.crt")]


def test_cluster_probe_passes_ca_ref(monkeypatch):
    from services import face_cluster_backends as backends
    from services import face_worker_client

    calls = []
    monkeypatch.setattr(face_worker_client, "handshake", lambda *args, **kwargs: (
        calls.append((args, kwargs)),
        {"protocol": "1.2", "capabilities": {}},
    )[1])
    backends._probe_runtime("worker-api", "python", {
        "endpoint": "https://worker.example", "token": "secret", "ca_ref": "controller-ca.crt",
    })
    assert calls[0][1]["ca_ref"] == "controller-ca.crt"
