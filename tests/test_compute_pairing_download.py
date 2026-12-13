# PURPOSE: Verify pairing packages use the configured Controller origin and download without rendering secrets.
# WHEN: Compute pairing API or Compute Nodes controls change.
# MAINTAIN: Use an in-memory authority and static frontend source only.
# DO NOT: Open a browser, contact Workers, or persist real credentials.
def test_pairing_api_uses_configured_controller_url_and_rejects_override(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import compute

    calls = []

    class Authority:
        def create_pairing(self, url):
            calls.append(url)
            return {"version": 1, "controller_url": url, "pairing_code": "secret"}

    monkeypatch.setenv("AISMART_CONTROLLER_URL", "https://gallery.example:37423")
    monkeypatch.setattr(compute, "_authority", Authority)
    app = FastAPI()
    app.include_router(compute.compute_router)
    client = TestClient(app)
    response = client.post("/api/compute/pairing", json={})
    assert response.status_code == 200
    assert response.json()["controller_url"] == "https://gallery.example:37423"
    assert calls == ["https://gallery.example:37423"]
    assert client.post(
        "/api/compute/pairing", json={"controller_url": "https://other.example"}
    ).status_code == 422


def test_compute_nodes_ui_downloads_gallerypair_without_rendering_pair_code():
    source = open("static/js/compute_nodes.js", encoding="utf-8").read()
    executable = source.split("const ComputeNodes", 1)[1]
    assert "/api/compute/pairing" in executable
    assert ".gallerypair" in executable
    assert "pairing_code" not in executable
    assert "JSON.stringify" in executable
