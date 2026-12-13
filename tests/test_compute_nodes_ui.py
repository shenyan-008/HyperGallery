# PURPOSE: Keep the Compute Nodes operational page isolated, credential-free, and stateful.
# WHEN: Compute-node UI markup, styling, or controls change.
# MAINTAIN: Assert public contracts without starting a browser or contacting Workers.
# DO NOT: Add credentials, pairing codes, or external requests.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_compute_nodes_page_has_loading_empty_error_and_refresh_states():
    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "static" / "js" / "compute_nodes.js").read_text(encoding="utf-8")
    assert 'id="compute-nodes-page"' in html
    assert 'id="compute-nodes-status"' in html
    assert 'id="compute-nodes-refresh"' in html
    for state in ("Loading compute nodes", "No compute nodes are paired", "Unable to load compute nodes"):
        assert state in script


def test_compute_nodes_page_is_hidden_until_selected_and_does_not_render_credentials():
    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "static" / "js" / "compute_nodes.js").read_text(encoding="utf-8").lower()
    executable = script.split("const computenodes", 1)[1]
    assert '<section id="compute-nodes-page"' in html
    assert "hidden" in html.split('<section id="compute-nodes-page"', 1)[1].split(">", 1)[0]
    assert "main-container" in script
    for secret in ("pairing_code", "certificate", "private_key", "bearer"):
        assert secret not in executable


def test_compute_nodes_page_has_dedicated_responsive_stylesheet():
    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "static" / "css" / "compute_nodes.css").read_text(encoding="utf-8")
    assert "/static/css/compute_nodes.css" in html
    assert "overflow-x: auto" in css
    assert "@media" in css
