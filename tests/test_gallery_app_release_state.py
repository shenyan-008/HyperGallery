# PURPOSE: Lock the machine-readable Gallery App transition from verified local release to NAS user gate.
# WHEN: Final evidence, package replay, or ready-for-NAS state handling changes.
# MAINTAIN: Keep NAS acceptance pending until explicit external evidence is supplied.
# DO NOT: Start Docker, inspect media, write user data, or mark NAS accepted in unit tests.


def test_release_state_stops_at_ready_for_nas_with_all_local_stages_complete():
    from scripts.finalize_gallery_app_release import assemble_release_state

    state = assemble_release_state(
        branch="codex/gallery-docker-product",
        head="a" * 40,
        image_id="sha256:" + "b" * 64,
        package_manifest_sha256="c" * 64,
        snapshot_manifest_sha256="d" * 64,
        oracle_sha256="e" * 64,
        browser_sha256="f" * 64,
        evidence={"final_verify": {"path": "evidence/final.json", "sha256": "1" * 64}},
    )

    assert state["status"] == "ready_for_nas"
    assert state["completed_stages"] == [
        "preflight", "source_baseline", "profile_snapshot", "focused_validation",
        "full_validation", "image_build", "cli_oracle", "docker_acceptance",
        "restart_acceptance", "package", "package_replay", "final_verify",
        "committed", "ready_for_nas",
    ]
    assert state["pending_stage"] == "nas_accepted"
    assert state["needs_human"] is True
    assert state["needs_judgment"] is False
    assert state["nas_accepted"] is False
    assert state["inputs"]["image_id"].startswith("sha256:")


def test_release_state_external_commands_decode_utf8(monkeypatch, tmp_path):
    from scripts import finalize_gallery_app_release as release

    captured = {}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        return type("Result", (), {"returncode": 0, "stdout": "{}", "stderr": ""})()

    monkeypatch.setattr(release.subprocess, "run", fake_run)
    release._run(["docker", "inspect", "container"], cwd=tmp_path)
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "strict"
