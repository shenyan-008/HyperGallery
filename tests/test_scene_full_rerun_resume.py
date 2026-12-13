# PURPOSE: Lock fail-closed Scene full-rerun manifests and fixed-anchor crash resume.
# WHEN: Change formal Scene full reruns, runner manifests, anchors, or target selection.
# MAINTAIN: Use only temporary numeric signatures and synthetic path metadata.
# DO NOT: Open media, profile databases, browsers, or network services.
import json
from types import SimpleNamespace

import pytest


def _universe(count=3):
    return {
        file_id: (
            f"X:/synthetic/{file_id}.jpg",
            f"folder/{file_id}.jpg",
            ".jpg",
            "image",
        )
        for file_id in range(1, count + 1)
    }


@pytest.fixture(autouse=True)
def _isolated_runtime(tmp_path, monkeypatch):
    import config
    from services import converge_run, processing_settings

    monkeypatch.setattr(config, "CURRENT_PROFILE", "synthetic", raising=False)
    monkeypatch.setattr(config, "DATABASE_PROFILE", "synthetic", raising=False)
    monkeypatch.setattr(config, "SOURCE_DIR", str(tmp_path / "source"), raising=False)
    monkeypatch.setattr(config, "DATABASE_DIR", str(tmp_path / "db"), raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "db" / "files.db"))
    monkeypatch.setattr(
        config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "db" / "signatures.db")
    )
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "db" / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "db" / "tag_sig.db"),
        "tags_ram": str(tmp_path / "db" / "tag_sig.db"),
        "scene": str(tmp_path / "db" / "tag_sig.db"),
        "face": str(tmp_path / "db" / "face_sig.db"),
        "search": str(tmp_path / "db" / "search_sig.db"),
        "color": str(tmp_path / "db" / "color_sig.db"),
    })
    monkeypatch.setattr(
        config, "TAGS_SCENE_DB_PATH", str(tmp_path / "db" / "scene.db")
    )
    monkeypatch.setattr(processing_settings, "get_setting", lambda _key: None)
    monkeypatch.setattr(converge_run, "_post_run_cleanup", lambda: None)
    monkeypatch.setattr(
        converge_run, "_adopt_existing_artifacts_as_current_signatures", lambda *_a: None
    )
    converge_run._state.update(
        running=False,
        total=0,
        done=0,
        success=0,
        errors=0,
        current_dimension="",
        status_text="",
        per_dimension={},
        fatal_error=None,
        known_terminal_failures=0,
        consistency_ok=None,
        consistency={},
    )


def _runner_args(path):
    return SimpleNamespace(scope="all", full_rerun_manifest=str(path))


def test_scene_signature_binds_ranked_top_25(monkeypatch):
    from services import signatures

    assert signatures.SCENE_STORAGE_TOP_K == 25
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "local")
    assert "|top25|" in signatures.scene_signature()
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")
    assert "|top25|" in signatures.scene_signature()


def test_manifest_binds_anchor_universe_code_signature_and_profile(tmp_path, monkeypatch):
    from services import converge_run, local_runner

    runtime_root = tmp_path / ".codex-runtime"
    manifest_path = runtime_root / "scene-run.json"
    monkeypatch.setattr(local_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe())
    scopes = {"scene": "all"}

    manifest = local_runner._prepare_full_rerun_manifest(
        _runner_args(manifest_path),
        ["scene"],
        scopes,
        {},
        converge_run,
    )

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["schema_version"] == 1
    assert manifest["dimension"] == "scene"
    assert manifest["rerun_anchor"] == "200.0"
    assert manifest["target_universe"]["count"] == 3
    assert len(manifest["target_universe"]["sha256"]) == 64
    assert manifest["code_signature"].startswith("sha256:")
    assert manifest["profile"]["name"] == "synthetic"
    assert manifest["profile"]["source_dir"].endswith("source")
    assert local_runner._prepare_full_rerun_manifest(
        _runner_args(manifest_path), ["scene"], scopes, {}, converge_run
    ) == manifest


def test_manifest_rejects_missing_or_changed_anchor_and_universe_drift(tmp_path, monkeypatch):
    from services import converge_run, local_runner

    manifest_path = tmp_path / ".codex-runtime" / "scene-run.json"
    monkeypatch.setattr(local_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe())
    scopes = {"scene": "all"}
    args = _runner_args(manifest_path)

    monkeypatch.delenv("AISMART_TAG_RERUN_STARTED_AT", raising=False)
    with pytest.raises(ValueError, match="anchor"):
        local_runner._prepare_full_rerun_manifest(
            args, ["scene"], scopes, {}, converge_run
        )

    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    local_runner._prepare_full_rerun_manifest(
        args, ["scene"], scopes, {}, converge_run
    )
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "201.0")
    with pytest.raises(ValueError, match="manifest mismatch"):
        local_runner._prepare_full_rerun_manifest(
            args, ["scene"], scopes, {}, converge_run
        )

    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe(4))
    with pytest.raises(ValueError, match="manifest mismatch"):
        local_runner._prepare_full_rerun_manifest(
            args, ["scene"], scopes, {}, converge_run
        )


def test_runner_rejects_missing_manifest_path_and_multiple_full_rerun_dimensions(
    tmp_path, monkeypatch
):
    from services import converge_run, local_runner

    monkeypatch.setattr(local_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe())
    with pytest.raises(ValueError, match="manifest path"):
        local_runner._prepare_full_rerun_manifest(
            SimpleNamespace(scope="all", full_rerun_manifest=None),
            ["scene"],
            {"scene": "all"},
            {},
            converge_run,
        )
    with pytest.raises(ValueError, match="exactly one"):
        local_runner._prepare_full_rerun_manifest(
            _runner_args(tmp_path / ".codex-runtime" / "dual.json"),
            ["tags_wd", "scene"],
            {"tags_wd": "all", "scene": "all"},
            {},
            converge_run,
        )


def test_runner_rejects_manifest_outside_runtime_root(tmp_path, monkeypatch):
    from services import converge_run, local_runner

    monkeypatch.setattr(local_runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe())
    with pytest.raises(ValueError, match="under .codex-runtime"):
        local_runner._prepare_full_rerun_manifest(
            _runner_args(tmp_path / "outside.json"),
            ["scene"],
            {"scene": "all"},
            {},
            converge_run,
        )


def test_supervisor_forwards_full_rerun_manifest(tmp_path):
    from services import local_supervisor

    manifest_path = str(tmp_path / "scene-run.json")
    args = local_supervisor._parse_args([
        "--profile", "synthetic",
        "--scope", "all",
        "--dim", "scene:enabled=true",
        "--full-rerun-manifest", manifest_path,
    ])

    child = local_supervisor._child_args(args)

    index = child.index("--full-rerun-manifest")
    assert child[index + 1] == manifest_path


def test_local_runner_dry_run_does_not_create_full_rerun_manifest(monkeypatch):
    from services import local_runner

    monkeypatch.setattr(
        local_runner,
        "_prepare_full_rerun_manifest",
        lambda *_args, **_kwargs: pytest.fail("dry-run created a manifest"),
    )
    dimensions = [
        "thumbnail:enabled=false",
        "search:enabled=false",
        "face:enabled=false",
        "tags_wd:enabled=false",
        "tags_ram:enabled=false",
        "scene:enabled=true",
        "color:enabled=false",
        "llm:enabled=false",
    ]
    argv = ["--profile", "synthetic", "--scope", "all", "--dry-run"]
    for dimension in dimensions:
        argv.extend(("--dim", dimension))

    assert local_runner.main(argv) == 0


def test_fixed_anchor_resumes_only_unsigned_scene_remainder(monkeypatch):
    from services import converge_run, signature_store, signatures

    universe = _universe()
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: dict(universe))
    monkeypatch.setattr(converge_run, "_release_dimension_resources", lambda *_a: None)
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    current = signatures.current_signatures()
    for file_id in universe:
        signature_store.record_signature(
            file_id, "thumbnail", current["thumbnail"], _ts=100.0
        )
    manifest = converge_run.build_full_rerun_manifest(
        {"scene": "all"}, universe=universe
    )
    first_segment = []

    def interrupted(file_ids, _universe, state, batch_size=None):
        del batch_size
        for file_id in file_ids[:2]:
            first_segment.append(file_id)
            signature_store.record_signature(
                file_id, "scene", current["scene"], _ts=250.0 + file_id
            )
            state["done"] += 1
            state["success"] += 1
        state["running"] = False

    monkeypatch.setattr(converge_run, "_run_scene_dimension", interrupted)
    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"scene": "all"}, full_rerun_manifest=manifest
    )
    assert first_segment == [1, 2]

    resumed = []
    monkeypatch.setattr(
        converge_run,
        "_run_scene_dimension",
        lambda file_ids, *_args, **_kwargs: resumed.extend(file_ids),
    )
    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"scene": "all"}, full_rerun_manifest=manifest
    )
    assert resumed == [3]


def test_runtime_rejects_manifest_when_universe_changes_before_start(monkeypatch):
    from services import converge_run

    original = _universe()
    monkeypatch.setenv("AISMART_TAG_RERUN_STARTED_AT", "200.0")
    manifest = converge_run.build_full_rerun_manifest(
        {"scene": "all"}, universe=original
    )
    monkeypatch.setattr(converge_run, "_image_universe", lambda include_video=False: _universe(4))
    calls = []
    monkeypatch.setattr(
        converge_run,
        "_run_scene_dimension",
        lambda *_args, **_kwargs: calls.append("ran"),
    )
    converge_run._state["running"] = True
    converge_run.run_convergence(
        {"scene": "all"}, full_rerun_manifest=manifest
    )
    assert calls == []
    assert "full_rerun_manifest_mismatch" in converge_run.get_state()["status_text"]
