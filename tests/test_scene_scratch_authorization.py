# PURPOSE: Prove external synthetic Scene scratch authorization v1 is bound, external, and exclusive.
# WHEN: Change Scene scratch authorization builder, loader, binding digest, or write semantics.
# MAINTAIN: Use only synthetic tmp campaign evidence and exact role/run/root bindings.
# DO NOT: Issue real P100 authority, open media, network, protected profiles, or overwrite evidence.
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from test_scene_performance_artifacts import (
    _campaign_fixture,
    _digest,
    _seal,
    _write_json,
)


def _authorization(tmp_path, fixture, *, run_id="baseline-1"):
    from scripts.scene_scratch_authorization import (
        build_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    path = tmp_path / "authorization" / f"{run_id}.json"
    path.parent.mkdir(exist_ok=True)
    document = build_scene_scratch_authorization(
        authorization_path=path,
        campaign_manifest=fixture["path"],
        role="baseline",
        measurement_run_id=run_id,
        approval_text_sha256="a" * 64,
        issuer="synthetic-test-issuer",
        approved_at="2026-07-29T12:00:00+08:00",
    )
    write_scene_scratch_authorization_exclusive(path, document)
    return path, document


def _formal_inputs(
    tmp_path,
    fixture,
    *,
    run_id="baseline-formal",
    scene_input_source="original",
):
    from scripts.scene_pipeline_performance import RESOURCE_KEYS
    from scripts.scene_scratch_authorization import (
        build_scene_formal_execution_config,
    )

    authorization_path = tmp_path / "authorization" / f"{run_id}.json"
    authorization_path.parent.mkdir(exist_ok=True)
    source_root = tmp_path / "source"
    source_root.mkdir()
    repository = fixture["repository_root"]
    artifact = (
        repository / "scripts" / "run_scene_performance_campaign.py"
    )
    artifact.parent.mkdir()
    artifact.write_text("# generated formal runner\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "scripts/run_scene_performance_campaign.py"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "add formal runner"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    input_file = tmp_path / "input.json"
    resources = tmp_path / "resources.json"
    config = tmp_path / "config.json"
    effective = {key: index + 1 for index, key in enumerate(RESOURCE_KEYS)}
    endpoints = (
        "http://127.0.0.1:18788",
        "http://127.0.0.1:18789",
    )
    deployments = [
        {
            "endpoint": endpoint,
            "worker_id": f"worker-{index}",
            "release": "scene-release-v1",
            "image_digest": "sha256:" + str(index) * 64,
            "model_version": "places365-v1",
        }
        for index, endpoint in enumerate(endpoints)
    ]
    _write_json(input_file, {"source": "campaign-bound"})
    _write_json(resources, effective)
    _write_json(
        config,
        build_scene_formal_execution_config(
            worker_endpoints=endpoints,
            effective_resources=effective,
            scene_input_source=scene_input_source,
        ),
    )
    return {
        "authorization_path": authorization_path,
        "source_root": source_root,
        "artifact": artifact,
        "config": config,
        "input_file": input_file,
        "resources": resources,
        "effective": effective,
        "endpoints": endpoints,
        "deployments": deployments,
        "repository": repository,
        "run_id": run_id,
    }


def _build_formal_authorization(fixture, values):
    from scripts.scene_scratch_authorization import (
        build_scene_formal_authorization,
    )

    return build_scene_formal_authorization(
        authorization_path=values["authorization_path"],
        campaign_manifest=fixture["path"],
        role="baseline",
        measurement_run_id=values["run_id"],
        approval_text_sha256="a" * 64,
        issuer="user-approved-test",
        approved_at="2026-07-29T12:00:00+08:00",
        monitor_ssh_target="user@10.20.0.10",
        repository_root=values["repository"],
        artifact=values["artifact"],
        config=values["config"],
        input_file=values["input_file"],
        resources=values["resources"],
        baseline_resources=values["effective"],
        source_root=values["source_root"],
        worker_endpoints=values["endpoints"],
        worker_deployments=values["deployments"],
        worker_scene_config_hash="b" * 64,
    )


def test_external_scratch_authorization_is_bound_and_exclusive(tmp_path):
    from scripts.scene_performance_campaign import load_scene_performance_campaign
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    fixture = _campaign_fixture(tmp_path)
    campaign = load_scene_performance_campaign(fixture["path"])
    path, document = _authorization(tmp_path, fixture)
    verified = load_scene_scratch_authorization(
        path,
        expected_campaign=campaign,
        expected_role="baseline",
        expected_measurement_run_id="baseline-1",
    )
    assert verified.run_root == fixture["scratch_root"] / "baseline-1"
    assert verified.approved_scratch_root == fixture["scratch_root"]
    assert verified.execution_binding_digest == document[
        "execution_binding_digest"
    ]
    assert len(verified.execution_binding_digest) == 64
    with pytest.raises(FileExistsError):
        write_scene_scratch_authorization_exclusive(path, document)
    with pytest.raises(TypeError, match="authorization manifest must be a Path"):
        load_scene_scratch_authorization({"schema": "forged"})


def test_authorization_rejects_wrong_campaign_run_root_and_inside_location(
    tmp_path,
):
    from scripts.scene_performance_campaign import load_scene_performance_campaign
    from scripts.scene_scratch_authorization import (
        build_scene_scratch_authorization,
        load_scene_scratch_authorization,
    )

    fixture = _campaign_fixture(tmp_path)
    path, document = _authorization(tmp_path, fixture)
    with pytest.raises(ValueError, match="run ID mismatch"):
        load_scene_scratch_authorization(
            path, expected_measurement_run_id="wrong-run"
        )
    other_root = tmp_path / "other-campaign"
    other_root.mkdir()
    other = _campaign_fixture(other_root)
    with pytest.raises(ValueError, match="wrong campaign"):
        load_scene_scratch_authorization(
            path,
            expected_campaign=load_scene_performance_campaign(other["path"]),
        )

    forged = copy.deepcopy(document)
    forged["run_root"] = str(fixture["scratch_root"] / "wrong-run")
    forged.pop("authorization_digest")
    forged.pop("execution_binding_digest")
    forged["authorization_digest"] = _seal(
        forged, "authorization_digest"
    )["authorization_digest"]
    forged["execution_binding_digest"] = _digest({
        "authorization_digest": forged["authorization_digest"],
        "campaign_digest": forged["campaign"]["campaign_digest"],
        "measurement_run_id": forged["measurement_run_id"],
        "role": forged["role"],
        "target_digest": forged["target_digest"],
    })
    _write_json(path, forged)
    with pytest.raises(ValueError, match="exact run root"):
        load_scene_scratch_authorization(path)

    inside_parent = fixture["scratch_root"] / "inside-run"
    inside_parent.mkdir()
    with pytest.raises(ValueError, match="outside the run root"):
        build_scene_scratch_authorization(
            authorization_path=inside_parent / "inside.json",
            campaign_manifest=fixture["path"],
            role="baseline",
            measurement_run_id="inside-run",
            approval_text_sha256="b" * 64,
            issuer="synthetic-test-issuer",
            approved_at="2026-07-29T12:00:00+08:00",
        )


def test_held_authorization_and_campaign_are_not_reopened_by_path(
    tmp_path,
    monkeypatch,
):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization_held,
    )
    from scripts.stable_evidence_image import acquire_stable_evidence_image

    fixture = _campaign_fixture(tmp_path)
    authorization_path, _document = _authorization(tmp_path, fixture)
    campaign_path = fixture["path"]
    original_read_bytes = Path.read_bytes

    with acquire_stable_evidence_image(
        authorization_path.parent,
        {"authorization": authorization_path},
    ) as authorization_image:
        with acquire_stable_evidence_image(
            campaign_path.parent,
            {"campaign": campaign_path},
        ) as campaign_image:
            held_authorization = authorization_image.json("authorization")
            held_campaign = campaign_image.json("campaign")

            def guarded_read_bytes(path):
                if path.resolve() in {
                    authorization_path.resolve(),
                    campaign_path.resolve(),
                }:
                    pytest.fail("held JSON was reopened by path")
                return original_read_bytes(path)

            monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
            verified = load_scene_scratch_authorization_held(
                held_authorization,
                held_campaign,
            )

    assert verified.authorization_digest
    assert verified.campaign_digest == fixture["document"]["campaign_digest"]


def test_formal_authorization_binds_the_complete_p100_runtime(tmp_path):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture)
    authorization_path = values["authorization_path"]
    document = _build_formal_authorization(fixture, values)
    write_scene_scratch_authorization_exclusive(
        authorization_path,
        document,
    )

    verified = load_scene_scratch_authorization(authorization_path)

    assert verified.authorization_type == "user-approved-p100"
    assert verified.runtime["monitor_ssh_target"] == "user@10.20.0.10"
    assert verified.runtime["input_mode"] == "campaign-bound-original"
    assert verified.runtime["worker_endpoints"] == [
        "http://127.0.0.1:18788",
        "http://127.0.0.1:18789",
    ]
    assert verified.runtime["worker_deployments"] == values["deployments"]
    assert verified.runtime["worker_model_digest"] == fixture["document"][
        "worker_model"
    ]["sha256"]
    assert verified.runtime["source_files_database"] == fixture["document"][
        "source_files_database"
    ]
    assert verified.runtime["output_root"] == document["run_root"]
    assert verified.runtime["artifact"]["sha256"] == hashlib.sha256(
        values["artifact"].read_bytes()
    ).hexdigest()

    forged = copy.deepcopy(document)
    forged["runtime"]["worker_endpoints"][1] = (
        forged["runtime"]["worker_endpoints"][0]
    )
    forged.pop("authorization_digest")
    forged.pop("execution_binding_digest")
    forged["authorization_digest"] = _digest(forged)
    forged["execution_binding_digest"] = _digest({
        "authorization_digest": forged["authorization_digest"],
        "campaign_digest": forged["campaign"]["campaign_digest"],
        "measurement_run_id": forged["measurement_run_id"],
        "role": forged["role"],
        "target_digest": forged["target_digest"],
        "runtime_digest": _digest(forged["runtime"]),
    })
    _write_json(authorization_path, forged)
    with pytest.raises(ValueError, match="worker endpoints"):
        load_scene_scratch_authorization(authorization_path)


def test_formal_authorization_binds_thumbnail_scene_input(tmp_path):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(
        tmp_path,
        fixture,
        run_id="thumbnail-formal",
        scene_input_source="thumbnail",
    )
    document = _build_formal_authorization(fixture, values)
    write_scene_scratch_authorization_exclusive(
        values["authorization_path"],
        document,
    )

    verified = load_scene_scratch_authorization(values["authorization_path"])

    assert verified.runtime["scene_input_source"] == "thumbnail"
    assert verified.runtime["input_mode"] == "campaign-bound-thumbnail"


def test_formal_config_rejects_unknown_scene_input_source(tmp_path):
    from scripts.scene_pipeline_performance import RESOURCE_KEYS
    from scripts.scene_scratch_authorization import (
        build_scene_formal_execution_config,
    )

    with pytest.raises(ValueError, match="Scene input source"):
        build_scene_formal_execution_config(
            worker_endpoints=(
                "http://127.0.0.1:18788",
                "http://127.0.0.1:18789",
            ),
            effective_resources={
                key: index + 1 for index, key in enumerate(RESOURCE_KEYS)
            },
            scene_input_source="invalid",
        )


def test_legacy_original_formal_authorization_is_normalized_in_memory(tmp_path):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture, run_id="legacy-original")
    document = _build_formal_authorization(fixture, values)
    config_document = json.loads(
        values["config"].read_text(encoding="utf-8")
    )
    config_document.pop("scene_input_source")
    _write_json(values["config"], config_document)
    document["runtime"]["config"] = {
        "path": str(values["config"].resolve()),
        "sha256": hashlib.sha256(values["config"].read_bytes()).hexdigest(),
        "canonical_digest": _digest(config_document),
    }
    document["runtime"].pop("scene_input_source")
    document.pop("authorization_digest")
    document.pop("execution_binding_digest")
    document["authorization_digest"] = _digest(document)
    document["execution_binding_digest"] = _digest({
        "authorization_digest": document["authorization_digest"],
        "campaign_digest": document["campaign"]["campaign_digest"],
        "measurement_run_id": document["measurement_run_id"],
        "role": document["role"],
        "target_digest": document["target_digest"],
        "runtime_digest": _digest(document["runtime"]),
    })
    write_scene_scratch_authorization_exclusive(
        values["authorization_path"],
        document,
    )

    verified = load_scene_scratch_authorization(values["authorization_path"])

    assert verified.runtime["scene_input_source"] == "original"
    assert verified.runtime["execution_config"]["scene_input_source"] == "original"


def test_formal_authorization_rejects_dirty_repository_at_issue(tmp_path):
    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture)
    (values["repository"] / "untracked.py").write_text(
        "# dirty formal authorization\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="clean repository|dirty"):
        _build_formal_authorization(fixture, values)


def test_formal_authorization_rejects_repository_drift_at_reload(tmp_path):
    from scripts.scene_scratch_authorization import (
        load_scene_scratch_authorization,
        write_scene_scratch_authorization_exclusive,
    )

    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture)
    document = _build_formal_authorization(fixture, values)
    write_scene_scratch_authorization_exclusive(
        values["authorization_path"],
        document,
    )
    (values["repository"] / "untracked.py").write_text(
        "# dirty after authorization\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="clean repository|dirty"):
        load_scene_scratch_authorization(values["authorization_path"])


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    (
        ("source_read_workers", 9, "source readers"),
        ("scene_batch_size", 65, "batch"),
        ("source_prefetch_files", 3, "fixed"),
        ("source_prefetch_mb", 4, "fixed"),
    ),
)
def test_formal_authorization_rejects_ineffective_scene_resources(
    tmp_path,
    key,
    value,
    expected,
):
    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture)
    effective = dict(values["effective"])
    effective[key] = value
    _write_json(values["resources"], effective)

    with pytest.raises(ValueError, match=expected):
        _build_formal_authorization(fixture, values)


def test_formal_authorization_allows_four_source_readers(tmp_path):
    from scripts.scene_scratch_authorization import (
        build_scene_formal_execution_config,
    )

    fixture = _campaign_fixture(tmp_path)
    values = _formal_inputs(tmp_path, fixture, run_id="source-readers-four")
    effective = dict(values["effective"])
    effective["source_read_workers"] = 4
    values["effective"] = effective
    _write_json(values["resources"], effective)
    _write_json(
        values["config"],
        build_scene_formal_execution_config(
            worker_endpoints=values["endpoints"],
            effective_resources=effective,
        ),
    )

    document = _build_formal_authorization(fixture, values)

    assert document["runtime"]["effective_resources"][
        "source_read_workers"
    ] == 4
