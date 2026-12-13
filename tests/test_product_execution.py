# PURPOSE: Define the event-driven product execution and evidence contract.
# WHEN: Product validation, P100 build orchestration, summaries, or acceptance execution changes.
# MAINTAIN: Use temporary commands and files only; prove no retry and complete evidence behavior.
# DO NOT: Build images, contact networks, inspect media, or invoke real acceptance workloads.
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def _manifest(commands, *, always, impact_rules=None):
    return {
        "schema_version": 1,
        "stage": "unit-product-run",
        "commands": commands,
        "always": always,
        "full": list(commands),
        "impact_rules": impact_rules or [],
    }


def test_product_runner_writes_compact_success_state_and_full_logs(tmp_path):
    from scripts.product_execution import run_manifest, summarize_state

    manifest = _manifest({
        "ok": {
            "argv": [sys.executable, "-c", "print('complete-output')"],
            "timeout_seconds": 10,
        },
    }, always=["ok"])
    state = run_manifest(
        tmp_path,
        manifest,
        tmp_path / "evidence",
        run_id="run-success",
        changed_files=[],
    )

    assert state["status"] == "passed"
    assert state["exit_code"] == 0
    assert state["failure_groups"] == []
    assert state["tests_not_executed"] == []
    assert state["needs_judgment"] is False
    assert Path(state["evidence_index"]).is_file()
    stdout = Path(state["commands"]["ok"]["stdout_path"])
    assert stdout.read_text(encoding="utf-8").strip() == "complete-output"
    summary = summarize_state(Path(state["state_path"]))
    assert summary == {
        "run_id": "run-success",
        "stage": "unit-product-run",
        "status": "passed",
        "exit_code": 0,
        "failure_count": 0,
        "failure_groups": [],
        "first_deviation": None,
        "evidence_index": state["evidence_index"],
        "needs_judgment": False,
        "needs_human": False,
    }


def test_product_runner_collects_all_failures_once_and_marks_blocked_dependents(tmp_path):
    from scripts.product_execution import run_manifest

    counter = tmp_path / "attempts.txt"
    fail_code = (
        "from pathlib import Path; import sys; "
        f"p=Path({str(counter)!r}); p.write_text((p.read_text() if p.exists() else '')+'x'); "
        "print('same failure 123', file=sys.stderr); raise SystemExit(7)"
    )
    manifest = _manifest({
        "first-failure": {"argv": [sys.executable, "-c", fail_code], "timeout_seconds": 10},
        "independent-failure": {
            "argv": [sys.executable, "-c", "import sys; print('same failure 456', file=sys.stderr); raise SystemExit(9)"],
            "timeout_seconds": 10,
        },
        "blocked": {
            "argv": [sys.executable, "-c", "raise SystemExit(99)"],
            "requires": ["first-failure"],
            "timeout_seconds": 10,
        },
    }, always=["first-failure", "independent-failure", "blocked"])

    state = run_manifest(
        tmp_path,
        manifest,
        tmp_path / "evidence",
        run_id="run-failed",
        changed_files=[],
    )

    assert counter.read_text(encoding="utf-8") == "x"
    assert state["status"] == "failed"
    assert state["exit_code"] == 1
    assert state["commands"]["first-failure"]["returncode"] == 7
    assert state["commands"]["independent-failure"]["returncode"] == 9
    assert state["commands"]["blocked"]["status"] == "not_executed"
    assert state["tests_not_executed"] == ["blocked"]
    assert len(state["failure_groups"]) == 1
    assert state["failure_groups"][0]["commands"] == ["first-failure", "independent-failure"]
    assert state["needs_judgment"] is True
    assert state["first_deviation"]["command_id"] == "first-failure"


def test_product_runner_uses_change_impact_map_without_running_unrelated_checks(tmp_path):
    from scripts.product_execution import run_manifest

    manifest = _manifest(
        {
            "always": {"argv": [sys.executable, "-c", "pass"]},
            "security": {"argv": [sys.executable, "-c", "pass"]},
            "unrelated": {"argv": [sys.executable, "-c", "raise SystemExit(4)"]},
        },
        always=["always"],
        impact_rules=[{"patterns": ["services/**", "compose*.yaml"], "checks": ["security"]}],
    )
    state = run_manifest(
        tmp_path,
        manifest,
        tmp_path / "evidence",
        run_id="run-impact",
        changed_files=["services/compute_pairing.py"],
    )

    assert state["selected_commands"] == ["always", "security"]
    assert set(state["commands"]) == {"always", "security"}
    assert state["status"] == "passed"


def test_product_runner_keeps_large_output_on_disk_and_only_indexes_an_excerpt(tmp_path):
    from scripts.product_execution import run_manifest

    manifest = _manifest({
        "large-failure": {
            "argv": [sys.executable, "-c", "import sys; print('z'*12000, file=sys.stderr); raise SystemExit(5)"],
        },
    }, always=["large-failure"])
    state = run_manifest(
        tmp_path,
        manifest,
        tmp_path / "evidence",
        run_id="run-large",
        changed_files=[],
    )

    command = state["commands"]["large-failure"]
    assert command["output_truncated"] is True
    assert len(state["first_deviation"]["excerpt"]) <= 2048
    assert len(Path(command["stderr_path"]).read_text(encoding="utf-8")) > 10000
    assert state["metrics"]["ai_facing_evidence_bytes"] < 8192


def test_p100_build_wrapper_is_one_non_retrying_command(tmp_path):
    from scripts.product_execution import p100_build_manifest

    source = tmp_path / "source"
    manifest = p100_build_manifest(source, "2026.7.18")
    assert manifest["always"] == ["p100-product-build"]
    command = manifest["commands"]["p100-product-build"]
    assert command["argv"] == [
        "bash",
        str(source / "scripts" / "build_product_images_p100.sh"),
        str(source),
        "2026.7.18",
    ]
    assert "retries" not in command


def test_product_runner_records_process_start_failure_without_retry(tmp_path):
    from scripts.product_execution import run_manifest

    manifest = _manifest({
        "missing-process": {"argv": [str(tmp_path / "does-not-exist")]},
    }, always=["missing-process"])
    state = run_manifest(
        tmp_path,
        manifest,
        tmp_path / "evidence",
        run_id="run-process-start",
        changed_files=[],
    )

    result = state["commands"]["missing-process"]
    assert result["returncode"] == 127
    assert result["failure_kind"] == "process_start"
    assert Path(result["stderr_path"]).read_text(encoding="utf-8")
    assert len(state["failure_groups"]) == 1


def test_dirty_fingerprint_includes_arbitrary_untracked_file_content(tmp_path, monkeypatch):
    from scripts import product_execution

    target = tmp_path / "other" / "new.bin"
    target.parent.mkdir()
    target.write_bytes(b"first")

    def fake_git(_root, *args):
        if args == ("branch", "--show-current"):
            return subprocess.CompletedProcess(args, 0, b"test\n", b"")
        if args == ("rev-parse", "HEAD"):
            return subprocess.CompletedProcess(args, 0, b"a" * 40 + b"\n", b"")
        if args == ("diff", "--binary", "HEAD"):
            return subprocess.CompletedProcess(args, 0, b"", b"")
        raise AssertionError(args)

    monkeypatch.setattr(product_execution, "_git", fake_git)
    first = product_execution._git_state(tmp_path, ["other/new.bin"])["dirty_diff_hash"]
    target.write_bytes(b"second")
    second = product_execution._git_state(tmp_path, ["other/new.bin"])["dirty_diff_hash"]
    assert first != second


def test_checked_in_validation_manifest_has_real_impact_and_full_profiles():
    import tomllib

    root = Path(__file__).resolve().parents[1]
    with (root / "requirements" / "product-validation.toml").open("rb") as handle:
        manifest = tomllib.load(handle)
    assert manifest["schema_version"] == 1
    assert "diff-check" in manifest["always"]
    assert "full-pytest" in manifest["full"]
    assert "shell-syntax" in manifest["full"]
    assert "compose-nas" in manifest["full"]
    assert manifest["commands"]["shell-syntax"]["argv"][:2] == [
        "{python}", "scripts/check_shell_syntax.py",
    ]
    assert any("services/**" in rule["patterns"] for rule in manifest["impact_rules"])
    runner_rules = [
        rule for rule in manifest["impact_rules"]
        if "scripts/product_execution.py" in rule["patterns"]
    ]
    assert runner_rules and "product-runner-tests" in runner_rules[0]["checks"]
    fleet_rules = [
        rule for rule in manifest["impact_rules"]
        if "services/worker_fleet_scheduler.py" in rule["patterns"]
    ]
    assert fleet_rules
    assert "worker-fleet-tests" in fleet_rules[0]["checks"]
    assert "compose-p100" in fleet_rules[0]["checks"]
    delivery_rules = [
        rule for rule in manifest["impact_rules"]
        if "services/offline_release.py" in rule["patterns"]
    ]
    assert delivery_rules and "delivery-tests" in delivery_rules[0]["checks"]
    app_rules = [
        rule for rule in manifest["impact_rules"]
        if "scripts/package_gallery_app_nas.py" in rule["patterns"]
    ]
    assert app_rules and "app-delivery-tests" in app_rules[0]["checks"]
    assert "compose-nas" in app_rules[0]["checks"]
    assert manifest["commands"]["compose-nas"]["argv"] == [
        "docker", "compose", "-f", "Gallery-App/docker-compose.yml", "config", "--quiet",
    ]
    app_delivery_argv = manifest["commands"]["app-delivery-tests"]["argv"]
    assert "tests/test_nas_compose_contract.py" in app_delivery_argv
    assert "tests/test_profile_snapshot.py" in app_delivery_argv
    assert "tests/test_nas_existing_data_bootstrap.py" in app_delivery_argv
    assert "tests/test_app_cross_host_search.py" in app_delivery_argv
    assert "tests/test_gallery_app_oracle.py" in app_delivery_argv
    assert "tests/test_gallery_app_browser_contract.py" in app_delivery_argv
    app_patterns = app_rules[0]["patterns"]
    assert "requirements/app.txt" in app_patterns
    assert "services/image_search.py" in app_patterns
    assert "scripts/gallery_app_oracle.py" in app_patterns
    assert "scripts/playwright_gallery_app_numeric.js" in app_patterns
    assert all(isinstance(spec["argv"], list) for spec in manifest["commands"].values())


def test_gallery_app_full_gate_excludes_worker_and_p100_commands():
    import tomllib

    root = Path(__file__).resolve().parents[1]
    with (root / "requirements" / "gallery-app-validation.toml").open("rb") as handle:
        manifest = tomllib.load(handle)
    assert manifest["stage"] == "gallery-app-static-gate"
    assert manifest["full"] == [
        "full-pytest", "python-compile", "compose-app", "compose-nas", "diff-check",
    ]
    assert not any("worker" in name or "p100" in name for name in manifest["commands"])


def test_product_runner_reuses_passed_stage_when_content_key_is_unchanged(tmp_path):
    from scripts.product_execution import run_manifest

    counter = tmp_path / "counter.txt"
    command = (
        "from pathlib import Path; "
        f"p=Path({str(counter)!r}); "
        "p.write_text((p.read_text() if p.exists() else '')+'x')"
    )
    manifest = _manifest({
        "once": {"argv": [sys.executable, "-c", command]},
    }, always=["once"])
    cache = tmp_path / "state" / "unit-product-run.json"

    first = run_manifest(
        tmp_path, manifest, tmp_path / "evidence", run_id="cache-first",
        changed_files=[], cache_path=cache,
    )
    second = run_manifest(
        tmp_path, manifest, tmp_path / "evidence", run_id="cache-second",
        changed_files=[], cache_path=cache,
    )

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert second["run_id"] == first["run_id"]
    assert counter.read_text(encoding="utf-8") == "x"


def test_stage_machine_resumes_after_a_changed_failed_stage_without_repeating_passed_stage(tmp_path):
    from scripts.product_execution import run_stage_machine

    counter = tmp_path / "stage-one.txt"
    first_stage = _manifest({
        "stage-one": {
            "argv": [
                sys.executable, "-c",
                "from pathlib import Path; "
                f"p=Path({str(counter)!r}); "
                "p.write_text((p.read_text() if p.exists() else '')+'x')",
            ],
        },
    }, always=["stage-one"])
    first_stage["stage"] = "preflight"
    failing_stage = _manifest({
        "stage-two": {"argv": [sys.executable, "-c", "raise SystemExit(7)"]},
    }, always=["stage-two"])
    failing_stage["stage"] = "source-baseline"

    failed = run_stage_machine(
        tmp_path, [first_stage, failing_stage],
        tmp_path / "evidence", tmp_path / "state",
    )
    assert failed["status"] == "failed"
    assert failed["completed_stages"] == ["preflight"]
    assert counter.read_text(encoding="utf-8") == "x"

    fixed_stage = _manifest({
        "stage-two": {"argv": [sys.executable, "-c", "pass"]},
    }, always=["stage-two"])
    fixed_stage["stage"] = "source-baseline"
    resumed = run_stage_machine(
        tmp_path, [first_stage, fixed_stage],
        tmp_path / "evidence", tmp_path / "state",
    )

    assert resumed["status"] == "passed"
    assert resumed["completed_stages"] == ["preflight", "source-baseline"]
    assert resumed["stages"]["preflight"]["cache_hit"] is True
    assert resumed["stages"]["source-baseline"]["cache_hit"] is False
    assert counter.read_text(encoding="utf-8") == "x"
