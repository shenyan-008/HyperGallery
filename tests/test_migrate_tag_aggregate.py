# PURPOSE: Lock resumable aggregate migration, recovery backups, and protected approval gates. WHEN: Change tag schema migration tooling. MAINTAIN: Use only tmp_path SQLite fixtures and injected writer state. DO NOT: Open protected profiles or execute migration against real databases.
"""Explicit tag aggregate migration contract tests."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_migration_batch_modules_stay_at_or_under_1000_physical_lines():
    repository_root = Path(__file__).resolve().parents[1]
    for relative_path in (
        "scripts/migrate_tag_aggregate.py",
        "scripts/tag_aggregate_migration_support.py",
    ):
        physical_lines = len(
            (repository_root / relative_path).read_text(encoding="utf-8").splitlines()
        )
        assert physical_lines <= 1000, (
            f"{relative_path} has {physical_lines} physical lines; expected at most 1000"
        )


def test_entry_apply_source_schema_uses_current_entry_rank_ddl(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration

    assert migration.RANK_ALTER_APPLY_DDL == (
        "ALTER TABLE file_tags ADD COLUMN rank INTEGER "
        "CHECK (rank IS NULL OR (rank >= 1 AND rank <= 25))"
    )
    paths, _signature = _create_profile(tmp_path / "profile")
    monkeypatch.setattr(
        migration,
        "RANK_ALTER_APPLY_DDL",
        "THIS IS NOT VALID SQL",
    )

    with pytest.raises(sqlite3.OperationalError, match="syntax error"):
        migration._apply_source_schema(paths["wd"], "wd")

    connection = sqlite3.connect(paths["wd"])
    try:
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info('file_tags')")
        }
    finally:
        connection.close()
    assert "rank" not in columns


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _create_profile(database_dir, profile="demo"):
    database_dir.mkdir(parents=True, exist_ok=True)
    stores = database_dir / f"{profile}_tag_stores"
    stores.mkdir()
    paths = {}
    for source in ("wd", "ram", "scene", "user"):
        path = stores / f"{profile}_tags_{source}.db"
        connection = sqlite3.connect(path)
        try:
            check = (
                f"source = '{source}'"
                if source != "user"
                else "source NOT IN ('wd','ram','scene')"
            )
            connection.executescript(
                "CREATE TABLE tags(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);"
                "CREATE TABLE file_tags("
                "id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, tag_id INTEGER NOT NULL,"
                "confidence INTEGER DEFAULT 0, source TEXT NOT NULL,"
                f"CHECK ({check}), UNIQUE(file_id,tag_id,source));"
                "CREATE TABLE tag_store_meta("
                "id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL);"
                "INSERT INTO tag_store_meta VALUES(1,7);"
                "INSERT INTO tags VALUES(1,'tag');"
                f"INSERT INTO file_tags VALUES(1,10,1,900,'{source}');"
            )
            connection.commit()
        finally:
            connection.close()
        paths[source] = path

    signature = database_dir / f"{profile}_artifact_sig.db"
    connection = sqlite3.connect(signature)
    try:
        connection.executescript(
            "CREATE TABLE artifact_signatures("
            "file_id INTEGER NOT NULL, dimension TEXT NOT NULL, signature TEXT NOT NULL);"
            "INSERT INTO artifact_signatures VALUES(10,'tags_wd','sig');"
        )
        connection.commit()
    finally:
        connection.close()
    return paths, signature


def _zero_writers():
    return {"count": 0, "error": None, "processes": []}


def test_writer_state_counts_controller_even_without_repository_in_command(
    tmp_path, monkeypatch
):
    import scripts.migrate_tag_aggregate as migration
    import services.local_process_control as process_control

    monkeypatch.setattr(
        process_control,
        "find_local_processes",
        lambda **_kwargs: {
            "error": None,
            "processes": [{"pid": 11, "role": "gallery"}],
        },
    )
    monkeypatch.setattr(
        process_control,
        "_powershell_processes",
        lambda: ([
            {
                "ProcessId": 12,
                "CommandLine": "python -m services.local_runner --profile demo",
            },
            {
                "ProcessId": 14,
                "CommandLine": "python app.py --profile demo",
            },
            {"ProcessId": 13, "CommandLine": "python unrelated.py"},
        ], None),
    )

    assert migration._writer_state(tmp_path, "demo", tmp_path) == {
        "count": 3,
        "error": None,
        "processes": [
            {"pid": 11, "role": "gallery"},
            {"pid": 12, "role": "controller"},
            {"pid": 14, "role": "gallery"},
        ],
    }


def test_dry_run_is_read_only_and_reports_exact_contract(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    database_dir = repository / ".codex-runtime" / "run-1" / "profile"
    sources, signature = _create_profile(database_dir)
    before = {str(path): _sha256(path) for path in (*sources.values(), signature)}
    backup = repository / ".codex-runtime" / "run-1" / "backup"
    evidence = repository / ".codex-runtime" / "run-1" / "preflight.json"
    connect_calls = []
    original_connect = migration.sqlite3.connect

    def tracked_connect(database, *args, **kwargs):
        connect_calls.append((str(database), kwargs.copy()))
        return original_connect(database, *args, **kwargs)

    monkeypatch.setattr(migration.sqlite3, "connect", tracked_connect)
    monkeypatch.setattr(migration, "_writer_state", lambda *_args, **_kwargs: _zero_writers())

    result = migration.preflight_tag_aggregate(
        database_dir,
        backup,
        evidence,
        repository_root=repository,
    )

    assert result["status"] == "planned"
    assert result["profile"] == "demo"
    assert result["writers"] == _zero_writers()
    assert result["planned_ddl"]["source_common"] == [
        "ALTER TABLE file_tags ADD COLUMN rank INTEGER",
        migration.TAG_STORE_CHANGE_TABLE_DDL,
    ]
    assert result["planned_ddl"]["source_scene"] == list(
        migration.SCENE_RANK_INDEX_DDL
    )
    assert result["planned_ddl"]["aggregate"] == list(
        migration.TAG_AGGREGATE_SCHEMA_DDL
    )
    assert result["free_space"]["required_bytes"] == 2 * sum(
        path.stat().st_size for path in (*sources.values(), signature)
    )
    assert all(item["quick_check"] == "ok" for item in result["source_stores"].values())
    assert result["artifact_signatures"]["quick_check"] == "ok"
    assert result["source_stores"]["wd"]["counts"]["file_tags"] == 1
    assert result["artifact_signatures"]["counts"]["artifact_signatures"] == 1
    assert len(connect_calls) == 5
    assert all("mode=ro" in database for database, _kwargs in connect_calls)
    assert not backup.exists()
    assert not (database_dir / "demo_tag_stores" / "demo_tags_all.db").exists()
    assert evidence.is_file()
    assert {str(path): _sha256(path) for path in (*sources.values(), signature)} == before


@pytest.mark.parametrize("case", ["protected", "f_profile", "legacy", "escape"])
def test_apply_rejects_unsafe_targets_before_any_writer_or_output(
    tmp_path, monkeypatch, case
):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    runtime = repository / ".codex-runtime" / "run"
    runtime.mkdir(parents=True)
    if case == "protected":
        database_dir = repository / "database" / "test"
        _create_profile(database_dir)
    elif case == "f_profile":
        database_dir = runtime / "f-profile"
        _create_profile(database_dir, "f")
    elif case == "legacy":
        database_dir = runtime / "demo_tags.db"
        database_dir.write_bytes(b"not-a-directory")
    else:
        outside = tmp_path / "outside"
        _create_profile(outside)
        database_dir = runtime / "linked-profile"
        try:
            database_dir.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlink unavailable: {exc}")

    evidence = runtime / f"{case}.json"
    backup = runtime / f"{case}-backup"

    def unexpected_writer_probe(*_args, **_kwargs):
        raise AssertionError("unsafe apply reached writer probing")

    monkeypatch.setattr(migration, "_writer_state", unexpected_writer_probe)
    with pytest.raises((ValueError, RuntimeError)):
        migration.preflight_tag_aggregate(
            database_dir,
            backup,
            evidence,
            apply=True,
            run_id=f"unsafe-{case}-001",
            repository_root=repository,
        )
    assert not evidence.exists()
    assert not backup.exists()


def test_apply_requires_run_id_before_writer_probe_or_output(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "run-2"
    database_dir = run_root / "profile"
    _create_profile(database_dir)
    backup = run_root / "backup"
    evidence = run_root / "apply.json"

    def unexpected_writer_probe(*_args, **_kwargs):
        raise AssertionError("missing run_id reached writer probing")

    monkeypatch.setattr(migration, "_writer_state", unexpected_writer_probe)
    with pytest.raises(ValueError, match="run_id"):
        migration.preflight_tag_aggregate(
            database_dir,
            backup,
            evidence,
            apply=True,
            repository_root=repository,
        )
    assert not backup.exists()
    assert not evidence.exists()
    assert not (database_dir / "demo_tag_stores" / "demo_tags_all.db").exists()


def test_isolated_apply_backs_up_migrates_audits_and_publishes(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration
    from scripts.audit_tag_policy import audit_tag_policy

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "run-3"
    database_dir = run_root / "profile"
    sources, signature = _create_profile(database_dir)
    legacy = database_dir / "demo_tags.db"
    ancillary = database_dir / "demo_files.db"
    for path, table in ((legacy, "legacy_marker"), (ancillary, "files")):
        connection = sqlite3.connect(path)
        try:
            connection.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY)")
            connection.execute(f"INSERT INTO {table} VALUES(1)")
            connection.commit()
        finally:
            connection.close()
    unchanged_before = {
        str(path): _sha256(path) for path in (legacy, ancillary, signature)
    }
    backup = run_root / "backup"
    evidence = run_root / "apply.json"
    monkeypatch.setattr(migration, "_writer_state", lambda *_args, **_kwargs: _zero_writers())

    result = migration.preflight_tag_aggregate(
        database_dir,
        backup,
        evidence,
        apply=True,
        run_id="isolated-run-001",
        repository_root=repository,
    )

    aggregate = database_dir / "demo_tag_stores" / "demo_tags_all.db"
    receipt = Path(str(aggregate) + ".receipt.json")
    assert result["status"] == "published"
    assert result["run_id"] == "isolated-run-001"
    assert aggregate.is_file()
    assert receipt.is_file()
    assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "published"
    assert sorted(path.name for path in backup.iterdir()) == sorted(
        [path.name for path in (*sources.values(), signature)]
    )
    for path in backup.iterdir():
        connection = sqlite3.connect(path)
        try:
            assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
        finally:
            connection.close()
    for source, path in sources.items():
        connection = sqlite3.connect(path)
        try:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info('file_tags')")
            }
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            assert "rank" in columns
            assert "tag_store_changes" in tables
            assert connection.execute(
                "SELECT COUNT(*) FROM file_tags"
            ).fetchone() == (1,)
            if source == "scene":
                connection.execute(
                    "UPDATE file_tags SET rank=1 WHERE id=1"
                )
                connection.rollback()
        finally:
            connection.close()
    audit = audit_tag_policy(
        database_dir,
        profile="demo",
        aggregate_database=aggregate,
    )
    assert audit["status"] == "equivalent"
    assert all(item["equivalent"] for item in audit["sources"].values())
    assert {
        str(path): _sha256(path) for path in (legacy, ancillary, signature)
    } == unchanged_before
    stage_dir = Path(result["stage_directory"])
    assert {
        "10-backup.json",
        "20-source-wd.json",
        "21-source-ram.json",
        "22-source-scene.json",
        "23-source-user.json",
        "30-aggregate-build.json",
        "40-equivalence-audit.json",
        "50-publication.json",
    } <= {path.name for path in stage_dir.iterdir()}


def test_resume_same_run_skips_completed_backup_stage(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "run-4"
    database_dir = run_root / "profile"
    _create_profile(database_dir)
    backup = run_root / "backup"
    evidence = run_root / "apply.json"
    monkeypatch.setattr(migration, "_writer_state", lambda *_args, **_kwargs: _zero_writers())

    def stop_after_backup(event, **details):
        if event == "after_stage" and details.get("stage") == "backup":
            raise RuntimeError("planned-stop-after-backup")

    with pytest.raises(RuntimeError, match="planned-stop-after-backup"):
        migration.preflight_tag_aggregate(
            database_dir,
            backup,
            evidence,
            apply=True,
            run_id="resume-run-001",
            repository_root=repository,
            fault_hook=stop_after_backup,
        )
    backup_hashes = {
        path.name: _sha256(path) for path in backup.iterdir()
    }

    def repeated_backup(*_args, **_kwargs):
        raise AssertionError("resume repeated a completed backup")

    monkeypatch.setattr(migration, "backup_database", repeated_backup)
    result = migration.preflight_tag_aggregate(
        database_dir,
        backup,
        evidence,
        apply=True,
        resume=True,
        run_id="resume-run-001",
        repository_root=repository,
    )
    assert result["status"] == "published"
    assert {path.name: _sha256(path) for path in backup.iterdir()} == backup_hashes


def test_protected_apply_receipt_is_checked_before_any_write(tmp_path, monkeypatch):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    database_dir = repository / "database" / "f"
    _create_profile(database_dir, profile="f")
    runtime = repository / ".codex-runtime" / "protected-run"
    runtime.mkdir(parents=True)
    backup = runtime / "backup"
    evidence = runtime / "apply.json"

    def unexpected_writer_probe(*_args, **_kwargs):
        raise AssertionError("missing receipt reached writer probing")

    monkeypatch.setattr(migration, "_writer_state", unexpected_writer_probe)
    with pytest.raises(ValueError, match="protected approval receipt"):
        migration.preflight_tag_aggregate(
            database_dir,
            backup,
            evidence,
            apply=True,
            run_id="protected-run-001",
            repository_root=repository,
        )
    assert not backup.exists()
    assert not evidence.exists()
    assert not (database_dir / "f_tag_stores" / "f_tags_all.db").exists()


def test_protected_apply_rejects_mismatched_receipt_before_writer_probe(
    tmp_path, monkeypatch
):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    database_dir = repository / "database" / "f"
    _create_profile(database_dir, profile="f")
    runtime = repository / ".codex-runtime" / "protected-mismatch"
    runtime.mkdir(parents=True)
    receipt = runtime / "approval.json"
    receipt.write_text(json.dumps({
        "approval_version": 1,
        "approved_schema_operation": migration.APPROVED_SCHEMA_OPERATION,
        "approval_text_sha256": "a" * 64,
        "approved_at": "2026-07-28T00:00:00+00:00",
        "artifact_signature_sha256": "b" * 64,
        "database_directory": str(database_dir.resolve()),
        "implementation_tree_hash": "c" * 40,
        "integrated_master_head": "d" * 40,
        "issuer": "main_agent",
        "profile": "f",
        "run_id": "different-run-id",
        "source_sha256": {source: "e" * 64 for source in ("wd", "ram", "scene", "user")},
    }), encoding="utf-8")

    def unexpected_writer_probe(*_args, **_kwargs):
        raise AssertionError("mismatched receipt reached writer probing")

    monkeypatch.setattr(migration, "_writer_state", unexpected_writer_probe)
    with pytest.raises(ValueError, match="protected approval receipt mismatch: run_id"):
        migration.preflight_tag_aggregate(
            database_dir,
            runtime / "backup",
            runtime / "apply.json",
            apply=True,
            run_id="protected-run-002",
            protected_approval_receipt=receipt,
            repository_root=repository,
        )
    assert not (runtime / "backup").exists()
    assert not (runtime / "apply.json").exists()


def test_apply_rejects_active_writer_before_backup_or_schema_write(
    tmp_path, monkeypatch
):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "writer-run"
    database_dir = run_root / "profile"
    sources, signature = _create_profile(database_dir)
    before = {str(path): _sha256(path) for path in (*sources.values(), signature)}
    monkeypatch.setattr(migration, "_writer_state", lambda *_args, **_kwargs: {
        "count": 1,
        "error": None,
        "processes": [{"pid": 77, "role": "controller"}],
    })

    with pytest.raises(RuntimeError, match="requires zero writers: 1"):
        migration.preflight_tag_aggregate(
            database_dir,
            run_root / "backup",
            run_root / "apply.json",
            apply=True,
            run_id="writer-run-001",
            repository_root=repository,
        )
    assert {str(path): _sha256(path) for path in (*sources.values(), signature)} == before
    assert not (run_root / "backup").exists()
    assert not (run_root / "apply.json").exists()


def test_exact_protected_receipt_allows_only_its_bound_temp_profile(
    tmp_path, monkeypatch
):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    database_dir = repository / "database" / "f"
    sources, signature = _create_profile(database_dir, profile="f")
    runtime = repository / ".codex-runtime" / "approved-f"
    runtime.mkdir(parents=True)
    receipt = runtime / "approval.json"
    receipt.write_text(json.dumps({
        "approval_version": 1,
        "approved_schema_operation": migration.APPROVED_SCHEMA_OPERATION,
        "approval_text_sha256": "a" * 64,
        "approved_at": "2026-07-28T00:00:00+00:00",
        "artifact_signature_sha256": _sha256(signature),
        "database_directory": str(database_dir.resolve()),
        "implementation_tree_hash": "c" * 40,
        "integrated_master_head": "d" * 40,
        "issuer": "main_agent",
        "profile": "f",
        "run_id": "approved-f-001",
        "source_sha256": {
            source: _sha256(path) for source, path in sources.items()
        },
    }), encoding="utf-8")
    monkeypatch.setattr(migration, "_writer_state", lambda *_args, **_kwargs: _zero_writers())
    monkeypatch.setattr(migration, "_git_identity", lambda _root: {
        "head": "d" * 40,
        "master": "d" * 40,
        "implementation_tree_hash": "c" * 40,
    })

    result = migration.preflight_tag_aggregate(
        database_dir,
        runtime / "backup",
        runtime / "apply.json",
        apply=True,
        run_id="approved-f-001",
        protected_approval_receipt=receipt,
        repository_root=repository,
    )

    assert result["status"] == "published"
    assert result["protected"] is True
    assert (database_dir / "f_tag_stores" / "f_tags_all.db").is_file()


def test_new_apply_rejects_existing_pending_path_before_writer_probe(
    tmp_path, monkeypatch
):
    import scripts.migrate_tag_aggregate as migration

    repository = tmp_path / "repo"
    run_root = repository / ".codex-runtime" / "pending-run"
    database_dir = run_root / "profile"
    _create_profile(database_dir)
    pending = (
        database_dir
        / "demo_tag_stores"
        / ".demo_tags_all.db.pending-existing-pending-001"
    )
    pending.touch()

    def unexpected_writer_probe(*_args, **_kwargs):
        raise AssertionError("existing pending path reached writer probing")

    monkeypatch.setattr(migration, "_writer_state", unexpected_writer_probe)
    with pytest.raises(FileExistsError, match="pending aggregate already exists"):
        migration.preflight_tag_aggregate(
            database_dir,
            run_root / "backup",
            run_root / "apply.json",
            apply=True,
            run_id="existing-pending-001",
            repository_root=repository,
        )
    assert not (run_root / "backup").exists()
    assert not (run_root / "apply.json").exists()
