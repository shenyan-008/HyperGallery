# PURPOSE: Tests for unified Gallery build/rebuild orchestration and safety gates.
# WHEN: Run before/after changing services.build_orchestrator, services.rebuild_safety, or build routes.
# MAINTAIN: Keep destructive paths on tmp_path only; never touch production databases or source libraries.
# DO NOT: Scan real photo libraries, delete real data, or launch long processing jobs.
import pytest


def test_build_plan_is_safe_and_explicit():
    from services import build_orchestrator

    plan = build_orchestrator.plan_build(
        profile="photos_test",
        source_dir="C:/gallery/sample_photos_test",
        database_dir="E:/Gallery/database/photos_test",
        command="build",
        scan=True,
        process=True,
        monitor=True,
        scope="stale_missing",
        dimensions=["thumbnail", "face", "search"],
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
    )

    assert plan["profile"] == "photos_test"
    assert plan["command"] == "build"
    assert plan["destructive"] is False
    assert plan["writes_source_dir"] is False
    assert plan["source_dir"].endswith("sample_photos_test")
    assert plan["database_dir"].replace("\\", "/").endswith("database/photos_test")
    assert plan["dimensions"] == ["thumbnail", "face", "search"]
    assert plan["phases"] == ["scan", "process", "monitor"]
    assert plan["read_order"] == "leaf-folder"
    assert plan["source_read_mode"] == "read-once-fanout"


def test_rebuild_plan_requires_backup_and_three_confirmations():
    from services import build_orchestrator

    plan = build_orchestrator.plan_rebuild(
        profile="photos_test",
        source_dir="C:/gallery/sample_photos_test",
        database_dir="E:/Gallery/database/photos_test",
        reset_db=True,
        backup_db=True,
        scan=True,
        process=True,
        monitor=False,
        scope="all",
        dimensions=["thumbnail", "face", "search"],
        read_order="leaf-folder",
        source_read_mode="read-once-fanout",
    )

    assert plan["command"] == "rebuild"
    assert plan["destructive"] is True
    assert plan["requires_backup"] is True
    assert plan["required_yes_count"] == 3
    assert plan["phases"] == ["backup-db", "reset-db", "scan", "process"]


def test_rebuild_refuses_reset_without_backup():
    from services import build_orchestrator

    with pytest.raises(ValueError, match="backup"):
        build_orchestrator.plan_rebuild(
            profile="photos_test",
            source_dir="C:/gallery/sample_photos_test",
            database_dir="E:/Gallery/database/photos_test",
            reset_db=True,
            backup_db=False,
            scan=True,
            process=True,
            monitor=False,
            scope="all",
            dimensions=["thumbnail"],
            read_order="path",
            source_read_mode="parallel",
        )


def test_triple_yes_confirmation_requires_three_exact_yes():
    from services import rebuild_safety

    answers = iter(["yes", "yes", "yes"])
    prompts = []

    assert rebuild_safety.confirm_triple_yes(
        input_fn=lambda prompt: prompts.append(prompt) or next(answers),
        output_fn=lambda message: None,
    ) is True
    assert len(prompts) == 3


def test_triple_yes_confirmation_rejects_any_mismatch():
    from services import rebuild_safety

    answers = iter(["yes", "YES", "yes"])

    assert rebuild_safety.confirm_triple_yes(
        input_fn=lambda prompt: next(answers),
        output_fn=lambda message: None,
    ) is False


def test_rebuild_database_archive_moves_current_db_as_backup(tmp_path):
    from services import rebuild_safety

    database_dir = tmp_path / "database" / "photos_test"
    database_dir.mkdir(parents=True)
    db_file = database_dir / "app.db"
    db_file.write_text("old", encoding="utf-8")

    result = rebuild_safety.archive_database_for_rebuild(
        database_dir=str(database_dir),
        run_id="run123",
    )

    assert database_dir.exists()
    assert list(database_dir.iterdir()) == []
    assert result["backup_dir"].endswith("photos_test.rebuild-backup.run123")
    assert result["manifest_path"].endswith("rebuild_manifest.json")
    assert (tmp_path / "database" / "photos_test.rebuild-backup.run123" / "app.db").read_text(
        encoding="utf-8") == "old"
    assert "photos_test.rebuild-backup.run123" in (
        tmp_path / "database" / "photos_test.rebuild-backup.run123" / "rebuild_manifest.json"
    ).read_text(encoding="utf-8")
