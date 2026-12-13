# PURPOSE: Guard CLI/web scan against accidentally running artifact generation.
# WHEN: Run after changing services.initializer incremental scan behavior.
# MAINTAIN: Keep this test fully mocked; it must not touch real source libraries.
# DO NOT: Open image bytes, launch processing jobs, or write production databases.
import sys
import types
import sqlite3

import pytest


class _FakeQuery:
    def all(self):
        return []

    def first(self):
        return None


class _FakeSession:
    def query(self, *args):
        return _FakeQuery()

    def close(self):
        pass


def _reset_real_database_bindings():
    import models.database as mdb

    for name in list(vars(mdb)):
        if name.endswith(("_engine", "_session_factory", "_async_engine", "_async_factory")):
            if not isinstance(getattr(mdb, name), types.FunctionType):
                setattr(mdb, name, None)


@pytest.fixture(autouse=True)
def isolated_tag_directory_lifecycle(monkeypatch):
    calls = {"schedule": [], "ensure": []}
    stub = types.ModuleType("services.tag_directory_index")

    def fake_schedule_after_file_change(*, file_ids, wait):
        calls["schedule"].append({"file_ids": tuple(file_ids), "wait": wait})
        return {"status": "queued"}

    def fake_ensure_index_background(*, reason, scan_complete):
        calls["ensure"].append({"reason": reason, "scan_complete": scan_complete})
        return {"status": "ready"}

    stub.schedule_after_file_change = fake_schedule_after_file_change
    stub.ensure_index_background = fake_ensure_index_background
    monkeypatch.setitem(sys.modules, "services.tag_directory_index", stub)
    import services
    monkeypatch.setattr(services, "tag_directory_index", stub, raising=False)
    return calls


def test_incremental_update_bootstraps_schema_for_empty_database(
    tmp_path, monkeypatch, isolated_tag_directory_lifecycle,
):
    import config

    db_dir = tmp_path / "database"
    monkeypatch.setattr(config, "CURRENT_PROFILE", "clean_scan_test")
    monkeypatch.setattr(config, "SOURCE_DIR", str(tmp_path / "source"))
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "DATABASE_PATH", str(db_dir / "files.db"))
    monkeypatch.setattr(config, "TAGS_DB_PATH", str(db_dir / "tags.db"))
    monkeypatch.setattr(config, "FACES_DB_PATH", str(db_dir / "faces.db"))
    monkeypatch.setattr(config, "DESCRIPTIONS_DB_PATH", str(db_dir / "descriptions.db"))
    monkeypatch.setattr(config, "COLORS_DB_PATH", str(db_dir / "colors.db"))

    _reset_real_database_bindings()

    scanner = types.ModuleType("services.scanner")
    scanner.scan_source_directory = lambda: []
    monkeypatch.setitem(sys.modules, "services.scanner", scanner)

    from services.initializer import run_incremental_update

    result = run_incremental_update(generate_artifacts=False)

    assert result == {"new_count": 0, "deleted_count": 0, "changed_count": 0}
    with sqlite3.connect(config.DATABASE_PATH) as con:
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "files" in tables
    assert isolated_tag_directory_lifecycle == {
        "schedule": [],
        "ensure": [{"reason": "scan-complete", "scan_complete": True}],
    }


def test_incremental_update_can_register_without_generating_artifacts(
    monkeypatch, isolated_tag_directory_lifecycle,
):
    calls = {"thumb": 0, "metadata": 0, "sync": 0, "delta": 0}
    file_row = {
        "absolute_path": r"X:\Photos\a.jpg",
        "relative_path": "a.jpg",
        "filename": "a.jpg",
        "extension": ".jpg",
        "size": 123,
        "created_time": None,
        "modified_time": None,
        "file_type": "image",
    }
    metadata_row = dict(file_row, file_sha512="", width=0, height=0, resolution=0)

    scanner = types.ModuleType("services.scanner")
    scanner.scan_source_directory = lambda: [file_row]
    monkeypatch.setitem(sys.modules, "services.scanner", scanner)

    metadata = types.ModuleType("services.metadata")

    def fake_extract(file_list):
        calls["metadata"] += 1
        assert file_list == [file_row]
        return [metadata_row]

    metadata.extract_metadata_batch = fake_extract
    monkeypatch.setitem(sys.modules, "services.metadata", metadata)

    file_info = types.ModuleType("models.file_info")
    file_info.write_to_delta_lake = lambda rows, path, mode="append": calls.__setitem__("delta", calls["delta"] + 1) or True
    file_info.sync_metadata_to_db = lambda rows: calls.__setitem__("sync", calls["sync"] + 1)
    monkeypatch.setitem(sys.modules, "models.file_info", file_info)

    database = types.ModuleType("models.database")
    database.File = type("File", (), {"relative_path": "relative_path", "absolute_path": "absolute_path"})
    database.get_session = lambda: _FakeSession()
    database.init_db = lambda: None
    monkeypatch.setitem(sys.modules, "models.database", database)

    thumbnail = types.ModuleType("services.thumbnail")

    def fail_thumbnail(*args, **kwargs):
        calls["thumb"] += 1
        raise AssertionError("scan must not generate thumbnails in lightweight mode")

    thumbnail.generate_thumbnails_batch = fail_thumbnail
    monkeypatch.setitem(sys.modules, "services.thumbnail", thumbnail)

    from services.initializer import run_incremental_update

    result = run_incremental_update(generate_artifacts=False)

    assert result == {"new_count": 1, "deleted_count": 0, "changed_count": 0}
    assert calls == {"thumb": 0, "metadata": 1, "sync": 1, "delta": 1}
    assert isolated_tag_directory_lifecycle == {
        "schedule": [{"file_ids": (), "wait": False}],
        "ensure": [{"reason": "scan-complete", "scan_complete": True}],
    }


def test_incremental_update_refuses_empty_scan_before_deleting_existing_artifacts(
    monkeypatch, isolated_tag_directory_lifecycle,
):
    class ExistingQuery:
        def all(self):
            return [types.SimpleNamespace(relative_path="existing.jpg")]

    class ExistingSession:
        def query(self, *_args):
            return ExistingQuery()

        def close(self):
            pass

    scanner = types.ModuleType("services.scanner")
    scanner.scan_source_directory = lambda: []
    monkeypatch.setitem(sys.modules, "services.scanner", scanner)

    database = types.ModuleType("models.database")
    database.File = type("File", (), {"relative_path": "relative_path"})
    database.get_session = lambda: ExistingSession()
    database.init_db = lambda: None
    monkeypatch.setitem(sys.modules, "models.database", database)

    from services import initializer

    monkeypatch.setattr(
        initializer,
        "_cleanup_deleted_files",
        lambda *_args: pytest.fail("destructive cleanup must not run"),
    )
    with pytest.raises(RuntimeError, match="empty scan"):
        initializer.run_incremental_update(generate_artifacts=False)
    assert isolated_tag_directory_lifecycle == {"schedule": [], "ensure": []}
