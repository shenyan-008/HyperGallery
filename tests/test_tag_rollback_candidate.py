# PURPOSE: Prove split tag stores can produce a lossless, non-overwriting legacy rollback candidate.
# WHEN: Validate the explicit split-to-legacy rollback tool and its failure boundaries.
# MAINTAIN: Cover ID collisions, source semantics, generations, input hashes, and pending preservation.
# DO NOT: Activate a candidate, modify canonical inputs, or weaken semantic digest checks.
import hashlib
import json
import sqlite3

import pytest


SOURCES = ("wd", "ram", "scene", "user")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_legacy(path):
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_time DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE file_tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
                confidence INTEGER DEFAULT 0,
                source TEXT DEFAULT '',
                UNIQUE(file_id, tag_id, source)
            );
            CREATE INDEX ix_file_tags_file_id ON file_tags(file_id);
            CREATE INDEX ix_file_tags_tag_id ON file_tags(tag_id);
            CREATE INDEX idx_file_tags_source ON file_tags(source);
            INSERT INTO tags(id,name,created_time) VALUES
                (5,'shared','2026-01-01'),
                (9,'zero-legacy','2026-01-02'),
                (10,'old-only','2026-01-03');
            INSERT INTO file_tags(id,file_id,tag_id,confidence,source) VALUES
                (50,1,10,100,'wd'),
                (51,2,10,200,'ram'),
                (52,3,10,300,'scene'),
                (53,4,10,400,'user');
            """
        )
        connection.commit()
    finally:
        connection.close()


def _create_store(path, source, tags, associations, generation=7):
    from models.database import initialize_tag_store

    initialize_tag_store(source, str(path))
    connection = sqlite3.connect(path)
    try:
        connection.executemany(
            "INSERT INTO tags(id,name,created_time) VALUES (?,?,?)", tags
        )
        connection.executemany(
            "INSERT INTO file_tags(id,file_id,tag_id,confidence,source) "
            "VALUES (?,?,?,?,?)",
            associations,
        )
        connection.execute(
            "UPDATE tag_store_meta SET generation=? WHERE id=1", (generation,)
        )
        connection.commit()
    finally:
        connection.close()


def _build_inputs(tmp_path):
    legacy = tmp_path / "profile_tags.db"
    stores = tmp_path / "profile_tag_stores"
    stores.mkdir()
    _create_legacy(legacy)
    _create_store(
        stores / "profile_tags_wd.db", "wd",
        [(1, "wd-new", "2026-02-01"), (2, "shared", "2026-02-02")],
        [(1, 101, 1, 901, "wd"), (2, 102, 2, 902, "wd")],
    )
    _create_store(
        stores / "profile_tags_ram.db", "ram",
        [(1, "ram-new", "2026-03-01"), (2, "shared", "2026-03-02")],
        [(1, 201, 1, 801, "ram"), (2, 202, 2, 802, "ram")],
    )
    _create_store(
        stores / "profile_tags_scene.db", "scene",
        [(1, "scene-new", "2026-04-01"), (2, "shared", "2026-04-02")],
        [(1, 301, 1, 701, "scene"), (2, 302, 2, 702, "scene")],
    )
    _create_store(
        stores / "profile_tags_user.db", "user",
        [(1, "user-new", "2026-05-01"), (2, "shared", "2026-05-02")],
        [(1, 401, 1, 1000, "user"), (2, 402, 2, 950, "llm")],
    )
    return legacy, stores


def _input_hashes(legacy, stores):
    return {
        "legacy": _sha256(legacy),
        **{source: _sha256(stores / f"profile_tags_{source}.db") for source in SOURCES},
    }


def test_dry_run_writes_only_evidence_and_refuses_unsafe_outputs(tmp_path):
    from scripts.build_legacy_tag_rollback_candidate import (
        build_legacy_tag_rollback_candidate,
    )

    legacy, stores = _build_inputs(tmp_path)
    hashes = _input_hashes(legacy, stores)
    output = tmp_path / "candidate.db"
    evidence = tmp_path / "dry.json"
    result = build_legacy_tag_rollback_candidate(
        legacy, stores, "profile", output, evidence, apply=False
    )
    assert result["status"] == "planned"
    assert result["generations_before"] == {source: 7 for source in SOURCES}
    assert not output.exists()
    assert not list(tmp_path.glob(".candidate.db.pending-*"))
    assert json.loads(evidence.read_text(encoding="utf-8"))["status"] == "planned"
    assert _input_hashes(legacy, stores) == hashes

    with pytest.raises(ValueError, match="canonical legacy"):
        build_legacy_tag_rollback_candidate(
            legacy, stores, "profile", legacy, tmp_path / "canonical.json", apply=True
        )
    existing = tmp_path / "existing.db"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="output"):
        build_legacy_tag_rollback_candidate(
            legacy, stores, "profile", existing,
            tmp_path / "existing.json", apply=True,
        )
    assert existing.read_bytes() == b"keep"
    assert _input_hashes(legacy, stores) == hashes


def test_apply_preserves_catalog_and_all_post_split_semantics(tmp_path):
    from scripts.build_legacy_tag_rollback_candidate import (
        build_legacy_tag_rollback_candidate,
    )

    legacy, stores = _build_inputs(tmp_path)
    hashes = _input_hashes(legacy, stores)
    output = tmp_path / "candidate.db"
    evidence = tmp_path / "apply.json"
    result = build_legacy_tag_rollback_candidate(
        legacy, stores, "profile", output, evidence, apply=True
    )
    assert result["status"] == "published"
    assert result["generations_after"] == {source: 7 for source in SOURCES}
    assert {source: result["sources"][source]["association_count"] for source in SOURCES} == {
        source: 2 for source in SOURCES
    }
    assert all(len(result["sources"][source]["semantic_sha256"]) == 64 for source in SOURCES)
    assert result["candidate"]["quick_check"] == "ok"
    assert result["candidate"]["orphan_count"] == 0
    assert result["candidate"]["legacy_zero_association_tags_retained"] == 2
    assert output.is_file()
    assert _input_hashes(legacy, stores) == hashes

    connection = sqlite3.connect(output)
    try:
        rows = set(connection.execute(
            "SELECT f.source,f.file_id,t.name,f.confidence FROM file_tags f "
            "JOIN tags t ON t.id=f.tag_id"
        ).fetchall())
        assert rows == {
            ("wd", 101, "wd-new", 901), ("wd", 102, "shared", 902),
            ("ram", 201, "ram-new", 801), ("ram", 202, "shared", 802),
            ("scene", 301, "scene-new", 701), ("scene", 302, "shared", 702),
            ("user", 401, "user-new", 1000), ("llm", 402, "shared", 950),
        }
        assert connection.execute(
            "SELECT COUNT(*) FROM tags WHERE name='shared'"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT COUNT(*) FROM tags WHERE name IN ('zero-legacy','old-only')"
        ).fetchone() == (2,)
        assert connection.execute(
            "SELECT COUNT(*) FROM file_tags f JOIN tags t ON t.id=f.tag_id "
            "WHERE t.name IN ('zero-legacy','old-only')"
        ).fetchone() == (0,)
        assert connection.execute(
            "SELECT COUNT(DISTINCT file_id) FROM file_tags f JOIN tags t ON t.id=f.tag_id "
            "WHERE t.name='shared'"
        ).fetchone() == (4,)
        association_ids = [row[0] for row in connection.execute(
            "SELECT id FROM file_tags ORDER BY id"
        )]
        assert len(association_ids) == len(set(association_ids)) == 8
    finally:
        connection.close()


def test_generation_drift_and_injected_failure_preserve_pending_and_inputs(
    tmp_path, monkeypatch
):
    import scripts.build_legacy_tag_rollback_candidate as rollback

    legacy, stores = _build_inputs(tmp_path)
    hashes = _input_hashes(legacy, stores)
    generations = iter([
        {source: 7 for source in SOURCES},
        {"wd": 8, "ram": 7, "scene": 7, "user": 7},
    ])
    monkeypatch.setattr(rollback, "_read_all_generations", lambda _paths: next(generations))
    output = tmp_path / "candidate.db"
    evidence = tmp_path / "drift.json"
    with pytest.raises(RuntimeError, match="generation changed"):
        rollback.build_legacy_tag_rollback_candidate(
            legacy, stores, "profile", output, evidence, apply=True
        )
    assert not output.exists()
    assert len(list(tmp_path.glob(".candidate.db.pending-*"))) == 1
    assert json.loads(evidence.read_text(encoding="utf-8"))["status"] == "failed"
    assert _input_hashes(legacy, stores) == hashes

    second_root = tmp_path / "injected"
    second_root.mkdir()
    legacy2, stores2 = _build_inputs(second_root)
    hashes2 = _input_hashes(legacy2, stores2)
    monkeypatch.setattr(
        rollback, "_read_all_generations",
        lambda _paths: {source: 7 for source in SOURCES},
    )
    monkeypatch.setattr(
        rollback, "_validate_candidate",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected validation")),
    )
    output2 = second_root / "candidate.db"
    evidence2 = second_root / "failure.json"
    with pytest.raises(RuntimeError, match="injected validation"):
        rollback.build_legacy_tag_rollback_candidate(
            legacy2, stores2, "profile", output2, evidence2, apply=True
        )
    assert not output2.exists()
    assert len(list(second_root.glob(".candidate.db.pending-*"))) == 1
    assert json.loads(evidence2.read_text(encoding="utf-8"))["status"] == "failed"
    assert _input_hashes(legacy2, stores2) == hashes2


def test_cli_defaults_to_dry_run(tmp_path, capsys):
    from scripts.build_legacy_tag_rollback_candidate import main

    legacy, stores = _build_inputs(tmp_path)
    output = tmp_path / "candidate.db"
    evidence = tmp_path / "cli.json"
    assert main([
        "--legacy-database", str(legacy),
        "--split-directory", str(stores),
        "--profile", "profile",
        "--output-database", str(output),
        "--evidence-json", str(evidence),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert not output.exists()
