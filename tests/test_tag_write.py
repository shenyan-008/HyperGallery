# PURPOSE: Lock source-local WD and RAM tag persistence semantics. WHEN: Change tag writers, storage floors, generations, or signature ordering. MAINTAIN: Use temporary source-specific stores for authoritative replacements. DO NOT: Open protected profiles or load real models/media.
"""_upsert_file_tag: writes confidence(×1000)+source, source-aware skip."""
import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _bind_expected_source(monkeypatch, database, factory, expected_source):
    def routed(source):
        assert source == expected_source
        return factory()

    def legacy_parameterless(*_args, **_kwargs):
        pytest.fail("tag writer used the legacy parameterless tag session")

    monkeypatch.setattr(database, "get_tag_session", routed, raising=False)
    monkeypatch.setattr(database, "get_tags_session", legacy_parameterless)


def _tags_session(tmp_path):
    from models.database import TagsBase
    eng = create_engine(f"sqlite:///{tmp_path / 'tags.db'}")
    TagsBase.metadata.create_all(eng)
    return sessionmaker(bind=eng)()


def _source_tag_engine(tmp_path, filename, source):
    from models.database import initialize_tag_store

    database = tmp_path / filename
    initialize_tag_store(source, str(database))
    return create_engine(f"sqlite:///{database}")


def test_upsert_writes_source_and_confidence(tmp_path):
    from services.ondemand_pipeline import _upsert_file_tag
    s = _tags_session(tmp_path)
    _upsert_file_tag(s, file_id=1, tag_id=10, score=0.873, source='wd')
    s.commit()
    row = s.execute(text("SELECT file_id, tag_id, confidence, source FROM file_tags")).fetchone()
    assert row == (1, 10, 873, 'wd')
    s.close()


def test_upsert_skips_same_source_duplicate(tmp_path):
    from services.ondemand_pipeline import _upsert_file_tag
    s = _tags_session(tmp_path)
    _upsert_file_tag(s, 1, 10, 0.9, 'wd'); s.commit()
    _upsert_file_tag(s, 1, 10, 0.5, 'wd'); s.commit()
    n = s.execute(text("SELECT COUNT(*) FROM file_tags")).scalar()
    assert n == 1
    s.close()


def test_upsert_allows_different_source(tmp_path):
    from services.ondemand_pipeline import _upsert_file_tag
    s = _tags_session(tmp_path)
    _upsert_file_tag(s, 1, 10, 0.9, 'wd'); s.commit()
    _upsert_file_tag(s, 1, 10, 1.0, 'user'); s.commit()
    n = s.execute(text("SELECT COUNT(*) FROM file_tags")).scalar()
    assert n == 2
    s.close()


def test_remote_batch_replaces_source_and_checkpoints_after_commit(tmp_path, monkeypatch):
    from models import database
    from models.database import FileTag, Tag
    from services import signature_store, signatures
    from services.ondemand_pipeline import _persist_remote_tag_batch

    eng = _source_tag_engine(tmp_path, "batch-tags.db", "wd")
    factory = sessionmaker(bind=eng)
    user_eng = _source_tag_engine(tmp_path, "batch-user-tags.db", "user")
    user_factory = sessionmaker(bind=user_eng)
    _bind_expected_source(monkeypatch, database, factory, "wd")
    monkeypatch.setattr(signatures, "tags_wd_signature", lambda: "wd-current")

    session = factory()
    old_tag = Tag(name="old")
    session.add(old_tag)
    session.flush()
    session.add(FileTag(file_id=1, tag_id=old_tag.id, confidence=100, source="wd"))
    session.commit()
    session.close()

    user_session = user_factory()
    user_tag = Tag(name="old")
    user_session.add(user_tag)
    user_session.flush()
    user_session.add(FileTag(
        file_id=1, tag_id=user_tag.id, confidence=900, source="user"
    ))
    user_session.commit()
    user_session.close()

    checkpoints = []

    def checkpoint(rows):
        check = factory()
        try:
            assert check.execute(text(
                "SELECT COUNT(*) FROM file_tags WHERE source='wd'"
            )).scalar() == 1
        finally:
            check.close()
        checkpoints.append(list(rows))

    monkeypatch.setattr(signature_store, "record_signatures_batch", checkpoint)
    result = _persist_remote_tag_batch("tags_wd", [
        (1, [("new", 0.9), ("new", 0.5), ("below-floor", 0.1)]),
        (2, []),
    ])

    session = factory()
    rows = session.execute(text(
        "SELECT ft.file_id,t.name,ft.confidence,ft.source "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id ORDER BY ft.source,t.name"
    )).fetchall()
    session.close()
    user_session = user_factory()
    user_rows = user_session.execute(text(
        "SELECT ft.file_id,t.name,ft.confidence,ft.source "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id"
    )).fetchall()
    user_session.close()

    assert result == [1, 2]
    assert rows == [(1, "new", 900, "wd")]
    assert user_rows == [(1, "old", 900, "user")]
    assert checkpoints == [[
        (1, "tags_wd", "wd-current"),
        (2, "tags_wd", "wd-current"),
    ]]


@pytest.mark.parametrize(
    ("dimension", "source", "signature_name"),
    [
        ("tags_wd", "wd", "tags_wd_signature"),
        ("tags_ram", "ram", "tags_ram_signature"),
    ],
)
def test_remote_tag_persistence_applies_exact_storage_floor_before_rounding(
    tmp_path, monkeypatch, dimension, source, signature_name
):
    from models import database
    from services import signature_store, signatures
    from services.ondemand_pipeline import _persist_remote_tag_batch

    eng = _source_tag_engine(tmp_path, f"{source}-boundary-tags.db", source)
    factory = sessionmaker(bind=eng)
    _bind_expected_source(monkeypatch, database, factory, source)
    monkeypatch.setattr(signatures, signature_name, lambda: f"{source}-current")
    monkeypatch.setattr(signature_store, "record_signatures_batch", lambda _rows: None)

    _persist_remote_tag_batch(dimension, [(1, [
        ("below-storage", 0.499999),
        ("at-storage", 0.500000),
        ("below-web", 0.749999),
        ("at-web", 0.750000),
    ])])

    session = factory()
    rows = session.execute(text(
        "SELECT t.name, ft.confidence FROM file_tags ft "
        "JOIN tags t ON t.id=ft.tag_id ORDER BY t.name"
    )).fetchall()
    session.close()

    assert rows == [
        ("at-storage", 500),
        ("at-web", 750),
        ("below-web", 750),
    ]
    session = factory()
    change = session.execute(text(
        "SELECT generation,kind,payload_json FROM tag_store_changes"
    )).one()
    session.close()
    assert change[:2] == (1, "replace_files")
    assert json.loads(change[2]) == {
        "file_ids": [1],
        "source": source,
        "tag_ids": [],
    }


@pytest.mark.parametrize(
    ("source", "runner_name", "signature_name"),
    [
        ("wd", "_run_wd_tagger", "tags_wd_signature"),
        ("ram", "_run_ram_tagger", "tags_ram_signature"),
    ],
)
def test_single_file_remote_pairs_filter_and_record_one_replacement(
    tmp_path, monkeypatch, source, runner_name, signature_name
):
    from models import database
    from services import ondemand_pipeline, signature_store, signatures

    eng = _source_tag_engine(tmp_path, f"{source}-single.db", source)
    factory = sessionmaker(bind=eng)
    _bind_expected_source(monkeypatch, database, factory, source)
    monkeypatch.setattr(signatures, signature_name, lambda: f"{source}-current")
    checkpoints = []
    monkeypatch.setattr(
        signature_store,
        "record_signature",
        lambda *args: checkpoints.append(args),
    )

    getattr(ondemand_pipeline, runner_name)(
        1,
        str(tmp_path / "unused.jpg"),
        overwrite=True,
        remote_pairs=[
            ("below-storage", 0.499999),
            ("at-storage", 0.500000),
            ("below-web", 0.749999),
            ("at-web", 0.750000),
        ],
    )

    session = factory()
    try:
        rows = session.execute(text(
            "SELECT t.name,ft.confidence FROM file_tags ft "
            "JOIN tags t ON t.id=ft.tag_id ORDER BY t.name"
        )).all()
        change = session.execute(text(
            "SELECT generation,kind,payload_json FROM tag_store_changes"
        )).one()
    finally:
        session.close()
        eng.dispose()
    assert rows == [
        ("at-storage", 500),
        ("at-web", 750),
        ("below-web", 750),
    ]
    assert change[:2] == (1, "replace_files")
    assert json.loads(change[2]) == {
        "file_ids": [1],
        "source": source,
        "tag_ids": [],
    }
    assert checkpoints == [(1, f"tags_{source}", f"{source}-current")]


def test_local_ram_fallback_matches_worker_storage_boundaries(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from models import database
    from services import ondemand_pipeline, signature_store

    eng = _source_tag_engine(tmp_path, "ram-local-boundary-tags.db", "ram")
    factory = sessionmaker(bind=eng)
    _bind_expected_source(monkeypatch, database, factory, "ram")
    monkeypatch.setattr(signature_store, "record_signature", lambda *_args: None)
    monkeypatch.setattr(
        ondemand_pipeline,
        "_load_tagging_image",
        lambda *_args, **_kwargs: object(),
    )

    pairs = [
        ("below-storage", 0.499999),
        ("at-storage", 0.500000),
        ("below-web", 0.749999),
        ("at-web", 0.750000),
    ]
    observed_floors = []

    def tag_with_scores(_image, floor):
        observed_floors.append(floor)
        return [(name, score) for name, score in pairs if score >= floor]

    monkeypatch.setitem(
        sys.modules,
        "services.ram_tagger",
        SimpleNamespace(
            get_ram_tagger=lambda: SimpleNamespace(tag_with_scores=tag_with_scores),
        ),
    )

    ondemand_pipeline._run_ram_tagger(
        1,
        str(tmp_path / "unused.jpg"),
        overwrite=True,
    )

    session = factory()
    rows = session.execute(text(
        "SELECT t.name, ft.confidence FROM file_tags ft "
        "JOIN tags t ON t.id=ft.tag_id ORDER BY t.name"
    )).fetchall()
    session.close()

    assert observed_floors == [0.50]
    assert rows == [
        ("at-storage", 500),
        ("at-web", 750),
        ("below-web", 750),
    ]
    session = factory()
    change = session.execute(text(
        "SELECT generation,kind,payload_json FROM tag_store_changes"
    )).one()
    session.close()
    assert change[:2] == (1, "replace_files")
    assert json.loads(change[2]) == {
        "file_ids": [1],
        "source": "ram",
        "tag_ids": [],
    }


def test_remote_batch_rewrites_only_changed_files_and_reports_timings(tmp_path, monkeypatch):
    from models import database
    from models.database import FileTag, Tag
    from services import signature_store, signatures
    from services.ondemand_pipeline import _persist_remote_tag_batch

    eng = _source_tag_engine(tmp_path, "fast-path-tags.db", "wd")
    user_eng = _source_tag_engine(tmp_path, "fast-path-user-tags.db", "user")
    user_factory = sessionmaker(bind=user_eng)
    statements = []
    event.listen(
        eng,
        "before_cursor_execute",
        lambda _conn, _cursor, statement, _parameters, _context, _executemany:
            statements.append(statement),
    )
    factory = sessionmaker(bind=eng)
    _bind_expected_source(monkeypatch, database, factory, "wd")
    monkeypatch.setattr(signatures, "tags_wd_signature", lambda: "wd-current")

    session = factory()
    same_tag = Tag(name="same")
    old_tag = Tag(name="old")
    session.add_all([same_tag, old_tag])
    session.flush()
    unchanged = FileTag(
        file_id=1, tag_id=same_tag.id, confidence=900, source="wd"
    )
    session.add_all([
        unchanged,
        FileTag(file_id=2, tag_id=old_tag.id, confidence=500, source="wd"),
    ])
    session.commit()
    unchanged_row_id = unchanged.id
    session.close()
    user_session = user_factory()
    user_tag = Tag(name="old")
    user_session.add(user_tag)
    user_session.flush()
    user_session.add(FileTag(
        file_id=2, tag_id=user_tag.id, confidence=700, source="user"
    ))
    user_session.commit()
    user_session.close()

    checkpoints = []
    timings = []
    monkeypatch.setattr(
        signature_store, "record_signatures_batch",
        lambda rows: checkpoints.append(list(rows)),
    )

    result = _persist_remote_tag_batch(
        "tags_wd",
        [(1, [("same", 0.9)]), (2, [("new", 0.8)])],
        timing_sink=timings.append,
    )

    session = factory()
    rows = session.execute(text(
        "SELECT ft.id,ft.file_id,t.name,ft.confidence,ft.source "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id "
        "ORDER BY ft.source,ft.file_id"
    )).fetchall()
    session.close()
    user_session = user_factory()
    user_rows = user_session.execute(text(
        "SELECT ft.file_id,t.name,ft.confidence,ft.source "
        "FROM file_tags ft JOIN tags t ON t.id=ft.tag_id"
    )).fetchall()
    user_session.close()

    assert result == [1, 2]
    assert rows[0] == (unchanged_row_id, 1, "same", 900, "wd")
    assert rows[1][1:] == (2, "new", 800, "wd")
    assert user_rows == [(2, "old", 700, "user")]
    assert any(
        "FROM file_tags INDEXED BY ix_file_tags_file_id" in statement
        for statement in statements
    )
    delete_statements = [
        statement for statement in statements
        if statement.lstrip().upper().startswith("DELETE FROM FILE_TAGS")
    ]
    assert delete_statements
    assert all("file_tags.id IN" in statement for statement in delete_statements)
    assert checkpoints == [[
        (1, "tags_wd", "wd-current"),
        (2, "tags_wd", "wd-current"),
    ]]
    assert len(timings) == 1
    assert timings[0]["unchanged_files"] == 1
    assert timings[0]["rewritten_files"] == 1
    assert timings[0]["mapping_rows"] == 2
    for name in (
        "normalize_ms", "tag_lookup_ms", "existing_lookup_ms",
        "delete_ms", "insert_ms", "rewrite_ms", "commit_ms", "signature_ms",
    ):
        assert timings[0][name] >= 0.0
    session = factory()
    change = session.execute(text(
        "SELECT generation,kind,payload_json FROM tag_store_changes"
    )).one()
    session.close()
    assert change[:2] == (1, "replace_files")
    assert json.loads(change[2])["file_ids"] == [2]


def test_remote_batch_signature_failure_is_safe_to_resume(tmp_path, monkeypatch):
    from models import database
    from models.database import FileTag
    from services import signature_store, signatures
    from services.ondemand_pipeline import _persist_remote_tag_batch

    eng = _source_tag_engine(tmp_path, "resume-tags.db", "ram")
    factory = sessionmaker(bind=eng)
    _bind_expected_source(monkeypatch, database, factory, "ram")
    monkeypatch.setattr(signatures, "tags_ram_signature", lambda: "ram-current")
    monkeypatch.setattr(
        signature_store, "record_signatures_batch",
        lambda _rows: (_ for _ in ()).throw(RuntimeError("checkpoint failed")),
    )

    items = [(7, [("tag", 0.8), ("tag", 0.7)])]
    with pytest.raises(RuntimeError, match="checkpoint failed"):
        _persist_remote_tag_batch("tags_ram", items)

    checkpoints = []
    monkeypatch.setattr(
        signature_store, "record_signatures_batch",
        lambda rows: checkpoints.append(list(rows)),
    )
    _persist_remote_tag_batch("tags_ram", items)

    session = factory()
    assert session.query(FileTag).filter_by(file_id=7, source="ram").count() == 1
    assert session.execute(text(
        "SELECT generation FROM tag_store_meta WHERE id=1"
    )).scalar_one() == 1
    assert session.execute(text(
        "SELECT COUNT(*) FROM tag_store_changes"
    )).scalar_one() == 1
    session.close()
    assert checkpoints == [[(7, "tags_ram", "ram-current")]]
