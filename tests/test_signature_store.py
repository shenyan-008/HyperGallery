# PURPOSE: tests for services/signature_store.py — per-(file_id,dimension) generation-signature store (1b)
# WHEN: run when changing the signature store schema/API
# MAINTAIN: keep in sync with services/signature_store.py
# DO NOT: rely on a real profile DB — the autouse fixture isolates ARTIFACT_SIG_DB_PATH to a tmp file
import pytest

import config


@pytest.fixture(autouse=True)
def _isolated_sig_db(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "sig.db"))
    # Split-store routing must be isolated too, or dimension-routed writes
    # would land in the real profile database directory.
    monkeypatch.setattr(
        config,
        "SIG_DB_PATHS",
        {
            "thumbnail": str(tmp_path / "thumb_sig.db"),
            "tags_wd": str(tmp_path / "tag_sig.db"),
            "tags_ram": str(tmp_path / "tag_sig.db"),
            "scene": str(tmp_path / "tag_sig.db"),
            "face": str(tmp_path / "face_sig.db"),
            "search": str(tmp_path / "search_sig.db"),
            "color": str(tmp_path / "color_sig.db"),
        },
    )


def test_record_and_get_roundtrip():
    from services import signature_store as st
    st.record_signature(1, "thumbnail", "sigA")
    assert st.get_signature(1, "thumbnail") == "sigA"
    assert st.get_signature(1, "tags_wd") is None
    assert st.get_signature(999, "thumbnail") is None


def test_upsert_overwrites():
    from services import signature_store as st
    st.record_signature(1, "thumbnail", "sigA")
    st.record_signature(1, "thumbnail", "sigB")
    assert st.get_signature(1, "thumbnail") == "sigB"


def test_count_by_signature_splits_current_and_stale():
    from services import signature_store as st
    for fid in (1, 2, 3):
        st.record_signature(fid, "tags_wd", "CUR")
    st.record_signature(4, "tags_wd", "OLD")
    st.record_signature(5, "tags_wd", "OLD")
    st.record_signature(9, "thumbnail", "CUR")  # other dimension must not bleed in
    current, stale = st.count_by_signature("tags_wd", "CUR")
    assert current == 3
    assert stale == 2


def test_batch_record():
    from services import signature_store as st
    st.record_signatures_batch([(1, "thumbnail", "s"), (2, "thumbnail", "s"), (3, "thumbnail", "s")])
    assert st.get_signature(2, "thumbnail") == "s"
    current, stale = st.count_by_signature("thumbnail", "s")
    assert current == 3 and stale == 0


def test_schema_initialization_runs_once_per_database_path(monkeypatch):
    from services import signature_store as st

    calls = []
    original = st._ensure_failure_schema

    def track_schema(connection):
        calls.append(1)
        return original(connection)

    monkeypatch.setattr(st, "_ensure_failure_schema", track_schema)

    st.record_signatures_batch([(1, "tags_wd", "current")])
    st.record_signatures_batch([(2, "tags_wd", "current")])

    assert calls == [1]


def test_terminal_failure_is_current_signature_scoped_and_success_clears_it():
    from services import signature_store as st
    from services.thumbnail_diagnostics import classify_failure

    first = classify_failure('image_header_unrecognized', '.jpg', 'image', b'not-an-image')
    first.update(file_id=1, dimension='thumbnail', signature='old')
    second = classify_failure('image_header_unrecognized', '.jpg', 'image', b'not-an-image')
    second.update(file_id=2, dimension='thumbnail', signature='current')

    st.record_failures_batch([first, second])

    assert st.current_failure_file_ids('thumbnail', 'current') == {2}
    assert st.current_failure_file_ids('thumbnail', 'old') == {1}

    st.record_signature(2, 'thumbnail', 'current')
    assert st.current_failure_file_ids('thumbnail', 'current') == set()


def test_legacy_failure_table_is_migrated_and_requires_reclassification(tmp_path, monkeypatch):
    import sqlite3
    import config
    from services import signature_store as st

    database = tmp_path / 'legacy_sig.db'
    monkeypatch.setattr(config, 'ARTIFACT_SIG_DB_PATH', str(database))
    # Route the 'thumbnail' dimension to this file: split-store routing means
    # failure rows for 'thumbnail' now live in its own db, not the legacy path.
    monkeypatch.setattr(
        config,
        'SIG_DB_PATHS',
        {**config.SIG_DB_PATHS, 'thumbnail': str(database)},
    )
    with sqlite3.connect(database) as connection:
        connection.execute(
            'CREATE TABLE artifact_failure ('
            'file_id INTEGER NOT NULL, dimension TEXT NOT NULL, signature TEXT NOT NULL, '
            'error_code TEXT NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY(file_id, dimension))'
        )
        connection.execute(
            "INSERT INTO artifact_failure VALUES (1, 'thumbnail', 'current', 'thumbnail_decode_failed', 1.0)"
        )

    connection = st._connect(dimension='thumbnail')
    try:
        columns = {row[1] for row in connection.execute('PRAGMA table_info(artifact_failure)')}
        row = connection.execute(
            'SELECT retry_disposition, diagnostic_version FROM artifact_failure WHERE file_id=1'
        ).fetchone()
    finally:
        connection.close()

    assert {'failure_stage', 'reason_key', 'attempt_count', 'diagnostic_version'} <= columns
    assert row == ('needs_reclassification', 0)
    assert st.failure_file_ids_requiring_diagnosis('thumbnail', 'current') == {1}


def test_retryable_failure_moves_to_manual_review_after_second_identical_attempt():
    from services import signature_store as st
    from services.image_failure_diagnostics import classify_runtime_failure

    row = classify_runtime_failure("face_processing_failed", ".jpg")
    row.update(
        file_id=7, dimension="face", signature="face-current",
        source_size=123, source_mtime_ns=456,
    )
    st.record_failures_batch([row])
    assert st.current_nonretryable_failure_file_ids("face", "face-current") == set()
    st.record_failures_batch([row])
    assert st.current_nonretryable_failure_file_ids("face", "face-current") == {7}
    summary = st.current_failure_summary("face", "face-current")
    assert summary[0]["retry_disposition"] == "manual_review_required"


def test_changed_source_fingerprint_resets_retry_limit():
    from services import signature_store as st
    from services.image_failure_diagnostics import classify_runtime_failure

    row = classify_runtime_failure("face_processing_failed", ".jpg")
    row.update(file_id=8, dimension="face", signature="face-current", source_size=1, source_mtime_ns=1)
    st.record_failures_batch([row, row])
    changed = dict(row, source_size=2, source_mtime_ns=2)
    st.record_failures_batch([changed])
    assert st.current_nonretryable_failure_file_ids("face", "face-current") == set()


def test_new_runtime_policy_reopens_old_manual_without_reopening_terminal():
    from services import signature_store as st
    from services.image_failure_diagnostics import classify_runtime_failure

    runtime = classify_runtime_failure("face_processing_failed", ".jpg")
    runtime.update(
        file_id=9, dimension="face", signature="face-current",
        source_size=1, source_mtime_ns=1, policy_signature="old-runtime-policy",
    )
    terminal = dict(
        runtime, file_id=10, retry_disposition="skip_until_source_or_config_changes"
    )
    st.record_failures_batch([runtime, runtime, terminal])
    excluded = st.current_nonretryable_failure_file_ids(
        "face", "face-current", manual_policy_signature="new-runtime-policy"
    )
    assert excluded == {10}


def _isolated_split_dbs(tmp_path, monkeypatch):
    """Isolate both the legacy path and per-dimension split paths to tmp files."""
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "legacy_sig.db"))
    monkeypatch.setattr(
        config,
        "SIG_DB_PATHS",
        {
            "thumbnail": str(tmp_path / "thumb_sig.db"),
            "tags_wd": str(tmp_path / "tag_sig.db"),
            "tags_ram": str(tmp_path / "tag_sig.db"),
            "scene": str(tmp_path / "tag_sig.db"),
            "face": str(tmp_path / "face_sig.db"),
            "search": str(tmp_path / "search_sig.db"),
            "color": str(tmp_path / "color_sig.db"),
        },
    )
    return tmp_path


def test_dimension_routes_to_split_db(tmp_path, monkeypatch):
    from services import signature_store as st
    _isolated_split_dbs(tmp_path, monkeypatch)
    st.record_signature(1, "thumbnail", "sig-thumb")
    st.record_signature(2, "tags_wd", "sig-wd")
    st.record_signature(3, "face", "sig-face")
    # each dimension lands in its own split file
    import sqlite3
    for dim, path in [
        ("thumbnail", "thumb_sig.db"),
        ("tags_wd", "tag_sig.db"),
        ("face", "face_sig.db"),
    ]:
        con = sqlite3.connect(str(tmp_path / path))
        rows = con.execute(
            "SELECT file_id FROM artifact_sig WHERE dimension=?", (dim,)
        ).fetchall()
        con.close()
        assert [r[0] for r in rows] != [], f"{dim} missing from split db"
    # legacy db must NOT receive split-routed rows (table may not even exist)
    con = sqlite3.connect(str(tmp_path / "legacy_sig.db"))
    try:
        n = con.execute("SELECT COUNT(*) FROM artifact_sig").fetchone()[0]
    except sqlite3.OperationalError:
        n = 0  # table never created == no legacy writes
    con.close()
    assert n == 0, "legacy db must stay empty for routed dimensions"


def test_batch_mixed_dimensions_split(tmp_path, monkeypatch):
    from services import signature_store as st
    _isolated_split_dbs(tmp_path, monkeypatch)
    st.record_signatures_batch(
        [(1, "thumbnail", "t"), (2, "tags_wd", "w"), (3, "face", "f"), (4, "search", "s")]
    )
    import sqlite3
    expect = {
        "thumb_sig.db": {("thumbnail", 1)},
        "tag_sig.db": {("tags_wd", 2)},
        "face_sig.db": {("face", 3)},
        "search_sig.db": {("search", 4)},
    }
    for path, want in expect.items():
        con = sqlite3.connect(str(tmp_path / path))
        got = {
            (r[1], r[0])
            for r in con.execute("SELECT file_id, dimension FROM artifact_sig")
        }
        con.close()
        assert got == want, f"{path}: got {got}, want {want}"


def test_clear_without_dimensions_covers_all_split_dbs(tmp_path, monkeypatch):
    from services import signature_store as st
    _isolated_split_dbs(tmp_path, monkeypatch)
    st.record_signatures_batch(
        [(1, "thumbnail", "t"), (2, "tags_wd", "w"), (3, "face", "f")]
    )
    deleted = st.clear_signatures_for_file_ids([1, 2, 3])
    assert deleted == 3
    import sqlite3
    for path in ("thumb_sig.db", "tag_sig.db", "face_sig.db"):
        con = sqlite3.connect(str(tmp_path / path))
        n = con.execute("SELECT COUNT(*) FROM artifact_sig").fetchone()[0]
        con.close()
        assert n == 0, f"{path} not cleared"
