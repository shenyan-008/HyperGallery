# PURPOSE: Verify parallel sidecar I/O and ordered description/FTS persistence.
# MAINTAIN: Use temporary text files and explicitly injected in-memory SQLite stores.
# DO NOT: Start a server or open profile databases.
import asyncio
import hashlib
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def loader(tmp_path, monkeypatch):
    from models import database
    from services import description

    def forbid_profile_engine(*args, **kwargs):
        pytest.fail("attempted to open a profile database")

    monkeypatch.setattr(database, "_create_sync_engine", forbid_profile_engine)
    monkeypatch.setattr(database, "_create_async_engine_wrapper", forbid_profile_engine)
    monkeypatch.setattr(database, "get_engine", forbid_profile_engine)
    monkeypatch.setattr(database, "get_desc_engine", forbid_profile_engine)
    monkeypatch.setattr(description, "DESCRIPTION_DIR", str(tmp_path))
    return description


@pytest.fixture
def descriptions(loader, monkeypatch):
    from models import database

    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    database.FileDescription.__table__.create(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "get_desc_session", factory)
    try:
        yield engine, factory, database.FileDescription
    finally:
        engine.dispose()


def _sidecar(root, name, payload, stamp="2026_11_01_12_00_00"):
    path = root / f"{name}_{stamp}.txt"
    path.write_bytes(payload)
    return str(path)


def _record(file_id, filename, folder=""):
    return SimpleNamespace(id=file_id, filename=filename, relative_path=os.path.join(folder, filename))


def test_hash_read_ahead_is_bounded(loader):
    class RecordingPool:
        def __init__(self):
            self.submitted = 0

        def submit(self, fn, arg):
            self.submitted += 1
            return fn(arg)

    pool = RecordingPool()
    window = loader._DESCRIPTION_IO_WINDOW
    items = ((i, i) for i in range(window * 5))
    jobs = loader._ordered_io_futures(pool, lambda value: value, items)
    for i, job in enumerate(jobs):
        assert job == (i, i)
        assert pool.submitted - i <= window
    assert pool.submitted == window * 5


def test_index_keeps_latest_mtime_first_tie_and_mirrored_paths(loader, tmp_path, monkeypatch):
    newest = _sidecar(tmp_path, "same.jpg", b"newest")
    older = _sidecar(tmp_path, "same.jpg", b"older", "2026_11_02_12_00_00")
    tied = _sidecar(tmp_path, "same.jpg", b"same mtime", "2026_11_03_12_00_00")
    nested = tmp_path / "trip"
    nested.mkdir()
    singleton = _sidecar(nested, "same.jpg", b"separate description")
    (tmp_path / "same.jpg_unindexed.txt").write_bytes(b"not an indexed filename")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    for path in (newest, tied):
        os.utime(path, (1_700_000_100, 1_700_000_100))

    # Deliberate encounter order: newest mtime is not the newest filename timestamp
    # and the first encounter wins when mtimes are equal.
    walked = [
        (str(tmp_path), ["trip"], [Path(p).name for p in (older, newest, tied)] + ["same.jpg_unindexed.txt"]),
        (str(nested), [], [Path(singleton).name]),
    ]
    monkeypatch.setattr(loader.os, "walk", lambda _: iter(walked))
    getmtime = os.path.getmtime
    mtime_threads = set()
    together = threading.Barrier(2)

    def concurrent_mtime(path):
        assert path != singleton
        mtime_threads.add(threading.get_ident())
        if path in (older, newest):
            together.wait(timeout=5)
        return getmtime(path)

    monkeypatch.setattr(loader.os.path, "getmtime", concurrent_mtime)
    assert list(loader._build_description_index().items()) == [
        ("same.jpg", newest), ("trip/same.jpg", singleton),
    ]
    assert len(mtime_threads) >= 2
    assert threading.get_ident() not in mtime_threads


def test_hashes_and_text_reads_overlap_but_db_stays_ordered(loader, descriptions, tmp_path, monkeypatch):
    engine, factory, model = descriptions
    first_bytes = "  第一行\r\n第二行  \r\n".encode("utf-8")
    first = _sidecar(tmp_path, "first.jpg", first_bytes)
    second = _sidecar(tmp_path, "second.jpg", b"  another  ")
    unchanged = _sidecar(tmp_path, "unchanged.jpg", b"same hash")
    invalid = _sidecar(tmp_path, "invalid.jpg", b"\xff")
    blank = _sidecar(tmp_path, "blank.jpg", b" \t\r\n")
    missing = str(tmp_path / "missing.txt")

    with factory.begin() as session:
        session.add(model(file_id=42, content="old", sha512="old", model="existing-model", tokens=31))
        session.add(model(file_id=17, content="keep", sha512=hashlib.sha512(b"same hash").hexdigest(),
                          source_file="old-location"))
        session.add(model(file_id=8, content="keep on decode error", sha512="before"))

    coordinator = threading.get_ident()
    writes = []

    @event.listens_for(engine, "before_cursor_execute")
    def check_db_thread(conn, cursor, statement, parameters, context, executemany):
        assert threading.get_ident() == coordinator
        if statement.startswith(("INSERT", "UPDATE", "DELETE")):
            writes.append(statement.split()[0])

    real_hash = loader.metadata.compute_sha512
    real_read = loader.read_description_content
    hashes = threading.Event()
    reads = threading.Event()
    bodies = set()

    def in_parallel(operation, finished, path):
        assert threading.get_ident() != coordinator
        if path == first:
            assert finished.wait(timeout=5), "the second file did not finish independently"
        value = operation(path)
        if path == second:
            finished.set()
        return value

    def read_text(path):
        bodies.add(path)
        return in_parallel(real_read, reads, path)

    monkeypatch.setattr(loader.metadata, "compute_sha512", lambda p: in_parallel(real_hash, hashes, p))
    monkeypatch.setattr(loader, "read_description_content", read_text)
    index = dict(zip(
        ["first.jpg", "second.jpg", "unchanged.jpg", "invalid.jpg", "blank.jpg", "missing.jpg"],
        [first, second, unchanged, invalid, blank, missing],
    ))
    records = [_record(file_id, name) for file_id, name in zip([42, 3, 17, 8, 9, 10], index)]
    records.append(_record(11, "no-sidecar.jpg"))
    assert loader.load_descriptions_for_files(None, records, index) == (2, [42, 3])
    assert bodies == {first, second, invalid, blank, missing}
    assert writes == ["UPDATE", "INSERT"]

    with factory() as session:
        rows = {row.file_id: row for row in session.query(model)}
        assert set(rows) == {42, 3, 17, 8}
        row = rows[42]
        assert row.content == "第一行\n第二行"
        assert row.sha512 == hashlib.sha512(first_bytes).hexdigest()
        assert (row.source_file, row.source_filename) == (first, Path(first).name)
        assert (row.model, row.tokens) == ("existing-model", 31)
        assert rows[3].content == "another"
        assert (rows[17].content, rows[17].source_file) == ("keep", "old-location")
        assert (rows[8].content, rows[8].sha512) == ("keep on decode error", "before")


def test_fallback_lookup_and_repeated_ids_keep_sequential_dedup(loader, descriptions, tmp_path):
    _, factory, model = descriptions
    first = _sidecar(tmp_path, "duplicate.jpg", b"older source", "loose_suffix")
    alternate = _sidecar(tmp_path, "alternate.jpg", b"older source")
    last = _sidecar(tmp_path, "last.jpg", b"later source")
    interleaved = _sidecar(tmp_path, "interleaved.jpg", b"other ID")
    records = [
        _record(2, "duplicate.jpg"), _record(3, "interleaved.jpg"),
        _record(2, "alternate.jpg"), _record(2, "last.jpg"),
    ]

    assert loader.load_descriptions_for_files(None, records) == (3, [2, 3, 2])
    with factory() as session:
        rows = {row.file_id: row for row in session.query(model)}
        assert rows[2].source_file == last
        assert rows[2].content == "later source"
        assert rows[3].source_file == interleaved
    assert Path(first).read_bytes() == Path(alternate).read_bytes()


@pytest.mark.parametrize("operation", ["hash", "body"])
def test_unexpected_io_error_rolls_back_batch_and_keeps_ordered_failure_contract(
    loader, descriptions, tmp_path, monkeypatch, caplog, operation,
):
    _, factory, model = descriptions
    first = _sidecar(tmp_path, "first.jpg", b"should roll back")
    broken = _sidecar(tmp_path, "broken.jpg", b"unexpected exception")
    later = _sidecar(tmp_path, "later.jpg", b"must not apply")
    owner, fn = (
        (loader.metadata, "compute_sha512") if operation == "hash"
        else (loader, "read_description_content")
    )
    real_io = getattr(owner, fn)

    def fail_selected(path):
        if path == broken:
            raise RuntimeError("unexpected I/O error")
        return real_io(path)

    monkeypatch.setattr(owner, fn, fail_selected)
    index = {"first.jpg": first, "broken.jpg": broken, "later.jpg": later}
    records = [_record(i, name) for i, name in enumerate(index, start=1)]
    # Do not return IDs for rows that were rolled back (the CLI updates FTS from these IDs).
    with pytest.raises(RuntimeError, match="unexpected I/O error"):
        loader.load_descriptions_for_files(None, records, index)
    with factory() as session:
        assert session.query(model).count() == 0


def test_web_updates_fts_after_description_commit_and_skips_unchanged(
    loader, descriptions, tmp_path, monkeypatch,
):
    from models import database
    from routes.update import trigger_description

    _, desc_factory, model = descriptions
    files_engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    try:
        database.File.__table__.create(files_engine)
        with files_engine.begin() as conn:
            conn.execute(text("CREATE VIRTUAL TABLE files_fts USING fts5(filename)"))
            conn.execute(database.File.__table__.insert(), [
                {"id": i, "absolute_path": f"sample/{name}", "relative_path": name,
                 "filename": name, "extension": ".jpg", "size": 1, "file_type": "image"}
                for i, name in [(1, "alpha.jpg"), (2, "missing.jpg"), (3, "bravo.jpg")]
            ])
        monkeypatch.setattr(database, "get_session", sessionmaker(bind=files_engine))
        monkeypatch.setattr(database, "get_engine", lambda: files_engine)
        _sidecar(tmp_path, "alpha.jpg", b"alpha text")
        _sidecar(tmp_path, "bravo.jpg", b"bravo text")
        batches = []
        real_update_fts = database.update_fts_for_files

        def update_after_commit(file_ids):
            with desc_factory() as session:
                assert [row.file_id for row in session.query(model).order_by(model.file_id)] == [1, 3]
            batches.append(list(file_ids))
            real_update_fts(file_ids)

        monkeypatch.setattr(database, "update_fts_for_files", update_after_commit)
        assert asyncio.run(trigger_description()) == {"status": "ok", "updated": 2}
        assert asyncio.run(trigger_description()) == {"status": "ok", "updated": 0}
        assert batches == [[1, 3]]
        with files_engine.connect() as conn:
            assert conn.execute(text("SELECT rowid, filename FROM files_fts ORDER BY rowid")).all() == [
                (1, "alpha.jpg"), (3, "bravo.jpg"),
            ]
    finally:
        files_engine.dispose()
