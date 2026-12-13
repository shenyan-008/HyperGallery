import os
import sqlite3
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from models import database
from services import file_integrity as integrity


JPEG = bytes.fromhex('ffd8ff') + bytes(300)
PNG = bytes.fromhex('89504e470d0a1a0a') + bytes(300)


@pytest.fixture
def library(tmp_path, monkeypatch):
    # The path resolver uses the real safe_join, but never imports the real profile.
    config = ModuleType('config')
    config.SOURCE_DIR = str(tmp_path)
    config.IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.svg'}
    config.VIDEO_EXTENSIONS = {'.mp4'}
    monkeypatch.setitem(sys.modules, 'config', config)

    engine = create_engine('sqlite:///:memory:', connect_args={'check_same_thread': True})
    database.File.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    coordinator = threading.get_ident()
    statements = []
    commits = []

    def get_session():
        assert threading.get_ident() == coordinator
        return sessions()

    @event.listens_for(engine, 'before_cursor_execute')
    def trace_sql(conn, cursor, statement, parameters, context, executemany):
        assert threading.get_ident() == coordinator
        statements.append((statement, parameters))

    @event.listens_for(engine, 'commit')
    def trace_commit(conn):
        assert threading.get_ident() == coordinator
        commits.append(True)

    monkeypatch.setattr(database, 'get_session', get_session)
    try:
        yield SimpleNamespace(
            root=tmp_path, engine=engine, sessions=sessions, statements=statements,
            commits=commits, coordinator=coordinator,
        )
    finally:
        engine.dispose()


def seed(library, rows):
    with library.sessions.begin() as session:
        session.add_all([
            database.File(
                id=file_id, absolute_path=str(library.root / f'indexed-{file_id}'),
                relative_path=path, filename=f'display-{file_id}', extension=ext,
                size=1, file_type='image', is_disguised=marked, disguise_reason=reason,
            )
            for file_id, path, ext, marked, reason in rows
        ])
    library.statements.clear()
    library.commits.clear()


def markers(library):
    with library.sessions() as session:
        return {
            file_id: (marked, reason)
            for file_id, marked, reason in session.query(
                database.File.id, database.File.is_disguised, database.File.disguise_reason,
            )
        }


def test_batch_probes_off_thread_but_applies_results_in_order(library, monkeypatch):
    monkeypatch.setattr(integrity, '_INTEGRITY_IO_WORKERS', 2)
    monkeypatch.setattr(integrity, '_INTEGRITY_BATCH_SIZE', 4)
    for path, content in {
        'first.jpg': PNG,
        'second.mp4': b'not a known container',
        'clean.jpg': JPEG,
        'drawing.svg': b'<svg/>',
        'read-error.jpg': JPEG,
        'probe-error.jpg': JPEG,
    }.items():
        (library.root / path).write_bytes(content)
    (library.root / 'directory.jpg').mkdir()
    seed(library, [
        (1, 'first.jpg', '.JPG', 0, ''),
        (2, 'second.mp4', '.mp4', 0, ''),
        (3, 'clean.jpg', '.jpg', 1, 'old mark'),
        (4, 'missing.jpg', '.jpg', 1, 'missing mark'),
        (5, 'drawing.svg', '.svg', 0, 'untouched reason'),
        (6, 'read-error.jpg', '.jpg', 1, 'old read mark'),
        (7, 'probe-error.jpg', '.jpg', 1, 'probe mark'),
        (8, 'directory.jpg', '.jpg', 1, 'directory mark'),
    ])

    stat_threads = set()
    read_threads = set()
    completion_order = []
    first_started = threading.Event()
    second_finished = threading.Event()
    real_guess = integrity.filetype.guess

    def isfile(path):
        stat_threads.add(threading.get_ident())
        return os.path.isfile(path)

    def guess(path):
        name = os.path.basename(path)
        read_threads.add(threading.get_ident())
        if name == 'first.jpg':
            assert not second_finished.is_set()
            first_started.set()
            assert second_finished.wait(5), 'second read must run while the first read is pending'
        elif name == 'second.mp4':
            assert first_started.wait(5)
        elif name == 'read-error.jpg':
            # The single-file classifier intentionally treats filetype I/O failure as clean.
            raise PermissionError('synthetic header read failure')
        elif name == 'probe-error.jpg':
            # A failure outside filetype.guess itself is a per-file batch error.
            return object()

        kind = real_guess(path)
        completion_order.append(name)
        if name == 'second.mp4':
            second_finished.set()
        return kind

    monkeypatch.setattr(integrity, 'os', SimpleNamespace(path=SimpleNamespace(isfile=isfile)))
    monkeypatch.setattr(integrity.filetype, 'guess', guess)

    assert integrity.batch_check_integrity() == {
        'total': 8, 'clean': 3, 'disguised': 2, 'errors': 3,
        'disguised_files': [
            {'id': 1, 'filename': 'display-1', 'real_mime': 'image/png', 'real_extension': '.png',
             'reason': '真实类型 image/png（.png），伪装为 .jpg'},
            {'id': 2, 'filename': 'display-2', 'real_mime': '', 'real_extension': '',
             'reason': '文件头无法识别（声称 .mp4，可能损坏或伪装）'},
        ],
    }
    assert len(stat_threads) == len(read_threads) == 2
    assert stat_threads == read_threads
    assert library.coordinator not in stat_threads
    assert completion_order.index('second.mp4') < completion_order.index('first.jpg')
    assert library.commits == [True]
    assert markers(library) == {
        1: (1, '真实类型 image/png（.png），伪装为 .jpg'),
        2: (1, '文件头无法识别（声称 .mp4，可能损坏或伪装）'),
        3: (0, ''),
        4: (1, 'missing mark'),
        5: (0, 'untouched reason'),
        6: (0, ''),
        7: (1, 'probe mark'),
        8: (1, 'directory mark'),
    }


def test_progress_positions_and_bounded_prefetch(library, monkeypatch, capsys):
    count = 1001
    missing = {200, 500}
    (library.root / 'clean.jpg').write_bytes(JPEG)
    seed(library, [
        (i, 'missing.jpg' if i in missing else 'clean.jpg', '.jpg', 0, '')
        for i in range(1, count + 1)
    ])
    batch_size = integrity._INTEGRITY_BATCH_SIZE
    executor = integrity.ThreadPoolExecutor
    dispatch_sizes = []

    class TracedExecutor(executor):
        def map(self, function, *iterables, **kwargs):
            args = list(zip(*iterables))
            dispatch_sizes.append(len(args))
            return super().map(function, *zip(*args), **kwargs)

    monkeypatch.setattr(integrity, 'ThreadPoolExecutor', TracedExecutor)
    progress = []

    def report(processed, total):
        assert threading.get_ident() == library.coordinator
        progress.append((processed, total))

    assert integrity.batch_check_integrity(report) == {
        'total': count, 'clean': count - len(missing), 'disguised': 0,
        'errors': len(missing), 'disguised_files': [],
    }
    assert progress == [(400, count), (600, count), (800, count), (1000, count)]
    output = capsys.readouterr().out
    assert f'500/{count} (' not in output
    assert f'1000/{count} (99.9%)' in output
    expected_batches = [batch_size] * (count // batch_size) + [count % batch_size]
    assert dispatch_sizes == expected_batches
    selects = [(sql, keys) for sql, keys in library.statements if sql.startswith('SELECT')]
    assert len(selects) == 1 + len(expected_batches)
    assert [len(keys) for _, keys in selects[1:]] == expected_batches
    assert library.commits == [True]


def test_bad_relative_path_rolls_back_prior_marker_updates(library, monkeypatch):
    monkeypatch.setattr(integrity, '_INTEGRITY_BATCH_SIZE', 2)
    (library.root / 'fake.jpg').write_bytes(PNG)
    (library.root / 'clean.jpg').write_bytes(JPEG)
    seed(library, [
        (1, 'fake.jpg', '.jpg', 0, ''),
        (2, 'clean.jpg', '.jpg', 1, 'old mark'),
        (3, 'clean.jpg', '.jpg', 0, ''),
        (4, os.path.join('..', 'outside.jpg'), '.jpg', 0, ''),
    ])

    with pytest.raises(HTTPException) as error:
        integrity.batch_check_integrity()

    assert error.value.status_code == 403
    assert any(sql.startswith('UPDATE files') for sql, _ in library.statements)
    assert not library.commits
    assert markers(library) == {1: (0, ''), 2: (1, 'old mark'), 3: (0, ''), 4: (0, '')}


def test_marker_prefetch_failure_falls_back_to_row_queries(library):
    (library.root / 'fake.jpg').write_bytes(PNG)
    (library.root / 'clean.jpg').write_bytes(JPEG)
    seed(library, [(1, 'fake.jpg', '.jpg', 0, ''), (2, 'clean.jpg', '.jpg', 1, 'old mark')])

    @event.listens_for(library.engine, 'before_cursor_execute')
    def fail_prefetch(conn, cursor, sql, parameters, context, executemany):
        if sql.startswith('SELECT') and 'files.id IN (' in sql:
            raise OperationalError(sql, parameters, sqlite3.OperationalError('synthetic select failure'))

    stats = integrity.batch_check_integrity()

    assert (stats['total'], stats['disguised'], stats['clean'], stats['errors']) == (2, 1, 1, 0)
    assert library.commits == [True]
    assert markers(library) == {1: (1, '真实类型 image/png（.png），伪装为 .jpg'), 2: (0, '')}


def test_single_file_entry_is_synchronous_and_retains_its_api(library, monkeypatch):
    (library.root / 'clean.jpeg').write_bytes(JPEG)
    seed(library, [
        (1, 'clean.jpeg', '.JPEG', 0, 'single-file always clears the reason'),
        (2, 'missing.jpg', '.jpg', 1, 'missing mark'),
    ])

    def unexpected_executor(*args, **kwargs):
        pytest.fail('single-file entry must not create an executor')

    monkeypatch.setattr(integrity, 'ThreadPoolExecutor', unexpected_executor)

    assert integrity.check_single_file_integrity(3) is None
    assert integrity.check_single_file_integrity(2) == {'error': '文件不存在'}
    assert integrity.check_single_file_integrity(1) == {
        'is_disguised': False, 'real_mime': 'image/jpeg', 'real_extension': '.jpg',
        'declared_extension': '.jpeg', 'reason': '',
    }
    assert library.commits == [True]
    assert markers(library) == {1: (0, ''), 2: (1, 'missing mark')}
