"""Isolated SQLite registration with real enumeration and injected I/O failures."""
import os
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from PIL import Image


@pytest.mark.parametrize('workers', [1, 4])
def test_incremental_scan_fences_failure_and_cancel_before_writes(tmp_path, monkeypatch, workers):
    from models import database, file_info
    from services import initializer, scanner, tag_directory_index
    from services.task_control import TaskCancelled
    src = tmp_path / 'source'
    src.mkdir()
    (src / 'denied').mkdir()
    for name in ('keep.jpg', 'denied/child.jpg'):
        Image.new('RGB',(32,32),'red').save(src / name)
    monkeypatch.setenv('AISMART_SCAN_WORKERS', str(workers))
    monkeypatch.setenv('AISMART_SCAN_DISABLE_MFT', '1')
    monkeypatch.setattr(scanner, 'SOURCE_DIR', str(src))
    monkeypatch.setattr(initializer, 'SOURCE_DIR', str(src))
    monkeypatch.setattr(initializer, 'DELTA_LAKE_DIR', str(tmp_path/'delta'))
    monkeypatch.setattr(tag_directory_index, 'ensure_index_background', lambda **kw:{'status':'disabled'})
    monkeypatch.setattr(tag_directory_index, 'schedule_after_file_change', lambda **kw:{'status':'disabled'})
    engine = create_engine('sqlite:///' + str(tmp_path / 'files.db'))
    database.File.__table__.create(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql('CREATE UNIQUE INDEX files_relative_unique ON files(relative_path)')
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(database, 'get_session', sessions)
    monkeypatch.setattr(file_info, 'get_session', sessions, raising=False)
    monkeypatch.setattr(database, 'init_db', lambda:None)
    monkeypatch.setattr(database, 'get_engine', lambda:engine)
    # Capture destructive calls directly; use the real SQLAlchemy registration, real files and Delta.
    def cleanup(session, paths):
        if paths:
            session.query(database.File).filter(database.File.relative_path.in_(paths)).delete(synchronize_session=False)
            session.commit()
        return []
    monkeypatch.setattr(initializer, '_cleanup_deleted_files', cleanup)
    def rows():
        with sessions() as s:
            return s.execute(select(database.File.filename).order_by(database.File.filename)).scalars().all()
    try:
        assert initializer.run_incremental_update()['new_count'] == 2
        assert rows() == ['child.jpg', 'keep.jpg']
        real=os.scandir
        Image.new('RGB',(32,32),'blue').save(src/'new.jpg')
        @contextmanager
        def broken(path):
            if Path(path) == src/'denied':
                raise PermissionError('test unreadable directory')
            with real(path) as entries:
                yield entries
        with monkeypatch.context() as scope:
            scope.setattr(scanner.os,'scandir',broken)
            with pytest.raises(scanner.IncompleteScan,match='test unreadable directory'):
                initializer.run_incremental_update()
        assert rows() == ['child.jpg', 'keep.jpg']
        cancel=threading.Event()
        @contextmanager
        def interrupted(path):
            with real(path) as entries:
                def iterate():
                    for item in entries:
                        yield item
                        cancel.set()
                yield iterate()
        with monkeypatch.context() as scope:
            scope.setattr(scanner.os,'scandir',interrupted)
            with pytest.raises(TaskCancelled):
                initializer.run_incremental_update(cancel_event=cancel)
        assert rows() == ['child.jpg', 'keep.jpg']
        assert initializer.run_incremental_update()['new_count'] == 1
        assert rows() == ['child.jpg', 'keep.jpg', 'new.jpg']
    finally:
        engine.dispose()


def test_omitted_existing_file_cannot_certify_deletion(tmp_path, monkeypatch):
    from services import scanner
    target = tmp_path/'exists.jpg'
    target.write_bytes(b'present')
    monkeypatch.setattr(scanner, 'SOURCE_DIR', str(tmp_path))
    with pytest.raises(scanner.IncompleteScan, match='仍存在'):
        scanner.confirm_missing_paths({'exists.jpg'})
    scanner.confirm_missing_paths({'truly-absent.jpg'})
