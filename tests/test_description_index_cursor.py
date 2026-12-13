import sys
from types import ModuleType, SimpleNamespace


def test_no_sidecars_means_no_files_database_session(monkeypatch):
    from models import database
    from services import description, initializer

    monkeypatch.setattr(description, '_build_description_index', dict)
    def no_session():
        raise AssertionError('no files session needed for empty sidecars')
    monkeypatch.setattr(database, 'get_session', no_session)
    assert initializer._load_descriptions_batched() == []


def test_description_import_uses_file_id_cursor_and_preserves_order(monkeypatch):
    from services import description, initializer

    fake_db = ModuleType('models.database')
    rows = [SimpleNamespace(id=i) for i in [10, 1003, 14000]]
    limits = []
    loaded = []
    calls = []
    class Id:
        def __gt__(self, cursor):
            return cursor
    class File:
        id = Id()
    class Session:
        def query(self, _model):
            self.cursor = None
            return self
        def count(self):
            return len(rows)
        def order_by(self, column):
            assert column is File.id
            return self
        def filter(self, cursor):
            self.cursor = cursor
            return self
        def limit(self, n):
            limits.append((self.cursor, n))
            return self
        def all(self):
            return [r for r in rows if self.cursor is None or r.id > self.cursor]
        def close(self):
            calls.append('close')

    index = {'sample': 'sidecar'}
    def load(session, batch, *, desc_index):
        assert desc_index is index
        loaded.extend(r.id for r in batch)
        return len(batch), [r.id for r in batch]
    fake_db.get_session = Session
    fake_db.File = File
    monkeypatch.setitem(sys.modules, 'models.database', fake_db)
    monkeypatch.setattr(description, '_build_description_index', lambda: index)
    monkeypatch.setattr(description, 'load_descriptions_for_files', load)
    assert initializer._load_descriptions_batched() == loaded == [10, 1003, 14000]
    assert limits == [(None, 1000), (14000, 1000)]
    assert calls == ['close']
