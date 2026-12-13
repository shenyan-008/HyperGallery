# PURPOSE: Reproduce and guard targeted FTS5 updates on real isolated SQLite indexes.
# WHEN: Changing update_fts_for_files or the external-content filename index contract.
# MAINTAIN: Load only the tested function AST; never import the real database module/config.
# DO NOT: Open photos/F databases, run services, rebuild production indexes, or load ML.
import ast
from contextlib import contextmanager
import logging
from pathlib import Path
import sqlite3
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "models" / "database.py"
FTS_DDL = """CREATE VIRTUAL TABLE files_fts USING fts5(
    filename, content='files', content_rowid='id', tokenize='trigram')"""


class Result:
    def __init__(self, cursor):
        self.cursor = cursor

    def fetchall(self):
        return self.cursor.fetchall()

    def scalar(self):
        row = self.cursor.fetchone()
        return row[0] if row else None


class TempEngine:
    def __init__(self, connection):
        self.connection = connection
        self.statements = []
        self.connected = False
        self.rollbacks = 0

    @contextmanager
    def connect(self):
        self.connected = True
        try:
            yield self
        finally:
            self.connected = False

    def execute(self, sql, parameters=()):
        self.statements.append((sql, parameters))
        return Result(self.connection.execute(sql, parameters))

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.rollbacks += 1
        self.connection.rollback()


def load_incremental(engine, rebuild):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    names = {"_fts_filename_sizes", "update_fts_for_files"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"get_engine": lambda: engine, "rebuild_fts_index": rebuild,
             "text": lambda sql: sql, "logger": logging.getLogger("isolated-fts-test")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["update_fts_for_files"]


class FTS5IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = sqlite3.connect(Path(self.directory.name) / "only-test.db")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE files(id INTEGER PRIMARY KEY, filename TEXT, description TEXT)")
        self.db.execute(FTS_DDL)
        self.db.commit()
        self.engine = TempEngine(self.db)
        self.rebuilds = 0
        self.before_rebuild = None
        self.update = load_incremental(self.engine, self.rebuild)

    def rebuild(self):
        self.assertFalse(self.engine.connected, "release the failed connection before rebuilding")
        self.rebuilds += 1
        if self.before_rebuild:
            self.before_rebuild()
        self.db.execute("DROP TABLE IF EXISTS files_fts")
        self.db.execute(FTS_DDL)
        self.db.execute("INSERT INTO files_fts(rowid, filename) SELECT id, filename FROM files")
        self.db.commit()

    def add(self, file_id, filename, *, indexed=False):
        self.db.execute("INSERT INTO files(id,filename) VALUES (?,?)", (file_id, filename))
        if indexed:
            self.db.execute("INSERT INTO files_fts(rowid,filename) VALUES (?,?)", (file_id, filename))
        self.db.commit()

    def match(self, term):
        phrase = '"' + term.replace('"', '""') + '"'
        return [row[0] for row in self.db.execute(
            "SELECT rowid FROM files_fts WHERE filename MATCH ? ORDER BY rowid", (phrase,))]

    def index_writes(self):
        return [sql for sql, _ in self.engine.statements
                if sql.lstrip().upper().startswith(("DELETE", "INSERT", "DROP", "CREATE", "UPDATE"))]

    def test_baseline_delete_of_absent_external_index_row_looks_corrupt(self):
        self.add(1, "baseline_photo.jpg")
        self.assertEqual(self.db.execute("PRAGMA quick_check").fetchone()[0], "ok")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM files_fts").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM files_fts_docsize").fetchone()[0], 0)
        with self.assertRaisesRegex(sqlite3.DatabaseError, "malformed"):
            self.db.execute("DELETE FROM files_fts WHERE rowid IN (1)")
        self.db.rollback()
        self.update([1])
        self.assertEqual(self.match("baseline_photo"), [1])
        self.assertEqual(self.rebuilds, 0)

    def test_new_row_after_metadata_upsert_is_inserted_without_delete_or_rebuild(self):
        self.db.execute("""INSERT INTO files(id,filename) VALUES (3,'newly_scanned.jpg')
            ON CONFLICT(id) DO UPDATE SET filename=excluded.filename""")
        self.db.commit()
        self.update([3])
        self.assertEqual(self.match("newly_scanned"), [3])
        self.assertEqual(self.rebuilds, 0)
        self.assertEqual(len(self.index_writes()), 1)
        self.assertTrue(self.index_writes()[0].lstrip().startswith("INSERT INTO files_fts"))

    def test_description_only_change_does_not_rewrite_healthy_filename_index(self):
        self.add(1, "healthy_filename.jpg", indexed=True)
        before = self.db.total_changes
        self.db.execute("UPDATE files SET description=? WHERE id=1", ("new sidecar description",))
        self.db.commit()
        self.assertEqual(self.db.total_changes, before + 1)
        self.update([1])
        self.assertEqual(self.db.total_changes, before + 1)
        self.assertEqual(self.index_writes(), [])
        self.assertEqual(self.rebuilds, 0)
        self.assertEqual(self.match("healthy_filename"), [1])

    def test_mixed_indexed_new_and_nonexistent_ids_preserve_unrelated_search(self):
        self.add(1, "already_indexed.jpg", indexed=True)
        self.add(2, "missing_index.jpg")
        self.add(3, "unrelated_filename.jpg", indexed=True)
        self.update([1, 2, 999, 2])
        self.assertEqual(self.match("already_indexed"), [1])
        self.assertEqual(self.match("missing_index"), [2])
        self.assertEqual(self.match("unrelated_filename"), [3])
        self.assertEqual(self.rebuilds, 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM files_fts_docsize").fetchone()[0], 3)
        self.engine.statements.clear()
        self.update([1, 2, 999])
        self.assertEqual(self.index_writes(), [])

    def test_short_empty_unicode_quoted_case_and_long_names_use_actual_tokenizer(self):
        names = ["", "a", "中文", "照片文件.jpg", 'a"quote_photo.jpg',
                 "MiXeD_Case.JPG", "x" * 180 + ".jpg", None, "éclair_photo.jpg"]
        for file_id, name in enumerate(names, 1):
            self.add(file_id, name, indexed=True)
        before = self.db.total_changes
        self.update(list(range(1, len(names) + 1)))
        self.assertEqual(self.db.total_changes, before)
        self.assertEqual(self.index_writes(), [])
        self.assertEqual(self.rebuilds, 0)
        self.assertEqual(self.match("照片文件"), [4])
        self.assertEqual(self.match('a"quote_photo'), [5])
        self.assertEqual(self.match("mixed_case"), [6])

    def test_renamed_filename_with_same_token_count_falls_back_to_rebuild(self):
        self.add(1, "old_photo.jpg", indexed=True)
        self.db.execute("UPDATE files SET filename='new_photo.jpg' WHERE id=1")
        self.db.commit()
        self.update([1])
        self.assertEqual(self.rebuilds, 1)
        self.assertEqual(self.engine.rollbacks, 1)
        self.assertEqual(self.match("old_photo"), [])
        self.assertEqual(self.match("new_photo"), [1])

    def test_rename_to_substring_does_not_leave_old_extra_terms(self):
        self.add(1, "prefix_current_photo_suffix.jpg", indexed=True)
        self.db.execute("UPDATE files SET filename='current_photo' WHERE id=1")
        self.db.commit()
        self.update([1])
        self.assertEqual(self.rebuilds, 1)
        self.assertEqual(self.match("prefix"), [])
        self.assertEqual(self.match("current_photo"), [1])

    def test_legacy_delete_after_content_row_is_gone_is_not_silently_ignored(self):
        self.add(1, "deleted_original.jpg", indexed=True)
        self.add(2, "surviving_original.jpg", indexed=True)
        self.db.execute("DELETE FROM files WHERE id=1")
        self.db.commit()
        self.db.execute("DELETE FROM files_fts WHERE rowid IN (1)")
        self.db.commit()
        self.assertEqual(self.match("deleted_original"), [1])
        self.update([1])
        self.assertEqual(self.rebuilds, 1)
        self.assertEqual(self.match("deleted_original"), [])
        self.assertEqual(self.match("surviving_original"), [2])

    def test_real_broken_fts_segment_keeps_exceptional_rebuild_fallback(self):
        self.add(1, "corrupt_segment_photo.jpg", indexed=True)
        self.db.execute("UPDATE files_fts_data SET block=x'00' WHERE id>10")
        self.db.commit()
        self.update([1])
        self.assertEqual(self.rebuilds, 1)
        self.assertEqual(self.match("corrupt_segment_photo"), [1])
        self.assertEqual(self.db.execute("PRAGMA quick_check").fetchone()[0], "ok")

    def test_batches_are_bounded_and_missing_ids_and_duplicates_are_idempotent(self):
        self.db.executemany("INSERT INTO files(id,filename) VALUES (?,?)",
                            [(number, "file_%05d.jpg" % number) for number in range(1, 1102)])
        self.db.commit()
        self.update(list(range(1, 1102)) + [1, 500, 1101, 8888])
        self.assertEqual(self.rebuilds, 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM files_fts_docsize").fetchone()[0], 1101)
        memberships = [sql for sql, _ in self.engine.statements if "FROM files_fts_docsize" in sql]
        self.assertEqual(len(memberships), 3)
        for sql in memberships:
            values = sql.split("IN (", 1)[1].split(")", 1)[0]
            self.assertLessEqual(len(values.split(",")), 500)
        self.assertEqual(self.match("file_01101"), [1101])

    def test_failure_rolls_back_prior_missing_batch_before_rebuild(self):
        self.add(1001, "old_final_photo.jpg", indexed=True)
        self.db.execute("UPDATE files SET filename='new_final_photo.jpg' WHERE id=1001")
        self.db.executemany("INSERT INTO files(id,filename) VALUES (?,?)",
                            [(number, "batch_photo_%04d.jpg" % number) for number in range(1, 501)])
        self.db.commit()
        self.before_rebuild = lambda: self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM files_fts_docsize WHERE id<=500").fetchone()[0], 0)
        self.update(list(range(1, 501)) + [1001])
        self.assertEqual(self.rebuilds, 1)
        self.assertEqual(self.match("new_final_photo"), [1001])
        self.assertEqual(self.match("batch_photo_0001"), [1])

    def test_empty_ids_have_no_connection_or_write_side_effect(self):
        self.update([])
        self.assertFalse(self.engine.connected)
        self.assertEqual(self.engine.statements, [])
        self.assertEqual(self.rebuilds, 0)


if __name__ == "__main__":
    unittest.main()
