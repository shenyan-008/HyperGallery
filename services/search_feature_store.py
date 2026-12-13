# PURPOSE: Persist resumable image-search vectors in one transactional staging database.
# WHEN: Accept encoded search batches before immutable Parquet and FAISS publication.
# MAINTAIN: Keep one owning connection, WAL journaling, exact signature/dimension metadata, and idempotent file IDs.
# DO NOT: Read source media, update artifact signatures, publish indexes, or delete prior artifacts.
from __future__ import annotations

import hashlib
import shutil
import sqlite3
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path, PurePosixPath


SCHEMA_VERSION = 1
DEFAULT_PERSIST_ROWS = 256


class SearchFeatureStageError(RuntimeError):
    pass


class SearchFeatureStageConflict(SearchFeatureStageError):
    pass


def stage_path(parquet_anchor) -> Path:
    anchor = Path(parquet_anchor)
    return anchor.with_name(f"{anchor.stem}.staging.sqlite")


def estimate_publish_bytes(expected_rows, dimension, *, hnsw_m=32) -> int:
    rows = max(0, int(expected_rows))
    width = int(dimension)
    if width <= 0:
        raise SearchFeatureStageError("search vector dimension must be positive")
    vector_bytes = width * 4
    stage_bytes = rows * (vector_bytes + 512)
    parquet_bytes = rows * (vector_bytes + 256)
    faiss_bytes = rows * (vector_bytes + int(hnsw_m) * 8 + 64)
    return int((stage_bytes + parquet_bytes + faiss_bytes) * 1.20) + 64 * 1024 * 1024


def preflight_publish_space(parquet_anchor, expected_rows, dimension, *, hnsw_m=32) -> dict:
    anchor = Path(parquet_anchor)
    required = estimate_publish_bytes(expected_rows, dimension, hnsw_m=hnsw_m)
    usage = shutil.disk_usage(anchor.parent)
    if int(usage.free) < required:
        raise SearchFeatureStageError(
            f"insufficient free space for search publication: free={usage.free} required={required}"
        )
    return {"free_bytes": int(usage.free), "required_bytes": required}


def normalize_relative_path(value) -> str:
    normalized = str(value or "").replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part in {"", "."} for part in path.parts)
        or (path.parts and ":" in path.parts[0])
    ):
        raise SearchFeatureStageError(f"invalid profile-relative search path: {value!r}")
    return path.as_posix()


class SearchFeatureStage:
    def __init__(self, path, run_id, generation_signature, dimension, expected_rows=None):
        self.path = Path(path)
        self.run_id = str(run_id)
        self.generation_signature = str(generation_signature)
        self.dimension = int(dimension)
        self.expected_rows = None if expected_rows is None else int(expected_rows)
        if not self.run_id or not self.generation_signature or self.dimension <= 0:
            raise SearchFeatureStageError("run ID, generation signature, and dimension are required")
        if self.expected_rows is not None and self.expected_rows < 0:
            raise SearchFeatureStageError("expected rows cannot be negative")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            self._configure()
            self._initialize()
        except Exception:
            self._connection.close()
            raise

    @classmethod
    def open(cls, parquet_anchor, run_id, generation_signature, dimension, expected_rows=None):
        return cls(
            stage_path(parquet_anchor),
            run_id,
            generation_signature,
            dimension,
            expected_rows=expected_rows,
        )

    def _configure(self):
        journal_mode = str(self._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0])
        if journal_mode.lower() != "wal":
            raise SearchFeatureStageError(f"search stage requires WAL journal mode, got {journal_mode}")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA busy_timeout=30000")

    def _initialize(self):
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS run_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
                    schema_version INTEGER NOT NULL,
                    run_id TEXT NOT NULL,
                    generation_signature TEXT NOT NULL,
                    dimension INTEGER NOT NULL CHECK (dimension>0),
                    expected_rows INTEGER,
                    state TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vectors (
                    file_id INTEGER PRIMARY KEY CHECK (file_id>0),
                    relative_path TEXT NOT NULL,
                    feature_vector BLOB NOT NULL,
                    vector_sha256 TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            row = self._connection.execute(
                "SELECT schema_version, run_id, generation_signature, dimension, expected_rows "
                "FROM run_meta WHERE singleton=1"
            ).fetchone()
            expected = (
                SCHEMA_VERSION,
                self.run_id,
                self.generation_signature,
                self.dimension,
                self.expected_rows,
            )
            if row is None:
                now = time.time()
                self._connection.execute(
                    "INSERT INTO run_meta VALUES (1,?,?,?,?,?,'collecting',?,?)",
                    (*expected, now, now),
                )
            else:
                actual = tuple(row)
                expected_without_optional = expected[:4]
                if actual[:4] != expected_without_optional:
                    raise SearchFeatureStageConflict(
                        f"existing search stage metadata differs: actual={actual[:4]!r} "
                        f"expected={expected_without_optional!r}"
                    )
                if self.expected_rows is not None and actual[4] != self.expected_rows:
                    self._connection.execute(
                        "UPDATE run_meta SET expected_rows=?, updated_at=? WHERE singleton=1",
                        (self.expected_rows, time.time()),
                    )
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise

    def pragmas(self) -> dict:
        return {
            "journal_mode": str(
                self._connection.execute("PRAGMA journal_mode").fetchone()[0]
            ).lower(),
            "synchronous": int(
                self._connection.execute("PRAGMA synchronous").fetchone()[0]
            ),
        }

    def upsert_vectors(self, rows):
        payload = []
        expected_bytes = self.dimension * 4
        now = time.time()
        for file_id, relative_path, feature_vector in rows:
            normalized_id = int(file_id)
            if normalized_id <= 0:
                raise SearchFeatureStageError("search file ID must be positive")
            vector = bytes(feature_vector)
            if len(vector) != expected_bytes:
                raise SearchFeatureStageError(
                    f"search vector byte length differs: file_id={normalized_id} "
                    f"actual={len(vector)} expected={expected_bytes}"
                )
            payload.append(
                (
                    normalized_id,
                    normalize_relative_path(relative_path),
                    sqlite3.Binary(vector),
                    hashlib.sha256(vector).hexdigest(),
                    now,
                )
            )
        if not payload:
            return 0
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            self._connection.executemany(
                """
                INSERT INTO vectors (
                    file_id, relative_path, feature_vector, vector_sha256, updated_at
                ) VALUES (?,?,?,?,?)
                ON CONFLICT(file_id) DO UPDATE SET
                    relative_path=excluded.relative_path,
                    feature_vector=excluded.feature_vector,
                    vector_sha256=excluded.vector_sha256,
                    updated_at=excluded.updated_at
                """,
                payload,
            )
            self._connection.execute(
                "UPDATE run_meta SET updated_at=? WHERE singleton=1", (now,)
            )
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise
        return len(payload)

    def file_ids(self) -> list[int]:
        return [
            int(row[0])
            for row in self._connection.execute("SELECT file_id FROM vectors ORDER BY file_id")
        ]

    def row_count(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def iter_records(self, batch_size=65536):
        cursor = self._connection.execute(
            "SELECT file_id, relative_path, feature_vector, vector_sha256 "
            "FROM vectors ORDER BY file_id"
        )
        size = max(1, int(batch_size))
        try:
            while rows := cursor.fetchmany(size):
                yield [
                    (int(file_id), str(relative_path), bytes(vector), str(vector_sha256))
                    for file_id, relative_path, vector, vector_sha256 in rows
                ]
        finally:
            if self._connection is not None:
                cursor.close()

    def quick_check(self) -> str:
        return str(self._connection.execute("PRAGMA quick_check").fetchone()[0])

    def close(self):
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()


class _OwnedSearchStage:
    """One SQLite owner for checkpoints from any encoder and final publication.

    The existing fanout locks serialize batch admission. Only actual SQLite
    operations cross to this thread, once per checkpoint or streamed read chunk,
    not once per image. SQLite's thread guard remains enabled.
    """

    def __init__(self, parquet_anchor, run_id, signature, dimension, expected_rows):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gallery-search-sqlite")
        try:
            self._stage = self._executor.submit(
                SearchFeatureStage.open, parquet_anchor, run_id, signature,
                dimension, expected_rows=expected_rows,
            ).result()
        except BaseException:
            self._executor.shutdown(wait=True, cancel_futures=True)
            raise
        self.path = self._stage.path
        self.run_id = self._stage.run_id
        self.generation_signature = self._stage.generation_signature
        self.dimension = self._stage.dimension
        self.expected_rows = self._stage.expected_rows

    def _call(self, name, *args):
        return self._executor.submit(getattr(self._stage, name), *args).result()

    def upsert_vectors(self, rows):
        return self._call('upsert_vectors', rows)

    def file_ids(self):
        return self._call('file_ids')

    def row_count(self):
        return self._call('row_count')

    def quick_check(self):
        return self._call('quick_check')

    def pragmas(self):
        return self._call('pragmas')

    def iter_records(self, batch_size=65536):
        records = self._stage.iter_records(batch_size)
        try:
            while True:
                rows = self._executor.submit(next, records, None).result()
                if rows is None:
                    break
                yield rows
        finally:
            executor = self._executor
            if executor is not None:
                try:
                    executor.submit(records.close).result()
                except RuntimeError:
                    if self._executor is not None:
                        raise

    def close(self):
        if self._executor is not None:
            try:
                self._call('close')
            finally:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None


class SearchFeatureCommitBuffer:
    """Commit bounded checkpoints, serialized by the caller's batch lock."""

    def __init__(
        self,
        parquet_anchor,
        generation_signature,
        *,
        expected_rows,
        run_id=None,
        checkpoint_rows=DEFAULT_PERSIST_ROWS,
    ):
        self.parquet_anchor = Path(parquet_anchor)
        self.generation_signature = str(generation_signature)
        self.expected_rows = int(expected_rows)
        self.run_id = str(run_id) if run_id is not None else None
        self.checkpoint_rows = int(checkpoint_rows)
        if not self.generation_signature or self.expected_rows < 0:
            raise SearchFeatureStageError("search signature and nonnegative expected rows are required")
        if self.checkpoint_rows <= 0:
            raise SearchFeatureStageError("search checkpoint rows must be positive")
        self._pending = OrderedDict()
        self.stage = None
        self._open_existing_stage()

    def _open_existing_stage(self):
        path = stage_path(self.parquet_anchor)
        if not path.is_file():
            return
        try:
            with closing(sqlite3.connect(path, timeout=30)) as connection:
                connection.execute("PRAGMA busy_timeout=30000")
                connection.execute("PRAGMA query_only=ON")
                row = connection.execute(
                    "SELECT run_id, generation_signature, dimension, expected_rows "
                    "FROM run_meta WHERE singleton=1"
                ).fetchone()
        except sqlite3.Error as exc:
            raise SearchFeatureStageError("existing search stage metadata is unreadable") from exc
        if not row:
            raise SearchFeatureStageError("existing search stage metadata is missing")
        actual_run_id, signature, dimension, _expected_rows = row
        if self.run_id is not None and self.run_id != str(actual_run_id):
            raise SearchFeatureStageConflict("existing search stage run ID differs")
        if str(signature) != self.generation_signature:
            raise SearchFeatureStageConflict("existing search stage signature differs")
        self.run_id = str(actual_run_id)
        self.stage = _OwnedSearchStage(
            self.parquet_anchor,
            self.run_id,
            self.generation_signature,
            int(dimension),
            expected_rows=self.expected_rows,
        )

    @staticmethod
    def _vector_bytes(value):
        import numpy as np

        if isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
            if len(raw) % 4:
                raise SearchFeatureStageError("search vector byte length is not float32 aligned")
            return raw, len(raw) // 4
        vector = np.asarray(value, dtype=np.float32)
        if vector.ndim != 1 or vector.size <= 0 or not np.isfinite(vector).all():
            raise SearchFeatureStageError("search vector must be one finite nonempty dimension")
        vector = np.ascontiguousarray(vector)
        return vector.tobytes(), int(vector.size)

    def _ensure_stage(self, dimension):
        if self.stage is not None:
            if self.stage.dimension != int(dimension):
                raise SearchFeatureStageConflict("search vector dimension differs from existing stage")
            return
        self.run_id = self.run_id or f"search-{time.time_ns()}"
        self.stage = _OwnedSearchStage(
            self.parquet_anchor,
            self.run_id,
            self.generation_signature,
            int(dimension),
            expected_rows=self.expected_rows,
        )

    def _commit(self, count):
        rows = [(file_id, path, vector)
                for file_id, (path, vector) in islice(self._pending.items(), count)]
        self.stage.upsert_vectors(rows)
        # Do not discard the pending tail when SQLite rolls back the batch.
        for file_id, _path, _vector in rows:
            del self._pending[file_id]
        return [(file_id, relative_path) for file_id, relative_path, _vector in rows]

    def accept(self, rows):
        for file_id, relative_path, feature_vector in rows:
            vector, dimension = self._vector_bytes(feature_vector)
            self._ensure_stage(dimension)
            normalized_id = int(file_id)
            if normalized_id <= 0:
                raise SearchFeatureStageError("search file ID must be positive")
            self._pending[normalized_id] = (
                normalize_relative_path(relative_path),
                vector,
            )
        committed = []
        while len(self._pending) >= self.checkpoint_rows:
            committed.extend(self._commit(self.checkpoint_rows))
        return committed

    def flush(self):
        if not self._pending:
            return []
        return self._commit(len(self._pending))

    def pending_count(self):
        return len(self._pending)

    def close(self):
        if self.stage is not None:
            self.stage.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()
