# PURPOSE: per-(file_id, dimension) generation-signature store (phase 1b) — records the signature
#          each artifact was produced with, so "check impact" is an indexed count, never a decode.
# WHEN: read/extend when the impact query or the recording sites change.
# MAINTAIN: schema keyed by (file_id, dimension); a fresh connection per call keeps it thread-safe
#           (recording runs in GPU/worker threads). Indexed on (dimension, signature) for fast counts.
# DO NOT: hold a cross-thread global connection here.
"""Generation-signature store (SQLite, per-profile)."""
import os
import time
import sqlite3
import threading

import config


_FAILURE_COLUMNS = {
    'failure_stage': "TEXT NOT NULL DEFAULT 'legacy'",
    'failure_class': "TEXT NOT NULL DEFAULT 'unknown'",
    'reason_key': "TEXT NOT NULL DEFAULT 'legacy_detail_unavailable'",
    'reason_text': "TEXT NOT NULL DEFAULT ''",
    'retry_disposition': "TEXT NOT NULL DEFAULT 'needs_reclassification'",
    'declared_extension': "TEXT NOT NULL DEFAULT ''",
    'observed_format': "TEXT NOT NULL DEFAULT 'unknown'",
    'observed_mime': "TEXT NOT NULL DEFAULT 'application/octet-stream'",
    'attempt_count': 'INTEGER NOT NULL DEFAULT 1',
    'first_failed_at': 'REAL',
    'last_attempt_at': 'REAL',
    'diagnostic_version': 'INTEGER NOT NULL DEFAULT 0',
    'source_size': 'INTEGER',
    'source_mtime_ns': 'INTEGER',
    'policy_signature': "TEXT NOT NULL DEFAULT ''",
}
_schema_lock = threading.Lock()
_schema_ready_paths = set()


def reset_schema_cache(database_path: str | None = None) -> None:
    """Clear schema-readiness cache for one DB path or all paths."""
    with _schema_lock:
        if database_path is None:
            _schema_ready_paths.clear()
        else:
            _schema_ready_paths.discard(os.path.abspath(database_path))


reset_for_tests = reset_schema_cache


def _ensure_failure_schema(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute('PRAGMA table_info(artifact_failure)')}
    for name, ddl in _FAILURE_COLUMNS.items():
        if name not in columns:
            conn.execute('ALTER TABLE artifact_failure ADD COLUMN %s %s' % (name, ddl))
    conn.execute("""
        UPDATE artifact_failure
        SET first_failed_at=COALESCE(first_failed_at, updated_at),
            last_attempt_at=COALESCE(last_attempt_at, updated_at),
            failure_stage=CASE WHEN failure_stage='' THEN 'legacy' ELSE failure_stage END,
            failure_class=CASE WHEN failure_class='' THEN 'unknown' ELSE failure_class END,
            reason_key=CASE WHEN reason_key='' THEN 'legacy_detail_unavailable' ELSE reason_key END,
            retry_disposition=CASE WHEN retry_disposition='' THEN 'needs_reclassification' ELSE retry_disposition END
        WHERE first_failed_at IS NULL OR last_attempt_at IS NULL
           OR failure_stage='' OR failure_class='' OR reason_key='' OR retry_disposition=''
    """)


def _initialize_schema(conn: sqlite3.Connection, database_path: str) -> None:
    with _schema_lock:
        if database_path in _schema_ready_paths:
            return
        conn.execute("""
            CREATE TABLE IF NOT EXISTS artifact_sig (
                file_id   INTEGER NOT NULL,
                dimension TEXT    NOT NULL,
                signature TEXT    NOT NULL,
                updated_at REAL   NOT NULL,
                PRIMARY KEY (file_id, dimension)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sig_dim_sig "
            "ON artifact_sig(dimension, signature)"
        )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS artifact_failure (
                file_id    INTEGER NOT NULL,
                dimension  TEXT    NOT NULL,
                signature  TEXT    NOT NULL,
                error_code TEXT    NOT NULL,
                updated_at REAL    NOT NULL,
                PRIMARY KEY (file_id, dimension)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_failure_dim_sig "
            "ON artifact_failure(dimension, signature)"
        )
        _ensure_failure_schema(conn)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_failure_resume "
            "ON artifact_failure(dimension, signature, retry_disposition, diagnostic_version)"
        )
        conn.commit()
        _schema_ready_paths.add(database_path)


def _sig_db_path(dimension):
    """Resolve the signature database path for a dimension.

    Split-store routing: known dimensions map to their own file via
    config.SIG_DB_PATHS; unknown dimensions and None fall back to the legacy
    consolidated store (config.ARTIFACT_SIG_DB_PATH).
    """
    if dimension and getattr(config, "SIG_DB_PATHS", None):
        path = config.SIG_DB_PATHS.get(dimension)
        if path:
            return path
    return config.ARTIFACT_SIG_DB_PATH


def _connect(
    *,
    database_path=None,
    connection_guard=None,
    dimension=None,
    create_parent=False,
) -> sqlite3.Connection:
    explicit_path = database_path is not None
    database_path = os.path.abspath(
        (config.ARTIFACT_SIG_DB_PATH if dimension is None else _sig_db_path(dimension))
        if database_path is None
        else database_path
    )
    parent = os.path.dirname(database_path)
    if explicit_path:
        if create_parent:
            os.makedirs(parent, exist_ok=True)
        elif not os.path.isdir(parent):
            raise FileNotFoundError(
                f"explicit signature database parent does not exist: {parent}"
            )
    else:
        os.makedirs(parent, exist_ok=True)
    # If a signature DB file was deleted or truncated, force schema re-init on recreate.
    try:
        exists_and_nonempty = os.path.isfile(database_path) and os.path.getsize(database_path) > 0
    except OSError:
        exists_and_nonempty = False
    if not exists_and_nonempty:
        reset_schema_cache(database_path)
    conn = sqlite3.connect(database_path, timeout=30)
    try:
        if connection_guard is not None:
            connection_guard(conn, database_path)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        _initialize_schema(conn, database_path)
        return conn
    except BaseException:
        conn.close()
        raise


def record_signature(
    file_id: int,
    dimension: str,
    signature: str,
    _ts: float = None,
    *,
    database_path=None,
    connection_guard=None,
):
    """Record (upsert) the signature an artifact was generated with."""
    conn = (
        _connect(dimension=dimension)
        if database_path is None and connection_guard is None
        else _connect(
            database_path=database_path,
            connection_guard=connection_guard,
        )
    )
    try:
        conn.execute(
            "INSERT OR REPLACE INTO artifact_sig (file_id, dimension, signature, updated_at) VALUES (?,?,?,?)",
            (int(file_id), dimension, signature, _ts if _ts is not None else time.time()),
        )
        conn.execute(
            "DELETE FROM artifact_failure WHERE file_id=? AND dimension=?",
            (int(file_id), dimension),
        )
        conn.commit()
    finally:
        conn.close()


def record_signatures_batch(
    rows,
    _ts: float = None,
    *,
    database_path=None,
    connection_guard=None,
):
    """rows = iterable of (file_id, dimension, signature)."""
    rows = list(rows)
    if not rows:
        return
    ts = _ts if _ts is not None else time.time()
    if database_path is not None or connection_guard is not None:
        conn = _connect(database_path=database_path, connection_guard=connection_guard)
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO artifact_sig (file_id, dimension, signature, updated_at) VALUES (?,?,?,?)",
                [(int(f), d, s, ts) for f, d, s in rows],
            )
            conn.executemany(
                "DELETE FROM artifact_failure WHERE file_id=? AND dimension=?",
                [(int(f), d) for f, d, _s in rows],
            )
            conn.commit()
        finally:
            conn.close()
        return
    # Split-store routing: group rows by resolved database path so one batch
    # may span multiple dimensions without cross-file writes.
    grouped = {}
    for f, d, s in rows:
        grouped.setdefault(_sig_db_path(d), []).append((int(f), d, s))
    for path, group in grouped.items():
        conn = _connect(database_path=path, create_parent=True)
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO artifact_sig (file_id, dimension, signature, updated_at) VALUES (?,?,?,?)",
                [(f, d, s, ts) for f, d, s in group],
            )
            conn.executemany(
                "DELETE FROM artifact_failure WHERE file_id=? AND dimension=?",
                [(f, d) for f, d, _s in group],
            )
            conn.commit()
        finally:
            conn.close()


def get_signature(file_id: int, dimension: str):
    conn = _connect(dimension=dimension)
    try:
        row = conn.execute(
            "SELECT signature FROM artifact_sig WHERE file_id=? AND dimension=?",
            (int(file_id), dimension),
        ).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def _normalize_failure_row(row, ts):
    if isinstance(row, dict):
        return {
            'file_id': int(row['file_id']), 'dimension': row['dimension'], 'signature': row['signature'],
            'error_code': str(row['error_code']), 'failure_stage': row['failure_stage'],
            'failure_class': row['failure_class'], 'reason_key': row['reason_key'],
            'reason_text': row['reason_text'], 'retry_disposition': row['retry_disposition'],
            'declared_extension': row.get('declared_extension', ''),
            'observed_format': row.get('observed_format', 'unknown'),
            'observed_mime': row.get('observed_mime', 'application/octet-stream'),
            'first_failed_at': ts, 'last_attempt_at': ts,
            'diagnostic_version': int(row.get('diagnostic_version', 1)),
            'source_size': row.get('source_size'),
            'source_mtime_ns': row.get('source_mtime_ns'),
            'policy_signature': str(row.get('policy_signature', '')),
        }
    file_id, dimension, signature, error_code = row
    return {
        'file_id': int(file_id), 'dimension': dimension, 'signature': signature,
        'error_code': str(error_code), 'failure_stage': 'legacy', 'failure_class': 'unknown',
        'reason_key': 'legacy_detail_unavailable',
        'reason_text': 'Legacy failure record lacks a detailed diagnostic.',
        'retry_disposition': 'needs_reclassification', 'declared_extension': '',
        'observed_format': 'unknown', 'observed_mime': 'application/octet-stream',
        'first_failed_at': ts, 'last_attempt_at': ts, 'diagnostic_version': 0,
        'source_size': None, 'source_mtime_ns': None, 'policy_signature': '',
    }


def _write_failures_group(path, group):
    conn = _connect(database_path=path, create_parent=True)
    try:
        conn.executemany(
            """
            INSERT INTO artifact_failure (
                file_id, dimension, signature, error_code, updated_at, failure_stage,
                failure_class, reason_key, reason_text, retry_disposition,
                declared_extension, observed_format, observed_mime, attempt_count,
                first_failed_at, last_attempt_at, diagnostic_version
                , source_size, source_mtime_ns, policy_signature
            ) VALUES (
                :file_id, :dimension, :signature, :error_code, :last_attempt_at, :failure_stage,
                :failure_class, :reason_key, :reason_text, :retry_disposition,
                :declared_extension, :observed_format, :observed_mime, 1,
                :first_failed_at, :last_attempt_at, :diagnostic_version
                , :source_size, :source_mtime_ns, :policy_signature
            )
            ON CONFLICT(file_id, dimension) DO UPDATE SET
                signature=excluded.signature, error_code=excluded.error_code,
                updated_at=excluded.updated_at, failure_stage=excluded.failure_stage,
                failure_class=excluded.failure_class, reason_key=excluded.reason_key,
                reason_text=excluded.reason_text, retry_disposition=excluded.retry_disposition,
                declared_extension=excluded.declared_extension, observed_format=excluded.observed_format,
                observed_mime=excluded.observed_mime,
                attempt_count=CASE
                    WHEN artifact_failure.signature=excluded.signature
                     AND artifact_failure.error_code=excluded.error_code
                     AND COALESCE(artifact_failure.source_size,-1)=COALESCE(excluded.source_size,-1)
                     AND COALESCE(artifact_failure.source_mtime_ns,-1)=COALESCE(excluded.source_mtime_ns,-1)
                     AND artifact_failure.policy_signature=excluded.policy_signature
                    THEN artifact_failure.attempt_count + 1 ELSE 1 END,
                retry_disposition=CASE
                    WHEN excluded.retry_disposition IN ('retry_next_run','retry_on_next_run')
                     AND artifact_failure.signature=excluded.signature
                     AND artifact_failure.error_code=excluded.error_code
                     AND COALESCE(artifact_failure.source_size,-1)=COALESCE(excluded.source_size,-1)
                     AND COALESCE(artifact_failure.source_mtime_ns,-1)=COALESCE(excluded.source_mtime_ns,-1)
                     AND artifact_failure.policy_signature=excluded.policy_signature
                     AND artifact_failure.attempt_count >= 1
                    THEN 'manual_review_required'
                    ELSE excluded.retry_disposition END,
                first_failed_at=CASE
                    WHEN artifact_failure.signature=excluded.signature
                     AND artifact_failure.error_code=excluded.error_code
                     AND COALESCE(artifact_failure.source_size,-1)=COALESCE(excluded.source_size,-1)
                     AND COALESCE(artifact_failure.source_mtime_ns,-1)=COALESCE(excluded.source_mtime_ns,-1)
                     AND artifact_failure.policy_signature=excluded.policy_signature
                    THEN artifact_failure.first_failed_at ELSE excluded.first_failed_at END,
                last_attempt_at=excluded.last_attempt_at,
                diagnostic_version=excluded.diagnostic_version,
                source_size=excluded.source_size,
                source_mtime_ns=excluded.source_mtime_ns,
                policy_signature=excluded.policy_signature
            """,
            group,
        )
        conn.commit()
    finally:
        conn.close()


def record_failures_batch(rows, _ts: float = None):
    """Upsert structured current failure states without source paths or source content."""
    rows = list(rows)
    if not rows:
        return
    ts = _ts if _ts is not None else time.time()
    payloads = [_normalize_failure_row(row, ts) for row in rows]
    grouped = {}
    for payload in payloads:
        grouped.setdefault(_sig_db_path(payload["dimension"]), []).append(payload)
    for path, group in grouped.items():
        _write_failures_group(path, group)


def current_failure_file_ids(dimension: str, current_sig: str) -> set:
    """Return current source/config terminal failures that must be skipped on resume."""
    conn = _connect(dimension=dimension)
    try:
        return {
            row[0] for row in conn.execute(
                """SELECT file_id FROM artifact_failure
                   WHERE dimension=? AND signature=?
                     AND retry_disposition='skip_until_source_or_config_changes'
                     AND diagnostic_version >= 1""",
                (dimension, current_sig),
            )
        }
    finally:
        conn.close()


def current_nonretryable_failure_file_ids(
    dimension: str, current_sig: str, manual_policy_signature: str = None
) -> set:
    """Return terminal and twice-failed states excluded from automatic retries."""
    conn = _connect(dimension=dimension)
    try:
        if manual_policy_signature is not None:
            query = """SELECT file_id FROM artifact_failure
                       WHERE dimension=? AND signature=?
                         AND (retry_disposition='skip_until_source_or_config_changes'
                              OR (retry_disposition='manual_review_required'
                                  AND policy_signature=?))
                         AND diagnostic_version >= 1"""
            parameters = (dimension, current_sig, manual_policy_signature)
        else:
            query = """SELECT file_id FROM artifact_failure
                       WHERE dimension=? AND signature=?
                         AND retry_disposition IN (
                             'skip_until_source_or_config_changes', 'manual_review_required'
                         ) AND diagnostic_version >= 1"""
            parameters = (dimension, current_sig)
        return {
            int(row[0]) for row in conn.execute(query, parameters)
        }
    finally:
        conn.close()


def failure_file_ids_requiring_diagnosis(dimension: str, current_sig: str) -> set:
    """Return old states that must be retried once to obtain a precise diagnostic."""
    conn = _connect(dimension=dimension)
    try:
        return {
            row[0] for row in conn.execute(
                """SELECT file_id FROM artifact_failure
                   WHERE dimension=? AND signature=?
                     AND (diagnostic_version < 1
                          OR retry_disposition='needs_reclassification')""",
                (dimension, current_sig),
            )
        }
    finally:
        conn.close()


def current_failure_summary(dimension: str, current_sig: str) -> list:
    """Return path-free grouped current failure reasons for audits and UI clients."""
    conn = _connect(dimension=dimension)
    try:
        return [
            {
                'error_code': row[0], 'failure_stage': row[1], 'failure_class': row[2],
                'reason_key': row[3], 'reason_text': row[4], 'retry_disposition': row[5],
                'count': int(row[6]),
            }
            for row in conn.execute(
                """SELECT error_code, failure_stage, failure_class, reason_key, reason_text,
                          retry_disposition, COUNT(*)
                   FROM artifact_failure
                   WHERE dimension=? AND signature=?
                   GROUP BY error_code, failure_stage, failure_class, reason_key, reason_text,
                            retry_disposition
                   ORDER BY COUNT(*) DESC, reason_key""",
                (dimension, current_sig),
            )
        ]
    finally:
        conn.close()


def clear_signatures_for_file_ids(file_ids, dimensions=None):
    ids = [int(fid) for fid in (file_ids or [])]
    if not ids:
        return 0
    dims = list(dimensions) if dimensions else None
    # Determine the set of signature databases to touch: explicit dimensions
    # route through their split stores; dimensions=None means ALL stores
    # (split files plus the legacy consolidated db).
    if dims:
        paths = sorted({_sig_db_path(d) for d in dims})
    else:
        split_paths = set(getattr(config, "SIG_DB_PATHS", {}).values())
        split_paths.add(config.ARTIFACT_SIG_DB_PATH)
        paths = sorted(split_paths)
    deleted = 0
    for path in paths:
        conn = _connect(database_path=path, create_parent=True)
        try:
            for start in range(0, len(ids), 900):
                chunk = ids[start:start + 900]
                params = list(chunk)
                sql = "DELETE FROM artifact_sig WHERE file_id IN (%s)" % ",".join(
                    "?" for _ in chunk
                )
                if dims:
                    sql += " AND dimension IN (%s)" % ",".join("?" for _ in dims)
                    params.extend(dims)
                cur = conn.execute(sql, params)
                deleted += cur.rowcount if cur.rowcount is not None else 0
                failure_sql = "DELETE FROM artifact_failure WHERE file_id IN (%s)" % ",".join(
                    "?" for _ in chunk
                )
                failure_params = list(chunk)
                if dims:
                    failure_sql += " AND dimension IN (%s)" % ",".join("?" for _ in dims)
                    failure_params.extend(dims)
                conn.execute(failure_sql, failure_params)
            conn.commit()
        finally:
            conn.close()
    return deleted


def stale_file_ids(dimension: str, current_sig: str) -> list:
    """file_ids that HAVE a signature for `dimension` but it differs from current (STALE)."""
    conn = _connect(dimension=dimension)
    try:
        return [r[0] for r in conn.execute(
            "SELECT file_id FROM artifact_sig WHERE dimension=? AND signature!=?",
            (dimension, current_sig),
        ).fetchall()]
    finally:
        conn.close()


def current_file_ids(dimension: str, current_sig: str) -> set:
    """file_ids whose stored signature for `dimension` EQUALS current (i.e. CURRENT).
    Used by the 1d executor to find tag targets whose thumbnail is NOT yet current —
    those must be regenerated first (spec §7.0 cross-helper dependency)."""
    conn = _connect(dimension=dimension)
    try:
        return {r[0] for r in conn.execute(
            "SELECT file_id FROM artifact_sig WHERE dimension=? AND signature=?",
            (dimension, current_sig),
        ).fetchall()}
    finally:
        conn.close()


def current_file_ids_updated_since(
    dimension: str, current_sig: str, updated_since: float,
) -> set:
    """Current file IDs durably checkpointed since a forced rerun began."""
    conn = _connect(dimension=dimension)
    try:
        return {r[0] for r in conn.execute(
            "SELECT file_id FROM artifact_sig "
            "WHERE dimension=? AND signature=? AND updated_at>=?",
            (dimension, current_sig, float(updated_since)),
        ).fetchall()}
    finally:
        conn.close()


def present_file_ids(dimension: str) -> set:
    """file_ids that have ANY signature row for `dimension` (i.e. NOT missing)."""
    conn = _connect(dimension=dimension)
    try:
        return {r[0] for r in conn.execute(
            "SELECT file_id FROM artifact_sig WHERE dimension=?", (dimension,)
        ).fetchall()}
    finally:
        conn.close()


def count_by_signature(dimension: str, current_sig: str):
    """Return (current_count, stale_count) over files that HAVE a signature row for `dimension`.
    `missing` is computed by the caller as (universe_total - current - stale)."""
    conn = _connect(dimension=dimension)
    try:
        current = conn.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension=? AND signature=?",
            (dimension, current_sig),
        ).fetchone()[0]
        total = conn.execute(
            "SELECT COUNT(*) FROM artifact_sig WHERE dimension=?",
            (dimension,),
        ).fetchone()[0]
        return current, total - current
    finally:
        conn.close()
