# PURPOSE: "check impact" - per-dimension stale/missing/current counts (phase 1b), the backend for
#          the web conflict-check button. An indexed count over the signature store, never a decode.
# WHEN: read/extend when adding a processed dimension or wiring the impact UI.
# MAINTAIN: universe = non-excluded image files (file_type='image' AND is_excluded=0) for thumbnail/tags_wd/tags_ram.
# DO NOT: iterate per-file here; counts come from indexed SQL.
"""Convergence / impact computation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading

import config
from services import signature_store
from services import signatures

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_MEM_IMPACT_CACHE: dict[tuple, dict[str, int]] = {}
_DISK_CACHE_LOADED_PATHS: set[str] = set()


def _readonly_uri(path: str | os.PathLike) -> str:
    return Path(os.path.abspath(os.fspath(path))).as_uri() + "?mode=ro"


def db_file_fingerprint(path: str | None) -> tuple[int, int, int, int] | None:
    """Return `(mtime_ns, size, wal_mtime_ns, wal_size)` for a SQLite file without opening it."""
    if not path:
        return None
    abs_path = os.path.abspath(os.fspath(path))
    try:
        st = os.stat(abs_path)
        mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
    except OSError:
        mtime_ns, size = -1, -1
    try:
        wst = os.stat(abs_path + "-wal")
        wal_mtime_ns, wal_size = int(wst.st_mtime_ns), int(wst.st_size)
    except OSError:
        wal_mtime_ns, wal_size = -1, -1
    return (mtime_ns, size, wal_mtime_ns, wal_size)


def _impact_cache_json_path() -> str | None:
    override_dir = os.environ.get("AISMART_IMPACT_CACHE_DIR", "").strip()
    db_path = str(getattr(config, "DATABASE_PATH", "") or "").strip()
    if not override_dir:
        db_dir = getattr(config, "DATABASE_DIR", None)
        if not db_dir:
            if not db_path or db_path == ":memory:" or db_path.startswith("file::memory:"):
                return None
            db_dir = os.path.dirname(os.path.abspath(db_path))
        target_dir = os.path.abspath(str(db_dir))
    else:
        target_dir = os.path.abspath(override_dir)

    profile = (
        getattr(config, "DATABASE_PROFILE", None)
        or getattr(config, "CURRENT_PROFILE", None)
        or "default"
    )
    return os.path.join(target_dir, f"{profile}_impact_cache.json")


def _serialize_cache_key(key_tuple: tuple) -> str:
    return json.dumps(key_tuple, ensure_ascii=True, separators=(",", ":"))


def _load_disk_cache_if_needed(cache_path: str | None) -> dict[str, dict[str, int]]:
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        entries = payload.get("entries") if isinstance(payload, dict) else None
        if isinstance(entries, dict):
            return entries
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _save_disk_cache(cache_path: str | None, entries: dict[str, dict[str, int]]) -> None:
    if not cache_path:
        return
    if os.environ.get("AISMART_IMPACT_CACHE_READONLY", "").strip() == "1":
        return
    try:
        parent = os.path.dirname(cache_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Bound disk cache size to recent 256 entries per profile
        if len(entries) > 256:
            keep_keys = list(entries.keys())[-256:]
            entries = {k: entries[k] for k in keep_keys}
        tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "entries": entries}, fh, ensure_ascii=False)
        os.replace(tmp_path, cache_path)
    except OSError:
        try:
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def clear_impact_cache() -> None:
    with _CACHE_LOCK:
        _MEM_IMPACT_CACHE.clear()
        _DISK_CACHE_LOADED_PATHS.clear()


reset_for_tests = clear_impact_cache


def impact_for_dimension(dimension: str, current_sig: str, universe_ids, dep_current_ids=None) -> dict:
    """Split the universe into current / stale / missing for one dimension, RESTRICTED to the
    universe. Signature rows for files NOT in the universe (deleted files, or a wrong-file_type
    row such as a legacy video thumbnail sig) are excluded - exactly mirroring services/convergence,
    which only ever processes universe files. This keeps "stale" from being inflated by orphan rows.

    dep_current_ids: if this dimension DEPENDS on another (tags depend on the thumbnail), pass the
    set of file_ids whose dependency is CURRENT. A file then counts as CURRENT only if its OWN
    signature matches AND its dependency is current - so a tag built on a STALE thumbnail correctly
    shows as stale instead of falsely current (the cross-dimension consistency bug).

    Scale note: intersects signature rows with the universe id set (O(rows))."""
    universe = universe_ids if isinstance(universe_ids, (set, frozenset)) else set(universe_ids)
    total = len(universe)
    has = signature_store.present_file_ids(dimension) & universe          # files that have a row
    own_current = signature_store.current_file_ids(dimension, current_sig) & universe
    really_current = own_current & set(dep_current_ids) if dep_current_ids is not None else own_current
    current = len(really_current)
    stale = len(has - really_current)            # has a row but not (own-current AND dep-current)
    missing = max(0, total - len(has))
    return {"total": total, "current": current, "stale": stale, "missing": missing}


def _files_excluded_clause(conn) -> str:
    from sqlalchemy import text
    cols = {str(r[1]) for r in conn.execute(text("PRAGMA table_info(files)")).fetchall()}
    return " AND is_excluded=0" if "is_excluded" in cols else ""


def _image_ids() -> set:
    from models.database import get_engine
    from sqlalchemy import text
    eng = get_engine()
    with eng.connect() as conn:
        excl = _files_excluded_clause(conn)
        return {int(r[0]) for r in conn.execute(
            text(f"SELECT id FROM files WHERE file_type='image'{excl}")).fetchall()}


_DEFAULT_IMAGE_IDS = _image_ids
_DEFAULT_IMPACT_FOR_DIMENSION = impact_for_dimension


def _can_use_fast_sql_impact() -> str | None:
    """Return resolved `files_db` path when file-backed SQLite fast path is safe and unpatched."""
    db_path = str(getattr(config, "DATABASE_PATH", "") or "").strip()
    if not db_path or db_path == ":memory:" or db_path.startswith("file::memory:"):
        return None
    if _image_ids is not _DEFAULT_IMAGE_IDS or impact_for_dimension is not _DEFAULT_IMPACT_FOR_DIMENSION:
        return None
    if getattr(signature_store.present_file_ids, "__module__", "") != "services.signature_store":
        return None
    if getattr(signature_store.current_file_ids, "__module__", "") != "services.signature_store":
        return None
    abs_db = os.path.abspath(db_path)
    if not os.path.isfile(abs_db) or os.path.getsize(abs_db) == 0:
        return None
    return abs_db


def _inspect_files_universe_ro(files_db: str) -> dict | None:
    """Inspect `files` universe using covering B-tree index probes where possible."""
    conn = sqlite3.connect(_readonly_uri(files_db), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA query_only = ON")
        has_files_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='files' LIMIT 1"
        ).fetchone()
        if not has_files_tbl:
            return {
                "mode": "empty",
                "total_images": 0,
                "min_id": 0,
                "max_id": 0,
                "has_is_excluded": True,
                "non_universe_tuples": (),
            }

        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(files)").fetchall()}
        has_is_excluded = "is_excluded" in cols

        min_id, max_id = conn.execute("SELECT MIN(id), COALESCE(MAX(id), 0) FROM files").fetchone()
        if min_id is None or int(max_id) <= 0:
            return {
                "mode": "empty",
                "total_images": 0,
                "min_id": 0,
                "max_id": 0,
                "has_is_excluded": has_is_excluded,
                "non_universe_tuples": (),
            }

        min_id = int(min_id)
        max_id = int(max_id)
        total_rows = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])

        # Contiguous 1..max_id fast path (covers multi-million libraries with zero table scan!)
        if min_id == 1 and total_rows == max_id:
            distinct_fts = [
                r[0]
                for r in conn.execute(
                    """
                    WITH RECURSIVE distinct_ft(ft) AS (
                        SELECT MIN(file_type) FROM files
                        UNION ALL
                        SELECT (SELECT MIN(file_type) FROM files WHERE file_type > distinct_ft.ft)
                        FROM distinct_ft WHERE ft IS NOT NULL
                    )
                    SELECT ft FROM distinct_ft WHERE ft IS NOT NULL
                    """
                ).fetchall()
            ]
            non_img_est = int(
                conn.execute("SELECT COUNT(*) FROM files WHERE file_type IS NULL").fetchone()[0]
            )
            for ft in distinct_fts:
                if ft != "image":
                    non_img_est += int(
                        conn.execute("SELECT COUNT(*) FROM files WHERE file_type = ?", (ft,)).fetchone()[0]
                    )
            excl_gt = excl_lt = excl_null = 0
            if has_is_excluded:
                excl_gt = int(conn.execute("SELECT COUNT(*) FROM files WHERE is_excluded > 0").fetchone()[0])
                excl_lt = int(conn.execute("SELECT COUNT(*) FROM files WHERE is_excluded < 0").fetchone()[0])
                excl_null = int(conn.execute("SELECT COUNT(*) FROM files WHERE is_excluded IS NULL").fetchone()[0])

            if (non_img_est + excl_gt + excl_lt + excl_null) <= 100_000:
                non_ids: set[int] = set()
                if non_img_est > 0:
                    non_ids.update(
                        int(r[0]) for r in conn.execute("SELECT id FROM files WHERE file_type IS NULL")
                    )
                    for ft in distinct_fts:
                        if ft != "image":
                            non_ids.update(
                                int(r[0])
                                for r in conn.execute("SELECT id FROM files WHERE file_type = ?", (ft,))
                            )
                if has_is_excluded:
                    if excl_gt > 0:
                        non_ids.update(
                            int(r[0]) for r in conn.execute("SELECT id FROM files WHERE is_excluded > 0")
                        )
                    if excl_lt > 0:
                        non_ids.update(
                            int(r[0]) for r in conn.execute("SELECT id FROM files WHERE is_excluded < 0")
                        )
                    if excl_null > 0:
                        non_ids.update(
                            int(r[0]) for r in conn.execute("SELECT id FROM files WHERE is_excluded IS NULL")
                        )
                total_images = total_rows - len(non_ids)
                return {
                    "mode": "contiguous",
                    "total_images": total_images,
                    "min_id": min_id,
                    "max_id": max_id,
                    "has_is_excluded": has_is_excluded,
                    "non_universe_tuples": tuple((fid,) for fid in sorted(non_ids)),
                }

        excl_sql = " AND is_excluded = 0" if has_is_excluded else ""
        total_images = int(
            conn.execute(f"SELECT COUNT(*) FROM files WHERE file_type = 'image'{excl_sql}").fetchone()[0]
        )
        if total_images == 0:
            return {
                "mode": "empty",
                "total_images": 0,
                "min_id": min_id,
                "max_id": max_id,
                "has_is_excluded": has_is_excluded,
                "non_universe_tuples": (),
            }
        return {
            "mode": "join_files",
            "total_images": total_images,
            "min_id": min_id,
            "max_id": max_id,
            "has_is_excluded": has_is_excluded,
            "non_universe_tuples": (),
        }
    finally:
        conn.close()


def _sig_db_has_artifact_table(sig_db: str) -> bool:
    if not sig_db or not os.path.isfile(sig_db):
        return False
    try:
        if os.path.getsize(sig_db) == 0:
            return False
    except OSError:
        return False
    conn = sqlite3.connect(_readonly_uri(sig_db), uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA query_only = ON")
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='artifact_sig' LIMIT 1"
            ).fetchone()
            is not None
        )
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _quick_uniform_sig_state(conn: sqlite3.Connection, schema: str, dim: str, target_sig: str) -> str:
    """Classify a dimension's signature uniformity in O(log N) via `idx_sig_dim_sig` probes:
    - `'empty'`   : 0 rows exist for `dim`
    - `'all_cur'` : >=1 rows exist and 100% have `signature == target_sig`
    - `'all_old'` : >=1 rows exist and 0% have `signature == target_sig`
    - `'mixed'`   : both `target_sig` and other signatures exist
    """
    any_row = conn.execute(
        f"SELECT 1 FROM {schema}.artifact_sig WHERE dimension = ? LIMIT 1", (dim,)
    ).fetchone()
    if any_row is None:
        return "empty"
    has_cur = (
        conn.execute(
            f"SELECT 1 FROM {schema}.artifact_sig WHERE dimension = ? AND signature = ? LIMIT 1",
            (dim, target_sig),
        ).fetchone()
        is not None
    )
    has_lt = (
        conn.execute(
            f"SELECT 1 FROM {schema}.artifact_sig WHERE dimension = ? AND signature < ? LIMIT 1",
            (dim, target_sig),
        ).fetchone()
        is not None
    )
    has_gt = (
        conn.execute(
            f"SELECT 1 FROM {schema}.artifact_sig WHERE dimension = ? AND signature > ? LIMIT 1",
            (dim, target_sig),
        ).fetchone()
        is not None
    )
    has_null = (
        conn.execute(
            f"SELECT 1 FROM {schema}.artifact_sig WHERE dimension = ? AND signature IS NULL LIMIT 1",
            (dim,),
        ).fetchone()
        is not None
    )
    has_other = has_lt or has_gt or has_null
    if has_cur and not has_other:
        return "all_cur"
    if not has_cur and has_other:
        return "all_old"
    return "mixed"


def _compute_dim_contiguous(
    dim: str,
    cur_sig: str,
    sig_db: str,
    universe_info: dict,
    needs_thumb: bool,
    thumb_sig: str | None,
    thumb_sig_db: str | None,
) -> dict[str, int]:
    total_images = int(universe_info["total_images"])
    max_id = int(universe_info["max_id"])
    non_universe_tuples = universe_info["non_universe_tuples"]

    if total_images <= 0 or not _sig_db_has_artifact_table(sig_db):
        return {"total": total_images, "current": 0, "stale": 0, "missing": max(0, total_images)}

    sig_uri = _readonly_uri(sig_db)
    conn = sqlite3.connect(":memory:", uri=True, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))

        dim_state = _quick_uniform_sig_state(conn, "sigdb", dim, cur_sig)
        if dim_state == "empty":
            return {"total": total_images, "current": 0, "stale": 0, "missing": total_images}

        has_pk_s = (
            conn.execute(
                "SELECT 1 FROM sigdb.sqlite_master WHERE type='index' AND name='sqlite_autoindex_artifact_sig_1'"
            ).fetchone()
            is not None
        )
        is_large_dim = (
            conn.execute(
                "SELECT 1 FROM sigdb.artifact_sig WHERE dimension = ? LIMIT 1 OFFSET 20000",
                (dim,),
            ).fetchone()
            is not None
        )

        # Ultra-fast covering PK path when signature state is uniform (all_cur or all_old) and has_pk_s!
        if has_pk_s and dim_state in ("all_cur", "all_old"):
            if non_universe_tuples:
                conn.execute("CREATE TEMP TABLE non_img(id INTEGER PRIMARY KEY)")
                conn.executemany("INSERT INTO temp.non_img(id) VALUES (?)", non_universe_tuples)

            if not needs_thumb or dim_state == "all_old":
                ni_tot = 0
                if non_universe_tuples:
                    ni_tot = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM temp.non_img n "
                            "CROSS JOIN sigdb.artifact_sig s ON s.file_id = n.id AND s.dimension = ?",
                            (dim,),
                        ).fetchone()[0]
                    )
                if not is_large_dim:
                    in_range = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM sigdb.artifact_sig "
                            "WHERE dimension = ? AND file_id >= 1 AND file_id <= ?",
                            (dim, max_id),
                        ).fetchone()[0]
                    )
                else:
                    shards = min(12, max(1, (max_id + 199_999) // 200_000))
                    step = (max_id + shards - 1) // shards
                    ranges = [
                        (i * step + 1, min(max_id, (i + 1) * step))
                        for i in range(shards)
                        if i * step + 1 <= max_id
                    ]

                    def _pk_cnt(bounds: tuple[int, int]) -> int:
                        lo, hi = bounds
                        sc = sqlite3.connect(":memory:", uri=True, timeout=30)
                        try:
                            sc.execute("PRAGMA busy_timeout = 30000")
                            sc.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))
                            return int(
                                sc.execute(
                                    "SELECT COUNT(*) FROM sigdb.artifact_sig "
                                    "INDEXED BY sqlite_autoindex_artifact_sig_1 "
                                    "WHERE dimension = ? AND file_id >= ? AND file_id <= ?",
                                    (dim, lo, hi),
                                ).fetchone()[0]
                            )
                        finally:
                            sc.close()

                    with ThreadPoolExecutor(max_workers=len(ranges), thread_name_prefix="impact-pk1") as pool:
                        in_range = sum(pool.map(_pk_cnt, ranges))

                has_count = int(in_range) - int(ni_tot)
                current = has_count if dim_state == "all_cur" else 0
                stale = has_count - current
                missing = max(0, total_images - has_count)
                return {"total": total_images, "current": current, "stale": stale, "missing": missing}

            # Here dim_state == "all_cur" AND needs_thumb is True!
            if not thumb_sig_db or not _sig_db_has_artifact_table(thumb_sig_db):
                # Thumbnail DB missing -> current=0, compute has_count via PK scan
                ni_tot = (
                    int(
                        conn.execute(
                            "SELECT COUNT(*) FROM temp.non_img n "
                            "CROSS JOIN sigdb.artifact_sig s ON s.file_id = n.id AND s.dimension = ?",
                            (dim,),
                        ).fetchone()[0]
                    )
                    if non_universe_tuples
                    else 0
                )
                idx_clause = "INDEXED BY sqlite_autoindex_artifact_sig_1 " if is_large_dim else ""
                in_range = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM sigdb.artifact_sig {idx_clause}"
                        "WHERE dimension = ? AND file_id >= 1 AND file_id <= ?",
                        (dim, max_id),
                    ).fetchone()[0]
                )
                has_count = int(in_range) - int(ni_tot)
                return {
                    "total": total_images,
                    "current": 0,
                    "stale": has_count,
                    "missing": max(0, total_images - has_count),
                }

            tsig_uri = _readonly_uri(thumb_sig_db)
            conn.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))
            thumb_state = _quick_uniform_sig_state(conn, "tsig", "thumbnail", thumb_sig or "")
            has_pk_t = (
                conn.execute(
                    "SELECT 1 FROM tsig.sqlite_master WHERE type='index' AND name='sqlite_autoindex_artifact_sig_1'"
                ).fetchone()
                is not None
            )

            if thumb_state in ("empty", "all_old"):
                ni_tot = (
                    int(
                        conn.execute(
                            "SELECT COUNT(*) FROM temp.non_img n "
                            "CROSS JOIN sigdb.artifact_sig s ON s.file_id = n.id AND s.dimension = ?",
                            (dim,),
                        ).fetchone()[0]
                    )
                    if non_universe_tuples
                    else 0
                )
                idx_clause = "INDEXED BY sqlite_autoindex_artifact_sig_1 " if is_large_dim else ""
                in_range = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM sigdb.artifact_sig {idx_clause}"
                        "WHERE dimension = ? AND file_id >= 1 AND file_id <= ?",
                        (dim, max_id),
                    ).fetchone()[0]
                )
                has_count = int(in_range) - int(ni_tot)
                return {
                    "total": total_images,
                    "current": 0,
                    "stale": has_count,
                    "missing": max(0, total_images - has_count),
                }

            if thumb_state == "all_cur" and has_pk_t:
                ni_tot = ni_both = 0
                if non_universe_tuples:
                    ni_tot, ni_both = conn.execute(
                        """
                        SELECT
                            COUNT(*),
                            COALESCE(SUM(CASE WHEN t.file_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                        FROM temp.non_img n
                        CROSS JOIN sigdb.artifact_sig s
                          ON s.file_id = n.id AND s.dimension = ?
                        LEFT JOIN tsig.artifact_sig t
                          ON t.file_id = n.id AND t.dimension = 'thumbnail'
                        """,
                        (dim,),
                    ).fetchone()
                if not is_large_dim:
                    in_has, in_both = conn.execute(
                        """
                        SELECT
                            COUNT(*),
                            COALESCE(SUM(CASE WHEN t.file_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                        FROM sigdb.artifact_sig s
                        LEFT JOIN tsig.artifact_sig t INDEXED BY sqlite_autoindex_artifact_sig_1
                          ON t.file_id = s.file_id AND t.dimension = 'thumbnail'
                        WHERE s.dimension = ? AND s.file_id >= 1 AND s.file_id <= ?
                        """,
                        (dim, max_id),
                    ).fetchone()
                else:
                    shards = min(12, max(1, (max_id + 199_999) // 200_000))
                    step = (max_id + shards - 1) // shards
                    ranges = [
                        (i * step + 1, min(max_id, (i + 1) * step))
                        for i in range(shards)
                        if i * step + 1 <= max_id
                    ]

                    def _pk_join_cnt(bounds: tuple[int, int]) -> tuple[int, int]:
                        lo, hi = bounds
                        sc = sqlite3.connect(":memory:", uri=True, timeout=30)
                        try:
                            sc.execute("PRAGMA busy_timeout = 30000")
                            sc.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))
                            sc.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))
                            h, b = sc.execute(
                                """
                                SELECT
                                    COUNT(*),
                                    COALESCE(SUM(CASE WHEN t.file_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                                FROM sigdb.artifact_sig s INDEXED BY sqlite_autoindex_artifact_sig_1
                                LEFT JOIN tsig.artifact_sig t INDEXED BY sqlite_autoindex_artifact_sig_1
                                  ON t.file_id = s.file_id AND t.dimension = 'thumbnail'
                                WHERE s.dimension = ? AND s.file_id >= ? AND s.file_id <= ?
                                """,
                                (dim, lo, hi),
                            ).fetchone()
                            return int(h), int(b)
                        finally:
                            sc.close()

                    with ThreadPoolExecutor(max_workers=len(ranges), thread_name_prefix="impact-pk2") as pool:
                        parts = list(pool.map(_pk_join_cnt, ranges))
                    in_has = sum(p[0] for p in parts)
                    in_both = sum(p[1] for p in parts)

                has_count = int(in_has) - int(ni_tot)
                really_cur = int(in_both) - int(ni_both)
                stale = has_count - really_cur
                missing = max(0, total_images - has_count)
                return {"total": total_images, "current": really_cur, "stale": stale, "missing": missing}

        # General mixed-signature path (both current and stale signatures exist in sigdb or tsig):
        sig_groups = conn.execute(
            "SELECT signature, COUNT(*) FROM sigdb.artifact_sig WHERE dimension = ? GROUP BY signature",
            (dim,),
        ).fetchall()
        raw_total = sum(int(cnt) for _sig, cnt in sig_groups)
        if raw_total == 0:
            return {"total": total_images, "current": 0, "stale": 0, "missing": total_images}
        raw_own_cur = sum(int(cnt) for sig_val, cnt in sig_groups if sig_val == cur_sig)

        low_tot, low_cur = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN signature = ? THEN 1 ELSE 0 END), 0) "
            "FROM sigdb.artifact_sig WHERE file_id < 1 AND +dimension = ?",
            (cur_sig, dim),
        ).fetchone()
        high_tot, high_cur = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN signature = ? THEN 1 ELSE 0 END), 0) "
            "FROM sigdb.artifact_sig WHERE file_id > ? AND +dimension = ?",
            (cur_sig, max_id, dim),
        ).fetchone()

        ni_tot = ni_cur = 0
        if non_universe_tuples:
            conn.execute(
                "CREATE TEMP TABLE IF NOT EXISTS non_img(id INTEGER PRIMARY KEY)"
            )
            if conn.execute("SELECT 1 FROM temp.non_img LIMIT 1").fetchone() is None:
                conn.executemany("INSERT INTO temp.non_img(id) VALUES (?)", non_universe_tuples)
            ni_tot, ni_cur = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN s.signature = ? THEN 1 ELSE 0 END), 0) "
                "FROM temp.non_img n "
                "CROSS JOIN sigdb.artifact_sig s ON s.file_id = n.id AND s.dimension = ?",
                (cur_sig, dim),
            ).fetchone()

        has_count = int(raw_total) - int(low_tot) - int(high_tot) - int(ni_tot)
        own_cur_count = int(raw_own_cur) - int(low_cur) - int(high_cur) - int(ni_cur)

        if not needs_thumb:
            current = own_cur_count
            stale = has_count - current
            missing = max(0, total_images - has_count)
            return {"total": total_images, "current": current, "stale": stale, "missing": missing}

        if own_cur_count <= 0 or not thumb_sig_db or not _sig_db_has_artifact_table(thumb_sig_db):
            return {
                "total": total_images,
                "current": 0,
                "stale": has_count,
                "missing": max(0, total_images - has_count),
            }

        if "tsig_uri" not in locals():
            tsig_uri = _readonly_uri(thumb_sig_db)
            conn.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))

        thumb_groups = conn.execute(
            "SELECT signature, COUNT(*) FROM tsig.artifact_sig WHERE dimension = 'thumbnail' GROUP BY signature"
        ).fetchall()
        raw_thumb_total = sum(int(cnt) for _sig, cnt in thumb_groups)
        raw_thumb_cur = sum(int(cnt) for sig_val, cnt in thumb_groups if sig_val == thumb_sig)
        if raw_thumb_cur == 0:
            return {
                "total": total_images,
                "current": 0,
                "stale": has_count,
                "missing": max(0, total_images - has_count),
            }

        if raw_own_cur <= 50_000:
            if non_universe_tuples:
                really_cur = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM sigdb.artifact_sig s
                        CROSS JOIN tsig.artifact_sig t
                          ON t.file_id = s.file_id AND t.dimension = 'thumbnail' AND t.signature = ?
                        WHERE s.dimension = ? AND s.signature = ?
                          AND s.file_id >= 1 AND s.file_id <= ?
                          AND s.file_id NOT IN (SELECT id FROM temp.non_img)
                        """,
                        (thumb_sig, dim, cur_sig, max_id),
                    ).fetchone()[0]
                )
            else:
                really_cur = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM sigdb.artifact_sig s
                        CROSS JOIN tsig.artifact_sig t
                          ON t.file_id = s.file_id AND t.dimension = 'thumbnail' AND t.signature = ?
                        WHERE s.dimension = ? AND s.signature = ?
                          AND s.file_id >= 1 AND s.file_id <= ?
                        """,
                        (thumb_sig, dim, cur_sig, max_id),
                    ).fetchone()[0]
                )
            stale = has_count - really_cur
            missing = max(0, total_images - has_count)
            return {"total": total_images, "current": really_cur, "stale": stale, "missing": missing}

        all_dim_cur = raw_total == raw_own_cur
        all_thumb_cur = raw_thumb_total == raw_thumb_cur
        has_pk_t = (
            conn.execute(
                "SELECT 1 FROM tsig.sqlite_master WHERE type='index' AND name='sqlite_autoindex_artifact_sig_1'"
            ).fetchone()
            is not None
        )

        ni_both_cur = 0
        if non_universe_tuples:
            ni_both_cur = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM temp.non_img n
                    CROSS JOIN sigdb.artifact_sig s
                      ON s.file_id = n.id AND s.dimension = ? AND s.signature = ?
                    CROSS JOIN tsig.artifact_sig t
                      ON t.file_id = n.id AND t.dimension = 'thumbnail' AND t.signature = ?
                    """,
                    (dim, cur_sig, thumb_sig),
                ).fetchone()[0]
            )
    finally:
        conn.close()

    shards = min(12, max(1, (max_id + 199_999) // 200_000))
    step = (max_id + shards - 1) // shards
    ranges = [(i * step + 1, min(max_id, (i + 1) * step)) for i in range(shards) if i * step + 1 <= max_id]

    use_covering_pk = all_dim_cur and all_thumb_cur and has_pk_s and has_pk_t

    def _count_shard(bounds: tuple[int, int]) -> int:
        lo, hi = bounds
        sc = sqlite3.connect(":memory:", uri=True, timeout=30)
        try:
            sc.execute("PRAGMA busy_timeout = 30000")
            sc.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))
            sc.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))
            if use_covering_pk:
                return int(
                    sc.execute(
                        """
                        SELECT COUNT(*)
                        FROM sigdb.artifact_sig s INDEXED BY sqlite_autoindex_artifact_sig_1
                        JOIN tsig.artifact_sig t INDEXED BY sqlite_autoindex_artifact_sig_1
                          ON t.file_id = s.file_id AND t.dimension = 'thumbnail'
                        WHERE s.dimension = ? AND s.file_id >= ? AND s.file_id <= ?
                        """,
                        (dim, lo, hi),
                    ).fetchone()[0]
                )
            return int(
                sc.execute(
                    """
                    SELECT COUNT(*)
                    FROM sigdb.artifact_sig s
                    JOIN tsig.artifact_sig t
                      ON t.file_id = s.file_id AND t.dimension = 'thumbnail' AND t.signature = ?
                    WHERE +s.dimension = ? AND +s.signature = ?
                      AND s.file_id >= ? AND s.file_id <= ?
                    """,
                    (thumb_sig, dim, cur_sig, lo, hi),
                ).fetchone()[0]
            )
        finally:
            sc.close()

    if len(ranges) == 1:
        in_range_both = _count_shard(ranges[0])
    else:
        with ThreadPoolExecutor(max_workers=len(ranges), thread_name_prefix="impact-pk") as pool:
            in_range_both = sum(pool.map(_count_shard, ranges))

    really_cur = int(in_range_both) - int(ni_both_cur)
    stale = has_count - really_cur
    missing = max(0, total_images - has_count)
    return {"total": total_images, "current": really_cur, "stale": stale, "missing": missing}


def _compute_dim_join_files(
    dim: str,
    cur_sig: str,
    files_db: str,
    sig_db: str,
    universe_info: dict,
    needs_thumb: bool,
    thumb_sig: str | None,
    thumb_sig_db: str | None,
) -> dict[str, int]:
    total_images = int(universe_info["total_images"])
    min_id = int(universe_info["min_id"])
    max_id = int(universe_info["max_id"])
    excl_sql = " AND f.is_excluded = 0" if universe_info["has_is_excluded"] else ""

    if total_images <= 0 or not _sig_db_has_artifact_table(sig_db):
        return {"total": total_images, "current": 0, "stale": 0, "missing": max(0, total_images)}

    sig_uri = _readonly_uri(sig_db)
    files_uri = _readonly_uri(files_db)
    thumb_ready = bool(needs_thumb and thumb_sig_db and _sig_db_has_artifact_table(thumb_sig_db))
    tsig_uri = _readonly_uri(thumb_sig_db) if thumb_ready and thumb_sig_db else None

    probe = sqlite3.connect(":memory:", uri=True, timeout=30)
    try:
        probe.execute("PRAGMA busy_timeout = 30000")
        probe.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))
        raw_total = int(
            probe.execute("SELECT COUNT(*) FROM sigdb.artifact_sig WHERE dimension = ?", (dim,)).fetchone()[0]
        )
        if raw_total == 0:
            return {"total": total_images, "current": 0, "stale": 0, "missing": total_images}

        # Small/medium signature dimension: drive directly from idx_sig_dim_sig on sigdb
        if raw_total <= 100_000 or (max_id - min_id) <= 100_000:
            probe.execute("ATTACH DATABASE ? AS fdb", (files_uri,))
            if not needs_thumb:
                has_cnt, cur_cnt = probe.execute(
                    f"""
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN s.signature = ? THEN 1 ELSE 0 END), 0)
                    FROM sigdb.artifact_sig s
                    JOIN fdb.files f ON f.id = s.file_id
                    WHERE s.dimension = ?
                      AND f.file_type = 'image'{excl_sql}
                    """,
                    (cur_sig, dim),
                ).fetchone()
                has_count = int(has_cnt)
                current = int(cur_cnt)
            elif not tsig_uri:
                has_count = int(
                    probe.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM sigdb.artifact_sig s
                        JOIN fdb.files f ON f.id = s.file_id
                        WHERE s.dimension = ?
                          AND f.file_type = 'image'{excl_sql}
                        """,
                        (dim,),
                    ).fetchone()[0]
                )
                current = 0
            else:
                probe.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))
                has_cnt, cur_cnt = probe.execute(
                    f"""
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN s.signature = ? AND t.file_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                    FROM sigdb.artifact_sig s
                    JOIN fdb.files f ON f.id = s.file_id
                    LEFT JOIN tsig.artifact_sig t
                      ON t.file_id = s.file_id AND t.dimension = 'thumbnail' AND t.signature = ?
                    WHERE s.dimension = ?
                      AND f.file_type = 'image'{excl_sql}
                    """,
                    (cur_sig, thumb_sig, dim),
                ).fetchone()
                has_count = int(has_cnt)
                current = int(cur_cnt)

            stale = has_count - current
            missing = max(0, total_images - has_count)
            return {"total": total_images, "current": current, "stale": stale, "missing": missing}
    finally:
        probe.close()

    # Large non-contiguous DB (>100k sig rows and >100k ID span): range-shard [min_id..max_id] across threads
    span = max_id - min_id + 1
    shards = min(8, max(1, (span + 249_999) // 250_000))
    step = (span + shards - 1) // shards
    ranges = [
        (min_id + i * step, min(max_id, min_id + (i + 1) * step - 1))
        for i in range(shards)
        if min_id + i * step <= max_id
    ]

    def _eval_shard(bounds: tuple[int, int]) -> tuple[int, int]:
        lo, hi = bounds
        sc = sqlite3.connect(":memory:", uri=True, timeout=30)
        try:
            sc.execute("PRAGMA busy_timeout = 30000")
            sc.execute("ATTACH DATABASE ? AS sigdb", (sig_uri,))
            sc.execute("ATTACH DATABASE ? AS fdb", (files_uri,))
            if not needs_thumb:
                h, c = sc.execute(
                    f"""
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN s.signature = ? THEN 1 ELSE 0 END), 0)
                    FROM sigdb.artifact_sig s
                    JOIN fdb.files f ON f.id = s.file_id
                    WHERE +s.dimension = ?
                      AND s.file_id >= ? AND s.file_id <= ?
                      AND f.file_type = 'image'{excl_sql}
                    """,
                    (cur_sig, dim, lo, hi),
                ).fetchone()
                return int(h), int(c)
            if not tsig_uri:
                h = sc.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM sigdb.artifact_sig s
                    JOIN fdb.files f ON f.id = s.file_id
                    WHERE +s.dimension = ?
                      AND s.file_id >= ? AND s.file_id <= ?
                      AND f.file_type = 'image'{excl_sql}
                    """,
                    (dim, lo, hi),
                ).fetchone()[0]
                return int(h), 0
            sc.execute("ATTACH DATABASE ? AS tsig", (tsig_uri,))
            h, c = sc.execute(
                f"""
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN s.signature = ? AND t.file_id IS NOT NULL THEN 1 ELSE 0 END), 0)
                FROM sigdb.artifact_sig s
                JOIN fdb.files f ON f.id = s.file_id
                LEFT JOIN tsig.artifact_sig t
                  ON t.file_id = s.file_id AND t.dimension = 'thumbnail' AND t.signature = ?
                WHERE +s.dimension = ?
                  AND s.file_id >= ? AND s.file_id <= ?
                  AND f.file_type = 'image'{excl_sql}
                """,
                (cur_sig, thumb_sig, dim, lo, hi),
            ).fetchone()
            return int(h), int(c)
        finally:
            sc.close()

    with ThreadPoolExecutor(max_workers=len(ranges), thread_name_prefix="impact-join") as pool:
        parts = list(pool.map(_eval_shard, ranges))

    has_count = sum(p[0] for p in parts)
    current = sum(p[1] for p in parts)
    stale = has_count - current
    missing = max(0, total_images - has_count)
    return {"total": total_images, "current": current, "stale": stale, "missing": missing}


def _compute_impact_fast_sql(
    files_db: str,
    cur: dict[str, str],
    deps: dict[str, str],
) -> dict[str, dict]:
    files_fp = db_file_fingerprint(files_db)
    thumb_sig = cur.get("thumbnail")
    thumb_db = os.path.abspath(signature_store._sig_db_path("thumbnail"))
    thumb_fp = db_file_fingerprint(thumb_db)

    cache_path = _impact_cache_json_path()
    with _CACHE_LOCK:
        disk_entries = _load_disk_cache_if_needed(cache_path)
        if cache_path and cache_path not in _DISK_CACHE_LOADED_PATHS:
            _DISK_CACHE_LOADED_PATHS.add(cache_path)

    dim_keys: dict[str, tuple] = {}
    dim_meta: dict[str, tuple[str, bool, str | None, str | None]] = {}
    cached_results: dict[str, dict[str, int]] = {}

    for dim, sig in cur.items():
        sig_db = os.path.abspath(signature_store._sig_db_path(dim))
        sig_fp = db_file_fingerprint(sig_db)
        needs_thumb = deps.get(dim) == "thumbnail" and dim != "thumbnail"
        dep_fp = thumb_fp if needs_thumb else None
        dep_sig = thumb_sig if needs_thumb else None
        dep_db = thumb_db if needs_thumb else None

        key_tuple = (
            files_db,
            files_fp,
            sig_db,
            sig_fp,
            dep_db,
            dep_fp,
            dim,
            sig,
            dep_sig,
        )
        dim_keys[dim] = key_tuple
        dim_meta[dim] = (sig_db, needs_thumb, dep_sig, dep_db)

        with _CACHE_LOCK:
            mem_hit = _MEM_IMPACT_CACHE.get(key_tuple)
        if mem_hit is not None:
            cached_results[dim] = dict(mem_hit)
            continue

        ser_key = _serialize_cache_key(key_tuple)
        disk_hit = disk_entries.get(ser_key)
        if isinstance(disk_hit, dict) and {"total", "current", "stale", "missing"} <= set(disk_hit.keys()):
            normalized = {
                "total": int(disk_hit["total"]),
                "current": int(disk_hit["current"]),
                "stale": int(disk_hit["stale"]),
                "missing": int(disk_hit["missing"]),
            }
            with _CACHE_LOCK:
                _MEM_IMPACT_CACHE[key_tuple] = normalized
            cached_results[dim] = dict(normalized)

    missing_dims = [dim for dim in cur if dim not in cached_results]
    if missing_dims:
        universe_info = _inspect_files_universe_ro(files_db)
        mode = universe_info["mode"]
        total_images = int(universe_info["total_images"])

        def _run_one_dim(dim: str) -> tuple[str, dict[str, int]]:
            sig = cur[dim]
            sig_db, needs_thumb, dep_sig, dep_db = dim_meta[dim]
            if mode == "empty":
                counts = {"total": 0, "current": 0, "stale": 0, "missing": 0}
            elif mode == "contiguous":
                counts = _compute_dim_contiguous(
                    dim, sig, sig_db, universe_info, needs_thumb, dep_sig, dep_db
                )
            else:
                counts = _compute_dim_join_files(
                    dim, sig, files_db, sig_db, universe_info, needs_thumb, dep_sig, dep_db
                )
            return dim, counts

        if mode == "empty" or len(missing_dims) == 1:
            computed = dict(_run_one_dim(d) for d in missing_dims)
        else:
            with ThreadPoolExecutor(
                max_workers=min(8, len(missing_dims)),
                thread_name_prefix="gallery-impact",
            ) as pool:
                computed = dict(pool.map(_run_one_dim, missing_dims))

        post_files_fp = db_file_fingerprint(files_db)
        post_thumb_fp = db_file_fingerprint(thumb_db)
        with _CACHE_LOCK:
            for dim, counts in computed.items():
                key_tuple = dim_keys[dim]
                _MEM_IMPACT_CACHE[key_tuple] = dict(counts)
                disk_entries[_serialize_cache_key(key_tuple)] = dict(counts)
                sig_db, needs_thumb, dep_sig, dep_db = dim_meta[dim]
                post_key_tuple = (
                    files_db,
                    post_files_fp,
                    sig_db,
                    db_file_fingerprint(sig_db),
                    dep_db,
                    post_thumb_fp if needs_thumb else None,
                    dim,
                    cur[dim],
                    dep_sig,
                )
                if post_key_tuple != key_tuple:
                    _MEM_IMPACT_CACHE[post_key_tuple] = dict(counts)
                    disk_entries[_serialize_cache_key(post_key_tuple)] = dict(counts)
                cached_results[dim] = dict(counts)
            if total_images >= 0:
                _save_disk_cache(cache_path, disk_entries)

    out = {}
    for dim, sig in cur.items():
        out[dim] = {"signature": sig, **cached_results[dim]}
    return out


def compute_impact() -> dict:
    """{dimension: {signature, total, current, stale, missing}} against the current settings.
    A dependent dimension (tags -> thumbnail) is current only where its thumbnail is also current."""
    cur = signatures.current_signatures()
    deps = signatures.current_dependencies()

    fast_files_db = _can_use_fast_sql_impact()
    if fast_files_db is not None:
        try:
            return _compute_impact_fast_sql(fast_files_db, cur, deps)
        except Exception:
            logger.debug("fast SQLite compute_impact failed; falling back to Python set intersection", exc_info=True)

    universe = _image_ids()
    # files whose thumbnail is current - the dependency baseline for tag dimensions
    current_thumb = signature_store.current_file_ids("thumbnail", cur["thumbnail"]) & universe
    out = {}
    for dim, sig in cur.items():
        dep = deps.get(dim)
        dep_current = current_thumb if dep == "thumbnail" else None
        out[dim] = {"signature": sig, **impact_for_dimension(dim, sig, universe, dep_current)}
    return out


def backfill_signatures() -> dict:
    """One-time adoption: stamp EXISTING artifacts with the CURRENT signature, declaring the
    present state as the baseline. After this, only future param/model changes show as STALE.
    thumbnail = files with has_thumbnail=1; tags_wd/tags_ram = files with that source's rows.
    Returns the count stamped per dimension."""
    from models.database import get_engine
    from sqlalchemy import text
    cur = signatures.current_signatures()

    # Source of truth for "has a thumbnail" = the thumbnail BLOB store, NOT files.has_thumbnail
    # (that flag can be stale: thumbnails may exist while the flag reads 0).
    from services.thumb_store import make_thumbnail_key
    conn = sqlite3.connect(config.THUMBNAIL_DB_PATH, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        thumb_keys = {r[0] for r in conn.execute("SELECT key FROM thumbnails").fetchall()}
    finally:
        conn.close()
    eng = get_engine()
    with eng.connect() as econn:
        excl = _files_excluded_clause(econn)
        file_rows = econn.execute(
            text(f"SELECT id, relative_path FROM files WHERE file_type='image'{excl}")
        ).fetchall()
    thumb_ids = [fid for fid, rel in file_rows if rel and make_thumbnail_key(rel) in thumb_keys]
    signature_store.record_signatures_batch([(fid, "thumbnail", cur["thumbnail"]) for fid in thumb_ids])

    from services.tag_store import tag_store_path
    tag_ids = {}
    for source in ('wd', 'ram'):
        conn = sqlite3.connect(tag_store_path(source), timeout=30)
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            tag_ids[source] = [
                row[0] for row in conn.execute(
                    "SELECT DISTINCT file_id FROM file_tags WHERE source=?", (source,)
                ).fetchall()
            ]
        finally:
            conn.close()
    wd = tag_ids['wd']
    ram = tag_ids['ram']
    signature_store.record_signatures_batch([(f, "tags_wd", cur["tags_wd"]) for f in wd])
    signature_store.record_signatures_batch([(f, "tags_ram", cur["tags_ram"]) for f in ram])

    return {"thumbnail": len(thumb_ids), "tags_wd": len(wd), "tags_ram": len(ram)}
