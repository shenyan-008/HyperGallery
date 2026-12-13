"""Parallel sharded builder & manifest helpers for Tag Directory Index v3.

Schema v3 partitions ``members`` and ``nodes`` by ``(source, tag_id % N)`` into
independent SQLite shard files under ``snapshot-<run_id>/``:

    snapshot-<run_id>/
        manifest.json
        shard-wd-0.sqlite ... shard-wd-3.sqlite
        shard-ram-0.sqlite ... shard-ram-11.sqlite
        shard-scene-0.sqlite ... shard-scene-3.sqlite
        shard-user-0.sqlite

Every read query in ``tag_directory_index`` targets a single ``(source, tag_id)``,
so every read opens exactly ONE small shard file with zero cross-shard joins.
During full backfill, independent worker processes build shards in parallel using
each tag store's covering index ``ix_file_tags_tag_conf(tag_id, file_id, confidence, rank)``
with zero redundant full-table scans, zero external sort for ``GROUP BY``, and
shard-level atomic checkpoint/resume.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any

logger = logging.getLogger(__name__)

SHARDED_SCHEMA_VERSION = 3
_TAG_ID_IN_CHUNK = 256


def compute_shard_map(
    source_paths: dict[str, Path],
    *,
    override_shards: int | None = None,
) -> dict[str, int]:
    """Choose adaptive shard counts per tag source based on source DB file size."""
    shard_map: dict[str, int] = {}
    for source, path in source_paths.items():
        if override_shards is not None and int(override_shards) > 0:
            shard_map[source] = max(1, min(32, int(override_shards)))
            continue
        try:
            size_bytes = path.stat().st_size if path.is_file() else 0
        except OSError:
            size_bytes = 0
        if size_bytes >= 100 * 1024**3:
            count = 32
        elif size_bytes >= 20 * 1024**3:
            count = 24
        elif size_bytes >= 4 * 1024**3:
            count = 4
        elif size_bytes >= 512 * 1024**2:
            count = 2
        else:
            count = 1
        shard_map[source] = count
    return shard_map


def shard_filename(source: str, shard_index: int) -> str:
    return f"shard-{source}-{int(shard_index)}.sqlite"


def resolve_shard_path(snapshot_dir: Path, shard_map: dict[str, int], source: str, tag_id: int) -> Path:
    count = max(1, int(shard_map.get(source, 1) or 1))
    return snapshot_dir / shard_filename(source, int(tag_id) % count)


def read_manifest(snapshot_dir: Path) -> dict[str, Any] | None:
    manifest_file = snapshot_dir / "manifest.json"
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return None
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _build_file_meta_db(files_db_path: Path, meta_db_path: Path) -> int:
    """Build a compact shared read-only file_meta + paths SQLite DB once for all shard workers."""
    from services import tag_directory_index as tdi

    tmp_path = Path(f"{meta_db_path}.tmp")
    for candidate in (tmp_path, meta_db_path):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass

    conn = sqlite3.connect(str(tmp_path), timeout=60)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-262144")
    conn.executescript(
        """
        CREATE TABLE paths (
            path_id INTEGER PRIMARY KEY,
            canonical_path TEXT NOT NULL UNIQUE,
            parent_path_id INTEGER,
            name TEXT NOT NULL
        );
        INSERT INTO paths(path_id,canonical_path,parent_path_id,name) VALUES(0,'',NULL,'');
        CREATE TABLE file_meta (
            file_id INTEGER PRIMARY KEY,
            leaf_path_id INTEGER NOT NULL,
            file_type TEXT NOT NULL,
            extension TEXT NOT NULL,
            month_key TEXT NOT NULL,
            is_excluded INTEGER NOT NULL
        );
        """
    )

    registry = tdi._PathRegistry(conn)
    dir_cache: dict[str, int] = {"": 0}
    files_conn = sqlite3.connect(files_db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    files_conn.execute("PRAGMA query_only=ON")
    total_files = 0
    try:
        cursor = files_conn.execute(
            "SELECT id, relative_path, file_type, extension, modified_time, is_excluded "
            "FROM files ORDER BY id"
        )
        while True:
            batch = cursor.fetchmany(100000)
            if not batch:
                break
            payload = []
            for fid, raw_path, file_type, extension, modified_time, excluded in batch:
                raw_s = raw_path or ""
                # Fast-path leaf directory lookup cached by raw parent string (53k dirs vs 4.58M files!)
                slash_pos = max(raw_s.rfind("\\"), raw_s.rfind("/"))
                raw_dir = raw_s[:slash_pos] if slash_pos > 0 else ""
                leaf_id = dir_cache.get(raw_dir)
                if leaf_id is None:
                    leaf_id = registry.ensure(tdi._canonical_path(raw_dir))
                    dir_cache[raw_dir] = leaf_id
                # Fast-path YYYY-MM extraction for standard ISO timestamps
                if isinstance(modified_time, str) and len(modified_time) >= 7 and modified_time[4] == "-":
                    mkey = modified_time[:7]
                else:
                    mkey = tdi._month_key(modified_time)
                payload.append((
                    int(fid),
                    leaf_id,
                    file_type or "",
                    (extension or "").lower(),
                    mkey,
                    1 if excluded is None else int(excluded),
                ))
            conn.executemany(
                "INSERT INTO file_meta(file_id,leaf_path_id,file_type,extension,month_key,is_excluded) "
                "VALUES(?,?,?,?,?,?)",
                payload,
            )
            total_files += len(payload)
        conn.commit()
    finally:
        files_conn.close()
        conn.close()

    os.replace(tmp_path, meta_db_path)
    return total_files


def _build_one_shard_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Subprocess worker: builds a single shard SQLite DB completely independently."""
    from services import tag_directory_index as tdi

    source = str(task["source"])
    shard_index = int(task["shard_index"])
    shard_count = int(task["shard_count"])
    src_db_path = Path(task["src_db_path"])
    meta_db_path = Path(task["meta_db_path"])
    shard_out_path = Path(task["shard_out_path"])
    identity = task["identity"]
    revision = str(task["revision"])
    profile = str(task["profile"])
    cache_kb = int(task["cache_kb"])
    tmp_dir = str(task["tmp_dir"])
    os.environ["TEMP"] = tmp_dir
    os.environ["TMP"] = tmp_dir

    # Crash-safe resume: if final shard file already exists and is ready, skip it.
    if shard_out_path.is_file():
        try:
            chk = sqlite3.connect(shard_out_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            try:
                row = chk.execute("SELECT state, revision FROM index_meta WHERE id=1").fetchone()
                if row and str(row[0]) == "ready" and str(row[1]) == revision:
                    m_cnt = int(chk.execute("SELECT COUNT(*) FROM members").fetchone()[0])
                    n_cnt = int(chk.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
                    return {
                        "source": source,
                        "shard_index": shard_index,
                        "members": m_cnt,
                        "nodes": n_cnt,
                        "elapsed_sec": 0.0,
                        "resumed": True,
                    }
            finally:
                chk.close()
        except sqlite3.Error:
            pass

    t0 = time.monotonic()
    tmp_shard = Path(f"{shard_out_path}.tmp")
    for stale in (tmp_shard, Path(f"{tmp_shard}-journal"), Path(f"{tmp_shard}-wal"), Path(f"{tmp_shard}-shm")):
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass

    # Query tag_ids belonging to this shard directly from the tiny `tags` table (0.1ms).
    tag_ids: list[int] = []
    has_file_tags = False
    if src_db_path.is_file():
        src_ro = sqlite3.connect(src_db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
        src_ro.execute("PRAGMA query_only=ON")
        try:
            has_file_tags = bool(src_ro.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_tags'"
            ).fetchone())
            has_tags = bool(src_ro.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tags'"
            ).fetchone())
            if has_file_tags and has_tags:
                tag_ids = [
                    int(r[0])
                    for r in src_ro.execute(
                        "SELECT id FROM tags WHERE (id % ?) = ? ORDER BY id",
                        (shard_count, shard_index),
                    ).fetchall()
                ]
            elif has_file_tags:
                tag_ids = [
                    int(r[0])
                    for r in src_ro.execute(
                        "SELECT DISTINCT tag_id FROM file_tags WHERE (tag_id % ?) = ? ORDER BY tag_id",
                        (shard_count, shard_index),
                    ).fetchall()
                ]
        finally:
            src_ro.close()

    conn = sqlite3.connect(str(tmp_shard), timeout=60)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute(f"PRAGMA cache_size={cache_kb}")
        tdi._configure_file_temp_store(conn)
        tdi._schema(conn, create_indexes=False)

        # Copy shared `paths` table once from file_meta.sqlite (~3MB, <30ms).
        conn.execute("ATTACH DATABASE ? AS _fm", (str(meta_db_path),))
        conn.execute("INSERT OR IGNORE INTO paths SELECT * FROM _fm.paths")
        conn.commit()

        inserted_members = 0
        if has_file_tags and tag_ids:
            conn.execute("ATTACH DATABASE ? AS _src", (str(src_db_path),))
            try:
                # Stream in sorted tag_id batches using covering index ix_file_tags_tag_conf(tag_id, file_id, ...):
                # zero full-table scan, zero external sort, 100% sequential PK append!
                for start in range(0, len(tag_ids), _TAG_ID_IN_CHUNK):
                    batch_tids = tag_ids[start:start + _TAG_ID_IN_CHUNK]
                    placeholders = ",".join("?" for _ in batch_tids)
                    cur = conn.execute(
                        "INSERT INTO members("
                        "source,tag_id,file_id,leaf_path_id,confidence,rank,"
                        "file_type,extension,month_key,is_excluded"
                        ") "
                        "SELECT "
                        "?, ft.tag_id, ft.file_id, fm.leaf_path_id, "
                        "MAX(COALESCE(ft.confidence, 0)), MIN(ft.rank), "
                        "fm.file_type, fm.extension, fm.month_key, fm.is_excluded "
                        "FROM _src.file_tags ft "
                        "JOIN _fm.file_meta fm ON fm.file_id = ft.file_id "
                        f"WHERE ft.tag_id IN ({placeholders}) "
                        "GROUP BY ft.tag_id, ft.file_id "
                        "ORDER BY ft.tag_id, ft.file_id",
                        (source, *batch_tids),
                    )
                    inserted_members += max(0, int(cur.rowcount or 0))
                conn.commit()
            finally:
                try:
                    conn.execute("DETACH DATABASE _src")
                except sqlite3.Error:
                    pass

        try:
            conn.execute("DETACH DATABASE _fm")
        except sqlite3.Error:
            pass

        node_count = tdi._build_nodes(conn)
        tdi._build_tag_months(conn)
        # Seed applied_changes for this shard's source
        gen = int((identity.get("source_generations") or {}).get(source, 0) or 0)
        conn.execute(
            "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
            (source, gen, int(task.get("max_change_id", 0) or 0)),
        )
        tdi._create_indexes(conn)

        now_iso = tdi._now_iso()
        conn.execute(
            "INSERT OR REPLACE INTO index_meta("
            "id,schema_version,profile,state,source_generations_json,"
            "source_revisions_json,files_revision_json,progress_json,revision,"
            "built_at,updated_at,error"
            ") VALUES(1,?,?,?,?,?,?,?,?,?,?,NULL)",
            (
                SHARDED_SCHEMA_VERSION,
                profile,
                "ready",
                json.dumps(identity.get("source_generations", {}), sort_keys=True),
                json.dumps(identity.get("source_revisions", {}), sort_keys=True),
                json.dumps(identity.get("files_revision", {}), sort_keys=True),
                json.dumps({"phase": "ready", "source": source, "shard_index": shard_index, "shard_count": shard_count}),
                revision,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")
    finally:
        conn.close()

    os.replace(tmp_shard, shard_out_path)
    return {
        "source": source,
        "shard_index": shard_index,
        "members": inserted_members,
        "nodes": int(node_count),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "resumed": False,
    }


def _read_max_change_ids(source_paths: dict[str, Path], source_generations: dict[str, int]) -> dict[str, int]:
    result: dict[str, int] = {}
    for source, path in source_paths.items():
        gen = int(source_generations.get(source, 0) or 0)
        max_cid = 0
        if path.is_file():
            try:
                c = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
                c.execute("PRAGMA query_only=ON")
                try:
                    has_tbl = c.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tag_store_changes'"
                    ).fetchone()
                    if has_tbl:
                        row = c.execute(
                            "SELECT COALESCE(MAX(id), 0) FROM tag_store_changes WHERE generation=?",
                            (gen,),
                        ).fetchone()
                        max_cid = int(row[0] or 0) if row else 0
                finally:
                    c.close()
            except sqlite3.Error:
                pass
        result[source] = max_cid
    return result


def build_sharded_full_index(
    *,
    run_id: str | None = None,
    resume: bool = False,
    force: bool = False,
    workers: int | None = None,
    override_shards: int | None = None,
    output_root: Path | None = None,
    publish_pointer: bool = True,
) -> dict[str, Any]:
    """Build a complete v3 sharded tag-directory index in parallel across CPU cores."""
    from services import file_directory_ledger, tag_directory_index as tdi, tag_store

    t_start = time.monotonic()
    cfg = tdi._config()
    file_directory_ledger.ensure_schema_path(cfg.DATABASE_PATH)
    run_id = tdi._safe_run_id(run_id or tdi._new_run_id("sharded"))
    root = Path(output_root).resolve() if output_root is not None else tdi.index_root().resolve()
    root.mkdir(parents=True, exist_ok=True)
    pending_dir = root / f"pending-{run_id}"
    snapshot_dir = root / f"snapshot-{run_id}"

    if force and not resume and pending_dir.exists():
        shutil.rmtree(pending_dir, ignore_errors=True)
    if not resume and pending_dir.exists():
        raise FileExistsError(f"pending sharded index already exists: {pending_dir}")
    if snapshot_dir.exists():
        raise FileExistsError(f"sharded snapshot already exists: {snapshot_dir}")
    pending_dir.mkdir(parents=True, exist_ok=True)

    identity = tdi._input_identity()
    revision = tdi._identity_key(identity)
    profile = tdi._profile_name()
    source_paths = tdi._source_paths()
    shard_map = compute_shard_map(source_paths, override_shards=override_shards)
    max_change_ids = _read_max_change_ids(source_paths, identity.get("source_generations", {}))

    # Step 1: Build shared file_meta.sqlite ONCE (~15-30s for 4.58M files)
    meta_db_path = pending_dir / "file_meta.sqlite"
    t_meta = time.monotonic()
    if not (resume and meta_db_path.is_file()):
        file_count = _build_file_meta_db(Path(cfg.DATABASE_PATH), meta_db_path)
    else:
        file_count = 0
    meta_sec = round(time.monotonic() - t_meta, 2)
    logger.info("[v3-sharded] file_meta ready (%d files in %.2fs)", file_count, meta_sec)

    # Step 2: Build all shards in parallel across ProcessPoolExecutor
    cpu_cnt = os.cpu_count() or 4
    total_shards = sum(shard_map.values())
    if workers is None:
        try:
            from services.memory_guard import get_sqlite_memory_profile
            tier = get_sqlite_memory_profile().get("tier", "high")
        except Exception:
            tier = "high"
        max_w = 4 if tier == "low" else (8 if tier == "medium" else min(16, max(2, cpu_cnt // 2)))
        cache_kb = -65536 if tier == "low" else (-131072 if tier == "medium" else -262144)
    else:
        max_w = max(1, min(32, int(workers)))
        cache_kb = -262144
    max_w = min(max_w, max(1, total_shards))

    tmp_dir = str(tdi._ensure_logs_tmp_dir())
    tasks: list[dict[str, Any]] = []
    # Schedule heaviest source (ram) first so long-pole shards start immediately
    ordered_sources = sorted(
        tag_store.TAG_STORE_SOURCES,
        key=lambda s: source_paths[s].stat().st_size if source_paths[s].is_file() else 0,
        reverse=True,
    )
    for source in ordered_sources:
        scount = shard_map[source]
        for sidx in range(scount):
            tasks.append({
                "source": source,
                "shard_index": sidx,
                "shard_count": scount,
                "src_db_path": str(source_paths[source].resolve()),
                "meta_db_path": str(meta_db_path),
                "shard_out_path": str(pending_dir / shard_filename(source, sidx)),
                "identity": identity,
                "revision": revision,
                "profile": profile,
                "cache_kb": cache_kb,
                "tmp_dir": tmp_dir,
                "max_change_id": max_change_ids.get(source, 0),
            })

    total_members = 0
    total_nodes = 0
    shard_reports: list[dict[str, Any]] = []
    if max_w <= 1 or len(tasks) <= 1:
        for task in tasks:
            rep = _build_one_shard_worker(task)
            shard_reports.append(rep)
            total_members += rep["members"]
            total_nodes += rep["nodes"]
    else:
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_build_one_shard_worker, task) for task in tasks]
            for fut in as_completed(futs):
                rep = fut.result()
                shard_reports.append(rep)
                total_members += rep["members"]
                total_nodes += rep["nodes"]
                logger.info(
                    "[v3-sharded] done %s#%d: members=%d nodes=%d in %.2fs%s",
                    rep["source"], rep["shard_index"], rep["members"], rep["nodes"],
                    rep["elapsed_sec"], " (resumed)" if rep.get("resumed") else "",
                )

    # Remove disposable file_meta.sqlite before publishing
    try:
        meta_db_path.unlink(missing_ok=True)
    except OSError:
        pass

    final_identity = tdi._input_identity()
    if final_identity != identity:
        raise tdi.TagDirectoryIndexStale("tag/files input changed during sharded full index build")
    final_revision = tdi._identity_key(final_identity)

    manifest = {
        "schema_version": SHARDED_SCHEMA_VERSION,
        "profile": profile,
        "state": "ready",
        "revision": final_revision,
        "shard_map": shard_map,
        "source_generations": final_identity.get("source_generations", {}),
        "source_revisions": final_identity.get("source_revisions", {}),
        "files_revision": final_identity.get("files_revision", {}),
        "members": total_members,
        "nodes": total_nodes,
        "built_at": tdi._now_iso(),
    }
    (pending_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    os.rename(pending_dir, snapshot_dir)

    if publish_pointer:
        pointer_payload = {
            "schema_version": SHARDED_SCHEMA_VERSION,
            "profile": profile,
            "database": snapshot_dir.name,
            "revision": final_revision,
            "shard_map": shard_map,
            "source_generations": final_identity.get("source_generations", {}),
            "published_at": tdi._now_iso(),
        }
        tdi._write_pointer(pointer_payload)
        tdi._purge_unreferenced_index_files(root, snapshot_dir.name)
        tdi._invalidate_directory_cache()

    elapsed_total = round(time.monotonic() - t_start, 2)
    return {
        "status": "ready",
        "schema_version": SHARDED_SCHEMA_VERSION,
        "run_id": run_id,
        "database": str(snapshot_dir),
        "shard_map": shard_map,
        "workers": max_w,
        "members": total_members,
        "nodes": total_nodes,
        "file_meta_sec": meta_sec,
        "elapsed_sec": elapsed_total,
        "revision": final_revision,
    }


def _write_manifest_atomic(snapshot_dir: Path, payload: dict[str, Any]) -> None:
    tmp = snapshot_dir / f"manifest.json.tmp-{os.getpid()}-{int(time.time() * 1000)}"
    encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with tmp.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, snapshot_dir / "manifest.json")


def _refresh_shard_has_children(conn: sqlite3.Connection, source: str, tag_ids: set[int]) -> None:
    if not tag_ids:
        return
    for tid in tag_ids:
        parents = {
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT parent_path_id FROM nodes WHERE source=? AND tag_id=? AND parent_path_id>0",
                (source, int(tid)),
            ).fetchall()
        }
        rows = conn.execute(
            "SELECT path_id, has_children FROM nodes WHERE source=? AND tag_id=?",
            (source, int(tid)),
        ).fetchall()
        for path_id, old_hc in rows:
            new_hc = 1 if int(path_id) in parents else 0
            if int(old_hc) != new_hc:
                conn.execute(
                    "UPDATE nodes SET has_children=? WHERE source=? AND tag_id=? AND path_id=?",
                    (new_hc, source, int(tid), int(path_id)),
                )


def update_sharded_index(
    snapshot: Any,
    *,
    sources: tuple[str, ...] | None = None,
    file_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Incrementally update only the touched v3 shards for changed files/tags (<50k files -> milliseconds)."""
    from collections import defaultdict
    from services import file_directory_ledger, tag_directory_index as tdi, tag_store

    snapshot_dir: Path = snapshot.path
    shard_map: dict[str, int] = dict(snapshot.shard_map or {})
    meta = read_manifest(snapshot_dir)
    if (
        not meta
        or int(meta.get("schema_version", 0)) != SHARDED_SCHEMA_VERSION
        or str(meta.get("profile")) != tdi._profile_name()
    ):
        return {"status": "needs_backfill", "available": False}

    selected = tuple(
        s for s in (sources or tag_store.TAG_STORE_SOURCES)
        if s in tag_store.TAG_STORE_SOURCES
    ) or tag_store.TAG_STORE_SOURCES
    explicit_ids = set(int(v) for v in (file_ids or set()) if int(v) > 0)
    start_stat_identity = tdi._input_stat_identity()

    applied = {
        s: int(v) for s, v in (meta.get("source_generations") or {}).items()
    }
    files_revision = meta.get("files_revision") or {}
    try:
        applied_files_generation = int(files_revision.get("generation"))
    except (TypeError, ValueError):
        return {"status": "needs_backfill", "available": False, "reason": "files_logical_revision_missing"}

    try:
        file_ids_from_ledger, _cur_fg, _file_cid, _file_cursors = (
            file_directory_ledger.read_changes(tdi._config().DATABASE_PATH, applied_files_generation)
        )
    except file_directory_ledger.FileDirectoryLedgerError as exc:
        return {"status": "needs_backfill", "available": False, "reason": str(exc)}

    changed_file_ids = set(file_ids_from_ledger) | explicit_ids
    if changed_file_ids:
        selected = tag_store.TAG_STORE_SOURCES

    if (
        not changed_file_ids
        and set(applied) == set(tag_store.TAG_STORE_SOURCES)
        and meta.get("source_revisions") == start_stat_identity.get("source_revisions")
        and meta.get("files_revision") == start_stat_identity.get("files_revision")
    ):
        current_generations = tdi._read_source_generations()
        if all(int(current_generations.get(s, 0)) == int(applied.get(s, 0)) for s in tag_store.TAG_STORE_SOURCES):
            return {
                "status": "unchanged",
                "available": True,
                "revision": str(meta.get("revision") or ""),
                "changed_tags": 0,
                "generations": current_generations,
            }

    source_change_plan: dict[str, tuple[set[int], set[int], int, int]] = {}
    union_changed_files: set[int] = set(changed_file_ids)
    for source in selected:
        s_changed_ids, s_changed_tag_ids, s_gen, s_cid, _cursors = tdi._read_changes(
            source, int(applied.get(source, 0)), include_cursors=True
        )
        merged = set(s_changed_ids) | set(changed_file_ids)
        union_changed_files.update(merged)
        source_change_plan[source] = (merged, s_changed_tag_ids, int(s_gen), int(s_cid))

    max_incremental_files = max(
        1, int(os.environ.get("AISMART_TAG_DIR_INCREMENTAL_MAX_FILES", "50000"))
    )
    if len(union_changed_files) > max_incremental_files:
        logger.info(
            "[v3-sharded] changed files (%d) exceed incremental threshold (%d); "
            "switching to parallel v3 sharded full rebuild",
            len(union_changed_files),
            max_incremental_files,
        )
        rebuilt = build_sharded_full_index(force=True, publish_pointer=True)
        return {
            **rebuilt,
            "available": rebuilt.get("status") == "ready",
            "switched_to_full_rebuild": True,
            "changed_files": len(union_changed_files),
        }

    total_changed_tags = 0
    touched_shards = 0
    for source in selected:
        merged_ids, _tag_ids, s_gen, s_cid = source_change_plan[source]
        if not merged_ids:
            continue
        scount = max(1, int(shard_map.get(source, 1) or 1))
        src_conn = tdi._open_incremental_source(source)
        try:
            all_new_rows = []
            for chunk in tdi._ids_chunks(sorted(merged_ids), size=2000):
                all_new_rows.extend(tdi._fetch_current_rows(source, chunk, connection=src_conn))
        finally:
            src_conn.close()

        new_by_shard: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in all_new_rows:
            new_by_shard[int(row["tag_id"]) % scount].append(row)

        id_list = sorted(merged_ids)
        for sidx in range(scount):
            shard_db = snapshot_dir / shard_filename(source, sidx)
            if not shard_db.is_file():
                continue
            conn = tdi._connect_index(shard_db, readonly=False)
            try:
                old_rows = []
                for chunk in tdi._ids_chunks(id_list, size=2000):
                    old_rows.extend(tdi._old_members(conn, source, chunk))
                shard_new = new_by_shard.get(sidx, [])
                if not old_rows and not shard_new:
                    continue

                conn.execute("BEGIN IMMEDIATE")
                registry = tdi._PathRegistry(conn)
                has_months = tdi._has_tag_months_table(conn)
                deltas: dict[tuple[int, int], int] = defaultdict(int)
                month_deltas: dict[tuple[int, str], int] = defaultdict(int)
                shard_changed_tags: set[int] = set()

                for row in old_rows:
                    tid = int(row["tag_id"])
                    shard_changed_tags.add(tid)
                    if not tdi._default_eligible(source, row["confidence"], row.get("rank"), row["is_excluded"]):
                        continue
                    for pid in registry.chain(int(row["leaf_path_id"])):
                        deltas[(tid, pid)] -= 1
                    if has_months:
                        month_deltas[(tid, str(row.get("month_key") or ""))] -= 1

                for row in shard_new:
                    tid = int(row["tag_id"])
                    shard_changed_tags.add(tid)
                    leaf_id = registry.ensure(tdi._leaf_directory(row["relative_path"]))
                    row["leaf_path_id"] = leaf_id
                    if not tdi._default_eligible(source, row["confidence"], row.get("rank"), row["is_excluded"]):
                        continue
                    for pid in registry.chain(leaf_id):
                        deltas[(tid, pid)] += 1
                    if has_months:
                        month_deltas[(tid, str(row.get("month_key") or ""))] += 1

                for chunk in tdi._ids_chunks(id_list, size=2000):
                    ph = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"DELETE FROM members WHERE source=? AND file_id IN ({ph})",
                        (source, *chunk),
                    )
                if shard_new:
                    tdi._insert_members(conn, registry, shard_new)
                for (tid, pid), d in deltas.items():
                    tdi._apply_node_delta(conn, registry, source, tid, pid, d)
                _refresh_shard_has_children(conn, source, shard_changed_tags)
                if has_months and month_deltas:
                    for (tid, mkey), md in month_deltas.items():
                        tdi._apply_month_delta(conn, source, tid, mkey, md)
                conn.execute(
                    "INSERT OR REPLACE INTO applied_changes(source,generation,change_id) VALUES(?,?,?)",
                    (source, s_gen, s_cid),
                )
                conn.commit()
                total_changed_tags += len(shard_changed_tags)
                touched_shards += 1
            finally:
                conn.close()

    final_identity = tdi._input_identity()
    final_revision = tdi._identity_key(final_identity)
    updated_manifest = dict(meta)
    updated_manifest.update({
        "state": "ready",
        "revision": final_revision,
        "source_generations": final_identity.get("source_generations", {}),
        "source_revisions": final_identity.get("source_revisions", {}),
        "files_revision": final_identity.get("files_revision", {}),
        "updated_at": tdi._now_iso(),
    })
    _write_manifest_atomic(snapshot_dir, updated_manifest)
    tdi._write_pointer({
        "schema_version": SHARDED_SCHEMA_VERSION,
        "profile": tdi._profile_name(),
        "database": snapshot_dir.name,
        "revision": final_revision,
        "shard_map": shard_map,
        "source_generations": final_identity.get("source_generations", {}),
        "published_at": tdi._now_iso(),
    })
    tdi._invalidate_directory_cache()
    return {
        "status": "updated",
        "available": True,
        "schema_version": SHARDED_SCHEMA_VERSION,
        "revision": final_revision,
        "changed_files": len(union_changed_files),
        "changed_tags": total_changed_tags,
        "touched_shards": touched_shards,
        "generations": final_identity.get("source_generations", {}),
    }
