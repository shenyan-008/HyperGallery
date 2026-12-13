# PURPOSE: Seal one immutable image-search Parquet/FAISS generation and purge superseded artifacts.
# WHEN: A transactional search feature stage has durably flushed and signatures are current.
# MAINTAIN: Verify exact IDs and hashes before pointer switch; make post-switch cleanup resumable and leak-free.
# DO NOT: Read source media or overwrite active vector/index artifacts before pointer switch.
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import logging
import os
import shutil
import stat
import struct
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from services import search_index_store
from services.search_feature_store import normalize_relative_path, preflight_publish_space, stage_path

logger = logging.getLogger(__name__)


class SearchArtifactPublishError(RuntimeError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_publish_memory():
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if os.name != "nt":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _id_digest_sorted_array(sorted_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    if sorted_ids.size:
        arr = np.ascontiguousarray(sorted_ids, dtype="<i8")
        view = memoryview(arr).cast("B")
        step = 8 * 1024 * 1024
        for offset in range(0, len(view), step):
            digest.update(view[offset : offset + step])
    return digest.hexdigest()


def _id_digest(values):
    if isinstance(values, np.ndarray):
        sorted_arr = np.sort(np.asarray(values, dtype="<i8"))
        return _id_digest_sorted_array(sorted_arr)
    if isinstance(values, (set, frozenset, list, tuple)):
        arr = np.fromiter((int(v) for v in values), dtype="<i8", count=len(values))
        arr.sort()
        return _id_digest_sorted_array(arr)
    arr = np.asarray([int(v) for v in values], dtype="<i8")
    arr.sort()
    return _id_digest_sorted_array(arr)


def _hook(callback, point):
    if callback is not None:
        callback(point)


def _safe_run_id(value):
    normalized = str(value or "")
    if not normalized or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in normalized):
        raise SearchArtifactPublishError("search run ID is not safe for artifact names")
    return normalized


def _expected_contract(expected_ids):
    if hasattr(expected_ids, "items"):
        paths = {
            int(file_id): normalize_relative_path(relative_path)
            for file_id, relative_path in expected_ids.items()
        }
        return set(paths), paths
    return {int(value) for value in expected_ids}, {}


def _active_sources(anchor, signature):
    anchor = Path(anchor)
    _pointer, manifest = search_index_store.load_current_manifest(anchor)
    sources = []
    selected = search_index_store.current_vector_store_path(anchor)
    if selected:
        sources.append(Path(selected))
    if manifest and not manifest.get("vector_store"):
        parts = Path(f"{anchor}.parts")
        for name in manifest.get("indexed_parts") or []:
            candidate = anchor if str(name) == anchor.name else parts / str(name)
            if candidate.is_file() and candidate not in sources:
                sources.append(candidate)
    if not manifest:
        parts = Path(f"{anchor}.parts")
        if anchor.is_file() and anchor not in sources:
            sources.append(anchor)
        if parts.is_dir():
            sources.extend(path for path in sorted(parts.glob("*.parquet")) if path not in sources)
    return sources


def _table(rows, signature, model_name):
    import pyarrow as pa

    return pa.table({
        "file_path": [row[1] for row in rows],
        "feature_vector": [row[2] for row in rows],
        "model_name": [model_name] * len(rows),
        "created_time": pa.array([datetime.now()] * len(rows), type=pa.timestamp("us")),
        "file_id": [row[0] for row in rows],
        "generation_signature": [signature] * len(rows),
    })


def _write_candidate(anchor, candidate, stage, expected_ids, expected_paths):
    import pyarrow.parquet as pq

    expected = {int(value) for value in expected_ids}
    staged_ids = set(stage.file_ids())
    unexpected_stage = staged_ids - expected
    if unexpected_stage:
        logger.info(
            "skipping %d staged search IDs no longer in expected universe",
            len(unexpected_stage),
        )
    writer = None
    seen = set()
    temporary = candidate.with_name(f"{candidate.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        for source_path in _active_sources(anchor, stage.generation_signature):
            parquet = pq.ParquetFile(source_path)
            required = {
                "file_path", "feature_vector", "model_name", "created_time",
                "file_id", "generation_signature",
            }
            if not required.issubset(parquet.schema_arrow.names):
                raise SearchArtifactPublishError(f"committed vector store schema is incomplete: {source_path}")
            for batch in parquet.iter_batches(batch_size=65536):
                payload = batch.to_pydict()
                selected = []
                for index, file_id in enumerate(payload["file_id"]):
                    if file_id is None:
                        continue
                    normalized = int(file_id)
                    if normalized not in expected or normalized in staged_ids:
                        continue
                    if str(payload["generation_signature"][index]) != stage.generation_signature:
                        continue
                    if normalized in seen:
                        raise SearchArtifactPublishError(f"duplicate predecessor search ID: {normalized}")
                    vector = bytes(payload["feature_vector"][index])
                    if len(vector) != stage.dimension * 4:
                        raise SearchArtifactPublishError(
                            f"predecessor vector dimension differs for file_id={normalized}"
                        )
                    selected.append((
                        normalized,
                        expected_paths.get(normalized, str(payload["file_path"][index])),
                        vector,
                    ))
                    seen.add(normalized)
                if selected:
                    table = _table(selected, stage.generation_signature, stage.generation_signature)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                    elif not table.schema.equals(writer.schema, check_metadata=False):
                        table = table.cast(writer.schema)
                    writer.write_table(table, row_group_size=65536)

        for rows in stage.iter_records(batch_size=65536):
            selected = []
            for file_id, relative_path, vector, vector_sha256 in rows:
                if file_id not in expected:
                    continue
                if file_id in seen:
                    raise SearchArtifactPublishError(f"duplicate staged search ID: {file_id}")
                if hashlib.sha256(vector).hexdigest() != vector_sha256:
                    raise SearchArtifactPublishError(f"staged vector digest differs for file_id={file_id}")
                selected.append((
                    file_id,
                    expected_paths.get(file_id, relative_path),
                    vector,
                ))
                seen.add(file_id)
            if selected:
                table = _table(selected, stage.generation_signature, stage.generation_signature)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                elif not table.schema.equals(writer.schema, check_metadata=False):
                    table = table.cast(writer.schema)
                writer.write_table(table, row_group_size=65536)
        if writer is None:
            raise SearchArtifactPublishError("no current search vectors are available for publication")
        writer.close()
        writer = None
        with temporary.open("rb+") as output:
            os.fsync(output.fileno())
        if seen != expected:
            raise SearchArtifactPublishError(
                f"published search ID set differs: actual={len(seen)} expected={len(expected)}"
            )
        os.replace(temporary, candidate)
    finally:
        if writer is not None:
            writer.close()
    return seen


def _audit_parquet(path, signature, expected_paths=None):
    import pyarrow.parquet as pq

    ids = set()
    rows = 0
    dimension = None
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        columns=["file_id", "file_path", "generation_signature", "feature_vector"],
        batch_size=65536,
    ):
        payload = batch.to_pydict()
        for file_id, file_path, row_signature, vector in zip(
            payload["file_id"], payload["file_path"],
            payload["generation_signature"], payload["feature_vector"]
        ):
            if file_id is None or vector is None or str(row_signature) != str(signature):
                raise SearchArtifactPublishError("published Parquet contains invalid signature or null rows")
            normalized = int(file_id)
            if normalized in ids:
                raise SearchArtifactPublishError(f"published Parquet contains duplicate ID: {normalized}")
            normalized_path = normalize_relative_path(file_path)
            if expected_paths is not None and expected_paths.get(normalized) != normalized_path:
                raise SearchArtifactPublishError(
                    f"published Parquet path differs for file_id={normalized}"
                )
            vector_dimension = len(bytes(vector)) // 4
            if len(bytes(vector)) % 4 or vector_dimension <= 0:
                raise SearchArtifactPublishError(f"published Parquet vector is invalid: {normalized}")
            if dimension is None:
                dimension = vector_dimension
            elif dimension != vector_dimension:
                raise SearchArtifactPublishError("published Parquet vector dimensions differ")
            ids.add(normalized)
            rows += 1
    return {"ids": ids, "rows": rows, "dimension": int(dimension or 0), "id_digest": _id_digest(ids)}


def _inspect_faiss_index(index, *, include_ids=True):
    import faiss

    if not hasattr(index, "id_map"):
        raise SearchArtifactPublishError("published FAISS index has no explicit ID map")
    raw_ids = np.asarray(faiss.vector_to_array(index.id_map), dtype="<i8")
    sorted_ids = np.sort(raw_ids)
    if sorted_ids.size > 1 and bool(np.any(sorted_ids[1:] == sorted_ids[:-1])):
        raise SearchArtifactPublishError("published FAISS index contains duplicate IDs")
    result = {
        "ids": set(int(value) for value in sorted_ids.tolist()) if include_ids else None,
        "rows": int(index.ntotal),
        "dimension": int(index.d),
        "id_digest": _id_digest_sorted_array(sorted_ids),
    }
    return result


def _read_faiss_index(path):
    import faiss

    with Path(path).open("rb") as source:
        reader = faiss.PyCallbackIOReader(lambda size: source.read(size))
        return faiss.read_index(reader)


def _write_faiss_index_atomic(index, index_path) -> str:
    import faiss

    last_digest = {"hex": ""}

    def write(tmp_path):
        digest = hashlib.sha256()

        def _sink(data):
            digest.update(data)
            return output.write(data)

        with open(tmp_path, "wb") as output:
            writer = faiss.PyCallbackIOWriter(_sink)
            faiss.write_index(index, writer)
        last_digest["hex"] = digest.hexdigest()

    search_index_store._atomic_replace(str(index_path), write)
    return last_digest["hex"]


def _try_incremental_faiss_append(
    index_root: Path,
    old_manifest: dict | None,
    stage,
    signature: str,
    expected_sorted: np.ndarray,
    expected_id_digest: str,
    index_path: Path,
    *,
    _capture_meta=None,
):
    """Append purely additive vectors to predecessor HNSW index without full rebuild."""
    import faiss

    if not old_manifest or not isinstance(old_manifest, dict):
        return None
    if str(old_manifest.get("generation_signature") or "") != str(signature):
        return None
    if str(old_manifest.get("index_type") or "") != "hnsw_l2_file_id":
        return None
    if int(old_manifest.get("dimension") or 0) != int(stage.dimension):
        return None
    old_index_name = str(old_manifest.get("index") or "")
    if not old_index_name:
        return None
    old_index_path = index_root / old_index_name
    if not old_index_path.is_file():
        return None

    from services.memory_guard import InsufficientMemoryError, check_memory_for_file
    check_memory_for_file("image_search_build", old_index_path, multiplier=1.2)

    old_index = None
    try:
        old_index = _read_faiss_index(old_index_path)
        if not hasattr(old_index, "id_map") or int(old_index.d) != int(stage.dimension):
            return None
        old_ids_sorted = np.sort(np.asarray(faiss.vector_to_array(old_index.id_map), dtype="<i8"))
        if old_ids_sorted.size != int(old_index.ntotal):
            return None
        if old_ids_sorted.size > 1 and bool(np.any(old_ids_sorted[1:] == old_ids_sorted[:-1])):
            return None
        old_digest = _id_digest_sorted_array(old_ids_sorted)
        if old_manifest.get("id_digest") and old_digest != old_manifest["id_digest"]:
            logger.info("incremental HNSW skipped: predecessor id_digest mismatch")
            return None

        # Must be strictly additive: every predecessor ID must remain in expected_sorted
        if old_ids_sorted.size > expected_sorted.size:
            return None
        if old_ids_sorted.size and not bool(
            np.all(np.isin(old_ids_sorted, expected_sorted, assume_unique=True))
        ):
            logger.info("incremental HNSW skipped: predecessor contains deleted IDs")
            return None

        # Predecessor IDs must not be overwritten by updated vectors in stage
        staged_ids_arr = np.asarray(stage.file_ids(), dtype="<i8")
        if staged_ids_arr.size and old_ids_sorted.size:
            if bool(np.any(np.isin(staged_ids_arr, old_ids_sorted, assume_unique=False))):
                logger.info("incremental HNSW skipped: stage overwrites existing predecessor IDs")
                return None

        new_mask = ~np.isin(expected_sorted, old_ids_sorted, assume_unique=True)
        new_ids_needed = set(int(v) for v in expected_sorted[new_mask].tolist())
        added_count = 0
        if new_ids_needed:
            for rows in stage.iter_records(batch_size=65536):
                batch_ids = []
                batch_vecs = []
                for file_id, _rel, vector, _sha in rows:
                    fid = int(file_id)
                    if fid not in new_ids_needed:
                        continue
                    batch_ids.append(fid)
                    batch_vecs.append(np.frombuffer(vector, dtype=np.float32))
                    new_ids_needed.remove(fid)
                if not batch_ids:
                    continue
                ids_arr = np.asarray(batch_ids, dtype=np.int64)
                vecs_arr = np.vstack(batch_vecs).astype(np.float32, copy=False)
                faiss.normalize_L2(vecs_arr)
                old_index.add_with_ids(vecs_arr, ids_arr)
                added_count += len(batch_ids)
                if not new_ids_needed:
                    break
        if new_ids_needed:
            logger.info(
                "incremental HNSW skipped: %d new IDs missing from stage",
                len(new_ids_needed),
            )
            return None

        in_memory_audit = _inspect_faiss_index(old_index, include_ids=False)
        if (
            in_memory_audit["rows"] != int(expected_sorted.size)
            or in_memory_audit["id_digest"] != expected_id_digest
        ):
            logger.info("incremental HNSW skipped: post-append audit mismatch")
            return None

        index_sha256 = _write_faiss_index_atomic(old_index, index_path)
        logger.info(
            "incremental HNSW append succeeded: reused=%d added=%d total=%d",
            int(old_ids_sorted.size),
            added_count,
            int(old_index.ntotal),
        )
        if isinstance(_capture_meta, dict):
            _capture_meta["faiss_audit"] = in_memory_audit
            _capture_meta["index_sha256"] = index_sha256
            _capture_meta["incremental_append"] = True
        return old_index
    except InsufficientMemoryError:
        raise
    except Exception as exc:
        logger.warning("incremental HNSW append failed, falling back to full rebuild: %s", exc)
        return None


def _configure_faiss_threads(faiss_mod) -> int:
    """Explicitly configure FAISS OpenMP threads so HNSW build saturates multi-core CPUs."""
    raw = str(os.environ.get("AISMART_FAISS_THREADS", "")).strip()
    try:
        threads = int(raw) if raw else max(1, os.cpu_count() or 1)
    except ValueError:
        threads = max(1, os.cpu_count() or 1)
    threads = max(1, threads)
    setter = getattr(faiss_mod, "omp_set_num_threads", None)
    if callable(setter):
        try:
            setter(threads)
        except Exception:
            pass
    return threads


def _hnsw_checkpoint_interval() -> int:
    raw = str(os.environ.get("AISMART_HNSW_CHECKPOINT_INTERVAL", "1000000")).strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 1_000_000


def _cleanup_hnsw_checkpoint(ckpt_index_path: Path, ckpt_meta_path: Path) -> None:
    for p in (ckpt_meta_path, ckpt_index_path):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _build_faiss(vector_store, signature, index_path, *, _capture_meta=None, skip_dup_set=False):
    from services.memory_guard import check_memory_for_file
    check_memory_for_file("image_search_build", vector_store, multiplier=1.5)
    import faiss
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    _configure_faiss_threads(faiss)
    ckpt_interval = _hnsw_checkpoint_interval()
    vector_store_path = Path(vector_store)
    vs_stat = vector_store_path.stat()
    vs_sig = {
        "vector_store_size": int(vs_stat.st_size),
        "vector_store_mtime_ns": int(vs_stat.st_mtime_ns),
        "signature": str(signature),
    }

    ckpt_index_path = Path(f"{index_path}.ckpt.faiss")
    ckpt_meta_path = Path(f"{index_path}.ckpt.json")

    index = None
    seen = None if skip_dup_set else set()
    resumed_batches = 0
    vectors_added_total = 0
    vectors_since_ckpt = 0
    resumed_from_checkpoint = False

    # Attempt crash-safe checkpoint resume if matching vector_store + signature checkpoint exists
    if ckpt_meta_path.is_file() and ckpt_index_path.is_file():
        try:
            ckpt_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
            if (
                isinstance(ckpt_meta, dict)
                and ckpt_meta.get("vector_store_size") == vs_sig["vector_store_size"]
                and ckpt_meta.get("vector_store_mtime_ns") == vs_sig["vector_store_mtime_ns"]
                and ckpt_meta.get("signature") == vs_sig["signature"]
                and int(ckpt_meta.get("batches_done", 0)) > 0
            ):
                loaded_index = _read_faiss_index(ckpt_index_path)
                if int(loaded_index.ntotal) == int(ckpt_meta.get("vectors_done", -1)):
                    index = loaded_index
                    resumed_batches = int(ckpt_meta["batches_done"])
                    vectors_added_total = int(loaded_index.ntotal)
                    resumed_from_checkpoint = True
                    if seen is not None:
                        ckpt_audit = _inspect_faiss_index(index, include_ids=True)
                        seen.update(int(v) for v in ckpt_audit.get("ids", ()))
                    logger.info(
                        "[search-build] Resumed HNSW build from checkpoint: %d vectors (%d batches)",
                        vectors_added_total,
                        resumed_batches,
                    )
        except Exception as exc:
            logger.warning("[search-build] Ignoring invalid HNSW checkpoint (%s), starting fresh", exc)
            _cleanup_hnsw_checkpoint(ckpt_index_path, ckpt_meta_path)

    parquet = pq.ParquetFile(vector_store)
    batch_idx = 0
    sig_str = str(signature)
    for batch in parquet.iter_batches(
        columns=["file_id", "generation_signature", "feature_vector"], batch_size=65536
    ):
        batch_idx += 1
        if batch_idx <= resumed_batches:
            del batch
            continue

        # Vectorized PyArrow filtering (eliminates per-row Python zip/dict overhead)
        col_fid = batch.column(0)
        col_sig = batch.column(1)
        col_vec = batch.column(2)
        sig_col_str = pc.cast(col_sig, pa.string()) if not pa.types.is_string(col_sig.type) and not pa.types.is_large_string(col_sig.type) else col_sig
        mask = pc.and_(
            pc.and_(pc.is_valid(col_fid), pc.is_valid(col_vec)),
            pc.equal(sig_col_str, sig_str),
        )
        filtered_fid = pc.filter(col_fid, mask)
        filtered_vec = pc.filter(col_vec, mask)
        del batch, col_fid, col_sig, col_vec, sig_col_str, mask

        n_rows = len(filtered_fid)
        if n_rows == 0:
            del filtered_fid, filtered_vec
            continue

        ids = filtered_fid.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if seen is not None:
            ids_list = ids.tolist()
            if any(value in seen for value in ids_list):
                raise SearchArtifactPublishError("candidate FAISS source contains duplicate IDs")
            seen.update(ids_list)

        raw_list = filtered_vec.to_pylist()
        del filtered_fid, filtered_vec
        first_len = len(raw_list[0])
        if first_len == 0 or first_len % 4 != 0:
            raise SearchArtifactPublishError("candidate FAISS source has invalid vector byte length")
        dim = first_len // 4
        if any(len(buf) != first_len for buf in raw_list):
            raise SearchArtifactPublishError("candidate FAISS source dimensions differ")
        vectors = np.frombuffer(b"".join(raw_list), dtype=np.float32).reshape(n_rows, dim).copy()
        del raw_list

        if index is None:
            index = search_index_store._new_hnsw(dim)
        if index.d != dim:
            raise SearchArtifactPublishError("candidate FAISS source dimensions differ")
        faiss.normalize_L2(vectors)
        index.add_with_ids(vectors, ids)
        vectors_added_total += n_rows
        vectors_since_ckpt += n_rows
        del vectors, ids

        if batch_idx % 8 == 0:
            pa.default_memory_pool().release_unused()

        if ckpt_interval > 0 and vectors_since_ckpt >= ckpt_interval:
            _write_faiss_index_atomic(index, ckpt_index_path)
            ckpt_tmp = Path(f"{ckpt_meta_path}.{os.getpid()}.tmp")
            ckpt_tmp.write_text(
                json.dumps(
                    {
                        **vs_sig,
                        "batches_done": batch_idx,
                        "vectors_done": vectors_added_total,
                        "dim": int(index.d),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.replace(ckpt_tmp, ckpt_meta_path)
            vectors_since_ckpt = 0
            logger.info(
                "[search-build] Saved HNSW checkpoint: %d vectors (%d batches)",
                vectors_added_total,
                batch_idx,
            )

    if index is None:
        raise SearchArtifactPublishError("candidate FAISS index has no vectors")

    in_memory_audit = _inspect_faiss_index(index, include_ids=not skip_dup_set)
    index_sha256 = _write_faiss_index_atomic(index, index_path)
    _cleanup_hnsw_checkpoint(ckpt_index_path, ckpt_meta_path)
    if isinstance(_capture_meta, dict):
        _capture_meta["faiss_audit"] = in_memory_audit
        _capture_meta["index_sha256"] = index_sha256
        _capture_meta["incremental_append"] = False
        _capture_meta["resumed_from_checkpoint"] = resumed_from_checkpoint
    return index


def _audit_faiss(path):
    index = _read_faiss_index(path)
    return _inspect_faiss_index(index)


def _stat_signature(path: Path) -> tuple[str, int, int]:
    st = Path(path).stat()
    return (str(Path(path).resolve()), int(st.st_size), int(st.st_mtime_ns))


def audit_current_generation(
    parquet_anchor,
    generation_signature,
    expected_paths=None,
    *,
    _verified_artifacts=None,
):
    pointer, manifest = search_index_store.load_current_manifest(
        parquet_anchor, generation_signature
    )
    if not pointer or not manifest:
        raise SearchArtifactPublishError("current search pointer or manifest is unavailable")
    vector_store = search_index_store.current_vector_store_path(
        parquet_anchor, generation_signature
    )
    index_name = str(manifest.get("index") or "")
    index_path = Path(search_index_store.index_dir(parquet_anchor)) / index_name
    if not vector_store or not index_path.is_file():
        raise SearchArtifactPublishError("current search vector or index artifact is unavailable")

    verified_match = False
    if isinstance(_verified_artifacts, dict):
        try:
            verified_match = (
                _verified_artifacts.get("vector_stat") == _stat_signature(Path(vector_store))
                and _verified_artifacts.get("index_stat") == _stat_signature(index_path)
            )
        except OSError:
            verified_match = False

    if verified_match:
        vec_sha = _verified_artifacts["vector_store_sha256"]
        idx_sha = _verified_artifacts["index_sha256"]
        if manifest.get("vector_store_sha256") and vec_sha != manifest["vector_store_sha256"]:
            raise SearchArtifactPublishError("current search vector store hash differs")
        if manifest.get("index_sha256") and idx_sha != manifest["index_sha256"]:
            raise SearchArtifactPublishError("current search index hash differs")
        parquet_audit = _verified_artifacts["parquet_audit"]
        faiss_audit = _verified_artifacts["faiss_audit"]
    else:
        if manifest.get("vector_store_sha256") and _sha256(vector_store) != manifest["vector_store_sha256"]:
            raise SearchArtifactPublishError("current search vector store hash differs")
        if manifest.get("index_sha256") and _sha256(index_path) != manifest["index_sha256"]:
            raise SearchArtifactPublishError("current search index hash differs")
        parquet_audit = _audit_parquet(
            vector_store, generation_signature,
            expected_paths=None if expected_paths is None else _expected_contract(expected_paths)[1],
        )
        faiss_audit = _audit_faiss(index_path)

    if parquet_audit.get("ids") is not None and faiss_audit.get("ids") is not None:
        if parquet_audit["ids"] != faiss_audit["ids"]:
            raise SearchArtifactPublishError("current Parquet and FAISS ID sets differ")
    elif (
        parquet_audit["rows"] != faiss_audit["rows"]
        or parquet_audit["id_digest"] != faiss_audit["id_digest"]
    ):
        raise SearchArtifactPublishError("current Parquet and FAISS ID sets differ")
    if parquet_audit["dimension"] != faiss_audit["dimension"]:
        raise SearchArtifactPublishError("current Parquet and FAISS dimensions differ")
    if int(manifest.get("vector_count", -1)) != parquet_audit["rows"]:
        raise SearchArtifactPublishError("current manifest vector count differs")
    if int(manifest.get("dimension", -1)) != parquet_audit["dimension"]:
        raise SearchArtifactPublishError("current manifest dimension differs")
    if manifest.get("id_digest") and manifest["id_digest"] != parquet_audit["id_digest"]:
        raise SearchArtifactPublishError("current manifest ID digest differs")
    return {
        "id_count": parquet_audit["rows"],
        "dimension": parquet_audit["dimension"],
        "id_digest": parquet_audit["id_digest"],
        "manifest": pointer["manifest"],
    }


def _cleanup_entries(anchor, stage_file, old_pointer, old_manifest, active_sources):
    anchor = Path(anchor)
    root = anchor.parent.resolve()
    candidates = []
    parts_dir = Path(f"{anchor}.parts")
    if parts_dir.is_dir():
        candidates.append(parts_dir)
    for source in active_sources:
        source = Path(source)
        if parts_dir in source.parents:
            continue
        candidates.append(source)
    if old_pointer and old_manifest:
        index_root = Path(search_index_store.index_dir(anchor))
        candidates.append(index_root / str(old_pointer.get("manifest") or ""))
        candidates.append(index_root / str(old_manifest.get("index") or ""))
    candidates.append(Path(stage_file))
    entries = []
    for source in candidates:
        if not source.exists():
            continue
        resolved = source.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise SearchArtifactPublishError(f"cleanup source escapes profile root: {source}") from exc
        if any(entry["source"] == relative.as_posix() for entry in entries):
            continue
        entries.append({
            "source": relative.as_posix(),
            "destination": (Path("artifacts") / relative).as_posix(),
        })
    return entries


def _write_cleanup(path, payload):
    search_index_store._write_json(str(path), payload)


def _audit_candidate_manifest(anchor, manifest, expected, expected_paths, signature):
    vector_store = Path(anchor).parent / str(manifest.get("vector_store") or "")
    index_path = Path(search_index_store.index_dir(anchor)) / str(manifest.get("index") or "")
    if not vector_store.is_file() or not index_path.is_file():
        raise SearchArtifactPublishError("prepared search candidate artifacts are unavailable")
    if _sha256(vector_store) != manifest.get("vector_store_sha256"):
        raise SearchArtifactPublishError("prepared search vector store hash differs")
    if _sha256(index_path) != manifest.get("index_sha256"):
        raise SearchArtifactPublishError("prepared search index hash differs")
    parquet_audit = _audit_parquet(
        vector_store, signature, expected_paths=expected_paths or None
    )
    faiss_audit = _audit_faiss(index_path)
    if parquet_audit["ids"] != expected or faiss_audit["ids"] != expected:
        raise SearchArtifactPublishError("prepared search candidate ID set differs")
    if parquet_audit["dimension"] != faiss_audit["dimension"]:
        raise SearchArtifactPublishError("prepared search candidate dimensions differ")
    return parquet_audit


def _recycle_unjournaled_candidates(anchor, run_id, candidates):
    existing = [Path(path) for path in candidates if Path(path).exists()]
    if not existing:
        return None
    root = Path(anchor).parent.resolve()
    orphan = root / ".gallery-recycle" / "search" / f"{run_id}-orphan-{time.time_ns()}"
    orphan.mkdir(parents=True)
    entries = []
    for source in existing:
        resolved = source.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise SearchArtifactPublishError(f"orphan candidate escapes profile root: {source}") from exc
        entries.append({
            "source": relative.as_posix(),
            "destination": (Path("artifacts") / relative).as_posix(),
        })
    journal = {"format": 1, "run_id": run_id, "status": "prepared", "entries": entries}
    search_index_store._write_json(str(orphan / "orphan.json"), journal)
    for entry in entries:
        source = root / Path(entry["source"])
        destination = orphan / Path(entry["destination"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
    journal["status"] = "complete"
    journal["completed_at"] = time.time()
    search_index_store._write_json(str(orphan / "orphan.json"), journal)
    return orphan


def _keep_search_recycle() -> bool:
    return os.environ.get("AISMART_KEEP_SEARCH_RECYCLE", "").strip() == "1"


def _rmtree_force(target: Path) -> None:
    if not target.exists():
        return

    def _onerror(func, path, _exc_info):
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            func(path)
        except OSError:
            pass

    shutil.rmtree(target, onerror=_onerror)


def _sweep_stale_search_temps(anchor: Path) -> None:
    parent = anchor.parent
    stem = anchor.stem
    if parent.is_dir():
        for tmp_file in parent.glob(f"{stem}*.tmp-*"):
            try:
                if tmp_file.is_dir() and not tmp_file.is_symlink():
                    _rmtree_force(tmp_file)
                elif tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)
            except OSError:
                pass
    idx_root = Path(search_index_store.index_dir(anchor))
    if idx_root.is_dir():
        for pattern in ("*.tmp-*", "*.tmp.*"):
            for tmp_file in idx_root.glob(pattern):
                try:
                    tmp_file.unlink(missing_ok=True)
                except OSError:
                    pass
    s_path = stage_path(anchor)
    if not s_path.exists():
        for suffix in ("-wal", "-shm"):
            try:
                Path(f"{s_path}{suffix}").unlink(missing_ok=True)
            except OSError:
                pass


def _purge_completed_recycle_dirs(anchor: Path, recycle_root: Path) -> None:
    if _keep_search_recycle():
        return
    if recycle_root.is_dir():
        for entry_dir in sorted(path for path in recycle_root.iterdir() if path.is_dir()):
            cleanup_path = entry_dir / "cleanup.json"
            orphan_path = entry_dir / "orphan.json"
            should_delete = False
            if cleanup_path.is_file():
                try:
                    data = json.loads(cleanup_path.read_text("utf-8"))
                    should_delete = data.get("status") == "complete"
                except (OSError, ValueError):
                    should_delete = False
            elif orphan_path.is_file():
                try:
                    data = json.loads(orphan_path.read_text("utf-8"))
                    should_delete = data.get("status") == "complete"
                except (OSError, ValueError):
                    should_delete = False
            if should_delete:
                _rmtree_force(entry_dir)
    _sweep_stale_search_temps(anchor)


def resume_pending_recycle(parquet_anchor, *, _verified_artifacts=None):
    anchor = Path(parquet_anchor)
    recycle_root = anchor.parent / ".gallery-recycle" / "search"
    if not recycle_root.is_dir():
        _sweep_stale_search_temps(anchor)
        return []
    completed = []
    for run_dir in sorted(path for path in recycle_root.iterdir() if path.is_dir()):
        cleanup_path = run_dir / "cleanup.json"
        try:
            cleanup = json.loads(cleanup_path.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if cleanup.get("status") == "complete":
            continue
        pointer, _manifest = search_index_store.load_current_manifest(
            anchor, cleanup.get("generation_signature")
        )
        if not pointer or pointer.get("manifest") != cleanup.get("new_manifest"):
            continue
        audit = audit_current_generation(
            anchor,
            cleanup["generation_signature"],
            _verified_artifacts=_verified_artifacts,
        )
        if (
            audit["id_count"] != int(cleanup.get("expected_count", -1))
            or audit["id_digest"] != cleanup.get("expected_id_digest")
        ):
            raise SearchArtifactPublishError("refusing recycle because current generation audit differs")
        moved = set(cleanup.get("moved") or [])
        for entry in cleanup.get("entries") or []:
            marker = entry["source"]
            source = anchor.parent / Path(entry["source"])
            destination = run_dir / Path(entry["destination"])
            if marker in moved:
                if not destination.exists() or source.exists():
                    raise SearchArtifactPublishError("recorded recycle move does not match filesystem")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.exists() and not destination.exists():
                os.replace(source, destination)
            elif source.exists() or not destination.exists():
                raise SearchArtifactPublishError(f"cannot resume recycle move for {entry['source']}")
            moved.add(marker)
            cleanup["status"] = "moving"
            cleanup["moved"] = sorted(moved)
            _write_cleanup(cleanup_path, cleanup)
        cleanup["status"] = "complete"
        cleanup["completed_at"] = time.time()
        _write_cleanup(cleanup_path, cleanup)
        completed.append(str(cleanup["run_id"]))
    _purge_completed_recycle_dirs(anchor, recycle_root)
    return completed


def publish_search_generation(parquet_anchor, stage, expected_ids, failure_hook=None, *, source_exceptions=None):
    anchor = Path(parquet_anchor)
    run_id = _safe_run_id(stage.run_id)
    signature = stage.generation_signature
    expected, expected_paths = _expected_contract(expected_ids)
    if not expected:
        raise SearchArtifactPublishError("expected search ID set is empty")
    omitted = {int(fid): str(reason) for fid, reason in (source_exceptions or {}).items()}
    if set(omitted) & expected:
        raise SearchArtifactPublishError('excluded search IDs must not be counted as indexed')
    if stage.quick_check() != "ok":
        raise SearchArtifactPublishError("search staging database quick_check failed")
    preflight_publish_space(anchor, len(expected), stage.dimension)

    old_pointer, old_manifest = search_index_store.load_current_manifest(anchor)
    active_sources = _active_sources(anchor, signature)
    index_root = Path(search_index_store.index_dir(anchor))
    index_root.mkdir(parents=True, exist_ok=True)
    vector_store = anchor.with_name(f"{anchor.stem}-{run_id}.parquet")
    index_name = f"index-{run_id}.faiss"
    index_path = index_root / index_name
    manifest_name = f"manifest-{run_id}.json"
    manifest_path = index_root / manifest_name
    recycle_dir = anchor.parent / ".gallery-recycle" / "search" / run_id
    prepared_manifest = None
    verified_artifacts = None
    if recycle_dir.exists():
        try:
            cleanup = json.loads((recycle_dir / "cleanup.json").read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise SearchArtifactPublishError(
                f"existing search recycle run is not resumable: {recycle_dir}"
            ) from exc
        if (
            cleanup.get("status") not in {"prepared", "moving"}
            or cleanup.get("new_manifest") != manifest_name
            or cleanup.get("generation_signature") != signature
        ):
            raise SearchArtifactPublishError(f"search recycle run conflicts: {recycle_dir}")
        try:
            prepared_manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise SearchArtifactPublishError("prepared search manifest is unavailable") from exc
        _audit_candidate_manifest(
            anchor, prepared_manifest, expected, expected_paths, signature
        )
    else:
        _recycle_unjournaled_candidates(
            anchor, run_id, (vector_store, index_path, manifest_path)
        )

    try:
        if prepared_manifest is None:
            written_ids = _write_candidate(
                anchor, vector_store, stage, expected, expected_paths
            )
            parquet_audit = _audit_parquet(
                vector_store, signature, expected_paths=expected_paths or None
            )
            if parquet_audit["ids"] != expected or written_ids != expected:
                raise SearchArtifactPublishError(
                    f"published search ID set differs: actual={len(parquet_audit['ids'])} expected={len(expected)}"
                )
            if parquet_audit["dimension"] != stage.dimension:
                raise SearchArtifactPublishError("published search vector dimension differs")
            expected_count = len(expected)
            expected_sorted = np.fromiter(expected, dtype="<i8", count=expected_count)
            expected_sorted.sort()
            expected_id_digest = _id_digest_sorted_array(expected_sorted)
            # Release multi-million-entry Python sets/dicts before FAISS HNSW allocation
            del written_ids
            parquet_audit["ids"] = None
            if isinstance(expected_paths, dict):
                expected_paths.clear()
            expected.clear()
            _release_publish_memory()

            faiss_capture = {}
            index = _try_incremental_faiss_append(
                index_root,
                old_manifest,
                stage,
                signature,
                expected_sorted,
                expected_id_digest,
                index_path,
                _capture_meta=faiss_capture,
            )
            if index is None:
                index = _build_faiss(
                    vector_store,
                    signature,
                    index_path,
                    _capture_meta=faiss_capture,
                    skip_dup_set=True,
                )
            del index
            del expected_sorted
            _release_publish_memory()
            faiss_audit = faiss_capture.get("faiss_audit") or _audit_faiss(index_path)
            if (
                faiss_audit["rows"] != expected_count
                or faiss_audit["id_digest"] != expected_id_digest
            ):
                raise SearchArtifactPublishError(
                    f"published FAISS ID set differs: actual={faiss_audit['rows']} expected={expected_count}"
                )
            vector_sha256 = _sha256(vector_store)
            index_sha256 = faiss_capture.get("index_sha256") or _sha256(index_path)
            manifest = {
                "format": 2,
                "run_id": run_id,
                "generation_signature": signature,
                "vector_store": vector_store.name,
                "vector_store_size": vector_store.stat().st_size,
                "vector_store_sha256": vector_sha256,
                "index": index_name,
                "index_size": index_path.stat().st_size,
                "index_sha256": index_sha256,
                "index_type": "hnsw_l2_file_id",
                "vector_count": expected_count,
                "dimension": stage.dimension,
                "id_digest": expected_id_digest,
                "published_at": time.time(),
                "predecessor_manifest": old_pointer.get("manifest") if old_pointer else None,
                "manifest_name": manifest_name,
            }
            if omitted:
                from collections import Counter
                manifest['source_excluded_count'] = len(omitted)
                manifest['source_exclusion_reasons'] = dict(Counter(omitted.values()))
                manifest['source_excluded_id_digest'] = _id_digest(omitted)
            search_index_store._write_json(str(manifest_path), manifest)
            verified_artifacts = {
                "vector_stat": _stat_signature(vector_store),
                "index_stat": _stat_signature(index_path),
                "vector_store_sha256": vector_sha256,
                "index_sha256": index_sha256,
                "parquet_audit": parquet_audit,
                "faiss_audit": faiss_audit,
            }
            _hook(failure_hook, "after_candidate")

            recycle_dir.mkdir(parents=True)
            if old_pointer:
                (recycle_dir / "current-before.json").write_text(
                    json.dumps(old_pointer, ensure_ascii=False, sort_keys=True), encoding="utf-8"
                )
            cleanup = {
                "format": 1,
                "run_id": run_id,
                "status": "prepared",
                "generation_signature": signature,
                "new_manifest": manifest_name,
                "expected_count": expected_count,
                "expected_id_digest": expected_id_digest,
                "entries": _cleanup_entries(
                    anchor, stage.path, old_pointer, old_manifest, active_sources
                ),
                "moved": [],
                "prepared_at": time.time(),
            }
            _write_cleanup(recycle_dir / "cleanup.json", cleanup)
        else:
            manifest = prepared_manifest
            expected_count = len(expected)
            expected_id_digest = _id_digest(expected)
        _hook(failure_hook, "before_pointer")
        search_index_store._write_json(str(Path(search_index_store.index_dir(anchor)) / "current.json"), {
            "format": 2,
            "generation_signature": signature,
            "manifest": manifest_name,
        })
        _hook(failure_hook, "after_pointer")
        audit = audit_current_generation(
            anchor,
            signature,
            expected_paths=expected_paths or None,
            _verified_artifacts=verified_artifacts,
        )
        if audit["id_count"] != expected_count or audit["id_digest"] != expected_id_digest:
            raise SearchArtifactPublishError("production reload audit differs after pointer switch")
    finally:
        stage.close()

    completed = resume_pending_recycle(anchor, _verified_artifacts=verified_artifacts)
    if run_id not in completed:
        raise SearchArtifactPublishError("search predecessor recycle did not complete")
    return manifest
