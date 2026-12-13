# PURPOSE: Stream durable search feature parts into crash-resumable FAISS snapshots.
# WHEN: Use after a read-once search feature build or when loading an image-search index.
# MAINTAIN: Publish an immutable FAISS snapshot before atomically switching the manifest pointer.
# DO NOT: Load all feature parts into pandas or re-encode source images during index recovery.
"""Crash-resumable, streaming FAISS persistence for image search."""

import json
import logging
import os
import time
from pathlib import Path, PurePath

import numpy as np

from config import HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M

logger = logging.getLogger(__name__)
DEDUPE_POLICY = "latest_part_wins_v1"


def index_dir(parquet_path):
    return f"{parquet_path}.index"


def _pointer_path(parquet_path):
    return os.path.join(index_dir(parquet_path), "current.json")


def _atomic_replace(path, write):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp-{os.getpid()}-{time.time_ns()}"
    try:
        write(tmp_path)
        with open(tmp_path, "rb+") as output:
            os.fsync(output.fileno())
        os.replace(tmp_path, path)
        try:
            directory = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        except OSError:
            directory = None
        if directory is not None:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except Exception:
        # Keep an unpublished temporary artifact for post-crash diagnosis; never delete it here.
        raise


def _write_json(path, payload):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    def _write(tmp):
        with open(tmp, "wb") as output:
            output.write(encoded)
    _atomic_replace(path, _write)


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as source:
            return json.load(source)
    except (OSError, ValueError) as exc:
        logger.warning("search index manifest unavailable %s: %s", path, exc)
        return None


def _safe_file_name(value):
    name = str(value or "")
    path = PurePath(name)
    if not name or path.name != name or name in {".", ".."}:
        return None
    return name


def load_current_manifest(parquet_path, generation_signature=None):
    """Return a validated pointer/manifest pair without loading FAISS."""
    pointer = _read_json(_pointer_path(parquet_path))
    if not pointer:
        return None, None
    pointer_signature = str(pointer.get("generation_signature") or "")
    if generation_signature is not None and pointer_signature != str(generation_signature):
        return None, None
    manifest_name = _safe_file_name(pointer.get("manifest"))
    if not manifest_name:
        return None, None
    manifest = _read_json(os.path.join(index_dir(parquet_path), manifest_name))
    if not manifest or str(manifest.get("generation_signature") or "") != pointer_signature:
        return None, None
    if not _safe_file_name(manifest.get("index")):
        return None, None
    vector_store = manifest.get("vector_store")
    if vector_store is not None and not _safe_file_name(vector_store):
        return None, None
    return pointer, manifest


def current_vector_store_path(parquet_path, generation_signature=None):
    """Resolve the immutable vector store selected by the current manifest."""
    _pointer, manifest = load_current_manifest(parquet_path, generation_signature)
    if manifest:
        name = _safe_file_name(manifest.get("vector_store"))
        if name:
            candidate = Path(parquet_path).parent / name
            if candidate.is_file():
                return str(candidate)
    anchor = Path(parquet_path)
    if anchor.is_file():
        return str(anchor)
    return None


def load_current_index(parquet_path, generation_signature):
    """Return the current matching durable index, or ``(None, None)``."""
    _pointer, manifest = load_current_manifest(parquet_path, generation_signature)
    if not manifest:
        return None, None
    root = index_dir(parquet_path)
    index_name = _safe_file_name(manifest.get("index"))
    index_path = os.path.join(root, index_name)
    from services.memory_guard import InsufficientMemoryError, check_memory_for_file
    check_memory_for_file("image_search_index", index_path, multiplier=1.15)
    try:
        import faiss
        with open(index_path, "rb") as source:
            reader = faiss.PyCallbackIOReader(lambda size: source.read(size))
            index = faiss.read_index(reader)
        inner = getattr(index, "index", index)
        if hasattr(inner, "hnsw"):
            inner.hnsw.efSearch = HNSW_EF_SEARCH
        return index, manifest
    except InsufficientMemoryError:
        raise
    except Exception as exc:
        logger.warning("search index snapshot unavailable: %s", exc)
        return None, None


def _new_hnsw(dim):
    import faiss

    base = faiss.IndexHNSWFlat(int(dim), HNSW_M)
    base.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    base.hnsw.efSearch = HNSW_EF_SEARCH
    return faiss.IndexIDMap2(base)


def _part_paths(parquet_path):
    from services.image_search import _feature_part_paths
    return _feature_part_paths(parquet_path)


def _index_ids(index):
    import faiss

    if index is None:
        return []
    return faiss.vector_to_array(index.id_map).astype(np.int64, copy=False).tolist()


def _part_ids(part_path, generation_signature):
    import pyarrow.parquet as pq

    result = set()
    parquet_file = pq.ParquetFile(part_path)
    for batch in parquet_file.iter_batches(
        columns=["file_id", "generation_signature"], batch_size=65536
    ):
        payload = batch.to_pydict()
        result.update(
            int(file_id)
            for file_id, signature in zip(
                payload["file_id"], payload["generation_signature"]
            )
            if file_id is not None and str(signature) == str(generation_signature)
        )
    return result


def _add_part(index, part_path, generation_signature, seen_ids=None):
    import faiss
    import pyarrow.parquet as pq

    added = 0
    parquet_file = pq.ParquetFile(part_path)
    for batch in parquet_file.iter_batches(
        columns=["file_id", "generation_signature", "feature_vector"], batch_size=65536
    ):
        payload = batch.to_pydict()
        rows = []
        for file_id, signature, vector in zip(
            payload["file_id"], payload["generation_signature"], payload["feature_vector"]
        ):
            if file_id is None or str(signature) != str(generation_signature) or vector is None:
                continue
            file_id = int(file_id)
            if seen_ids is not None and file_id in seen_ids:
                continue
            rows.append((file_id, vector))
            if seen_ids is not None:
                seen_ids.add(file_id)
        if not rows:
            continue
        ids = np.asarray([item[0] for item in rows], dtype=np.int64)
        vectors = np.vstack([
            np.frombuffer(item[1], dtype=np.float32)
            if isinstance(item[1], (bytes, bytearray, memoryview))
            else np.asarray(item[1], dtype=np.float32)
            for item in rows
        ]).astype(np.float32, copy=False)
        if vectors.ndim != 2 or vectors.shape[0] != ids.shape[0]:
            raise RuntimeError(f"invalid search feature rows in {part_path}")
        if index is None:
            index = _new_hnsw(vectors.shape[1])
        if index.d != vectors.shape[1]:
            raise RuntimeError(
                f"search feature dimension mismatch: index={index.d}, part={vectors.shape[1]}"
            )
        faiss.normalize_L2(vectors)
        index.add_with_ids(vectors, ids)
        added += len(ids)
    return index, added


def _publish_snapshot(parquet_path, generation_signature, index, indexed_parts):
    import faiss

    root = index_dir(parquet_path)
    os.makedirs(root, exist_ok=True)
    version = f"{int(time.time() * 1000)}-{time.time_ns()}"
    index_name = f"index-{version}.faiss"
    manifest_name = f"manifest-{version}.json"
    index_path = os.path.join(root, index_name)
    manifest_path = os.path.join(root, manifest_name)

    def _write_faiss(tmp):
        with open(tmp, "wb") as output:
            writer = faiss.PyCallbackIOWriter(lambda data: output.write(data))
            faiss.write_index(index, writer)

    _atomic_replace(index_path, _write_faiss)
    manifest = {
        "format": 1,
        "dedupe_policy": DEDUPE_POLICY,
        "generation_signature": str(generation_signature),
        "index": index_name,
        "indexed_parts": list(indexed_parts),
        "vector_count": int(index.ntotal),
        "dimension": int(index.d),
        "index_type": "hnsw_l2_file_id",
        "published_at": time.time(),
    }
    _write_json(manifest_path, manifest)
    _write_json(_pointer_path(parquet_path), {
        "format": 1,
        "generation_signature": str(generation_signature),
        "manifest": manifest_name,
    })
    return manifest


def build_or_resume(parquet_path, generation_signature, checkpoint_rows=None, progress_callback=None):
    """Build from committed parts only; a crash resumes from the last published snapshot."""
    try:
        checkpoint_rows = int(
            checkpoint_rows or os.environ.get("AISMART_SEARCH_INDEX_CHECKPOINT_ROWS", "250000")
        )
    except ValueError:
        checkpoint_rows = 250000
    checkpoint_rows = max(1, checkpoint_rows)

    index, manifest = load_current_index(parquet_path, generation_signature)
    indexed_parts = set(manifest.get("indexed_parts", [])) if manifest else set()
    pending_rows = 0
    parts = _part_paths(parquet_path)
    if not parts:
        return index, manifest or {"vector_count": 0, "indexed_parts": []}

    indexed_ids = _index_ids(index)
    if (
        index is not None
        and (
            manifest.get("dedupe_policy") != DEDUPE_POLICY
            or len(indexed_ids) != len(set(indexed_ids))
        )
    ):
        index, manifest, indexed_parts, indexed_ids = None, None, set(), []

    pending_parts = [
        part_path for part_path in reversed(parts)
        if os.path.basename(part_path) not in indexed_parts
    ]
    if index is not None and pending_parts:
        newest_indexed = max(indexed_parts) if indexed_parts else ""
        newer_parts = [
            part_path for part_path in pending_parts
            if os.path.basename(part_path) > newest_indexed
        ]
        existing_ids = set(indexed_ids)
        if any(
            _part_ids(part_path, generation_signature) & existing_ids
            for part_path in newer_parts
        ):
            index, manifest, indexed_parts, indexed_ids = None, None, set(), []
            pending_parts = list(reversed(parts))

    seen_ids = set(indexed_ids)

    for part_path in pending_parts:
        part_name = os.path.basename(part_path)
        index, added = _add_part(
            index, part_path, generation_signature, seen_ids=seen_ids
        )
        indexed_parts.add(part_name)
        pending_rows += added
        if progress_callback:
            progress_callback(int(index.ntotal) if index is not None else 0, len(parts))
        if index is not None and pending_rows >= checkpoint_rows:
            manifest = _publish_snapshot(parquet_path, generation_signature, index, sorted(indexed_parts))
            pending_rows = 0

    if index is not None and (pending_rows or manifest is None):
        manifest = _publish_snapshot(parquet_path, generation_signature, index, sorted(indexed_parts))
    return index, manifest or {"vector_count": 0, "indexed_parts": []}
