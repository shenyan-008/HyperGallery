# PURPOSE: Verify a committed remote image-search index and API self-match without exposing media.
# WHEN: Run after a bounded or complete P100 search feature build.
# MAINTAIN: Read one committed test item through product helpers and print numeric evidence only.
# DO NOT: Inspect media content, print source paths, write profile data, or bypass Worker auth.
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="test")
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


async def _query_api(payload):
    from models.database import get_async_engine
    from routes.image_search import search_by_image
    from starlette.datastructures import UploadFile

    upload = UploadFile(filename="query-image", file=io.BytesIO(payload))
    try:
        return await search_by_image(upload)
    finally:
        await get_async_engine().dispose()


def _validate_index_id_sets(signature_ids, feature_ids, faiss_ids, index_count, manifest_count):
    signature_ids = [int(value) for value in signature_ids]
    feature_ids = [int(value) for value in feature_ids]
    faiss_ids = [int(value) for value in faiss_ids]
    expected = set(signature_ids)
    if len(expected) != len(signature_ids):
        raise RuntimeError("duplicate current search signature IDs")
    if len(set(feature_ids)) != len(feature_ids):
        raise RuntimeError("duplicate committed search feature IDs")
    if len(set(faiss_ids)) != len(faiss_ids):
        raise RuntimeError("duplicate FAISS search IDs")
    if expected != set(feature_ids) or expected != set(faiss_ids):
        raise RuntimeError("search signature, feature, and FAISS ID sets disagree")
    if len(expected) != int(index_count) or len(expected) != int(manifest_count):
        raise RuntimeError("search ID sets and published vector counts disagree")
    return len(expected)


def main():
    args = _parse_args()

    import config
    import faiss
    from services.image_search import feature_file_ids_for_signature
    from services import search_index_store, signature_store, signatures

    signature = signatures.current_signatures()["search"]
    current_ids = sorted(signature_store.current_file_ids("search", signature))
    if not current_ids:
        raise RuntimeError("no current search signatures are available")

    file_id = current_ids[0]
    index, manifest = search_index_store.load_current_index(
        config.ITOI_PARQUET_PATH, signature
    )
    if index is None or manifest is None:
        raise RuntimeError("no matching durable search index is published")
    if int(index.ntotal) != int(manifest.get("vector_count", -1)):
        raise RuntimeError("search index and manifest counts disagree")
    feature_ids = feature_file_ids_for_signature(signature, config.ITOI_PARQUET_PATH)
    faiss_ids = faiss.vector_to_array(index.id_map).astype("int64", copy=False).tolist()
    audited_count = _validate_index_id_sets(
        current_ids, feature_ids, faiss_ids, index.ntotal, manifest.get("vector_count", -1)
    )

    report = {
        "current_signatures": len(current_ids),
        "feature_ids": len(feature_ids),
        "index_vectors": int(index.ntotal),
        "audited_ids": audited_count,
        "id_sets_equal": True,
    }
    if args.audit_only:
        print(json.dumps(report, sort_keys=True), flush=True)
        return

    from models.database import File, get_session
    from services.converge_run import _read_original_bytes
    from services.security import source_relative_path

    session = get_session()
    try:
        record = session.query(File).filter(File.id == file_id).one()
        payload = _read_original_bytes(source_relative_path(record.relative_path))
    finally:
        session.close()
    result = asyncio.run(_query_api(payload))
    files = list(result.get("files") or [])
    if not files or int(files[0].get("id", -1)) != file_id:
        raise RuntimeError("query image is not the first search result")
    similarity = float(files[0].get("similarity", 0))
    if similarity < 99.0:
        raise RuntimeError("query image self-match similarity is below 99 percent")

    report.update({
        "query_results": len(files),
        "self_match_file_id": file_id,
        "self_match_similarity": similarity,
    })
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
