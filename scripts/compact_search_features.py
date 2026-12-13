# PURPOSE: Seal crash-resumable image-search parts into one portable Parquet vector store.
# WHEN: A profile has finished image-search generation and must be migrated without part-file sprawl.
# MAINTAIN: Validate IDs, signatures, vector bytes, manifest counts, and atomic publication before archiving parts.
# DO NOT: Read source media, run inference, overwrite an existing compacted store, or delete source parts.
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


class SearchFeatureCompactionError(RuntimeError):
    pass


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SearchFeatureCompactionError(f"invalid JSON: {path}") from exc


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    try:
        with temporary.open("wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except Exception:
        raise


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_digest_update(digest, file_id: int, vector: bytes) -> None:
    digest.update(int(file_id).to_bytes(8, byteorder="little", signed=True))
    digest.update(len(vector).to_bytes(8, byteorder="little"))
    digest.update(vector)


def _audit_parquet(paths, generation_signature: str, dimension: int):
    import pyarrow.parquet as pq

    digest = hashlib.sha256()
    file_ids = set()
    rows = 0
    duplicate_ids = 0
    expected_bytes = int(dimension) * 4
    for path in paths:
        parquet = pq.ParquetFile(path)
        try:
            required = {"file_id", "generation_signature", "feature_vector"}
            if not required.issubset(parquet.schema_arrow.names):
                raise SearchFeatureCompactionError(f"required columns are missing: {path.name}")
            for batch in parquet.iter_batches(
                columns=["file_id", "generation_signature", "feature_vector"],
                batch_size=65536,
            ):
                payload = batch.to_pydict()
                for file_id, signature, vector in zip(
                    payload["file_id"],
                    payload["generation_signature"],
                    payload["feature_vector"],
                ):
                    if str(signature) != generation_signature:
                        continue
                    if file_id is None or vector is None:
                        raise SearchFeatureCompactionError("current search rows contain null IDs or vectors")
                    file_id = int(file_id)
                    vector = bytes(vector)
                    if len(vector) != expected_bytes:
                        raise SearchFeatureCompactionError(
                            f"vector byte width differs for file_id {file_id}: {len(vector)} != {expected_bytes}"
                        )
                    if file_id in file_ids:
                        duplicate_ids += 1
                    file_ids.add(file_id)
                    rows += 1
                    _row_digest_update(digest, file_id, vector)
        finally:
            parquet.close()
    return {
        "rows": rows,
        "file_ids": file_ids,
        "duplicate_file_ids": duplicate_ids,
        "vector_bytes_sha256": digest.hexdigest(),
    }


def compact_feature_parts(parquet_path, archive_dir):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parquet_path = Path(parquet_path).resolve()
    archive_dir = Path(archive_dir).resolve()
    parts_dir = Path(f"{parquet_path}.parts")
    index_dir = Path(f"{parquet_path}.index")
    pointer_path = index_dir / "current.json"
    if parquet_path.exists():
        raise SearchFeatureCompactionError(f"refusing to overwrite compacted store: {parquet_path}")
    if archive_dir.exists():
        raise SearchFeatureCompactionError(f"archive already exists: {archive_dir}")
    if not parts_dir.is_dir() or not pointer_path.is_file():
        raise SearchFeatureCompactionError("parts directory or current index pointer is missing")

    pointer = _json(pointer_path)
    manifest_name = str(pointer.get("manifest") or "")
    signature = str(pointer.get("generation_signature") or "")
    manifest_path = index_dir / manifest_name
    manifest = _json(manifest_path)
    if not signature or str(manifest.get("generation_signature")) != signature:
        raise SearchFeatureCompactionError("current pointer and manifest signatures differ")
    dimension = int(manifest.get("dimension", 0))
    expected_rows = int(manifest.get("vector_count", -1))
    referenced_names = [str(name) for name in manifest.get("indexed_parts") or []]
    if dimension <= 0 or expected_rows < 0 or not referenced_names:
        raise SearchFeatureCompactionError("current manifest is incomplete")
    if len(referenced_names) != len(set(referenced_names)):
        raise SearchFeatureCompactionError("current manifest contains duplicate part names")
    actual_names = sorted(path.name for path in parts_dir.glob("*.parquet") if path.is_file())
    if sorted(referenced_names) != actual_names:
        raise SearchFeatureCompactionError("manifest parts differ from committed Parquet files")
    if any(parts_dir.glob("*.tmp")):
        raise SearchFeatureCompactionError("temporary Parquet files must be quarantined before compaction")
    part_paths = [parts_dir / name for name in referenced_names]

    before = _audit_parquet(part_paths, signature, dimension)
    if before["duplicate_file_ids"]:
        raise SearchFeatureCompactionError(
            f"duplicate file_id rows prevent lossless compaction: {before['duplicate_file_ids']}"
        )
    if before["rows"] != expected_rows or len(before["file_ids"]) != expected_rows:
        raise SearchFeatureCompactionError(
            f"manifest/vector rows differ: manifest={expected_rows} rows={before['rows']} "
            f"unique={len(before['file_ids'])}"
        )

    temporary = parquet_path.with_name(f"{parquet_path.name}.compacting-{os.getpid()}.tmp")
    if temporary.exists():
        raise SearchFeatureCompactionError(f"temporary output already exists: {temporary}")
    writer = None
    output_schema = None
    try:
        for part_path in part_paths:
            parquet = pq.ParquetFile(part_path)
            try:
                for batch in parquet.iter_batches(batch_size=65536):
                    signature_index = batch.schema.get_field_index("generation_signature")
                    mask = pc.equal(batch.column(signature_index), pa.scalar(signature))
                    selected = batch.filter(mask)
                    if not selected.num_rows:
                        continue
                    table = pa.Table.from_batches([selected])
                    if writer is None:
                        output_schema = table.schema
                        writer = pq.ParquetWriter(temporary, output_schema, compression="zstd")
                    elif not table.schema.equals(output_schema, check_metadata=False):
                        raise SearchFeatureCompactionError(f"Parquet schemas differ: {part_path.name}")
                    writer.write_table(table)
            finally:
                parquet.close()
        if writer is None:
            raise SearchFeatureCompactionError("no current search vectors were found")
        writer.close()
        writer = None
        with temporary.open("rb+") as output:
            os.fsync(output.fileno())
        after = _audit_parquet([temporary], signature, dimension)
        if (
            after["rows"] != before["rows"]
            or after["file_ids"] != before["file_ids"]
            or after["duplicate_file_ids"]
            or after["vector_bytes_sha256"] != before["vector_bytes_sha256"]
        ):
            raise SearchFeatureCompactionError("compacted Parquet verification differs from source parts")
        os.replace(temporary, parquet_path)
    finally:
        if writer is not None:
            writer.close()

    compact_version = f"compact-{int(time.time() * 1000)}-{time.time_ns()}"
    compact_manifest_name = f"manifest-{compact_version}.json"
    compact_manifest_path = index_dir / compact_manifest_name
    compact_manifest = dict(manifest)
    compact_manifest.update({
        "indexed_parts": [parquet_path.name],
        "vector_store": parquet_path.name,
        "vector_store_sha256": _file_sha256(parquet_path),
        "compacted_from_parts": len(part_paths),
        "compacted_at": time.time(),
    })
    _atomic_json(compact_manifest_path, compact_manifest)

    archive_dir.mkdir(parents=True)
    (archive_dir / "current-before-compaction.json").write_text(
        json.dumps(pointer, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    archived_parts = archive_dir / "parts"
    os.replace(parts_dir, archived_parts)
    compact_pointer = dict(pointer)
    compact_pointer["manifest"] = compact_manifest_name
    try:
        _atomic_json(pointer_path, compact_pointer)
    except Exception:
        os.replace(archived_parts, parts_dir)
        raise
    os.replace(manifest_path, archive_dir / manifest_path.name)

    return {
        "parquet": str(parquet_path),
        "rows": after["rows"],
        "distinct_file_ids": len(after["file_ids"]),
        "duplicate_file_ids": after["duplicate_file_ids"],
        "dimension": dimension,
        "parts_archived": len(part_paths),
        "archive": str(archive_dir),
        "vector_bytes_sha256_before": before["vector_bytes_sha256"],
        "vector_bytes_sha256_after": after["vector_bytes_sha256"],
        "parquet_sha256": compact_manifest["vector_store_sha256"],
        "manifest": compact_manifest_name,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", type=Path, required=True)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = compact_feature_parts(
        args.database_dir / f"{args.profile}_features.parquet",
        args.archive_dir,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
