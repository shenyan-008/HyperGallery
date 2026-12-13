import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from services import search_artifact_publish as sap


def _write_two_rowgroup_parquet(path: Path, sig: str, n_per_group: int = 32, dim: int = 16) -> None:
    rng = np.random.default_rng(42)
    schema = pa.schema([
        ("file_id", pa.int64()),
        ("generation_signature", pa.string()),
        ("feature_vector", pa.binary()),
    ])
    writer = pq.ParquetWriter(str(path), schema)
    try:
        for g in range(2):
            fids = [g * n_per_group + i + 1 for i in range(n_per_group)]
            sigs = [sig] * n_per_group
            vecs = [rng.standard_normal(dim).astype(np.float32).tobytes() for _ in range(n_per_group)]
            table = pa.table(
                {"file_id": fids, "generation_signature": sigs, "feature_vector": vecs},
                schema=schema,
            )
            writer.write_table(table)
    finally:
        writer.close()


def test_build_faiss_checkpoint_resume_and_cleanup(tmp_path, monkeypatch):
    parquet_path = tmp_path / "vectors.parquet"
    index_path = tmp_path / "vectors.faiss"
    sig = "sig-test-v1"
    _write_two_rowgroup_parquet(parquet_path, sig, n_per_group=32, dim=16)

    # Force checkpoint after 1st batch (32 vectors), then simulate crash right after saving checkpoint
    monkeypatch.setenv("AISMART_HNSW_CHECKPOINT_INTERVAL", "32")
    monkeypatch.setenv("AISMART_FAISS_THREADS", "2")

    orig_write = sap._write_faiss_index_atomic
    write_calls = []

    def _crash_after_first_ckpt(index, target):
        sha = orig_write(index, target)
        write_calls.append(Path(target).name)
        if str(target).endswith(".ckpt.faiss") and len(write_calls) == 1:
            # Let caller write ckpt.json? No — simulate crash during 2nd batch by raising on 2nd write
            return sha
        return sha

    # Wrap ParquetFile.iter_batches to yield 2 batches of 32 and crash on 2nd batch during run 1
    orig_iter = pq.ParquetFile.iter_batches
    run_state = {"attempt": 1}

    def _small_batches(self, *args, **kwargs):
        kwargs["batch_size"] = 32
        for idx, batch in enumerate(orig_iter(self, *args, **kwargs), start=1):
            if run_state["attempt"] == 1 and idx == 2:
                raise RuntimeError("simulated power loss during batch 2")
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _small_batches)

    # Attempt 1: builds batch 1, saves checkpoint, then crashes on batch 2
    with pytest.raises(RuntimeError, match="simulated power loss"):
        sap._build_faiss(parquet_path, sig, index_path)

    ckpt_index = Path(f"{index_path}.ckpt.faiss")
    ckpt_meta = Path(f"{index_path}.ckpt.json")
    assert ckpt_index.is_file()
    assert ckpt_meta.is_file()
    meta_data = json.loads(ckpt_meta.read_text(encoding="utf-8"))
    assert meta_data["batches_done"] == 1
    assert meta_data["vectors_done"] == 32

    # Attempt 2: resumes from checkpoint, finishes batch 2, cleans up checkpoint files
    run_state["attempt"] = 2
    capture = {}
    index = sap._build_faiss(parquet_path, sig, index_path, _capture_meta=capture)
    assert index.ntotal == 64
    assert capture["resumed_from_checkpoint"] is True
    assert index_path.is_file()
    assert not ckpt_index.exists()
    assert not ckpt_meta.exists()
