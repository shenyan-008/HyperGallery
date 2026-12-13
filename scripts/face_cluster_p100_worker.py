# PURPOSE: Compute bounded-memory face-neighbor clusters on CPU or CUDA backends.
# WHEN: Invoked by the hardware-neutral face clustering service locally or over SSH.
# MAINTAIN: Keep the worker standalone and preserve validated staged result files.
# DO NOT: Read source photos, open the Gallery database, or write production assignments.
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np


def _merge_topk(torch, best_scores, best_indices, scores, offset, keep):
    local_keep = min(keep, scores.shape[1])
    local_scores, local_indices = torch.topk(scores, local_keep, dim=1)
    local_indices += offset
    merged_scores = torch.cat((best_scores, local_scores), dim=1)
    merged_indices = torch.cat((best_indices, local_indices), dim=1)
    best_scores, positions = torch.topk(merged_scores, keep, dim=1)
    best_indices = torch.gather(merged_indices, 1, positions)
    return best_scores, best_indices


def exact_topk(torch, corpus, query_start, query_end, top_k, candidate_chunk):
    """Return exact cosine Top-K plus one slot used to discard self matches."""
    queries = corpus[query_start:query_end]
    keep = min(top_k + 1, corpus.shape[0])
    best_scores = torch.full(
        (queries.shape[0], keep), -float("inf"), dtype=torch.float32, device=corpus.device
    )
    best_indices = torch.full(
        (queries.shape[0], keep), -1, dtype=torch.int64, device=corpus.device
    )
    for candidate_start in range(0, corpus.shape[0], candidate_chunk):
        candidate_end = min(candidate_start + candidate_chunk, corpus.shape[0])
        scores = queries @ corpus[candidate_start:candidate_end].T
        best_scores, best_indices = _merge_topk(
            torch, best_scores, best_indices, scores, candidate_start, keep
        )
    return best_scores, best_indices


def _raw_components_numpy(face_count, pair_arrays):
    if face_count <= 0:
        return np.empty(0, dtype=np.int32)
    non_empty = [p for p in pair_arrays if len(p) > 0]
    parent = np.arange(face_count, dtype=np.int32)
    if not non_empty:
        return parent
    edge_chunk = 1_048_576
    while True:
        changed = False
        for pairs in non_empty:
            for start in range(0, len(pairs), edge_chunk):
                sub = pairs[start : start + edge_chunk]
                ru = parent[sub[:, 0]]
                rv = parent[sub[:, 1]]
                diff = ru != rv
                if diff.any():
                    changed = True
                    a = ru[diff]
                    b = rv[diff]
                    np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
        if not changed:
            break
    _, raw_labels = np.unique(parent, return_inverse=True)
    return raw_labels.astype(np.int32, copy=False)


def labels_from_pairs(face_count, pair_arrays, min_samples):
    if face_count <= 0:
        return np.empty(0, dtype=np.int32)
    cached_pairs = [p for p in pair_arrays if len(p) > 0]
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        graph = csr_matrix((face_count, face_count), dtype=np.bool_)
        for pairs in cached_pairs:
            part = csr_matrix(
                (np.ones(len(pairs), dtype=np.bool_), (pairs[:, 0], pairs[:, 1])),
                shape=(face_count, face_count),
            )
            graph = graph.maximum(part)
        graph = graph.maximum(graph.T)
        _, raw_labels = connected_components(graph, directed=False, return_labels=True)
    except ImportError:
        raw_labels = _raw_components_numpy(face_count, cached_pairs)
    sizes = np.bincount(raw_labels)
    keep = sizes >= min_samples
    remap = np.full(len(sizes), -1, dtype=np.int32)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
    return remap[raw_labels]


def _load_corpus(torch, embeddings_path, device, copy_chunk=131072):
    source = np.load(embeddings_path, mmap_mode="r")
    corpus = torch.empty(source.shape, dtype=torch.float32, device=device)
    for start in range(0, len(source), copy_chunk):
        end = min(start + copy_chunk, len(source))
        batch = torch.from_numpy(np.asarray(source[start:end]).copy()).to(device)
        batch = torch.nn.functional.normalize(batch, p=2, dim=1)
        corpus[start:end].copy_(batch)
    return corpus


def _gpu_worker(
    physical_gpu,
    embeddings_path,
    query_start,
    query_end,
    edge_path,
    top_k,
    threshold,
    query_batch,
    candidate_chunk,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    import torch

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    corpus = _load_corpus(torch, embeddings_path, device)
    partial_path = edge_path + ".partial"
    with open(partial_path, "wb") as output:
        for start in range(query_start, query_end, query_batch):
            end = min(start + query_batch, query_end)
            scores, indices = exact_topk(
                torch, corpus, start, end, top_k, candidate_chunk
            )
            rows = torch.arange(start, end, device=device).unsqueeze(1).expand_as(indices)
            mask = (indices != rows) & (scores >= threshold)
            pairs = torch.stack((rows[mask], indices[mask]), dim=1)
            pairs.to(dtype=torch.int32).cpu().numpy().tofile(output)
            if (start - query_start) % (query_batch * 20) == 0:
                print(
                    json.dumps(
                        {
                            "gpu": physical_gpu,
                            "done": end - query_start,
                            "total": query_end - query_start,
                        }
                    ),
                    flush=True,
                )
    os.replace(partial_path, edge_path)


def _normalized_rows(faiss, rows):
    values = np.ascontiguousarray(np.asarray(rows, dtype=np.float32).copy())
    faiss.normalize_L2(values)
    return values


def _cpu_small_worker(
    embeddings_path, edge_path, top_k, threshold, query_batch, candidate_chunk
):
    source = np.load(embeddings_path, mmap_mode="r")
    face_count = len(source)
    if face_count > 5000:
        raise RuntimeError("cpu-small supports at most 5000 faces")
    corpus = np.asarray(source, dtype=np.float32).copy()
    norms = np.linalg.norm(corpus, axis=1, keepdims=True)
    corpus /= np.maximum(norms, np.finfo(np.float32).eps)
    partial_path = edge_path + ".partial"
    with open(partial_path, "wb") as output:
        for start in range(0, face_count, int(query_batch)):
            end = min(start + int(query_batch), face_count)
            keep = min(int(top_k) + 1, face_count)
            best_scores = np.full((end - start, keep), -np.inf, dtype=np.float32)
            best_indices = np.full((end - start, keep), -1, dtype=np.int64)
            for candidate_start in range(0, face_count, int(candidate_chunk)):
                candidate_end = min(candidate_start + int(candidate_chunk), face_count)
                scores = corpus[start:end] @ corpus[candidate_start:candidate_end].T
                local_keep = min(keep, scores.shape[1])
                local_positions = np.argpartition(scores, -local_keep, axis=1)[:, -local_keep:]
                local_scores = np.take_along_axis(scores, local_positions, axis=1)
                local_indices = local_positions + candidate_start
                merged_scores = np.concatenate((best_scores, local_scores), axis=1)
                merged_indices = np.concatenate((best_indices, local_indices), axis=1)
                positions = np.argpartition(merged_scores, -keep, axis=1)[:, -keep:]
                best_scores = np.take_along_axis(merged_scores, positions, axis=1)
                best_indices = np.take_along_axis(merged_indices, positions, axis=1)
            rows = np.arange(start, end, dtype=np.int64)[:, None]
            mask = (best_indices >= 0) & (best_indices != rows) & (best_scores >= threshold)
            if mask.any():
                np.column_stack((np.broadcast_to(rows, best_indices.shape)[mask], best_indices[mask])).astype(
                    np.int32, copy=False
                ).tofile(output)
    os.replace(partial_path, edge_path)


def _faiss_cpu_worker(
    embeddings_path,
    edge_path,
    top_k,
    threshold,
    nlist,
    nprobe,
    train_size,
    add_batch,
    query_batch,
):
    import faiss

    source = np.load(embeddings_path, mmap_mode="r")
    face_count, dimension = source.shape
    if face_count < 2:
        partial_path = edge_path + ".partial"
        with open(partial_path, "wb"):
            pass
        os.replace(partial_path, edge_path)
        return
    effective_nlist = min(int(nlist), max(1, face_count // 2))
    train_count = min(int(train_size), face_count)
    positions = np.linspace(0, face_count - 1, train_count, dtype=np.int64)
    quantizer = faiss.IndexFlatIP(int(dimension))
    index = faiss.IndexIVFFlat(
        quantizer, int(dimension), effective_nlist, faiss.METRIC_INNER_PRODUCT
    )
    index.train(_normalized_rows(faiss, source[positions]))
    index.nprobe = min(int(nprobe), effective_nlist)
    for start in range(0, face_count, int(add_batch)):
        end = min(start + int(add_batch), face_count)
        index.add(_normalized_rows(faiss, source[start:end]))
    partial_path = edge_path + ".partial"
    with open(partial_path, "wb") as output:
        for start in range(0, face_count, int(query_batch)):
            end = min(start + int(query_batch), face_count)
            scores, indices = index.search(
                _normalized_rows(faiss, source[start:end]), min(int(top_k) + 1, face_count)
            )
            rows = np.arange(start, end, dtype=np.int32)[:, None]
            mask = (indices >= 0) & (indices != rows) & (scores >= float(threshold))
            if mask.any():
                np.column_stack((np.broadcast_to(rows, indices.shape)[mask], indices[mask])).astype(
                    np.int32, copy=False
                ).tofile(output)
    os.replace(partial_path, edge_path)


def _write_json_atomically(path, value):
    partial = Path(str(path) + ".partial")
    partial.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def _load_shard_checkpoint(path, expected, query_start):
    if not path.exists():
        return int(query_start)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("settings") != expected:
        raise RuntimeError("existing GPU shard checkpoint does not match this clustering run")
    return max(int(query_start), int(saved.get("next_query", query_start)))


def _find_reusable_completed_edge(output_dir: Path, prefix: str) -> Path | None:
    for candidate in sorted(output_dir.glob(f"{prefix}.attempt*.bin")):
        try:
            if candidate.is_file() and candidate.stat().st_size % 8 == 0:
                return candidate
        except OSError:
            continue
    return None


def _adopt_prior_shard_checkpoint(edge_path: str, physical_gpu: int, expected_settings: dict) -> None:
    target_partial = Path(edge_path + ".partial")
    target_ckpt = Path(edge_path + ".checkpoint.json")
    if target_ckpt.exists():
        return
    parent = Path(edge_path).parent
    for cand_ckpt in sorted(parent.glob(f"edges.gpu{int(physical_gpu)}.attempt*.bin.checkpoint.json"), reverse=True):
        if cand_ckpt == target_ckpt:
            continue
        cand_partial = Path(str(cand_ckpt)[:-len(".checkpoint.json")] + ".partial")
        if not cand_partial.is_file():
            continue
        try:
            saved = json.loads(cand_ckpt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if saved.get("settings") != expected_settings:
            continue
        try:
            os.replace(cand_partial, target_partial)
            os.replace(cand_ckpt, target_ckpt)
            return
        except OSError:
            continue


def _torch_ivfflat_gpu_worker(
    physical_gpu,
    embeddings_path,
    query_start,
    query_end,
    edge_path,
    top_k,
    threshold,
    nlist,
    nprobe,
    train_size,
    add_batch,
    query_batch,
):
    """Run bounded-VRAM FP16 Tensor-Core IVF-Flat neighbor search via PyTorch CUDA when faiss-gpu is absent."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    import torch
    import torch.nn.functional as F

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    source = np.load(embeddings_path, mmap_mode="r")
    face_count, dimension = source.shape
    if face_count < 2:
        raise ValueError("at least two embeddings are required")

    use_fp16 = os.environ.get("AISMART_FACE_CLUSTER_FP16", "1") != "0"
    compute_dtype = torch.float16 if use_fp16 else torch.float32
    effective_nlist = min(int(nlist), max(1, face_count // 2))
    eff_nprobe = min(int(nprobe), effective_nlist)
    train_count = min(int(train_size), face_count)

    partial_path = edge_path + ".partial"
    checkpoint_path = Path(edge_path + ".checkpoint.json")
    settings = {
        "engine": "faiss_ivfflat",
        "gpu": int(physical_gpu),
        "query_start": int(query_start),
        "query_end": int(query_end),
        "top_k": int(top_k),
        "threshold": float(threshold),
        "nlist": int(effective_nlist),
        "nprobe": int(eff_nprobe),
    }
    _adopt_prior_shard_checkpoint(edge_path, physical_gpu, settings)
    resume_start = _load_shard_checkpoint(checkpoint_path, settings, query_start)
    if resume_start >= query_end and Path(partial_path).is_file():
        os.replace(partial_path, edge_path)
        return

    with torch.inference_mode():
        # 1. Train IVF centroids on GPU using Lloyd K-Means
        train_positions = np.linspace(0, face_count - 1, train_count, dtype=np.int64)
        train_np = np.ascontiguousarray(source[train_positions], dtype=np.float32)
        train_x = F.normalize(torch.from_numpy(train_np).to(device=device, dtype=torch.float32), p=2, dim=1).to(compute_dtype)
        del train_np
        init_pos = torch.linspace(0, train_count - 1, effective_nlist, dtype=torch.long, device=device)
        centroids = train_x[init_pos].clone()
        km_chunk = max(1024, min(8192, train_count))
        for _ in range(12):
            sums = torch.zeros((effective_nlist, dimension), dtype=torch.float32, device=device)
            counts = torch.zeros((effective_nlist,), dtype=torch.int32, device=device)
            for s in range(0, train_count, km_chunk):
                e = min(s + km_chunk, train_count)
                sub = train_x[s:e]
                assign = (sub @ centroids.T).argmax(dim=1)
                sums.index_add_(0, assign, sub.float())
                counts.index_add_(0, assign, torch.ones((e - s,), dtype=torch.int32, device=device))
            non_empty = counts > 0
            if non_empty.any():
                centroids[non_empty] = F.normalize(sums[non_empty], p=2, dim=1).to(compute_dtype)
            del sums, counts
        del train_x
        torch.cuda.empty_cache()

        # 2. Assign all database vectors to nearest centroid (Pass 1: zero full-corpus VRAM)
        db_cid = torch.empty((face_count,), dtype=torch.int32, device=device)
        assign_step = max(2048, min(16384, int(add_batch)))
        for s in range(0, face_count, assign_step):
            e = min(s + assign_step, face_count)
            chunk_np = np.ascontiguousarray(source[s:e], dtype=np.float32)
            sub = F.normalize(torch.from_numpy(chunk_np).to(device=device, dtype=torch.float32), p=2, dim=1).to(compute_dtype)
            for cs in range(0, e - s, 8192):
                ce = min(cs + 8192, e - s)
                db_cid[s + cs : s + ce] = (sub[cs:ce] @ centroids.T).argmax(dim=1).to(torch.int32)
            del sub, chunk_np

        order = torch.argsort(db_cid)
        sorted_db_cid = db_cid[order]
        del db_cid
        db_counts = torch.bincount(sorted_db_cid, minlength=effective_nlist)
        del sorted_db_cid
        db_offsets_cpu = np.zeros((effective_nlist + 1,), dtype=np.int64)
        db_offsets_cpu[1:] = np.cumsum(db_counts.cpu().numpy(), dtype=np.int64)
        del db_counts

        inv_order = torch.empty((face_count,), dtype=torch.int64, device=device)
        inv_order[order] = torch.arange(face_count, dtype=torch.int64, device=device)
        orig_ids = order.to(torch.int32)
        del order

        # Populate contiguous CSR corpus once (single 4.0 GiB allocation for 4.21M x 512 FP16!)
        corpus_csr = torch.empty((face_count, dimension), dtype=compute_dtype, device=device)
        load_step = max(8192, int(add_batch))
        for s in range(0, face_count, load_step):
            e = min(s + load_step, face_count)
            chunk_np = np.ascontiguousarray(source[s:e], dtype=np.float32)
            sub = F.normalize(torch.from_numpy(chunk_np).to(device=device, dtype=torch.float32), p=2, dim=1).to(compute_dtype)
            corpus_csr[inv_order[s:e]] = sub
            del sub, chunk_np
        torch.cuda.empty_cache()

        # 3. Coarse top-nprobe centroid lookup + inverted centroid Tensor-Core fine search
        q_total = int(query_end - resume_start)
        probe_cids = torch.empty((q_total, eff_nprobe), dtype=torch.int32, device=device)
        for qs in range(0, q_total, 8192):
            qe = min(qs + 8192, q_total)
            q_sub = corpus_csr[inv_order[resume_start + qs : resume_start + qe]]
            _, top_c = torch.topk(q_sub @ centroids.T, eff_nprobe, dim=1)
            probe_cids[qs:qe] = top_c.to(torch.int32)
            del q_sub, top_c
        del centroids

        flat_cids = probe_cids.reshape(-1)
        del probe_cids
        q_sort_order = torch.argsort(flat_cids)
        sorted_flat_cids = flat_cids[q_sort_order]
        del flat_cids
        flat_q = torch.div(q_sort_order, eff_nprobe, rounding_mode="floor").to(torch.int32)
        del q_sort_order
        q_counts = torch.bincount(sorted_flat_cids, minlength=effective_nlist)
        del sorted_flat_cids
        q_offsets_cpu = np.zeros((effective_nlist + 1,), dtype=np.int64)
        q_offsets_cpu[1:] = np.cumsum(q_counts.cpu().numpy(), dtype=np.int64)
        del q_counts
        torch.cuda.empty_cache()

        keep = min(int(top_k) + 1, face_count)
        neg_inf = -65504.0 if use_fp16 else -float("inf")
        best_scores = torch.full((q_total, keep), neg_inf, dtype=compute_dtype, device=device)
        best_ids = torch.full((q_total, keep), -1, dtype=torch.int32, device=device)

        q_tile = 2048
        db_tile = 16384
        for c in range(effective_nlist):
            db_s = int(db_offsets_cpu[c])
            db_e = int(db_offsets_cpu[c + 1])
            q_s = int(q_offsets_cpu[c])
            q_e = int(q_offsets_cpu[c + 1])
            if db_s >= db_e or q_s >= q_e:
                continue
            for qs in range(q_s, q_e, q_tile):
                qe = min(qs + q_tile, q_e)
                q_local = flat_q[qs:qe].long()
                q_vecs = corpus_csr[inv_order[resume_start + q_local]]
                cur_scores = best_scores[q_local]
                cur_ids = best_ids[q_local]
                for ds in range(db_s, db_e, db_tile):
                    de = min(ds + db_tile, db_e)
                    x_sub = corpus_csr[ds:de]
                    sim = q_vecs @ x_sub.T
                    loc_k = min(keep, de - ds)
                    loc_sc, loc_pos = torch.topk(sim, loc_k, dim=1)
                    loc_id = orig_ids[ds + loc_pos]
                    merged_sc = torch.cat((cur_scores, loc_sc), dim=1)
                    merged_id = torch.cat((cur_ids, loc_id), dim=1)
                    cur_scores, top_pos = torch.topk(merged_sc, keep, dim=1)
                    cur_ids = torch.gather(merged_id, 1, top_pos)
                best_scores[q_local] = cur_scores
                best_ids[q_local] = cur_ids
            if (c + 1) % 4096 == 0 or (c + 1) == effective_nlist:
                print(json.dumps({
                    "engine": "faiss_ivfflat",
                    "backend_impl": "torch_cuda_ivfflat",
                    "gpu": int(physical_gpu),
                    "centroids_done": int(c + 1),
                    "centroids_total": int(effective_nlist),
                }), flush=True)

        del flat_q, corpus_csr, inv_order, orig_ids
        torch.cuda.empty_cache()

        mode = "ab" if resume_start > query_start else "wb"
        emit_step = max(4096, int(query_batch) * 16)
        with open(partial_path, mode) as output:
            for qs in range(0, q_total, emit_step):
                qe = min(qs + emit_step, q_total)
                sc_sub = best_scores[qs:qe].float()
                id_sub = best_ids[qs:qe]
                rows = torch.arange(resume_start + qs, resume_start + qe, dtype=torch.int32, device=device).unsqueeze(1).expand_as(id_sub)
                mask = (id_sub >= 0) & (id_sub != rows) & (sc_sub >= float(threshold))
                if mask.any():
                    pairs = torch.stack((rows[mask], id_sub[mask]), dim=1)
                    pairs.cpu().numpy().astype(np.int32, copy=False).tofile(output)
            output.flush()
            os.fsync(output.fileno())
        _write_json_atomically(checkpoint_path, {
            "settings": settings,
            "next_query": int(query_end),
            "completed": True,
        })
    os.replace(partial_path, edge_path)


def _faiss_gpu_worker(
    physical_gpu,
    embeddings_path,
    query_start,
    query_end,
    edge_path,
    top_k,
    threshold,
    nlist,
    nprobe,
    train_size,
    add_batch,
    query_batch,
):
    """Build one bounded GPU IVF index and emit edges for its query shard."""
    try:
        import faiss as _faiss_probe
        has_native_faiss_gpu = hasattr(_faiss_probe, "StandardGpuResources") and hasattr(_faiss_probe, "GpuIndexIVFFlat")
    except Exception:
        has_native_faiss_gpu = False
    if not has_native_faiss_gpu:
        return _torch_ivfflat_gpu_worker(
            physical_gpu,
            embeddings_path,
            query_start,
            query_end,
            edge_path,
            top_k,
            threshold,
            nlist,
            nprobe,
            train_size,
            add_batch,
            query_batch,
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    import faiss

    source = np.load(embeddings_path, mmap_mode="r")
    face_count, dimension = source.shape
    if face_count < 2:
        raise ValueError("at least two embeddings are required")
    effective_nlist = min(int(nlist), max(1, face_count // 2))
    train_count = min(int(train_size), face_count)
    train_positions = np.linspace(0, face_count - 1, train_count, dtype=np.int64)
    resources = faiss.StandardGpuResources()
    co = faiss.GpuIndexIVFFlatConfig()
    co.device = 0
    co.useFloat16 = os.environ.get("AISMART_FACE_CLUSTER_FP16", "1") != "0"
    index = faiss.GpuIndexIVFFlat(
        resources,
        int(dimension),
        effective_nlist,
        faiss.METRIC_INNER_PRODUCT,
        co,
    )
    index.train(_normalized_rows(faiss, source[train_positions]))
    index.nprobe = min(int(nprobe), effective_nlist)
    for start in range(0, face_count, int(add_batch)):
        end = min(start + int(add_batch), face_count)
        index.add(_normalized_rows(faiss, source[start:end]))

    partial_path = edge_path + ".partial"
    checkpoint_path = Path(edge_path + ".checkpoint.json")
    settings = {
        "engine": "faiss_ivfflat",
        "gpu": int(physical_gpu),
        "query_start": int(query_start),
        "query_end": int(query_end),
        "top_k": int(top_k),
        "threshold": float(threshold),
        "nlist": int(effective_nlist),
        "nprobe": int(index.nprobe),
    }
    _adopt_prior_shard_checkpoint(edge_path, physical_gpu, settings)
    resume_start = _load_shard_checkpoint(checkpoint_path, settings, query_start)
    mode = "ab" if resume_start > query_start else "wb"
    with open(partial_path, mode) as output:
        for start in range(resume_start, query_end, int(query_batch)):
            end = min(start + int(query_batch), query_end)
            scores, indices = index.search(
                _normalized_rows(faiss, source[start:end]),
                min(int(top_k) + 1, face_count),
            )
            rows = np.arange(start, end, dtype=np.int32)[:, None]
            mask = (
                (indices >= 0)
                & (indices != rows)
                & (scores >= float(threshold))
            )
            if mask.any():
                pairs = np.column_stack((
                    np.broadcast_to(rows, indices.shape)[mask],
                    indices[mask],
                )).astype(np.int32, copy=False)
                pairs.tofile(output)
            output.flush()
            os.fsync(output.fileno())
            _write_json_atomically(checkpoint_path, {
                "settings": settings,
                "next_query": int(end),
                "completed": int(end) == int(query_end),
            })
            if (start - query_start) % (int(query_batch) * 20) == 0:
                print(json.dumps({
                    "engine": "faiss_ivfflat",
                    "gpu": physical_gpu,
                    "done": end - query_start,
                    "total": query_end - query_start,
                }), flush=True)
    os.replace(partial_path, edge_path)


def _read_pairs(path):
    edge_path = Path(path)
    if edge_path.stat().st_size == 0:
        return np.empty((0, 2), dtype=np.int32)
    raw = np.memmap(edge_path, mode="r", dtype=np.int32)
    if len(raw) % 2:
        raise ValueError(f"corrupt edge file: {path}")
    return raw.reshape(-1, 2)


def _write_npy_atomically(path, array):
    target = Path(path)
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        with open(partial, "wb") as fh:
            np.save(fh, array)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(partial, target)
    except Exception:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _checkpoint_payload(args, face_count):
    return {
        "engine": args.engine,
        "input_hash": args.input_hash,
        "face_count": int(face_count),
        "top_k": int(args.top_k),
        "threshold": float(args.threshold),
        "min_samples": int(args.min_samples),
        "nlist": int(args.nlist),
        "nprobe": int(args.nprobe),
    }


def _prepare_checkpoint(output_dir, payload):
    path = output_dir / "checkpoint.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != payload:
            raise RuntimeError("existing checkpoint does not match this clustering run")
        return
    _write_json_atomically(path, payload)


def run(args):
    embeddings = np.load(args.embeddings, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.dtype != np.float32:
        raise ValueError("embeddings must be a two-dimensional float32 NPY array")
    face_count = len(embeddings)
    engine = {
        "faiss_ivfflat": "faiss_gpu",
        "exact_topk": "faiss_gpu",
    }.get(args.engine, args.engine)
    gpu_ids = [int(value) for value in args.gpu_ids.split(",") if value.strip()]
    if engine == "faiss_gpu" and not gpu_ids:
        raise ValueError("faiss-gpu requires at least one GPU id")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _prepare_checkpoint(output_dir, _checkpoint_payload(args, face_count))
    if engine == "cpu_small":
        reusable = _find_reusable_completed_edge(output_dir, "edges.cpu")
        edge_path = str(reusable) if reusable is not None else str(output_dir / f"edges.cpu.attempt{args.attempt}.bin")
        if not Path(edge_path).exists():
            _cpu_small_worker(
                args.embeddings, edge_path, args.top_k, args.threshold,
                args.query_batch, args.candidate_chunk,
            )
        ranges = [(None, 0, face_count, edge_path)]
    elif engine == "faiss_cpu":
        reusable = _find_reusable_completed_edge(output_dir, "edges.cpu")
        edge_path = str(reusable) if reusable is not None else str(output_dir / f"edges.cpu.attempt{args.attempt}.bin")
        if not Path(edge_path).exists():
            _faiss_cpu_worker(
                args.embeddings, edge_path, args.top_k, args.threshold,
                args.nlist, args.nprobe, args.train_size, args.add_batch,
                args.query_batch,
            )
        ranges = [(None, 0, face_count, edge_path)]
    else:
        ranges = []
        for index, gpu_id in enumerate(gpu_ids):
            start = face_count * index // len(gpu_ids)
            end = face_count * (index + 1) // len(gpu_ids)
            reusable = _find_reusable_completed_edge(output_dir, f"edges.gpu{gpu_id}")
            edge_path = str(reusable) if reusable is not None else str(output_dir / f"edges.gpu{gpu_id}.attempt{args.attempt}.bin")
            ranges.append((gpu_id, start, end, edge_path))

    if engine == "faiss_gpu":
        context = mp.get_context("spawn")
        processes = []
        for gpu_id, start, end, edge_path in ranges:
            if Path(edge_path).exists():
                continue
            target = _faiss_gpu_worker if args.engine != "exact_topk" else _gpu_worker
            if target is _faiss_gpu_worker:
                process_args = (
                    gpu_id, args.embeddings, start, end, edge_path, args.top_k,
                    args.threshold, args.nlist, args.nprobe, args.train_size,
                    args.add_batch, args.query_batch,
                )
            else:
                process_args = (
                    gpu_id, args.embeddings, start, end, edge_path, args.top_k,
                    args.threshold, args.query_batch, args.candidate_chunk,
                )
            process = context.Process(target=target, args=process_args)
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        if any(process.exitcode != 0 for process in processes):
            return 2

    pair_arrays = [_read_pairs(item[3]) for item in ranges]
    labels = labels_from_pairs(face_count, pair_arrays, args.min_samples)
    labels_path = output_dir / f"labels.attempt{args.attempt}.npy"
    _write_npy_atomically(labels_path, labels)
    labels_hash = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    valid = labels >= 0
    group_count = int(labels[valid].max() + 1) if valid.any() else 0
    summary = {
        "attempt": args.attempt,
        "face_count": face_count,
        "group_count": group_count,
        "assigned_count": int(valid.sum()),
        "unassigned_count": int((~valid).sum()),
        "top_k": args.top_k,
        "threshold": args.threshold,
        "input_hash": args.input_hash,
        "labels_file": labels_path.name,
        "labels_hash": labels_hash,
        "engine": engine,
        "nlist": args.nlist if engine in {"faiss_cpu", "faiss_gpu"} else None,
        "nprobe": args.nprobe if engine in {"faiss_cpu", "faiss_gpu"} else None,
    }
    summary_path = output_dir / f"summary.attempt{args.attempt}.json"
    _write_json_atomically(summary_path, summary)
    print(json.dumps(summary), flush=True)
    return 0


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu-ids", default="0,1")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--min-samples", type=int, default=2)
    parser.add_argument("--query-batch", type=int, default=512)
    parser.add_argument("--candidate-chunk", type=int, default=262144)
    parser.add_argument(
        "--engine",
        choices=("cpu_small", "faiss_cpu", "faiss_gpu", "faiss_ivfflat", "exact_topk"),
        default="faiss_gpu",
    )
    parser.add_argument("--nlist", type=int, default=32768)
    parser.add_argument("--nprobe", type=int, default=16)
    parser.add_argument("--train-size", type=int, default=262144)
    parser.add_argument("--add-batch", type=int, default=131072)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--input-hash")
    parser.add_argument("--self-test", action="store_true")
    return parser


def self_test(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_dir / "self_test_embeddings.npy"
    if embeddings_path.exists():
        raise RuntimeError("self-test output already exists; choose a new output directory")
    vectors = np.array(
        [[1, 0], [0.98, 0.02], [0, 1], [0.02, 0.98], [-1, 0], [0, -1]],
        dtype=np.float32,
    )
    np.save(embeddings_path, vectors)
    args.embeddings = str(embeddings_path)
    args.input_hash = "p100-self-test"
    args.top_k = min(args.top_k, 3)
    args.threshold = max(args.threshold, 0.8)
    args.min_samples = 2
    status = run(args)
    if status:
        return status
    summary = json.loads(
        (output_dir / f"summary.attempt{args.attempt}.json").read_text(encoding="utf-8")
    )
    labels = np.load(output_dir / f"labels.attempt{args.attempt}.npy")
    valid = (
        summary["group_count"] == 2
        and summary["assigned_count"] == 4
        and summary["unassigned_count"] == 2
        and labels[0] == labels[1] >= 0
        and labels[2] == labels[3] >= 0
        and labels[0] != labels[2]
        and labels[4] == labels[5] == -1
    )
    if not valid:
        raise RuntimeError("face cluster self-test produced an unexpected cluster result")
    print("face cluster self-test passed", flush=True)
    return 0


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.self_test:
        sys.exit(self_test(arguments))
    if not arguments.embeddings or not arguments.input_hash:
        build_parser().error("--embeddings and --input-hash are required unless --self-test is used")
    sys.exit(run(arguments))
