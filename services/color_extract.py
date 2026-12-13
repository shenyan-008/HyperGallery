"""色调提取与搜索（向量化 + 内存缓存）"""
import colorsys
import json
import logging
import os
import re
import threading
from io import BytesIO

logger = logging.getLogger(__name__)

N_COLORS = 10
_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


def init_color_process() -> None:
    """将色调进程池子进程的原生线程数设为 1，不修改父进程。"""
    import os
    from multiprocessing import parent_process

    if parent_process() is None:
        return

    # 本模块延迟导入 NumPy，使 spawn 工作者可在加载数值库前设置预算。
    for name in (
        'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
    ):
        os.environ[name] = '1'
    os.environ.pop('KMP_DUPLICATE_LIB_OK', None)

    try:
        import numpy  # noqa: F401  preload native BLAS libraries
        from threadpoolctl import threadpool_limits

        # 不使用 with：预算在 initializer 返回后仍须生效。
        threadpool_limits(limits=1)
    except Exception:
        pass


def _fast_weighted_rgb_kmeans(arr_u8, n_colors: int) -> tuple:
    """Pure-NumPy float32 vectorized weighted K-Means++ on unique/binned 150px RGB pixels."""
    import numpy as np

    total_pixels = int(arr_u8.shape[0])
    if total_pixels <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float64), 0

    r_i32 = arr_u8[:, 0].astype(np.int32)
    g_i32 = arr_u8[:, 1].astype(np.int32)
    b_i32 = arr_u8[:, 2].astype(np.int32)
    packed = (r_i32 << 16) | (g_i32 << 8) | b_i32
    uniq_packed, uniq_counts = np.unique(packed, return_counts=True)
    unique_count = int(uniq_packed.size)
    k = max(1, min(int(n_colors), unique_count, total_pixels))

    ur = ((uniq_packed >> 16) & 0xFF).astype(np.float32)
    ug = ((uniq_packed >> 8) & 0xFF).astype(np.float32)
    ub = (uniq_packed & 0xFF).astype(np.float32)

    if unique_count <= k:
        centers = np.column_stack((ur, ug, ub))
        return centers, uniq_counts.astype(np.float64), total_pixels

    if unique_count > 1024:
        # Group into 6-bit RGB cells while preserving exact weighted mean RGB per cell (<0.5/255 error)
        bins = (((uniq_packed >> 18) & 0x3F) << 12) | (((uniq_packed >> 10) & 0x3F) << 6) | ((uniq_packed >> 2) & 0x3F)
        _ubins, inv = np.unique(bins, return_inverse=True)
        m = int(_ubins.size)
        if m > k:
            w_f64 = uniq_counts.astype(np.float64)
            pts_w64 = np.bincount(inv, weights=w_f64, minlength=m)
            inv_w = 1.0 / np.maximum(pts_w64, 1.0)
            pr = (np.bincount(inv, weights=w_f64 * ur, minlength=m) * inv_w).astype(np.float32)
            pg = (np.bincount(inv, weights=w_f64 * ug, minlength=m) * inv_w).astype(np.float32)
            pb = (np.bincount(inv, weights=w_f64 * ub, minlength=m) * inv_w).astype(np.float32)
            pts = np.column_stack((pr, pg, pb))
            pts_w = pts_w64.astype(np.float32)
        else:
            pts = np.column_stack((ur, ug, ub))
            pts_w64 = uniq_counts.astype(np.float64)
            pts_w = pts_w64.astype(np.float32)
    else:
        pts = np.column_stack((ur, ug, ub))
        pts_w64 = uniq_counts.astype(np.float64)
        pts_w = pts_w64.astype(np.float32)

    m_pts = int(pts.shape[0])
    k = max(1, min(k, m_pts))
    if m_pts <= k:
        return pts, pts_w64, total_pixels

    # Deterministic weighted K-Means++ initialization
    rng = np.random.default_rng(42)
    centers = np.empty((k, 3), dtype=np.float32)
    first_probs = pts_w64 / float(total_pixels)
    first_idx = int(rng.choice(m_pts, p=first_probs))
    centers[0] = pts[first_idx]

    pts_sq = np.sum(pts * pts, axis=1, keepdims=True)  # (M, 1)
    diff0 = pts - centers[0]
    min_d2 = np.sum(diff0 * diff0, axis=1)
    for c_idx in range(1, k):
        weighted_d2 = pts_w64 * np.maximum(min_d2, 0.0)
        w_sum = float(weighted_d2.sum())
        if w_sum > 0.0 and np.isfinite(w_sum):
            probs = weighted_d2 / w_sum
            probs[-1] = max(0.0, 1.0 - float(probs[:-1].sum()))
            ps = float(probs.sum())
            if ps > 0.0:
                probs /= ps
                chosen = int(rng.choice(m_pts, p=probs))
            else:
                chosen = int(np.argmax(min_d2))
        else:
            chosen = int(np.argmax(min_d2))
        centers[c_idx] = pts[chosen]
        if c_idx + 1 < k:
            diff_c = pts - centers[c_idx]
            d2_c = np.sum(diff_c * diff_c, axis=1)
            min_d2 = np.minimum(min_d2, d2_c)

    # Vectorized Lloyd iterations in float32 (stops once all centroids shift < 0.4 RGB)
    labels = np.zeros(m_pts, dtype=np.int32)
    w_r = pts_w64 * pts[:, 0]
    w_g = pts_w64 * pts[:, 1]
    w_b = pts_w64 * pts[:, 2]
    for _ in range(24):
        ctr_sq = np.sum(centers * centers, axis=1)  # (k,)
        dists = pts_sq + ctr_sq - 2.0 * (pts @ centers.T)
        new_labels = np.argmin(dists, axis=1)
        cluster_w = np.bincount(new_labels, weights=pts_w64, minlength=k)
        new_centers = np.empty_like(centers)
        non_empty = cluster_w > 0.0
        if np.all(non_empty):
            inv_cw = 1.0 / cluster_w
            new_centers[:, 0] = np.bincount(new_labels, weights=w_r, minlength=k) * inv_cw
            new_centers[:, 1] = np.bincount(new_labels, weights=w_g, minlength=k) * inv_cw
            new_centers[:, 2] = np.bincount(new_labels, weights=w_b, minlength=k) * inv_cw
        else:
            safe_inv = 1.0 / np.maximum(cluster_w, 1.0)
            new_centers[:, 0] = np.bincount(new_labels, weights=w_r, minlength=k) * safe_inv
            new_centers[:, 1] = np.bincount(new_labels, weights=w_g, minlength=k) * safe_inv
            new_centers[:, 2] = np.bincount(new_labels, weights=w_b, minlength=k) * safe_inv
            row_min_d2 = dists[np.arange(m_pts), new_labels]
            for empty_k in np.flatnonzero(~non_empty):
                far_idx = int(np.argmax(row_min_d2 * pts_w))
                new_centers[int(empty_k)] = pts[far_idx]
                row_min_d2[far_idx] = 0.0
        shift_sq = float(np.max(np.sum((new_centers - centers) ** 2, axis=1)))
        centers = new_centers
        labels = new_labels
        if shift_sq <= 0.16:
            break

    final_counts = np.bincount(labels, weights=pts_w64, minlength=k)
    keep = final_counts > 0.0
    return centers[keep], final_counts[keep], total_pixels


def _extract_colors(source, n_colors: int, *, thumbnail: bool = False) -> str:
    import numpy as np
    from PIL import Image, ImageOps

    try:
        import pillow_avif  # noqa: F401  register optional AVIF decoder
    except Exception:
        pass

    with Image.open(source) as opened:
        img = opened
        if thumbnail:
            img = img.convert('RGB')
            # 旧缩略图路径先转 RGB 再保存为 PNG，未传 EXIF/XMP 元数据。
            img.info.clear()
        img = ImageOps.exif_transpose(img)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img.thumbnail((150, 150))
        arr_u8 = np.asarray(img, dtype=np.uint8).reshape(-1, 3)

    centers, counts, total = _fast_weighted_rgb_kmeans(arr_u8, n_colors)
    if total <= 0 or len(counts) == 0:
        return ''

    colors = []
    for center, count in sorted(zip(centers, counts), key=lambda x: -float(x[1])):
        r = max(0, min(255, int(center[0])))
        g = max(0, min(255, int(center[1])))
        b = max(0, min(255, int(center[2])))
        hex_val = f'#{r:02X}{g:02X}{b:02X}'
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        colors.append({
            'hex': hex_val,
            'h': round(h * 360),
            's': round(s * 100),
            'l': round(l * 100),
            'pct': round(float(count) / total * 100),
        })

    return json.dumps(colors, ensure_ascii=False)


def extract_convergence_colors(source: str | bytes) -> str:
    """从原图路径或内存缩略图提取主色调，异常交给收敛调用方处理。"""
    if isinstance(source, bytes):
        with BytesIO(source) as stream:
            return _extract_colors(stream, N_COLORS, thumbnail=True)
    return _extract_colors(source, N_COLORS)


def extract_dominant_colors(image_path: str | bytes, n_colors: int = N_COLORS) -> str:
    """从原图或内存缩略图提取主色调，返回 JSON 字符串；提取失败时返回空字符串。"""
    try:
        if isinstance(image_path, (bytes, bytearray, memoryview)):
            with BytesIO(bytes(image_path)) as stream:
                return _extract_colors(stream, n_colors, thumbnail=True)
        return _extract_colors(image_path, n_colors)
    except Exception as e:
        logger.debug("色调提取失败 %s: %s", image_path if isinstance(image_path, str) else "<bytes>", e)
        return ''


def _extract_dominant_colors_prefer_thumb(
    thumb_bytes: bytes | None,
    image_path: str,
    n_colors: int = N_COLORS,
) -> str:
    """优先使用 ThumbnailStore 内存缩略图字节提取色调，失败或缺失时回退原图。"""
    if thumb_bytes:
        try:
            with BytesIO(thumb_bytes) as stream:
                colors_json = _extract_colors(stream, n_colors, thumbnail=True)
            if colors_json:
                return colors_json
        except Exception as exc:
            logger.debug("缩略图色调提取回退原图 %s: %s", image_path, exc)
    return extract_dominant_colors(image_path, n_colors)


def hex_to_hsl(hex_color: str) -> tuple:
    """HEX 转 HSL（支持 #RRGGBB / RRGGBB / #RGB / RGB，非法输入抛 ValueError）"""
    if not isinstance(hex_color, str):
        raise ValueError("hex color must be a string")
    cleaned = hex_color.strip()
    if not _HEX_COLOR_RE.match(cleaned):
        raise ValueError(f"invalid hex color: {hex_color!r}")
    raw = cleaned[1:] if cleaned.startswith('#') else cleaned
    if len(raw) == 3:
        raw = ''.join(ch * 2 for ch in raw)
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    return round(h * 360), round(s * 100), round(l * 100)


def batch_extract_colors(batch_size: int = 500, progress_callback=None):
    """批量提取主色调 → colors.db（优先读取 ThumbnailStore，复用单一进程池）"""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from config import MAX_WORKERS
    from models.database import get_session, File, get_colors_session, FileColor
    from services.security import source_relative_path
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    # 查哪些文件还没有色调（流式游标读取，避免百万级 ORM 对象常驻）
    colors_session = get_colors_session()
    try:
        raw_colors_conn = colors_session.connection().connection.driver_connection
        color_cur = raw_colors_conn.execute(f"SELECT file_id FROM {FileColor.__tablename__}")
        extracted_ids = set()
        while True:
            id_rows = color_cur.fetchmany(10000)
            if not id_rows:
                break
            extracted_ids.update(int(row[0]) for row in id_rows if row[0] is not None)
    finally:
        colors_session.close()

    file_session = get_session()
    try:
        raw_file_conn = file_session.connection().connection.driver_connection
        file_cur = raw_file_conn.execute(
            f"SELECT id, relative_path FROM {File.__tablename__} WHERE file_type = 'image'"
        )
        tasks = []
        while True:
            img_rows = file_cur.fetchmany(10000)
            if not img_rows:
                break
            for fid, rel_path in img_rows:
                fid_int = int(fid)
                if fid_int not in extracted_ids:
                    tasks.append((fid_int, str(rel_path), source_relative_path(rel_path)))
    finally:
        file_session.close()

    total = len(tasks)
    if total == 0:
        logger.info("所有图片已提取主色调，跳过")
        return 0

    import os
    try:
        thumb_store = get_thumb_store()
    except Exception:
        thumb_store = None

    done = 0

    def _commit_color_results_map(results_map: dict[int, str]) -> None:
        if not results_map:
            return
        colors_session = get_colors_session()
        try:
            result_fids = list(results_map.keys())
            existing_map = {}
            for offset in range(0, len(result_fids), 900):
                sub_ids = result_fids[offset:offset + 900]
                for row in colors_session.query(FileColor).filter(FileColor.file_id.in_(sub_ids)).all():
                    existing_map[int(row.file_id)] = row
            for fid_c, c_json in results_map.items():
                existing = existing_map.get(fid_c)
                if existing is not None:
                    existing.dominant_colors = c_json
                else:
                    colors_session.add(FileColor(file_id=fid_c, dominant_colors=c_json))
            colors_session.commit()
        finally:
            colors_session.close()
        try:
            from services.signatures import color_signature
            from services import signature_store
            _csig = color_signature()
            signature_store.record_signatures_batch([(fid_c, "color", _csig) for fid_c in results_map])
        except Exception as e:
            logger.debug("色调签名回写失败: %s", e)

    try:
        from services import remote_compute as _rc
        if _rc.should_try_remote("color"):
            if not _rc._candidate_targets("color"):
                if _rc.is_remote_only("color"):
                    raise _rc.RemoteComputeUnavailable("No healthy remote compute worker supports 'color'")
            else:
                pipe = _rc.get_remote_pipeline_settings("color")
                rem_batch = max(1, min(128, int(pipe["batch_size"])))
                byte_cap = int(getattr(_rc, "REMOTE_JSON_BATCH_MAX_BYTES", 24 * 1024 * 1024))
                done_fids: set[int] = set()
                pending_results: dict[int, str] = {}

                def _iter_remote_color_batches():
                    req_items, batch_fids = [], []
                    b_bytes = 0
                    for c_start in range(0, len(tasks), 512):
                        sub = tasks[c_start:c_start + 512]
                        t_map = {}
                        if thumb_store is not None:
                            try:
                                t_map = thumb_store.load_many(
                                    [make_thumbnail_key(rp) for _, rp, _ in sub],
                                    populate_cache=False,
                                )
                            except Exception:
                                t_map = {}
                        for fid_i, rp_i, ap_i in sub:
                            t_ent = t_map.get(make_thumbnail_key(rp_i)) if t_map else None
                            if t_ent and t_ent[0]:
                                raw = bytes(t_ent[0])
                                is_th = True
                                ext_i = ".avif"
                            else:
                                try:
                                    with open(ap_i, "rb") as fh:
                                        raw = fh.read()
                                    if not raw:
                                        raise ValueError("empty")
                                except Exception:
                                    done_fids.add(fid_i)
                                    continue
                                is_th = False
                                ext_i = os.path.splitext(ap_i)[1].lower() or ".jpg"
                            if req_items and (len(req_items) >= rem_batch or (b_bytes + len(raw)) > byte_cap):
                                yield (batch_fids, req_items)
                                req_items, batch_fids, b_bytes = [], [], 0
                            req_items.append({"bytes": raw, "extension": ext_i, "thumbnail": is_th})
                            batch_fids.append(fid_i)
                            b_bytes += len(raw)
                            if len(req_items) >= rem_batch or b_bytes >= byte_cap:
                                yield (batch_fids, req_items)
                                req_items, batch_fids, b_bytes = [], [], 0
                    if req_items:
                        yield (batch_fids, req_items)

                try:
                    for (b_fids, _req_items), out_items in _rc.pipelined_remote_batches(
                        _iter_remote_color_batches(),
                        lambda b: _rc.remote_extract_colors(b[1], n_colors=COLOR_CLUSTERS),
                        concurrency=pipe["concurrency"],
                    ):
                        for fid_o, row_o in zip(b_fids, out_items):
                            done_fids.add(fid_o)
                            done += 1
                            if row_o.get("success") and row_o.get("colors_json"):
                                pending_results[fid_o] = str(row_o["colors_json"])
                        if progress_callback:
                            progress_callback(min(done, total), total)
                        if len(pending_results) >= 256:
                            _commit_color_results_map(pending_results)
                            pending_results.clear()
                    if pending_results:
                        _commit_color_results_map(pending_results)
                        pending_results.clear()
                    invalidate_color_cache()
                    return done
                except _rc.RemoteComputeUnavailable:
                    if pending_results:
                        _commit_color_results_map(pending_results)
                        pending_results.clear()
                    if _rc.is_remote_only("color"):
                        raise
                    tasks = [t for t in tasks if t[0] not in done_fids]
    except Exception as rem_exc:
        from services import remote_compute as _rc_chk
        if isinstance(rem_exc, _rc_chk.RemoteComputeUnavailable) and _rc_chk.is_remote_only("color"):
            raise
        logger.debug("远程主色调提取跳过，使用本地多进程: %s", rem_exc)

    workers = min(max(MAX_WORKERS, max(2, (os.cpu_count() or 8) - 2)), 32)
    logger.info("开始批量提取主色调: %d 张待处理，%d 进程并行", len(tasks), workers)

    with ProcessPoolExecutor(max_workers=workers, initializer=init_color_process) as executor:
        for chunk_start in range(0, total, batch_size):
            chunk = tasks[chunk_start:chunk_start + batch_size]
            thumb_map = {}
            if thumb_store is not None:
                try:
                    chunk_keys = [make_thumbnail_key(rel_path) for _, rel_path, _ in chunk]
                    thumb_map = thumb_store.load_many(chunk_keys, populate_cache=False)
                except Exception as exc:
                    logger.debug("批量读取缩略图跳过，回退原图: %s", exc)
                    thumb_map = {}

            results = {}
            future_map = {}
            for fid, rel_path, abs_path in chunk:
                thumb_entry = thumb_map.get(make_thumbnail_key(rel_path)) if thumb_map else None
                thumb_bytes = thumb_entry[0] if thumb_entry else None
                fut = executor.submit(_extract_dominant_colors_prefer_thumb, thumb_bytes, abs_path)
                future_map[fut] = fid
            thumb_map.clear()

            for future in as_completed(future_map):
                fid = future_map[future]
                try:
                    colors_json = future.result()
                    if colors_json:
                        results[fid] = colors_json
                except Exception:
                    pass

                done += 1
                if done % 50 == 0 and progress_callback:
                    progress_callback(done, total)
                if done % 200 == 0:
                    pct = done / total * 100 if total else 0
                    print(f"\r[主色调] {done}/{total} ({pct:.1f}%)",
                          end='', flush=True)

            # 写入 colors.db
            if results:
                colors_session = get_colors_session()
                try:
                    result_fids = list(results.keys())
                    existing_map = {}
                    for offset in range(0, len(result_fids), 900):
                        sub_ids = result_fids[offset:offset + 900]
                        for row in colors_session.query(FileColor).filter(FileColor.file_id.in_(sub_ids)).all():
                            existing_map[int(row.file_id)] = row
                    for fid, colors_json in results.items():
                        existing = existing_map.get(fid)
                        if existing is not None:
                            existing.dominant_colors = colors_json
                        else:
                            colors_session.add(FileColor(file_id=fid, dominant_colors=colors_json))
                    colors_session.commit()
                finally:
                    colors_session.close()
                # 1b: record the color generation signature for the just-extracted files
                try:
                    from services.signatures import color_signature
                    from services import signature_store
                    _csig = color_signature()
                    signature_store.record_signatures_batch([(fid, "color", _csig) for fid in results])
                except Exception as e:
                    logger.debug("色调签名回写失败: %s", e)

    if progress_callback and done % 50 != 0:
        progress_callback(done, total)

    print()
    logger.info("主色调提取完成: %d 张", done)
    invalidate_color_cache()
    return done


# ──────── 内存色调缓存（向量化搜索） ────────

class _ColorCacheDict(dict):
    """Compact cache dict that lazily synthesizes legacy 'ranges' only if requested."""

    def __getitem__(self, key):
        if key == 'ranges' and not dict.__contains__(self, 'ranges') and dict.__contains__(self, 'file_offsets'):
            offsets = dict.__getitem__(self, 'file_offsets')
            return [(int(offsets[i]), int(offsets[i + 1])) for i in range(max(0, len(offsets) - 1))]
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == 'ranges' and not dict.__contains__(self, 'ranges') and dict.__contains__(self, 'file_offsets'):
            return self['ranges']
        return super().get(key, default)

    def __contains__(self, key):
        if key == 'ranges' and dict.__contains__(self, 'file_offsets'):
            return True
        return super().__contains__(key)


_color_cache_lock = threading.RLock()
_color_cache = _ColorCacheDict()
_COLOR_MMAP_SCHEMA_VERSION = 1
_COLOR_MMAP_ARRAY_SPECS = (
    ('file_ids', 'int64'),
    ('file_offsets', 'int32'),
    ('h', 'float32'),
    ('s', 'float32'),
    ('l', 'float32'),
    ('pct', 'float32'),
)


def _color_mmap_cache_dir() -> str | None:
    import config
    db_path = getattr(config, 'COLORS_DB_PATH', None)
    if not db_path or str(db_path).strip() in ('', ':memory:'):
        return None
    return f"{db_path}.mmap_cache"


def _colors_db_file_stat(db_path: str) -> dict:
    def _stat_pair(path: str) -> tuple[int, int]:
        try:
            st = os.stat(path)
            return int(st.st_size), int(st.st_mtime_ns)
        except OSError:
            return 0, 0

    db_size, db_mtime_ns = _stat_pair(db_path)
    wal_size, wal_mtime_ns = _stat_pair(f"{db_path}-wal")
    return {
        'db_size': db_size,
        'db_mtime_ns': db_mtime_ns,
        'wal_size': wal_size,
        'wal_mtime_ns': wal_mtime_ns,
    }


def _colors_db_content_sig(raw_conn, table_name: str) -> dict:
    row = raw_conn.execute(
        f"SELECT COUNT(*), COALESCE(MIN(id), 0), COALESCE(MAX(id), 0), COALESCE(MAX(file_id), 0) "
        f"FROM {table_name}"
    ).fetchone()
    return {
        'row_count': int(row[0] or 0),
        'min_id': int(row[1] or 0),
        'max_id': int(row[2] or 0),
        'max_file_id': int(row[3] or 0),
    }


def _atomic_write_json(path: str, payload: dict) -> None:
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp_path, path)


def _cleanup_old_color_mmap_gens(cache_dir: str, keep_gen: str) -> None:
    import shutil
    try:
        entries = os.listdir(cache_dir)
    except OSError:
        return
    for name in entries:
        if not name.startswith('gen-') or name == keep_gen:
            continue
        full = os.path.join(cache_dir, name)
        if os.path.isdir(full):
            shutil.rmtree(full, ignore_errors=True)


def _try_load_color_mmap_cache(raw_conn, table_name: str):
    """尝试从磁盘无损 mmap 加载色调数组；签名不匹配或缺失时返回 None。"""
    import config
    import numpy as np

    cache_dir = _color_mmap_cache_dir()
    db_path = getattr(config, 'COLORS_DB_PATH', None)
    if not cache_dir or not db_path:
        return None
    current_path = os.path.join(cache_dir, 'current.json')
    if not os.path.exists(current_path):
        return None
    try:
        with open(current_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
    except Exception:
        return None
    if not isinstance(meta, dict) or meta.get('schema_version') != _COLOR_MMAP_SCHEMA_VERSION:
        return None

    gen_name = str(meta.get('gen') or '')
    if not gen_name or '/' in gen_name or '\\' in gen_name:
        return None
    gen_dir = os.path.join(cache_dir, gen_name)
    if not os.path.isdir(gen_dir):
        return None

    # 1. O(1) stat 快速校验；若 mtime/WAL 变化（如 checkpoint），回退校验行数/边界签名
    cur_stat = _colors_db_file_stat(str(db_path))
    if meta.get('file_stat') != cur_stat:
        try:
            cur_sig = _colors_db_content_sig(raw_conn, table_name)
        except Exception:
            return None
        if meta.get('content_sig') != cur_sig:
            return None
        # 内容未变仅文件 stat 变化（例如 WAL checkpoint），刷新 stat 以便下次 O(1) 命中
        try:
            meta['file_stat'] = cur_stat
            _atomic_write_json(current_path, meta)
        except OSError:
            pass

    arrays = {}
    try:
        for name, expected_dtype in _COLOR_MMAP_ARRAY_SPECS:
            npy_path = os.path.join(gen_dir, f"{name}.npy")
            if not os.path.exists(npy_path):
                return None
            arr = np.load(npy_path, mmap_mode='r', allow_pickle=False)
            if str(arr.dtype) != expected_dtype:
                return None
            arrays[name] = arr
    except Exception:
        return None

    return _ColorCacheDict({
        'file_ids': arrays['file_ids'],
        'file_offsets': arrays['file_offsets'],
        'h': arrays['h'],
        's': arrays['s'],
        'l': arrays['l'],
        'pct': arrays['pct'],
        'ready': True,
        'mmap': True,
        'gen': gen_name,
    })


def _save_color_mmap_cache(raw_conn, table_name: str, arrays: dict):
    """将无损 NumPy 数组原子落盘为可 mmap 的独立 .npy 目录，并返回 mmap 视图。"""
    import config
    import time
    import uuid
    import numpy as np

    cache_dir = _color_mmap_cache_dir()
    db_path = getattr(config, 'COLORS_DB_PATH', None)
    if not cache_dir or not db_path:
        return None
    try:
        os.makedirs(cache_dir, exist_ok=True)
        content_sig = _colors_db_content_sig(raw_conn, table_name)
        file_stat = _colors_db_file_stat(str(db_path))
        gen_name = f"gen-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        gen_dir = os.path.join(cache_dir, gen_name)
        os.makedirs(gen_dir, exist_ok=True)

        for name, _ in _COLOR_MMAP_ARRAY_SPECS:
            np.save(os.path.join(gen_dir, f"{name}.npy"), arrays[name], allow_pickle=False)

        meta = {
            'schema_version': _COLOR_MMAP_SCHEMA_VERSION,
            'gen': gen_name,
            'file_stat': file_stat,
            'content_sig': content_sig,
            'file_count': int(len(arrays['file_ids'])),
            'entry_count': int(len(arrays['h'])),
        }
        _atomic_write_json(os.path.join(cache_dir, 'current.json'), meta)
        _cleanup_old_color_mmap_gens(cache_dir, gen_name)

        mmap_arrays = {}
        for name, _ in _COLOR_MMAP_ARRAY_SPECS:
            mmap_arrays[name] = np.load(os.path.join(gen_dir, f"{name}.npy"), mmap_mode='r', allow_pickle=False)
        return _ColorCacheDict({
            'file_ids': mmap_arrays['file_ids'],
            'file_offsets': mmap_arrays['file_offsets'],
            'h': mmap_arrays['h'],
            's': mmap_arrays['s'],
            'l': mmap_arrays['l'],
            'pct': mmap_arrays['pct'],
            'ready': True,
            'mmap': True,
            'gen': gen_name,
        })
    except Exception as e:
        logger.debug("写入色调 mmap 磁盘缓存失败（回退纯内存缓存）: %s", e)
        return None


def invalidate_color_cache():
    """线程安全地清空内存色调缓存，并标记磁盘 mmap 缓存失效"""
    with _color_cache_lock:
        _color_cache.clear()
    cache_dir = _color_mmap_cache_dir()
    if cache_dir:
        current_path = os.path.join(cache_dir, 'current.json')
        try:
            if os.path.exists(current_path):
                os.remove(current_path)
        except OSError:
            pass


def _build_color_cache():
    """从磁盘无损 mmap 缓存秒级挂载，或从 colors.db 流式构建并落盘（支持 452 万+ 行）"""
    from array import array
    import numpy as np
    from models.database import get_colors_session, FileColor

    session = get_colors_session()
    try:
        raw_conn = session.connection().connection.driver_connection
        cached = _try_load_color_mmap_cache(raw_conn, FileColor.__tablename__)
        if cached is not None:
            with _color_cache_lock:
                _color_cache.clear()
                _color_cache.update(cached)
            logger.info(
                "色调 mmap 磁盘缓存已瞬时挂载: %d 张图片, %d 个颜色条目",
                len(cached['file_ids']),
                len(cached['h']),
            )
            return cached

        cursor = raw_conn.execute(
            f"SELECT file_id, dominant_colors FROM {FileColor.__tablename__} "
            "WHERE dominant_colors IS NOT NULL AND dominant_colors != '' AND dominant_colors != '[]'"
        )

        file_ids_buf = array('q')
        offsets_buf = array('i', [0])
        all_h = array('f')
        all_s = array('f')
        all_l = array('f')
        all_pct = array('f')

        idx = 0
        while True:
            rows = cursor.fetchmany(10000)
            if not rows:
                break
            for fid, dc_json in rows:
                if not dc_json:
                    continue
                try:
                    colors = json.loads(dc_json)
                    if not colors:
                        continue
                except (json.JSONDecodeError, TypeError):
                    continue

                added = 0
                for c in colors:
                    if not isinstance(c, dict) or 'h' not in c or 's' not in c or 'l' not in c:
                        continue
                    all_h.append(float(c['h']))
                    all_s.append(float(c['s']))
                    all_l.append(float(c['l']))
                    all_pct.append(float(c.get('pct', 10)))
                    idx += 1
                    added += 1

                if added > 0:
                    file_ids_buf.append(int(fid))
                    offsets_buf.append(idx)

        file_ids_arr = np.frombuffer(file_ids_buf, dtype=np.int64).copy()
        file_offsets_arr = np.frombuffer(offsets_buf, dtype=np.int32).copy()
        h_arr = np.frombuffer(all_h, dtype=np.float32).copy()
        s_arr = np.frombuffer(all_s, dtype=np.float32).copy()
        l_arr = np.frombuffer(all_l, dtype=np.float32).copy()
        pct_arr = np.frombuffer(all_pct, dtype=np.float32).copy()

        arrays = {
            'file_ids': file_ids_arr,
            'file_offsets': file_offsets_arr,
            'h': h_arr,
            's': s_arr,
            'l': l_arr,
            'pct': pct_arr,
        }
        # 优先落盘为 mmap 缓存，落盘成功后立即释放 ~750MB 堆副本改为 mmap 视图
        mmap_snapshot = _save_color_mmap_cache(raw_conn, FileColor.__tablename__, arrays)
        snapshot = mmap_snapshot if mmap_snapshot is not None else _ColorCacheDict({
            **arrays,
            'ready': True,
        })
        with _color_cache_lock:
            _color_cache.clear()
            _color_cache.update(snapshot)

        logger.info(
            "色调缓存已构建: %d 张图片, %d 个颜色条目 (mmap=%s)",
            len(file_ids_arr),
            idx,
            bool(mmap_snapshot is not None),
        )
        return snapshot

    finally:
        session.close()


def _normalize_snapshot_arrays(snap):
    """兼容紧凑 file_offsets 快照与旧式 ranges 测试桩。"""
    import numpy as np

    h_arr = snap['h']
    s_arr = snap['s']
    l_arr = snap['l']
    pct_arr = snap['pct']
    raw_fids = snap['file_ids']
    file_ids = raw_fids if isinstance(raw_fids, np.ndarray) and raw_fids.dtype == np.int64 else np.asarray(raw_fids, dtype=np.int64)

    if dict.__contains__(snap, 'file_offsets') if isinstance(snap, _ColorCacheDict) else ('file_offsets' in snap):
        raw_offsets = snap['file_offsets']
        file_offsets = (
            raw_offsets
            if isinstance(raw_offsets, np.ndarray) and raw_offsets.dtype == np.int32
            else np.asarray(raw_offsets, dtype=np.int32)
        )
        ranges_override = None
    else:
        ranges = snap.get('ranges') or []
        if not ranges:
            file_offsets = np.zeros(1, dtype=np.int32)
            ranges_override = None
        else:
            contiguous = all(ranges[i][1] == ranges[i + 1][0] for i in range(len(ranges) - 1)) and ranges[0][0] == 0
            if contiguous:
                file_offsets = np.empty(len(ranges) + 1, dtype=np.int32)
                file_offsets[0] = 0
                file_offsets[1:] = [int(r[1]) for r in ranges]
                ranges_override = None
            else:
                file_offsets = np.zeros(1, dtype=np.int32)
                ranges_override = ranges

    return h_arr, s_arr, l_arr, pct_arr, file_ids, file_offsets, ranges_override


def _get_color_cache_snapshot():
    """原子获取色调缓存只读快照，防止并发清空导致 KeyError"""
    with _color_cache_lock:
        if _color_cache.get('ready'):
            return _normalize_snapshot_arrays(_color_cache)
    built = _build_color_cache()
    return _normalize_snapshot_arrays(built)


def search_colors_fast(target_h, target_s, target_l, threshold=3.0, top_k: int | None = None):
    """全向量化色调搜索（reduceat + argpartition/argsort，452 万图 ~20ms）"""
    import numpy as np

    h_arr, s_arr, l_arr, pct_arr, file_ids, file_offsets, ranges_override = _get_color_cache_snapshot()

    if len(h_arr) == 0 or len(file_ids) == 0:
        return []

    abs_dh = np.abs(h_arr - target_h)
    dh = np.minimum(abs_dh, 360.0 - abs_dh) / 180.0
    ds = np.abs(s_arr - target_s) / 100.0
    dl = np.abs(l_arr - target_l) / 100.0
    dist = (dh * 2.0) ** 2 + (dl * 1.2) ** 2 + (ds * 0.8) ** 2

    weight = np.maximum(pct_arr / 100.0, 0.05)
    scores = dist / weight

    if ranges_override is not None:
        min_scores = np.array(
            [float(np.min(scores[int(s):int(e)])) if e > s else np.inf for s, e in ranges_override],
            dtype=np.float32,
        )
    else:
        starts = file_offsets[:-1]
        ends = file_offsets[1:]
        counts = ends - starts
        if len(starts) == 0:
            return []
        if starts[0] == 0 and ends[-1] == len(scores) and np.all(counts > 0):
            min_scores = np.minimum.reduceat(scores, starts)
        elif starts[0] == 0 and ends[-1] == len(scores):
            valid = counts > 0
            min_scores = np.full(len(starts), np.inf, dtype=np.float32)
            if np.any(valid):
                min_scores[valid] = np.minimum.reduceat(scores, starts[valid])
        else:
            min_scores = np.array(
                [float(np.min(scores[int(s):int(e)])) if e > s else np.inf for s, e in zip(starts, ends)],
                dtype=np.float32,
            )

    hit_mask = min_scores <= threshold
    hit_indices = np.flatnonzero(hit_mask)
    if hit_indices.size == 0:
        return []

    hit_fids = file_ids[hit_indices]
    hit_scores = min_scores[hit_indices]

    if top_k is not None and top_k > 0 and hit_scores.size > top_k:
        part_idx = np.argpartition(hit_scores, top_k - 1)[:top_k]
        # Preserve original index order before stable sort so ties break deterministically
        part_idx = np.sort(part_idx)
        hit_fids = hit_fids[part_idx]
        hit_scores = hit_scores[part_idx]

    if hit_scores.size > 1:
        order = np.argsort(hit_scores, kind='stable')
        hit_fids = hit_fids[order]
        hit_scores = hit_scores[order]

    return list(zip(hit_fids.tolist(), hit_scores.astype(float).tolist()))
