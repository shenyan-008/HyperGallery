# PURPOSE: Metadata-only source registration service for clean-slate gallery scans.
# WHEN: cli.py scan --register-only needs files.db registration without artifact generation.
# MAINTAIN: Keep artifact generation out of this service.
# DO NOT: Open image bytes unless compute_sha=True is explicitly requested.
import logging
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


def _current_file_count():
    from models.database import File, get_session

    session = get_session()
    try:
        return session.query(File).count()
    finally:
        session.close()


def _fill_sha512(metadata_list, workers):
    from services.metadata import compute_sha512

    with ThreadPoolExecutor(max_workers=max(1, int(workers or 1))) as executor:
        for item, sha in zip(metadata_list, executor.map(lambda m: compute_sha512(m["absolute_path"]), metadata_list)):
            item["file_sha512"] = sha
    return metadata_list


def register_metadata_only(allow_existing=False, compute_sha=False, sha_workers=16):
    import config
    from models.database import init_db, rebuild_timeline_stats
    from models.file_info import sync_metadata_to_db, write_to_delta_lake
    from services.metadata import extract_metadata_batch
    from services.scanner import scan_source_directory

    started = time.time()
    init_db()
    existing = _current_file_count()
    if existing and not allow_existing:
        raise RuntimeError("files.db already has %d rows; use normal scan for incremental updates" % existing)

    file_list = scan_source_directory()
    metadata_list = extract_metadata_batch(file_list) if file_list else []
    if compute_sha:
        metadata_list = _fill_sha512(metadata_list, sha_workers)
    if metadata_list:
        if not write_to_delta_lake(metadata_list, config.DELTA_LAKE_DIR, mode="overwrite"):
            raise RuntimeError("Delta Lake write failed; files.db was not updated")
        sync_metadata_to_db(metadata_list)
    rebuild_timeline_stats()
    try:
        from services import tag_directory_index
        tag_directory_index.ensure_index_background(
            reason="metadata-register", scan_complete=True
        )
    except Exception:
        logger.warning("元数据登记后目录索引启动失败", exc_info=True)
    return {
        "profile": config.CURRENT_PROFILE,
        "source_dir": config.SOURCE_DIR,
        "files": len(metadata_list),
        "elapsed_sec": time.time() - started,
        "compute_sha": bool(compute_sha),
    }
