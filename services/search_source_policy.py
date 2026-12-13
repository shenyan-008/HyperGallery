"""Classify search source failures without relabeling them as embeddings."""
from contextlib import closing
from pathlib import Path
import sqlite3

SEARCH_SOURCE_POLICY = 'search-pillow-source-v1'
SEARCH_TERMINAL_SOURCE_CODES = frozenset({'search_image_decode_failed', 'search_image_size_limit'})


def source_token(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


# This fallback only handles actual JPEG bytes rejected by the normal size
# guard. Bound both source geometry and the IDCT-reduced decode dimensions;
# never change Pillow's process-global MAX_IMAGE_PIXELS policy.
_LARGE_JPEG_MAX_SOURCE_PIXELS = 512_000_000
_LARGE_JPEG_MAX_DECODED_PIXELS = 12_000_000


def bounded_large_jpeg(source):
    from PIL import Image, JpegImagePlugin, UnidentifiedImageError

    source.seek(0)
    if not source.read(3).startswith(b'\xff\xd8\xff'):
        raise UnidentifiedImageError('oversized source is not a JPEG')
    source.seek(0)
    jpeg = JpegImagePlugin.JpegImageFile(source)
    try:
        width, height = jpeg.size
        if not width or not height or width * height > _LARGE_JPEG_MAX_SOURCE_PIXELS:
            raise Image.DecompressionBombError('JPEG exceeds the bounded source size')
        jpeg.draft('RGB', (max(1, width // 8), max(1, height // 8)))
        width, height = jpeg.size
        if width * height > _LARGE_JPEG_MAX_DECODED_PIXELS:
            raise Image.DecompressionBombError('JPEG cannot be reduced to safe decode size')
        return jpeg.convert('RGB')
    finally:
        jpeg.close()


def classify_decode_error(exception, extension, payload):
    """Only explicit Pillow identification/size failures are terminal."""
    from PIL import Image, UnidentifiedImageError
    from services.thumbnail_diagnostics import sniff_content

    if isinstance(exception, Image.DecompressionBombError):
        code = 'search_image_size_limit'
        reason = 'Image exceeds the safe full-resolution decode limit.'
    elif isinstance(exception, UnidentifiedImageError):
        code = 'search_image_decode_failed'
        reason = 'The actual source bytes were not recognized by the image decoder.'
    else:
        return None
    form, mime = sniff_content(payload[:64])
    return {'error_code': code, 'failure_stage': 'search_decode', 'failure_class': 'source_input',
            'reason_key': code, 'reason_text': reason, 'retry_disposition': 'skip_until_source_or_config_changes',
            'declared_extension': extension, 'observed_format': form, 'observed_mime': mime,
            'diagnostic_version': 2, 'policy_signature': SEARCH_SOURCE_POLICY}


def terminal_source_exceptions(signature_db, signature, universe, *, stat=source_token):
    """Only proofs for unchanged, registered sources and this exact signature qualify."""
    path = Path(signature_db)
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='artifact_failure'")}
        if not names:
            return {}
        rows = conn.execute(
            "SELECT file_id,error_code,source_size,source_mtime_ns FROM artifact_failure "
            "WHERE dimension='search' AND signature=? AND policy_signature=? "
            "AND retry_disposition='skip_until_source_or_config_changes' AND diagnostic_version>=2",
            (signature, SEARCH_SOURCE_POLICY),
        ).fetchall()
    return {int(fid):code for fid, code, size, mtime in rows
            if code in SEARCH_TERMINAL_SOURCE_CODES and fid in universe
            and size is not None and mtime is not None and stat(universe[fid][0]) == (size,mtime)}
