# PURPOSE: stable, path-free thumbnail failure diagnostics for persistence and audit reports.
# WHEN: use when thumbnail generation or read-once fanout records a failure.
# MAINTAIN: keep error codes stable; add new reasons instead of reusing an unrelated code.
# DO NOT: store source paths, filenames, image bytes, or raw exception messages.
"""Structured thumbnail-failure classification."""
from __future__ import annotations

from typing import Any


RAW_EXTENSIONS = {'.3fr', '.arw', '.cr2', '.cr3', '.dng', '.nef', '.nrw', '.orf', '.raf', '.rw2'}


def sniff_content(source_data: bytes | None) -> tuple[str, str]:
    """Return a conservative (format, MIME) from a short source prefix."""
    data = source_data or b''
    if data.startswith(b'\xff\xd8\xff'):
        return 'jpeg', 'image/jpeg'
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png', 'image/png'
    if data.startswith((b'GIF87a', b'GIF89a')):
        return 'gif', 'image/gif'
    if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        return 'webp', 'image/webp'
    if data.startswith(b'BM'):
        return 'bmp', 'image/bmp'
    if data.startswith((b'II*\x00', b'MM\x00*')):
        return 'tiff', 'image/tiff'
    return 'unknown', 'application/octet-stream'


def classify_failure(error_code: str, extension: str = '', file_type: str = '',
                     source_data: bytes | None = None) -> dict[str, Any]:
    """Produce the complete safe database payload for one thumbnail failure."""
    ext = (extension or '').lower()
    observed_format, observed_mime = sniff_content(source_data)
    code = str(error_code or 'thumbnail_internal_failed')
    stage = 'internal'
    failure_class = 'internal'
    reason_key = 'thumbnail_internal_failed'
    reason_text = 'Thumbnail generation ended without a classified diagnostic.'
    retry_disposition = 'retry_next_run'

    if code == 'source_missing':
        stage, failure_class, reason_key = 'source_check', 'source_missing', 'source_path_missing'
        reason_text, retry_disposition = 'Source file is missing at processing time.', 'retry_next_run'
    elif code == 'source_stat_failed':
        stage, failure_class, reason_key = 'source_check', 'source_unreadable', 'source_stat_failed'
        reason_text, retry_disposition = 'Source file metadata could not be read.', 'retry_next_run'
    elif code == 'source_read_failed':
        stage, failure_class, reason_key = 'source_read', 'source_unreadable', 'source_read_failed'
        reason_text, retry_disposition = 'Source file bytes could not be read.', 'retry_next_run'
    elif code == 'content_type_mismatch':
        stage, failure_class, reason_key = 'decoder_identify', 'content_not_image', 'declared_extension_content_mismatch'
        reason_text = 'Source content type does not match its declared image extension.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code == 'image_header_unrecognized':
        stage, failure_class, reason_key = 'decoder_identify', 'content_not_image', 'image_header_unrecognized'
        reason_text = 'Declared image bytes do not contain a recognized image header.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code == 'image_payload_truncated_unrecoverable':
        stage, failure_class, reason_key = 'decoder_load', 'content_corrupt', 'image_payload_truncated_unrecoverable'
        reason_text = 'Image data is truncated and cannot be decoded with tolerant loading.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code in {'image_payload_decode_failed', 'thumbnail_decode_failed'}:
        stage, failure_class, reason_key = 'decoder_load', 'content_corrupt', 'image_payload_decode_failed'
        reason_text = 'Image decoder rejected the source payload.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code in {'raw_decoder_unavailable', 'decode_or_encode_failed'} and ext in RAW_EXTENSIONS:
        code = 'raw_decoder_unavailable'
        stage, failure_class, reason_key = 'decoder_load', 'dependency_unavailable', 'raw_decoder_unavailable'
        reason_text = 'No enabled decoder can generate a thumbnail for this RAW format.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code in {'image_format_unsupported', 'unsupported_format'}:
        stage, failure_class, reason_key = 'decoder_identify', 'format_unsupported', 'image_format_unsupported'
        reason_text = 'No enabled thumbnail decoder supports this declared image format.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code in {'payload_too_large_for_remote_worker', 'video_too_large_for_remote_worker'}:
        stage, failure_class, reason_key = 'remote_upload', 'source_oversized', code
        reason_text = 'Source file exceeds the remote compute worker upload size limit.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code == 'empty_video_file':
        stage, failure_class, reason_key = 'decoder_identify', 'content_not_image', 'empty_video_file'
        reason_text = 'Source video file is empty (0 bytes).'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code == 'video_decode_failed':
        stage, failure_class, reason_key = 'decoder_load', 'content_corrupt', 'video_decode_failed'
        reason_text = 'Video decoder rejected the source stream or container metadata.'
        retry_disposition = 'skip_until_source_or_config_changes'
    elif code == 'thumbnail_encode_failed':
        stage, failure_class, reason_key = 'encoder', 'output_encode_failed', 'thumbnail_encode_failed'
        reason_text, retry_disposition = 'Thumbnail output encoder failed.', 'retry_next_run'
    elif code == 'thumbnail_store_write_failed':
        stage, failure_class, reason_key = 'blob_store', 'persistence_failed', 'thumbnail_blob_store_failed'
        reason_text, retry_disposition = 'Thumbnail bytes were generated but could not be stored.', 'retry_next_run'
    elif code == 'thumbnail_metadata_write_failed':
        stage, failure_class, reason_key = 'metadata_commit', 'persistence_failed', 'thumbnail_metadata_commit_failed'
        reason_text, retry_disposition = 'Thumbnail was generated but file metadata could not be committed.', 'retry_next_run'
    elif code == 'thumbnail_signature_write_failed':
        stage, failure_class, reason_key = 'signature_commit', 'persistence_failed', 'thumbnail_signature_commit_failed'
        reason_text, retry_disposition = 'Thumbnail was generated but its resume signature could not be committed.', 'retry_next_run'
    elif code == 'thumbnail_internal_error':
        stage, failure_class, reason_key = 'internal', 'internal', 'thumbnail_internal_failed'
        reason_text, retry_disposition = 'Thumbnail worker raised an unexpected internal error.', 'retry_next_run'

    return {
        'error_code': code,
        'failure_stage': stage,
        'failure_class': failure_class,
        'reason_key': reason_key,
        'reason_text': reason_text,
        'retry_disposition': retry_disposition,
        'declared_extension': ext,
        'observed_format': observed_format,
        'observed_mime': observed_mime,
        'diagnostic_version': 1,
    }
