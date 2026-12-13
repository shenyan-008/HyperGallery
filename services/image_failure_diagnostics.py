# PURPOSE: Shared, path-free image decoding and failure classification for processing dimensions.
# WHEN: Decode already-read source bytes or persist a stable retry decision.
# MAINTAIN: Keep error codes and retry policies stable; never include source paths or bytes.
# DO NOT: Read source files, write databases, or log user media content.
"""Safe image decoding and structured source-failure diagnostics."""

from __future__ import annotations

import io
import re

from services.thumbnail_diagnostics import RAW_EXTENSIONS, sniff_content
from services.pillow_runtime import pillow_truncated_images


POLICY_SIGNATURE = "image-decode-v1|opencv+pillow"
RUNTIME_POLICY_SIGNATURE = "face-runtime-v2|serialized-inference+sqlite-write"
RETRY_NEXT = "retry_next_run"
SKIP_UNTIL_CHANGED = "skip_until_source_or_config_changes"
MANUAL_REVIEW = "manual_review_required"


_AVIF_BRANDS = {b"avif", b"avis"}
_HEIC_BRANDS = {
    b"heic", b"heix", b"hevc", b"hevx",
    b"heim", b"heis", b"hevm", b"hevs",
    b"mif1", b"msf1",
}


def _sniff_image_content(source_data):
    """Identify standard raster headers plus ISO BMFF HEIC/AVIF ftyp brands."""
    observed_format, observed_mime = sniff_content(source_data)
    if observed_format != "unknown":
        return observed_format, observed_mime
    data = bytes(source_data or b"")
    if len(data) >= 12 and data[4:8] == b"ftyp":
        box_size = int.from_bytes(data[0:4], "big")
        end = min(len(data), box_size if box_size >= 12 else len(data), 64)
        brands = [data[8:12]]
        # Compatible brands start at byte 16 (after 4-byte major brand + 4-byte minor version)
        for offset in range(16, end - 3, 4):
            brands.append(data[offset:offset + 4])
        if any(brand in _AVIF_BRANDS for brand in brands):
            return "avif", "image/avif"
        if any(brand in _HEIC_BRANDS for brand in brands):
            return "heic", "image/heic"
    return observed_format, observed_mime


def _payload(error_code, extension, source_data, retry_disposition, reason_text,
             failure_stage="decoder_load", failure_class="content_corrupt"):
    observed_format, observed_mime = _sniff_image_content(source_data)
    return {
        "error_code": error_code,
        "failure_stage": failure_stage,
        "failure_class": failure_class,
        "reason_key": error_code,
        "reason_text": reason_text,
        "retry_disposition": retry_disposition,
        "declared_extension": (extension or "").lower(),
        "observed_format": observed_format,
        "observed_mime": observed_mime,
        "diagnostic_version": 2,
        "policy_signature": POLICY_SIGNATURE,
    }


def classify_source_failure(error_code, extension="", source_data=None):
    code = str(error_code or "image_decode_failed")
    ext = (extension or "").lower()
    if code in {"source_missing", "source_stat_failed", "source_read_failed"}:
        return _payload(
            code, ext, source_data, RETRY_NEXT,
            "Source media was temporarily unavailable.",
            failure_stage="source_read", failure_class="source_unavailable",
        )
    if ext in RAW_EXTENSIONS:
        return _payload(
            "raw_decoder_unavailable", ext, source_data, SKIP_UNTIL_CHANGED,
            "No enabled decoder can produce pixels for this RAW format.",
            failure_class="dependency_unavailable",
        )
    observed_format, _mime = _sniff_image_content(source_data)
    if observed_format == "unknown":
        return _payload(
            "image_header_unrecognized", ext, source_data, SKIP_UNTIL_CHANGED,
            "Source bytes do not contain a recognized image header.",
            failure_stage="decoder_identify", failure_class="content_not_image",
        )
    return _payload(
        code, ext, source_data, SKIP_UNTIL_CHANGED,
        "Available decoders rejected the source image payload.",
    )


def classify_runtime_failure(error_code, extension="", failure_stage="processing",
                             exception_type="runtime_error"):
    safe_type = re.sub(r"[^A-Za-z0-9_]", "_", str(exception_type or "runtime_error"))[:80]
    deterministic = str(exception_type or "").lower() in {"cv2.error", "opencv.error"}
    payload = _payload(
        error_code, extension, None, SKIP_UNTIL_CHANGED if deterministic else RETRY_NEXT,
        (
            "OpenCV rejected this source during deterministic face processing."
            if deterministic else
            "Face processing failed after source decoding and may be retried."
        ),
        failure_stage=failure_stage,
        failure_class="content_unsupported" if deterministic else "runtime",
    )
    payload["reason_key"] = "%s:%s:%s" % (error_code, failure_stage, safe_type)
    payload["policy_signature"] = RUNTIME_POLICY_SIGNATURE
    return payload


def decode_image_bytes(source_data, extension=""):
    """Return ``(bgr_image, None)`` or ``(None, diagnostic)`` without rereading media."""
    import cv2
    import numpy as np

    data = bytes(source_data or b"")
    if data:
        try:
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            image = None
        if image is not None:
            return image, None
    try:
        from PIL import Image

        with pillow_truncated_images(False):
            with Image.open(io.BytesIO(data)) as value:
                rgb = np.asarray(value.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None
    except Exception:
        return None, classify_source_failure(
            "image_payload_decode_failed", extension, data[:64]
        )
