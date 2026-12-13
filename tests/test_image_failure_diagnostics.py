# PURPOSE: Verify path-free face decoding fallback and stable failure policies.
# WHEN: Change shared image decoding or face failure classification.
# MAINTAIN: Use generated in-memory bytes only; never read user media.
# DO NOT: Touch profile databases or source libraries.
import io


def test_pillow_fallback_decodes_valid_image_when_opencv_rejects(monkeypatch):
    import cv2
    from PIL import Image
    from services.image_failure_diagnostics import decode_image_bytes

    stream = io.BytesIO()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(stream, format="PNG")
    monkeypatch.setattr(cv2, "imdecode", lambda *_args, **_kwargs: None)
    image, diagnostic = decode_image_bytes(stream.getvalue(), ".png")
    assert diagnostic is None
    assert image.shape == (3, 4, 3)


def test_pillow_fallback_decodes_when_opencv_raises(monkeypatch):
    import cv2
    from PIL import Image
    from services.image_failure_diagnostics import decode_image_bytes

    stream = io.BytesIO()
    Image.new("RGB", (3, 2), (1, 2, 3)).save(stream, format="PNG")
    monkeypatch.setattr(
        cv2, "imdecode", lambda *_args, **_kwargs: (_ for _ in ()).throw(cv2.error("bad"))
    )
    image, diagnostic = decode_image_bytes(stream.getvalue(), ".png")
    assert diagnostic is None
    assert image.shape == (2, 3, 3)


def test_corrupt_image_is_terminal_and_path_free():
    from services.image_failure_diagnostics import decode_image_bytes

    image, diagnostic = decode_image_bytes(b"not-an-image", ".jpg")
    assert image is None
    assert diagnostic["retry_disposition"] == "skip_until_source_or_config_changes"
    assert diagnostic["reason_key"] == "image_header_unrecognized"
    assert "path" not in diagnostic


def test_raw_without_decoder_is_terminal_dependency_state():
    from services.image_failure_diagnostics import classify_source_failure

    diagnostic = classify_source_failure("image_payload_decode_failed", ".cr2", b"II*\x00")
    assert diagnostic["reason_key"] == "raw_decoder_unavailable"
    assert diagnostic["failure_class"] == "dependency_unavailable"


def test_runtime_failure_records_only_sanitized_stage_and_exception_type():
    from services.image_failure_diagnostics import (
        RUNTIME_POLICY_SIGNATURE,
        classify_runtime_failure,
    )

    diagnostic = classify_runtime_failure(
        "face_persistence_failed", ".jpg",
        failure_stage="face_persistence", exception_type="OperationalError:path",
    )
    assert diagnostic["reason_key"].endswith("OperationalError_path")
    assert diagnostic["policy_signature"] == RUNTIME_POLICY_SIGNATURE
    assert "path" not in diagnostic


def test_opencv_processing_error_is_terminal_until_source_or_policy_changes():
    from services.image_failure_diagnostics import classify_runtime_failure

    diagnostic = classify_runtime_failure(
        "face_inference_failed", ".jpg",
        failure_stage="face_inference", exception_type="cv2.error",
    )
    assert diagnostic["retry_disposition"] == "skip_until_source_or_config_changes"
    assert diagnostic["failure_class"] == "content_unsupported"
