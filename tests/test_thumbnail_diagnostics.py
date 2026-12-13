# PURPOSE: Verify stable, path-free classifications for thumbnail failure persistence.
# WHEN: Run after changing services/thumbnail_diagnostics.py or thumbnail failure handling.
# MAINTAIN: Assert codes and retry policy, not raw decoder exception text.
# DO NOT: Read production media or write production databases.
from services.thumbnail_diagnostics import classify_failure


def test_unknown_bytes_declared_as_jpeg_are_terminal_content_not_image():
    diagnostic = classify_failure('image_header_unrecognized', '.jpg', 'image', b'not-an-image')

    assert diagnostic['failure_class'] == 'content_not_image'
    assert diagnostic['reason_key'] == 'image_header_unrecognized'
    assert diagnostic['retry_disposition'] == 'skip_until_source_or_config_changes'
    assert diagnostic['observed_mime'] == 'application/octet-stream'


def test_raw_generic_failure_becomes_explicit_decoder_unavailable():
    diagnostic = classify_failure('decode_or_encode_failed', '.cr2', 'image', b'raw-bytes')

    assert diagnostic['error_code'] == 'raw_decoder_unavailable'
    assert diagnostic['failure_stage'] == 'decoder_load'
    assert diagnostic['reason_key'] == 'raw_decoder_unavailable'
    assert diagnostic['retry_disposition'] == 'skip_until_source_or_config_changes'
