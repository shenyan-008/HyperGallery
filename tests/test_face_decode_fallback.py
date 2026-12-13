# PURPOSE: Regression tests for face source decoding that OpenCV cannot handle.
# WHEN: Changing prepare_face_image or terminal face failure recording.
# MAINTAIN: Synthetic in-memory images only; never read the real photo library.
# DO NOT: Load face models, touch GPU, or write production databases.
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.local_gallery_launcher import prepare_runtime

prepare_runtime(ROOT)

import numpy as np
from PIL import Image


def gif_bytes(width=8, height=6):
    buffer = io.BytesIO()
    Image.new('P', (width, height), 0).save(buffer, format='GIF')
    return buffer.getvalue()


def png_bytes(width=8, height=6):
    buffer = io.BytesIO()
    Image.new('RGB', (width, height), (10, 20, 30)).save(buffer, format='PNG')
    return buffer.getvalue()


def test_png_bytes_still_decode_through_the_opencv_path():
    from services.face_recognition import prepare_face_image

    image = prepare_face_image(png_bytes())
    assert image.shape == (6, 8, 3)
    assert image.dtype == np.uint8


def test_gif_bytes_decode_through_the_pillow_fallback():
    from services.face_recognition import prepare_face_image

    image = prepare_face_image(gif_bytes())
    assert image.shape == (6, 8, 3)
    assert image.dtype == np.uint8


def test_gif_path_decodes_after_opencv_rejects_the_file(tmp_path):
    from services.face_recognition import prepare_face_image

    path = tmp_path / 'misnamed.gif.jpg'
    path.write_bytes(gif_bytes())
    image = prepare_face_image(str(path))
    assert image.shape == (6, 8, 3)


def test_undecodable_bytes_raise_a_classified_terminal_error():
    from services.face_recognition import FaceImageDecodeError, prepare_face_image

    with pytest.raises(FaceImageDecodeError) as excinfo:
        prepare_face_image(b'\x00' * 64)
    error = excinfo.value
    assert error.error_code == 'face_source_decode_failed'
    assert error.stage == 'face_decode'
    assert error.source_head and len(error.source_head) <= 64


def test_empty_buffer_is_a_classified_terminal_error_too():
    from services.face_recognition import FaceImageDecodeError, prepare_face_image

    with pytest.raises(FaceImageDecodeError) as excinfo:
        prepare_face_image(b'')
    assert excinfo.value.error_code == 'face_source_decode_failed'
    assert isinstance(excinfo.value, ValueError)


def test_decode_failure_record_is_terminal_and_carries_the_source_stamp(tmp_path):
    from services import converge_run

    data = gif_bytes()
    path = tmp_path / 'broken.jpg'
    path.write_bytes(data)

    class DecodeFailure(Exception):
        error_code = 'face_source_decode_failed'
        source_head = data[:64]

    payload = converge_run._face_decode_failure_record(
        7, (str(path), 'relative.jpg', '.jpg', 'image'), DecodeFailure(), 'face-sig',
    )
    assert payload['file_id'] == 7
    assert payload['dimension'] == 'face'
    assert payload['signature'] == 'face-sig'
    assert payload['error_code'] == 'face_source_decode_failed'
    assert payload['retry_disposition'] == 'skip_until_source_or_config_changes'
    assert payload['source_size'] == len(data)
    assert payload['source_mtime_ns'] == path.stat().st_mtime_ns


def test_recording_a_terminal_failure_never_counts_as_a_retryable_error(monkeypatch):
    from services import converge_run, signature_store

    written = []
    monkeypatch.setattr(signature_store, 'record_failures_batch', lambda rows: written.extend(rows))
    state = {'known_terminal_failures': 0, 'errors': 0}
    converge_run._record_face_terminal_failure({'file_id': 3, 'dimension': 'face'}, state)
    assert written == [{'file_id': 3, 'dimension': 'face'}]
    assert state == {'known_terminal_failures': 1, 'errors': 0}

    def failing(rows):
        raise RuntimeError('signature database unavailable')

    monkeypatch.setattr(signature_store, 'record_failures_batch', failing)
    converge_run._record_face_terminal_failure({'file_id': 4, 'dimension': 'face'}, state)
    assert state == {'known_terminal_failures': 1, 'errors': 1}
