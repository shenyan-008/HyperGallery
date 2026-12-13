# PURPOSE: Exercise shared local face read/decode/detect/crop without native models or profile state.
# WHEN: Changing the bounded-prefetch face preparation APIs or their legacy path wrappers.
# MAINTAIN: Fake cv2/numpy/config/model boundaries; use only synthetic in-memory arrays and bytes.
# DO NOT: Load app, real config, databases, ML libraries, services, or source photos.
import importlib.util
import os
import tempfile
from pathlib import Path
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "services" / "face_recognition.py"


def load_service_module():
    config = ModuleType("config")
    config.FACE_CROP_SIZE = 160
    progress = ModuleType("services.face_progress")
    services = ModuleType("services")
    services.face_progress = progress
    stubs = {"config": config, "services": services, "services.face_progress": progress}
    spec = importlib.util.spec_from_file_location("_isolated_local_face_preparation", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class FakeImage:
    def __init__(self, height=100, width=200, channels=3, *, pixels="BGR"):
        self.shape = (height, width, channels)
        self.size = height * width * channels
        self.pixels = pixels
        self.slices = []

    def __getitem__(self, indexes):
        self.slices.append(indexes)
        y, x = indexes
        height, width = self.shape[:2]
        top, bottom, step_y = y.indices(height)
        left, right, step_x = x.indices(width)
        return FakeImage(len(range(top, bottom, step_y)), len(range(left, right, step_x)),
                         pixels=self.pixels)


class FakeBBox:
    def __init__(self, values):
        self.values = values

    def astype(self, dtype):
        return SimpleNamespace(tolist=lambda: [dtype(value) for value in self.values])


def fake_cv2(image=None):
    cv2 = ModuleType("cv2")
    cv2.IMREAD_COLOR = 1
    cv2.INTER_AREA = 3
    cv2.IMWRITE_JPEG_QUALITY = 1
    cv2.imread = Mock(return_value=image)
    cv2.imdecode = Mock(return_value=image)
    cv2.resize = Mock(side_effect=lambda crop, size, interpolation: crop)
    cv2.imencode = Mock(return_value=(True, SimpleNamespace(tobytes=lambda: b"jpeg-face")))
    return cv2


class LocalFacePreparationTests(unittest.TestCase):
    def setUp(self):
        self.module = load_service_module()
        self.image = FakeImage()
        self.cv2 = fake_cv2(self.image)

    def service(self, faces=()):
        service = self.module.FaceRecognitionService()
        service.ensure_loaded = Mock()
        service._app = SimpleNamespace(get=Mock(return_value=list(faces)))
        return service

    def test_path_preparation_keeps_imread_defaults_and_bgr_identity(self):
        with patch.dict(sys.modules, {"cv2": self.cv2}), \
                patch.object(self.module, "_ensure_torch_loaded", side_effect=AssertionError("no torch")), \
                patch.object(self.module, "_ensure_numpy", side_effect=AssertionError("no native setup")):
            self.assertIs(self.module.prepare_face_image(Path("synthetic.jpg")), self.image)
        self.cv2.imread.assert_called_once_with(os.fspath(Path("synthetic.jpg")))
        self.cv2.imdecode.assert_not_called()
        self.assertEqual(self.image.pixels, "BGR")

    def test_encoded_bytes_decode_in_memory_once_without_path_or_color_conversion(self):
        encoded = object()
        numpy = ModuleType("numpy")
        numpy.uint8 = object()
        numpy.frombuffer = Mock(return_value=encoded)
        for payload in (b"encoded", bytearray(b"encoded"), memoryview(b"encoded")):
            with patch.dict(sys.modules, {"cv2": self.cv2, "numpy": numpy}):
                self.assertIs(self.module.prepare_face_image(payload), self.image)
            numpy.frombuffer.assert_called_with(payload, dtype=numpy.uint8)
            self.cv2.imdecode.assert_called_with(encoded, self.cv2.IMREAD_COLOR)
        self.assertEqual(self.cv2.imdecode.call_count, 3)
        self.cv2.imread.assert_not_called()

    def test_path_imread_failure_uses_unicode_safe_encoded_bytes(self):
        numpy = ModuleType('numpy')
        numpy.uint8 = object()
        numpy.frombuffer = Mock(return_value='encoded')
        self.cv2.imread.return_value = None
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'cv2': self.cv2, 'numpy': numpy}):
            path = Path(tmp) / '公开测试.png'
            path.write_bytes(b'image-bytes')
            self.assertIs(self.module.prepare_face_image(path), self.image)
        numpy.frombuffer.assert_called_once_with(b'image-bytes', dtype=numpy.uint8)
        self.cv2.imdecode.assert_called_once_with('encoded', self.cv2.IMREAD_COLOR)

    def test_invalid_decode_is_not_a_successful_zero_face_scan(self):
        for decoded in (None, FakeImage(height=0), FakeImage(channels=1)):
            self.cv2.imread.return_value = decoded
            with patch.dict(sys.modules, {"cv2": self.cv2}):
                with self.assertRaisesRegex(ValueError, "decoded BGR"):
                    self.module.prepare_face_image("synthetic.jpg")

    def test_unsupported_input_and_empty_buffer_fail_before_inference(self):
        numpy = ModuleType("numpy")
        numpy.frombuffer = Mock()
        with patch.dict(sys.modules, {"cv2": self.cv2, "numpy": numpy}):
            with self.assertRaises(TypeError):
                self.module.prepare_face_image(object())
            with self.assertRaisesRegex(ValueError, "empty"):
                self.module.prepare_face_image(b"")
        numpy.frombuffer.assert_not_called()
        self.cv2.imdecode.assert_not_called()

    def test_detection_preserves_model_outputs_and_does_not_read_or_decode(self):
        embeddings = [object(), object(), object()]
        faces = [SimpleNamespace(bbox=FakeBBox([1.8, 2.1, 30.9, 40.4]), det_score=0.95,
                                 normed_embedding=embeddings[0], age=21.9, gender=1),
                 SimpleNamespace(bbox=FakeBBox([4, 5, 50, 60]), det_score=0.8,
                                 normed_embedding=embeddings[1], age=None, gender=0),
                 SimpleNamespace(bbox=FakeBBox([7, 8, 70, 80]), det_score=0.7,
                                 normed_embedding=embeddings[2], age=None, gender=None)]
        service = self.service(faces)
        with patch.dict(sys.modules, {"cv2": self.cv2}), \
                patch.object(self.module, "prepare_face_image", side_effect=AssertionError("must reuse array")):
            result = service.detect_faces_from_array(self.image)
        service.ensure_loaded.assert_called_once_with()
        service._app.get.assert_called_once_with(self.image)
        self.assertEqual(result[0]["bbox"], [1, 2, 30, 40])
        self.assertEqual([item["age"] for item in result], [21, 0, 0])
        self.assertEqual([item["gender"] for item in result], ["M", "F", ""])
        self.assertEqual([item["det_score"] for item in result], [0.95, 0.8, 0.7])
        for item, embedding in zip(result, embeddings):
            self.assertIs(item["embedding"], embedding)
        self.cv2.imread.assert_not_called()
        self.cv2.imdecode.assert_not_called()

    def test_empty_model_result_and_strict_array_errors(self):
        service = self.service()
        self.assertEqual(service.detect_faces_from_array(self.image), [])
        with self.assertRaises(ValueError):
            service.detect_faces_from_array(None)
        service._app.get.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            service.detect_faces_from_array(self.image)

    def test_legacy_detection_delegates_and_keeps_error_contract(self):
        service = self.service()
        with patch.object(self.module, "prepare_face_image", return_value=self.image) as prepare, \
                patch.object(service, "detect_faces_from_array", return_value=[{"bbox": [1, 2, 3, 4]}]) as detect:
            self.assertEqual(service.detect_faces("synthetic.jpg"), [{"bbox": [1, 2, 3, 4]}])
            prepare.assert_called_once_with("synthetic.jpg")
            detect.assert_called_once_with(self.image)
        with patch.object(self.module, "prepare_face_image", side_effect=ValueError("bad image")):
            self.assertEqual(service.detect_faces("synthetic.jpg"), [])
        service.ensure_loaded.side_effect = RuntimeError("model unavailable")
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            service.detect_faces("synthetic.jpg")

    def test_array_crop_keeps_padding_size_bgr_and_jpeg_options(self):
        service = self.service()
        with patch.dict(sys.modules, {"cv2": self.cv2}):
            self.assertEqual(service.crop_face_array_to_blob(self.image, [20, 30, 80, 70]), b"jpeg-face")
        self.assertEqual(self.image.slices, [(slice(18, 82), slice(2, 98))])
        crop, size = self.cv2.resize.call_args.args
        self.assertEqual(crop.shape, (64, 96, 3))
        self.assertEqual(crop.pixels, "BGR")
        self.assertEqual(size, (160, 160))
        self.assertEqual(self.cv2.resize.call_args.kwargs, {"interpolation": self.cv2.INTER_AREA})
        self.cv2.imencode.assert_called_once_with(".jpg", crop, [self.cv2.IMWRITE_JPEG_QUALITY, 90])
        service.ensure_loaded.assert_not_called()
        self.cv2.imread.assert_not_called()
        self.cv2.imdecode.assert_not_called()

    def test_array_crop_clips_at_image_edges_without_changing_source(self):
        self.module.config.FACE_CROP_SIZE = 80
        with patch.dict(sys.modules, {"cv2": self.cv2}):
            result = self.service().crop_face_array_to_blob(self.image, [0, 0, 200, 100])
        self.assertEqual(result, b"jpeg-face")
        self.assertEqual(self.image.slices, [(slice(0, 100), slice(0, 200))])
        self.assertEqual(self.cv2.resize.call_args.args[1], (80, 80))
        self.assertEqual(self.image.shape, (100, 200, 3))
        self.assertEqual(self.image.pixels, "BGR")

    def test_crop_invalid_empty_and_failed_encoding_keep_empty_bytes(self):
        service = self.service()
        with patch.dict(sys.modules, {"cv2": self.cv2}):
            self.assertEqual(service.crop_face_array_to_blob(None, [0, 0, 1, 1]), b"")
            self.assertEqual(service.crop_face_array_to_blob(self.image, [50, 50, 50, 50]), b"")
            self.cv2.imencode.return_value = (False, None)
            self.assertEqual(service.crop_face_array_to_blob(self.image, [1, 2, 30, 40]), b"")
            self.cv2.resize.side_effect = RuntimeError("resize failed")
            self.assertEqual(service.crop_face_array_to_blob(self.image, [1, 2, 30, 40]), b"")

    def test_legacy_crop_delegates_and_preserves_failure_fallback(self):
        service = self.service()
        bbox = [1, 2, 30, 40]
        with patch.object(self.module, "prepare_face_image", return_value=self.image) as prepare, \
                patch.object(service, "crop_face_array_to_blob", return_value=b"crop") as crop:
            self.assertEqual(service.crop_face_to_blob("synthetic.jpg", bbox), b"crop")
            prepare.assert_called_once_with("synthetic.jpg")
            crop.assert_called_once_with(self.image, bbox)
        with patch.object(self.module, "prepare_face_image", side_effect=ValueError("bad decode")):
            self.assertEqual(service.crop_face_to_blob("synthetic.jpg", bbox), b"")

    def test_one_read_and_decode_is_shared_by_all_detected_face_crops(self):
        service = self.service()
        numpy = ModuleType("numpy")
        numpy.uint8 = object()
        numpy.frombuffer = Mock(return_value=object())
        with patch.dict(sys.modules, {"cv2": self.cv2, "numpy": numpy}):
            image = self.module.prepare_face_image(b"synthetic encoded image")
            service.detect_faces_from_array(image)
            for bbox in ([1, 2, 30, 40], [50, 50, 80, 80], [100, 10, 180, 90]):
                self.assertEqual(service.crop_face_array_to_blob(image, bbox), b"jpeg-face")
        self.cv2.imread.assert_not_called()
        self.cv2.imdecode.assert_called_once()
        self.assertEqual(self.cv2.resize.call_count, 3)
        service._app.get.assert_called_once_with(self.image)

    def test_two_prefetch_reads_overlap_without_loading_model_or_native_settings(self):
        barrier = threading.Barrier(2)
        thread_ids = set()
        lock = threading.Lock()
        def read(_path):
            with lock:
                thread_ids.add(threading.get_ident())
            barrier.wait(timeout=5)
            return FakeImage()
        self.cv2.imread.side_effect = read
        before = dict(os.environ)
        with patch.dict(sys.modules, {"cv2": self.cv2}), \
                patch.object(self.module, "_ensure_torch_loaded", side_effect=AssertionError("no torch")), \
                patch.object(self.module, "_ensure_numpy", side_effect=AssertionError("no native setup")), \
                patch.object(self.module.FaceRecognitionService, "ensure_loaded", side_effect=AssertionError("no model")):
            with ThreadPoolExecutor(max_workers=2) as pool:
                images = list(pool.map(self.module.prepare_face_image, ["synthetic-1.jpg", "synthetic-2.jpg"]))
        self.assertEqual(len(thread_ids), 2)
        self.assertEqual(len(images), 2)
        self.assertIsNot(images[0], images[1])
        self.assertEqual(dict(os.environ), before)


if __name__ == "__main__":
    unittest.main()
