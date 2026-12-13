# PURPOSE: Regression tests for Windows face-model import order.
# WHEN: Run after changing services.face_recognition startup logic.
# MAINTAIN: Keep this static; do not import torch, insightface, or load model weights.
# DO NOT: Touch source libraries, GPU models, or production databases.
from pathlib import Path


def test_face_service_imports_torch_before_insightface():
    text = Path("services/face_recognition.py").read_text(encoding="utf-8")
    ensure_body = text.split("def ensure_loaded", 1)[1].split("@staticmethod", 1)[0]

    assert "import numpy as np" not in text.split("class FaceRecognitionService", 1)[0]
    assert "_ensure_torch_loaded()" in ensure_body
    assert "_ensure_numpy()" in ensure_body
    assert ensure_body.index("_ensure_torch_loaded()") < ensure_body.index("_ensure_numpy()")
    assert ensure_body.index("_ensure_numpy()") < ensure_body.index("_fix_windows_dll_paths")
    assert ensure_body.index("_ensure_torch_loaded()") < ensure_body.index("import insightface")


def test_ondemand_pipeline_preloads_torch_before_numpy_for_taggers():
    text = Path("services/ondemand_pipeline.py").read_text(encoding="utf-8")
    top_level = text.split("def process_file_ondemand", 1)[0]

    assert "import numpy as np" not in top_level
    assert "def _ensure_torch_loaded_before_numpy" in text

    colors_body = text.split("def _extract_colors_from_image", 1)[1].split("def _detect_disguise", 1)[0]
    wd_body = text.split("def _run_wd_tagger", 1)[1].split("def _run_ram_tagger", 1)[0]

    assert colors_body.index("_ensure_torch_loaded_before_numpy()") < colors_body.index("import numpy as np")
    assert wd_body.index("_ensure_torch_loaded_before_numpy()") < wd_body.index("import numpy as np")
