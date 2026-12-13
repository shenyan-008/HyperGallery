# PURPOSE: per-dimension generation signatures (phase 1b) - encode the model/params an artifact
#          was produced with so the system can tell STALE (sig != current) from CURRENT/MISSING
#          without decoding the file.
# WHEN: read/extend when adding a processed dimension or changing its generation params.
# MAINTAIN: keep model params + input routing in sync with the real generators.
#           bump SCHEME_VERSION when the signature FORMAT changes (re-marks everything stale).
# DO NOT: read the file/DB here - signatures are computed purely from settings + fixed model params.
"""Generation signatures per dimension."""
import hashlib
import os

import config
import services.processing_settings as ps

# Bump when the signature string FORMAT changes (not when a param value changes -
# a value change is supposed to re-stale only the affected dimension).
SCHEME_VERSION = 2

# Fixed generation params - MUST match the actual generators.
WD_MODEL = "wd-eva02-large-tagger-v3"
WD_STORAGE_FLOOR = 0.50
WD_FLOOR = WD_STORAGE_FLOOR
RAM_MODEL = "ram_plus_swin_large_14m"
RAM_STORAGE_FLOOR = 0.50
RAM_FLOOR = RAM_STORAGE_FLOOR
TAG_OUTPUT_SCHEMA = "full-threshold-v1"
COLOR_N = 10
SCENE_MODEL = "rope_vit_reg4_b14_capi-places365"
SCENE_STORAGE_TOP_K = 25
SCENE_TOP_K = SCENE_STORAGE_TOP_K
FACE_MODEL = "buffalo_l"
FACE_DET_SIZE = 640


def _local_search_model() -> str:
    return (
        f"{getattr(config, 'CLIP_MODEL_NAME', 'clip')}|"
        f"{getattr(config, 'CLIP_PRETRAINED', '')}|"
        f"{getattr(config, 'ITOI_MODEL', '')}|"
        f"{getattr(config, 'SEARCH_GPU_PRECISION', 'fp32')}"
    )


def _remote_search_model() -> str:
    return (
        f"{getattr(config, 'REMOTE_SEARCH_MODEL_NAME', 'siglip2')}|"
        f"sha256={getattr(config, 'REMOTE_SEARCH_MODEL_SHA256', '')}|"
        f"{getattr(config, 'REMOTE_SEARCH_PRECISION', 'fp32')}"
    )


def _remote_scene_model() -> str:
    return (
        f"{getattr(config, 'REMOTE_SCENE_MODEL_NAME', SCENE_MODEL)}|"
        f"sha256={getattr(config, 'REMOTE_SCENE_MODEL_SHA256', '')}|"
        f"metadata_sha256={getattr(config, 'REMOTE_SCENE_METADATA_SHA256', '')}|fp32"
    )


# The dimensions that carry a generation signature.
DIMENSIONS = ("thumbnail", "tags_wd", "tags_ram", "color", "scene", "search", "face", "llm")
MODEL_DIMENSIONS = tuple(d for d in DIMENSIONS if d != "thumbnail")


def _thumb_params() -> str:
    return f"{ps.get_thumbnail_short_edge()}se|q{ps.get_thumbnail_quality()}"


def _source_sig(dimension: str) -> str:
    source = ps.get_dimension_input_source(dimension)
    if source == ps.INPUT_THUMBNAIL:
        return f"src=thumb({_thumb_params()})"
    return "src=original"


def current_dependencies() -> dict:
    """Dynamic cross-dimension dependencies for the current input-source settings."""
    return {dim: "thumbnail" for dim in MODEL_DIMENSIONS
            if ps.get_dimension_input_source(dim) == ps.INPUT_THUMBNAIL}


def __getattr__(name: str):
    """Dynamic compatibility attributes without import-time DB I/O or frozen config."""
    if name == "DEPENDS_ON":
        return current_dependencies()
    if name == "SEARCH_MODEL":
        return _local_search_model()
    if name == "REMOTE_SEARCH_MODEL":
        return _remote_search_model()
    if name == "REMOTE_SCENE_MODEL":
        return _remote_scene_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def thumbnail_signature() -> str:
    return f"v{SCHEME_VERSION}|thumb|{_thumb_params()}"


def tags_wd_signature() -> str:
    return (
        f"v{SCHEME_VERSION}|wd|{WD_MODEL}|floor{WD_FLOOR}|"
        f"output={TAG_OUTPUT_SCHEMA}|{_source_sig('tags_wd')}"
    )


def tags_ram_signature() -> str:
    return (
        f"v{SCHEME_VERSION}|ram|{RAM_MODEL}|floor{RAM_FLOOR}|"
        f"output={TAG_OUTPUT_SCHEMA}|{_source_sig('tags_ram')}"
    )


def color_signature() -> str:
    return f"v{SCHEME_VERSION}|color|kmeans|k{COLOR_N}|150px|{_source_sig('color')}"


def local_scene_backend() -> str:
    backend = os.environ.get('AISMART_LOCAL_SCENE_BACKEND', 'birder').strip().lower()
    if backend not in ('birder', 'onnx'):
        raise ValueError('AISMART_LOCAL_SCENE_BACKEND must be birder or onnx')
    return backend


def scene_signature() -> str:
    transport = os.environ.get("AISMART_GPU_PROCESS_TRANSPORT", "local").strip().lower()
    if transport == 'worker-api':
        model = _remote_scene_model()
    elif local_scene_backend() == 'onnx':
        model = f'{SCENE_MODEL}|backend=onnx-bicubic-fp32'
    else:
        model = SCENE_MODEL
    return f"v{SCHEME_VERSION}|scene|{model}|top{SCENE_TOP_K}|{_source_sig('scene')}"


def search_signature() -> str:
    transport = os.environ.get("AISMART_GPU_PROCESS_TRANSPORT", "local").strip().lower()
    model = _remote_search_model() if transport == "worker-api" else _local_search_model()
    return f"v{SCHEME_VERSION}|search|{model}|{_source_sig('search')}"


def face_signature() -> str:
    model = getattr(config, "FACE_MODEL_NAME", FACE_MODEL)
    det_size = tuple(getattr(config, "FACE_DET_SIZE", (FACE_DET_SIZE, FACE_DET_SIZE)))
    threshold = float(getattr(config, "FACE_DET_THRESH", 0.5))
    crop_size = int(getattr(config, "FACE_CROP_SIZE", 160))
    transport = os.environ.get("AISMART_FACE_PROCESS_TRANSPORT", "local").strip().lower()
    if transport == "worker-api":
        transport = "worker-api-gpu-required-v2"
    transport_suffix = "" if transport == "local" else f"|transport={transport}"
    source = _source_sig('face')
    if (
        model == FACE_MODEL
        and det_size == (FACE_DET_SIZE, FACE_DET_SIZE)
        and threshold == 0.5
        and crop_size == 160
        and source == "src=original"
    ):
        return f"v{SCHEME_VERSION}|face|{FACE_MODEL}|det{FACE_DET_SIZE}|{source}{transport_suffix}"
    width, height = det_size
    return (
        f"v3|face|{model}|det{width}x{height}|threshold{threshold:g}|"
        f"crop{crop_size}|modules=all|{source}{transport_suffix}"
    )


def llm_signature(runtime=None) -> str:
    """Signature for the exact provider snapshot used to generate descriptions."""
    from services.llm_provider_registry import (
        THINKING_ADAPTER_QWEN,
        get_active_runtime,
    )

    runtime = runtime or get_active_runtime()
    prompt = runtime.description_prompt or getattr(config, "LLM_DESCRIPTION_PROMPT", "")
    prompt_hash = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
    thinking = f"{runtime.thinking_adapter}:{runtime.reasoning_effort}"
    thinking_budget = getattr(runtime, "thinking_budget", None)
    if (
        runtime.thinking_adapter == THINKING_ADAPTER_QWEN
        and runtime.reasoning_effort != "off"
        and thinking_budget is not None
    ):
        thinking = f"{thinking}:budget={int(thinking_budget)}"
    signature = (
        f"v3|llm|provider={runtime.provider_id}|model={runtime.model}|"
        f"thinking={thinking}|"
        f"max={runtime.max_image_size}|tokens={runtime.max_tokens}|"
        f"temp={runtime.temperature:g}|prompt={prompt_hash}"
    )
    # Only an effective video prompt that differs from the built-in extends the
    # format; the default signature stays byte-identical so an upgrade never
    # re-marks existing descriptions stale (pre-filled default text included).
    default_video_prompt = getattr(config, "VIDEO_DESCRIPTION_PROMPT", "")
    video_prompt = runtime.video_description_prompt or default_video_prompt
    if video_prompt != default_video_prompt:
        video_hash = hashlib.sha1(video_prompt.encode("utf-8")).hexdigest()[:12]
        signature += f"|video_prompt={video_hash}"
    return f"{signature}|{_source_sig('llm')}"


def current_signatures() -> dict:
    """{dimension: current signature string} computed from current settings + model params."""
    return {
        "thumbnail": thumbnail_signature(),
        "tags_wd": tags_wd_signature(),
        "tags_ram": tags_ram_signature(),
        "color": color_signature(),
        "scene": scene_signature(),
        "search": search_signature(),
        "face": face_signature(),
        "llm": llm_signature(),
    }
