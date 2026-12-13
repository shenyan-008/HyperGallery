# PURPOSE: tests for services/signatures.py - per-dimension generation signatures (phase 1b)
# WHEN: run when changing the signature scheme or its inputs
# MAINTAIN: keep in sync with services/signatures.py + the real generation params
# DO NOT: assert exact signature strings beyond the documented contract (they may gain fields)
import services.signatures as sig


MODEL_DIMS = ("tags_wd", "tags_ram", "color", "scene", "search", "face", "llm")


def test_current_signatures_has_all_signed_dimensions(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    cur = sig.current_signatures()
    assert set(cur) == {"thumbnail", *MODEL_DIMS}
    assert all(isinstance(v, str) and v for v in cur.values())


def test_original_fed_signature_ignores_thumbnail_params(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: "original")
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    c85 = sig.color_signature()
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 90)
    assert sig.color_signature() == c85


def test_thumbnail_signature_reflects_settings(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    s640 = sig.thumbnail_signature()
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 768)
    s768 = sig.thumbnail_signature()
    assert s640 != s768


def test_tag_signatures_depend_on_thumbnail_input(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: "thumbnail")
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    wd85, ram85 = sig.tags_wd_signature(), sig.tags_ram_signature()
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 90)
    assert sig.tags_wd_signature() != wd85
    assert sig.tags_ram_signature() != ram85


def test_wd_and_ram_signatures_differ(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    assert sig.tags_wd_signature() != sig.tags_ram_signature()


def test_tag_signatures_encode_full_threshold_output_contract():
    import services.signatures as sig

    assert "output=full-threshold-v1" in sig.tags_wd_signature()
    assert "output=full-threshold-v1" in sig.tags_ram_signature()


def test_remote_search_signature_binds_siglip2_checkpoint(monkeypatch):
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")

    value = sig.search_signature()

    assert "siglip2-so400m-patch16-384" in value
    assert "sha256=422750e06216f053d85d4176fb6a9d4c5e71ded2d1b7c7e0e6c2efd909a1e427" in value
    assert "|fp32|" in value


def test_remote_search_signature_separates_fp16_vectors(monkeypatch):
    import config

    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")
    monkeypatch.setattr(config, "REMOTE_SEARCH_PRECISION", "fp16")

    assert "|fp16|" in sig.search_signature()


def test_remote_scene_signature_binds_onnx_metadata_precision_and_top_25(monkeypatch):
    monkeypatch.setenv("AISMART_GPU_PROCESS_TRANSPORT", "worker-api")

    value = sig.scene_signature()

    assert "rope_vit_reg4_b14_capi-places365" in value
    assert "sha256=1f15b8b62947f899bf07c40b49d8b74d8154f93ebe90dd2753344cac8ed097a2" in value
    assert "metadata_sha256=242fe09aaafcb5f56d805cfd3cd1c5b78f8be47a153b88d275335a2383160fd8" in value
    assert "fp32" in value
    assert "top25" in value


def test_scheme_version_bump_changes_all(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    before = sig.thumbnail_signature()
    monkeypatch.setattr(sig, "SCHEME_VERSION", sig.SCHEME_VERSION + 1)
    assert sig.thumbnail_signature() != before


def test_all_model_dimensions_can_be_thumbnail_fed(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: "thumbnail")

    cur = sig.current_signatures()
    assert all("src=thumb(" in cur[d] for d in MODEL_DIMS)
    assert sig.current_dependencies() == {d: "thumbnail" for d in MODEL_DIMS}


def test_all_model_dimensions_can_be_original_fed(monkeypatch):
    import services.processing_settings as ps
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: "original")

    cur = sig.current_signatures()
    assert all("src=original" in cur[d] for d in MODEL_DIMS)
    assert sig.current_dependencies() == {}


def test_face_signature_preserves_legacy_defaults_and_tracks_real_parameters(monkeypatch):
    import config
    import services.processing_settings as ps

    monkeypatch.setattr(config, "FACE_MODEL_NAME", "buffalo_l")
    monkeypatch.setattr(config, "FACE_DET_SIZE", (640, 640))
    monkeypatch.setattr(config, "FACE_DET_THRESH", 0.5)
    monkeypatch.setattr(config, "FACE_CROP_SIZE", 160)
    monkeypatch.setenv("AISMART_FACE_PROCESS_TRANSPORT", "local")
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda _dim: "original")
    assert sig.face_signature() == "v2|face|buffalo_l|det640|src=original"

    monkeypatch.setattr(config, "FACE_DET_THRESH", 0.35)
    assert "threshold0.35" in sig.face_signature()
    monkeypatch.setattr(config, "FACE_CROP_SIZE", 192)
    assert "crop192" in sig.face_signature()
