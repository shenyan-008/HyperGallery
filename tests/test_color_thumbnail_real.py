# PURPOSE: Exercise real thumbnail decoding, KMeans and color/signature persistence with offline originals.
# DO NOT: Use production database paths, mock the color extractor, or start a Gallery server.
import io
import json

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def color_env(tmp_path, monkeypatch):
    import config
    from services import processing_settings, thumb_store, converge_run
    from models import database

    monkeypatch.setattr(config, "SETTINGS_DB_PATH", str(tmp_path / "settings.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {"color": str(tmp_path / "color_sig.db")})
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "legacy_sig.db"))
    monkeypatch.setattr(processing_settings, "get_setting", lambda key: None)
    store = thumb_store.ThumbnailStore(str(tmp_path / "thumbs.db"), cache_size_mb=1)
    store.initialize()
    monkeypatch.setattr(thumb_store, "get_thumb_store", lambda: store)
    engine = create_engine("sqlite:///" + str(tmp_path / "colors.db"))
    database.ColorsBase.metadata.create_all(engine)
    monkeypatch.setattr(database, "get_colors_session", sessionmaker(bind=engine))
    source = tmp_path / "offline" / "original.jpg"
    meta = (str(source), "album/original.jpg", ".jpg", "image")
    state = {"running": True, "done": 0, "success": 0, "errors": 0}
    yield converge_run, store, engine, meta, state
    store.close()
    engine.dispose()


def test_real_color_from_stored_thumbnail_succeeds_without_original(color_env, monkeypatch):
    from services import signatures, signature_store, thumb_store
    from models.database import FileColor
    converge_run, store, engine, meta, state = color_env
    monkeypatch.setattr(converge_run, "_dimension_source", lambda dim: "thumbnail")
    image = Image.new("RGB", (24, 24), (240, 10, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    store.save(thumb_store.make_thumbnail_key(meta[1]), buffer.getvalue(), "image/png")

    converge_run._run_color_dimension([7], {7: meta}, state)

    assert state["success"] == state["done"] == 1
    assert state["errors"] == 0
    with engine.connect() as connection:
        colors = json.loads(connection.execute(select(FileColor.dominant_colors)).scalar_one())
    assert colors == [{"hex": "#F00A14", "h": 357, "s": 92, "l": 49, "pct": 100}]
    assert signature_store.get_signature(7, "color") == signatures.color_signature()


def test_original_input_still_requires_the_selected_original(color_env, monkeypatch):
    from services import signature_store
    from models.database import FileColor
    converge_run, _store, engine, meta, state = color_env
    monkeypatch.setattr(converge_run, "_dimension_source", lambda dim: "original")
    converge_run._run_color_dimension([7], {7: meta}, state)
    assert state["success"] == 0 and state["errors"] == state["done"] == 1
    assert state["error_summary"] == {"color": {"FileNotFoundError": 1}}
    assert signature_store.get_signature(7, "color") is None
    with engine.connect() as connection:
        assert connection.execute(select(FileColor.file_id)).fetchall() == []
    assert str(meta[0]) not in json.dumps(state["error_samples"])


def test_missing_thumbnail_records_failure_without_a_false_signature(color_env, monkeypatch):
    from services import signature_store
    converge_run, _store, _engine, meta, state = color_env
    monkeypatch.setattr(converge_run, "_dimension_source", lambda dim: "thumbnail")
    converge_run._run_color_dimension([7], {7: meta}, state)
    assert state["success"] == 0 and state["errors"] == 1
    assert signature_store.get_signature(7, "color") is None
    assert state["error_samples"][0]["file_id"] == 7
