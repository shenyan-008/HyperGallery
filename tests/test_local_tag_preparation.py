"""Local WD/RAM input preparation, with fake models and stores only."""
import io
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from PIL import Image

from services import ondemand_pipeline as pipeline


def _png(color):
    buf = io.BytesIO()
    Image.new("RGBA", (7, 3), color).save(buf, format="PNG")
    return buf.getvalue()


def _thumb_store(monkeypatch, load):
    monkeypatch.setitem(sys.modules, "services.thumb_store", SimpleNamespace(
        make_thumbnail_key=lambda relative_path: f"key:{relative_path}",
        get_thumb_store=lambda: SimpleNamespace(load=load),
    ))


def test_explicit_source_routing_and_detached_images(monkeypatch):
    thumb = _png((1, 2, 3, 4))
    original = _png((10, 20, 30, 40))
    reads = []

    def load(key):
        reads.append(("thumbnail", key))
        return (thumb, "image/png") if key == "key:kept.png" else (None, None)

    def open_source(path, mode):
        assert mode == "rb"
        reads.append(("original", path))
        return io.BytesIO(original)

    _thumb_store(monkeypatch, load)
    monkeypatch.setattr(pipeline, "open", open_source, raising=False)
    monkeypatch.setitem(sys.modules, "models.database", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "services.processing_settings", SimpleNamespace())

    cases = [
        ("kept.png", "thumbnail", None, (1, 2, 3, 4)),
        ("kept.png", "original", None, (10, 20, 30, 40)),
        ("missing.png", "thumbnail", original, (10, 20, 30, 40)),
    ]
    for relative, source, file_bytes, expected in cases:
        prepared = pipeline._prepare_local_tag_input(
            1, "disk.png", file_bytes, "tags_ram", relative, input_source=source,
        )
        image = prepared._for_runner(1, "tags_ram")
        assert image.mode == "RGBA"
        assert image.getpixel((0, 0)) == expected
        prepared.close()
        prepared.close()
        with pytest.raises(ValueError, match="closed"):
            prepared._for_runner(1, "tags_ram")
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))

    assert reads == [
        ("thumbnail", "key:kept.png"), ("original", "disk.png"),
        ("thumbnail", "key:missing.png"),
    ]


def test_corrupt_input_raises_before_inference(monkeypatch):
    _thumb_store(monkeypatch, lambda _key: (None, None))
    with pytest.raises(Image.UnidentifiedImageError):
        pipeline._prepare_local_tag_input(
            1, "unused.png", b"broken", "tags_ram", "missing.png",
            input_source="thumbnail",
        )


@pytest.fixture
def fake_taggers(monkeypatch):
    import services

    leader = threading.get_ident()
    events = []
    existing = set()
    state = SimpleNamespace(events=events, existing=existing, infer=None)

    def record(*event):
        assert threading.get_ident() == leader, event
        events.append(event)

    class Tag:
        pass

    class FileTag:
        pass

    class Query:
        def filter_by(self, **fields):
            self.fields = fields
            return self

        def count(self):
            return int(self.fields["file_id"] in existing)

        def delete(self):
            record("delete", self.fields["file_id"], self.fields["source"])

        def first(self):
            return SimpleNamespace(id=self.fields["name"])

    class Session:
        def query(self, model):
            assert model in (Tag, FileTag)
            return Query()

        def close(self):
            pass

        def commit(self):
            record("commit", self.source)

    def get_session(source):
        assert threading.get_ident() == leader
        session = Session()
        session.source = source
        return session

    def tag_pairs(source, image):
        record("infer", source)
        return state.infer(source, image)

    def local_only(*_args):
        pytest.fail("prepared inputs must not call remote inference")

    fake_db = SimpleNamespace(get_tag_session=get_session, Tag=Tag, FileTag=FileTag)
    fake_signature_store = SimpleNamespace(record_signature=lambda *args: record("signature", *args))
    fake_modules = {
        "models.database": fake_db,
        "services.signature_store": fake_signature_store,
        "services.signatures": SimpleNamespace(
            WD_STORAGE_FLOOR=0.50, RAM_STORAGE_FLOOR=0.50,
            tags_wd_signature=lambda: "wd-current", tags_ram_signature=lambda: "ram-current",
        ),
        "services.tag_store": SimpleNamespace(record_tag_store_change=lambda _session, **kwargs:
            record("change", kwargs["source"], kwargs["file_ids"])),
        "services.wd_tagger": SimpleNamespace(
            SKIP_TAGS={"skip"},
            get_tagger=lambda: SimpleNamespace(
                ensure_loaded=lambda: record('initialize', 'wd'),
                tag_names=["keep", "skip", "low", "rating", "keep"],
                tag_categories=[0, 0, 0, 9, 0],
                model=SimpleNamespace(
                    get_inputs=lambda: [SimpleNamespace(name="pixels")],
                    run=lambda _outputs, inputs: [[tag_pairs("wd", inputs["pixels"])]],
                ),
            ),
        ),
        "services.ram_tagger": SimpleNamespace(get_ram_tagger=lambda: SimpleNamespace(
            tag_with_scores=lambda image, floor: tag_pairs("ram", image) if floor == 0.5 else pytest.fail("floor"),
        )),
    }
    for module, fake in fake_modules.items():
        monkeypatch.setitem(sys.modules, module, fake)
    monkeypatch.setattr(services, "signature_store", fake_signature_store, raising=False)
    monkeypatch.setattr(pipeline, "_upsert_file_tag", lambda _session, *args: record("tag", *args))
    monkeypatch.setattr(pipeline, "_ensure_torch_loaded_before_numpy", lambda: None)
    monkeypatch.setattr(pipeline, "_remote_tag_pairs", local_only)
    return state


@pytest.mark.parametrize("source", ("wd", "ram"))
def test_bounded_prefetch_overlaps_and_runner_is_serial(monkeypatch, fake_taggers, source):
    image_bytes = _png((12, 34, 56, 0))
    first_reads = threading.Barrier(2)
    next_read = threading.Event()
    coordinator = threading.get_ident()
    reads = []

    def load(key):
        assert threading.get_ident() != coordinator
        reads.append(key)
        if key != "key:3.png":
            first_reads.wait(timeout=5)
        else:
            next_read.set()
        return image_bytes, "image/png"

    _thumb_store(monkeypatch, load)
    inference_count = 0

    def infer(_, image):
        nonlocal inference_count
        inference_count += 1
        if inference_count == 1:
            assert next_read.wait(timeout=5), "producer did not progress during serial inference"
        if source == "ram":
            assert image.mode == "RGBA"
            assert image.getpixel((0, 0)) == (12, 34, 56, 0)
            return [("keep", 0.50), ("low", 0.49)]

        import numpy as np

        old_input = Image.new("RGBA", (7, 7), "white")
        old_input.paste(Image.open(io.BytesIO(image_bytes)).convert("RGBA"), (0, 2))
        expected_rgb = old_input.convert("RGB").resize((448, 448), Image.LANCZOS)
        assert image.dtype == np.float32
        np.testing.assert_array_equal(image, np.asarray(expected_rgb)[None, :, :, ::-1])
        return [0.50, 0.9, 0.49, 0.9, 0.8]

    fake_taggers.infer = infer
    dimension = f"tags_{source}"
    runner = getattr(pipeline, f"_run_{source}_tagger")
    with ThreadPoolExecutor(max_workers=2) as executor:
        def submit(file_id):
            return executor.submit(
                pipeline._prepare_local_tag_input, file_id, "unused.png",
                dimension=dimension, relative_path=f"{file_id}.png", input_source="thumbnail",
            )

        window = [submit(1), submit(2)]
        for index in range(3):
            prepared = window.pop(0).result(timeout=6)
            if index == 0:
                window.append(submit(3))
            try:
                runner(index + 1, "unused.png", overwrite=True, prepared_input=prepared)
            finally:
                prepared.close()

    assert sorted(reads) == ["key:1.png", "key:2.png", "key:3.png"]
    assert [event for event in fake_taggers.events if event[0] != 'initialize'] == [
        event
        for file_id in (1, 2, 3)
        for event in (
            ("infer", source), ("tag", file_id, "keep", 0.50, source),
            ("change", source, (file_id,)), ("commit", source),
            ("signature", file_id, dimension, f"{source}-current"),
        )
    ]


@pytest.mark.parametrize("source", ("wd", "ram"))
def test_existing_skip_failure_and_empty_overwrite(monkeypatch, fake_taggers, source):
    file_id = 1
    dimension = f"tags_{source}"
    runner = getattr(pipeline, f"_run_{source}_tagger")
    fake_taggers.existing.add(file_id)
    monkeypatch.setattr(pipeline, "_load_tagging_image", lambda *_args, **_kwargs:
                        pytest.fail("runner tried to read the image"))
    runner(file_id, "unused.png")  # Legacy skip still avoids any image reads.
    assert fake_taggers.events == []

    image = Image.new("RGB", (448, 448))
    prepared = pipeline._PreparedLocalTagInput(file_id, dimension, image)

    def fail(*_args):
        raise RuntimeError("inference failed")

    try:
        fake_taggers.infer = fail
        with pytest.raises(RuntimeError, match="inference failed"):
            runner(file_id, "unused.png", overwrite=True, prepared_input=prepared)
        if source == 'wd':
            assert fake_taggers.events == [('initialize', 'wd'), ('infer', 'wd')]
        else:
            assert fake_taggers.events == [('infer', 'ram')]
        fake_taggers.events.clear()

        fake_taggers.infer = lambda *_args: []
        runner(file_id, "unused.png", overwrite=True, prepared_input=prepared)
    finally:
        prepared.close()

    assert [event for event in fake_taggers.events if event[0] != 'initialize'] == [
        ("infer", source), ("delete", file_id, source), ("change", source, (file_id,)),
        ("commit", source), ("signature", file_id, dimension, f"{source}-current"),
    ]
