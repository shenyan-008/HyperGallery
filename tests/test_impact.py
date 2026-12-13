# PURPOSE: tests for services/impact.py — per-dimension stale/missing/current impact counts (1b)
# WHEN: run when changing the impact computation
# MAINTAIN: keep in sync with services/impact.py + services/signature_store.py
# DO NOT: depend on a real profile DB (autouse fixture isolates the signature store)
import pytest


@pytest.fixture(autouse=True)
def _isolated_sig_db(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", str(tmp_path / "sig.db"))
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(tmp_path / "thumb_sig.db"),
        "tags_wd": str(tmp_path / "tag_sig.db"),
        "tags_ram": str(tmp_path / "tag_sig.db"),
        "scene": str(tmp_path / "tag_sig.db"),
        "face": str(tmp_path / "face_sig.db"),
        "search": str(tmp_path / "search_sig.db"),
        "color": str(tmp_path / "color_sig.db"),
    })



def test_impact_for_dimension_splits_current_stale_missing():
    from services import signature_store as st, impact
    for f in (1, 2, 3):
        st.record_signature(f, "tags_wd", "CUR")
    st.record_signature(4, "tags_wd", "OLD")
    r = impact.impact_for_dimension("tags_wd", "CUR", universe_ids=set(range(1, 11)))
    assert r == {"total": 10, "current": 3, "stale": 1, "missing": 6}


def test_missing_is_clamped_non_negative():
    from services import signature_store as st, impact
    for f in (1, 2, 3, 4, 5):
        st.record_signature(f, "tags_wd", "CUR")
    r = impact.impact_for_dimension("tags_wd", "CUR", universe_ids={1, 2, 3})
    assert r["missing"] == 0  # files 4,5 are outside the universe → excluded, not negative


def test_empty_store_all_missing():
    from services import impact
    r = impact.impact_for_dimension("tags_ram", "CUR", universe_ids=set(range(1, 8)))
    assert r == {"total": 7, "current": 0, "stale": 0, "missing": 7}


def test_tag_current_requires_dependency_current():
    """A tag whose OWN signature matches but whose thumbnail (dependency) is NOT current must show
    as 冲突, not 最新 — otherwise 标签=最新 while 缩略图=冲突 (the reported cross-dimension bug)."""
    from services import signature_store as st, impact
    st.record_signature(1, "tags_wd", "CUR")   # own tag sig current
    st.record_signature(2, "tags_wd", "CUR")   # own tag sig current
    # file 1's thumbnail is current; file 2's is NOT (dep_current_ids only has 1)
    r = impact.impact_for_dimension("tags_wd", "CUR", universe_ids={1, 2}, dep_current_ids={1})
    assert r == {"total": 2, "current": 1, "stale": 1, "missing": 0}


def test_no_dependency_unchanged_behavior():
    """Without a dependency (thumbnail dimension itself), behavior is unchanged."""
    from services import signature_store as st, impact
    st.record_signature(1, "thumbnail", "CUR")
    st.record_signature(2, "thumbnail", "OLD")
    r = impact.impact_for_dimension("thumbnail", "CUR", universe_ids={1, 2})
    assert r == {"total": 2, "current": 1, "stale": 1, "missing": 0}


def test_orphan_rows_outside_universe_are_excluded():
    """A signature row for a file no longer in the universe (deleted file, or a wrong-file_type
    row like a legacy video thumbnail sig) must NOT count as stale — else the convergence loop
    looks like it never closes (the real bug seen on photos_test: thumbnail stuck at stale=1)."""
    from services import signature_store as st, impact
    st.record_signature(1, "thumbnail", "CUR")      # in universe, current
    st.record_signature(248, "thumbnail", "OLD")    # orphan (e.g. a video) NOT in universe
    r = impact.impact_for_dimension("thumbnail", "CUR", universe_ids={1})
    assert r == {"total": 1, "current": 1, "stale": 0, "missing": 0}



def test_compute_impact_uses_dynamic_thumbnail_dependencies(monkeypatch):
    from services import impact, signature_store as st, signatures
    import services.processing_settings as ps

    monkeypatch.setattr(impact, "_image_ids", lambda: {1})
    monkeypatch.setattr(ps, "get_thumbnail_short_edge", lambda: 640)
    monkeypatch.setattr(ps, "get_thumbnail_quality", lambda: 85)

    source = {dim: "original" for dim in signatures.MODEL_DIMENSIONS}
    monkeypatch.setattr(ps, "get_dimension_input_source", lambda dim: source.get(dim, "original"))
    cur = signatures.current_signatures()
    st.record_signature(1, "thumbnail", "OLD")
    st.record_signature(1, "search", cur["search"])
    out = impact.compute_impact()
    assert out["search"]["current"] == 1
    assert out["search"]["stale"] == 0

    source["search"] = "thumbnail"
    cur = signatures.current_signatures()
    st.record_signature(1, "search", cur["search"])
    out = impact.compute_impact()
    assert out["search"]["current"] == 0
    assert out["search"]["stale"] == 1
