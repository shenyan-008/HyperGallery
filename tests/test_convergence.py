# PURPOSE: tests for services/convergence.py — pick the file set to (re)process per dimension+scope (1d, spec §3.2)
# WHEN: run when changing the scope→file-id selection
# MAINTAIN: keep in sync with services/convergence.py + services/signature_store.py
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



def _seed():
    from services import signature_store as st
    st.record_signature(1, "tags_wd", "CUR")   # current
    st.record_signature(2, "tags_wd", "OLD")   # stale
    st.record_signature(3, "tags_wd", "OLD")   # stale
    # universe = {1,2,3,4,5}; 4 and 5 have NO row -> missing


def test_scope_stale_returns_only_stale():
    _seed()
    from services import convergence
    ids = convergence.files_to_process("tags_wd", "CUR", [1, 2, 3, 4, 5], "stale")
    assert set(ids) == {2, 3}


def test_scope_stale_missing_returns_stale_plus_missing():
    _seed()
    from services import convergence
    ids = convergence.files_to_process("tags_wd", "CUR", [1, 2, 3, 4, 5], "stale_missing")
    assert set(ids) == {2, 3, 4, 5}


def test_scope_all_returns_everything():
    _seed()
    from services import convergence
    ids = convergence.files_to_process("tags_wd", "CUR", [1, 2, 3, 4, 5], "all")
    assert set(ids) == {1, 2, 3, 4, 5}


def test_invalid_scope_raises():
    from services import convergence
    with pytest.raises(ValueError):
        convergence.files_to_process("tags_wd", "CUR", [1], "bogus")


def test_orphan_stale_row_not_in_universe_is_excluded():
    # a stale row for a file no longer in the universe must not be processed
    from services import signature_store as st, convergence
    st.record_signature(99, "tags_wd", "OLD")
    ids = convergence.files_to_process("tags_wd", "CUR", [1, 2], "stale_missing")
    assert 99 not in ids


def test_dep_stale_selects_files_whose_dependency_is_stale():
    """A file whose own tag sig is CURRENT but whose thumbnail (dependency) is STALE must still be
    selected for re-tag — the cross-dimension bug (tag built on an out-of-date thumbnail)."""
    from services import signature_store as st, convergence
    st.record_signature(1, "tags_wd", "CUR")   # own sig current
    st.record_signature(2, "tags_wd", "CUR")   # own sig current
    # file 2's thumbnail is stale → selected even though its tag sig matches
    out = convergence.files_to_process("tags_wd", "CUR", [1, 2], "stale", dep_stale_ids={2})
    assert out == [2]


def test_dep_stale_without_a_tag_row_is_missing_not_stale():
    """A file with a stale thumbnail but NO tag row yet is 'missing', not 'stale' — only files that
    already have a tag artifact are pulled in by the dependency."""
    from services import signature_store as st, convergence
    st.record_signature(1, "tags_wd", "CUR")
    out = convergence.files_to_process("tags_wd", "CUR", [1, 3], "stale", dep_stale_ids={3})
    assert out == []   # file 3 has no tag row → not added to stale
