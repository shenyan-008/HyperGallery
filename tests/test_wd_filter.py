# tests/test_wd_filter.py
"""_wd_filter: full English vocab >= floor, skip meta/rating, no top-N cap."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_wd_filter_keeps_all_above_floor_english_no_cap():
    from services.ondemand_pipeline import _wd_filter
    names = [f"tag{i}" for i in range(13)] + ["rating_meta", "highres"]
    cats = [0] * 13 + [9, 0]
    output = [0.30] * 13 + [0.99, 0.99]
    skip = {"highres"}
    res = _wd_filter(output, names, cats, skip_tags=skip, floor=0.25)
    got = {r['tag_name'] for r in res}
    assert got == {f"tag{i}" for i in range(13)}
    assert all(r['confidence'] == 0.30 for r in res)


def test_wd_filter_drops_below_floor():
    from services.ondemand_pipeline import _wd_filter
    res = _wd_filter([0.24, 0.26], ["a", "b"], [0, 0], skip_tags=set(), floor=0.25)
    assert {r['tag_name'] for r in res} == {"b"}
