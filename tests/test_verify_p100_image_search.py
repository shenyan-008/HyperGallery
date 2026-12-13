# PURPOSE: Verify strict ID-set auditing for a committed P100 image-search index.
# WHEN: Search signatures, feature parts, or FAISS persistence logic changes.
# MAINTAIN: Keep checks numeric and independent of profile media.
# DO NOT: Read databases, indexes, source paths, or media.
import pytest

from scripts.verify_p100_image_search import _validate_index_id_sets


def test_image_search_id_sets_must_match_without_duplicates():
    assert _validate_index_id_sets([1, 2], [2, 1], [1, 2], 2, 2) == 2

    with pytest.raises(RuntimeError, match="duplicate FAISS"):
        _validate_index_id_sets([1, 2], [1, 2], [1, 1], 2, 2)
    with pytest.raises(RuntimeError, match="sets disagree"):
        _validate_index_id_sets([1, 2], [1, 3], [1, 2], 2, 2)
    with pytest.raises(RuntimeError, match="vector counts disagree"):
        _validate_index_id_sets([1, 2], [1, 2], [1, 2], 3, 2)
