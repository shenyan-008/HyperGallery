# PURPOSE: Verify the single-file face probe emits numeric results without source metadata.
# WHEN: Diagnose a hardware-specific face-count difference on Photos_TEST.
# MAINTAIN: Use synthetic inference results only.
# DO NOT: Read real media, databases, or credentials.
from types import SimpleNamespace


def test_summarize_face_probe_results_is_numeric_and_path_free():
    from scripts.probe_face_file_id import summarize_results

    result = summarize_results(461, [
        [{"det_score": 0.50001}],
        [],
        [SimpleNamespace(det_score=0.49999), {"det_score": 0.75}],
    ])

    assert result == {
        "file_id": 461,
        "iterations": 3,
        "face_counts": [1, 0, 2],
        "det_scores": [[0.50001], [], [0.49999, 0.75]],
        "stable": False,
    }
    assert "path" not in repr(result).lower()
