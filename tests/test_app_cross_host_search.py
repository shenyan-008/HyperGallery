# PURPOSE: Keep Gallery App search usable after an unchanged profile moves from Windows to Linux.
# WHEN: App dependencies, search path resolution, or real acceptance helpers change.
# MAINTAIN: Require CPU FAISS in App and resolve source media only from relative paths.
# DO NOT: Import model runtimes, read media, start Docker, or rewrite stored database paths.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_app_image_includes_cpu_faiss_for_existing_search_indexes():
    requirements = (ROOT / "requirements" / "app.txt").read_text("utf-8").splitlines()
    assert "faiss-cpu==1.11.0" in requirements


def test_search_results_ignore_stale_stored_absolute_paths():
    source = (ROOT / "services" / "image_search.py").read_text("utf-8")
    resolver = source.split("def _file_paths_for_ids", 1)[1].split("\n    #", 1)[0]
    assert "source_relative_path(relative_path)" in resolver
    assert "absolute_path or source_relative_path" not in resolver


def test_real_search_acceptance_helpers_resolve_the_current_library_root():
    browser = (ROOT / "scripts" / "run_search_browser_sample.py").read_text("utf-8")
    verifier = (ROOT / "scripts" / "verify_p100_image_search.py").read_text("utf-8")
    assert "source_relative_path" in browser
    assert "query(File.absolute_path)" not in browser
    assert "source_relative_path(record.relative_path)" in verifier
    assert "_read_original_bytes(record.absolute_path)" not in verifier
