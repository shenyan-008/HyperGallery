# PURPOSE: Regression tests for the external Gallery copy boundary.
# WHEN: Run after copying or refactoring the standalone Gallery project.
# MAINTAIN: Keep this test text-only and independent of source image contents.
# DO NOT: Read source library contents, start services, or touch production databases.
from pathlib import Path


TEXT_EXTENSIONS = {
    ".py",
    ".js",
    ".css",
    ".html",
    ".json",
    ".txt",
    ".md",
    ".qml",
}


def test_external_gallery_copy_references_v15_only_for_photos_test_source():
    project_root = Path(__file__).resolve().parents[1]
    legacy_root = ("E:" + "\\AISmart Gallery" + "\\V15")
    allowed_source = legacy_root + "\\Photos_TEST"
    allowed_source_forward = allowed_source.replace("\\", "/")
    forbidden_database = legacy_root + "\\database"
    forbidden_database_forward = forbidden_database.replace("\\", "/")
    legacy_roots = (legacy_root, legacy_root.replace("\\", "/"))
    allowed_sources = (allowed_source, allowed_source_forward)
    forbidden_databases = (forbidden_database, forbidden_database_forward)
    offenders = []

    for path in project_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        if any(part in {".pytest_cache", "__pycache__", "vips-dev-x64-all-8.18.2"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        has_legacy_root = any(token in text for token in legacy_roots)
        has_allowed_source = any(token in text for token in allowed_sources)
        has_forbidden_database = any(token in text for token in forbidden_databases)
        if has_forbidden_database or (has_legacy_root and not has_allowed_source):
            offenders.append(str(path.relative_to(project_root)))

    assert offenders == []
