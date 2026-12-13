# PURPOSE: Lock the real Gallery UI regressions found during Docker acceptance.
# WHEN: Tag hydration, color search UI, or real-media browser acceptance changes.
# MAINTAIN: Keep assertions focused on user-visible behavior and privacy-safe proof.
# DO NOT: Start Docker, inspect media contents, or depend on the protected profile.
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_existing_tags_hydrate_without_creating_user_tag_writes():
    source = (ROOT / "static" / "js" / "tags.js").read_text("utf-8")

    assert "_hydratingFileTags" in source
    assert "if (this._hydratingFileTags) return;" in source
    assert "fileId !== this.currentFileId" in source


def test_color_palette_is_above_gallery_and_has_selectable_swatches():
    main_css = (ROOT / "static" / "css" / "main.css").read_text("utf-8")
    search_css = (ROOT / "static" / "css" / "search.css").read_text("utf-8")
    search_js = (ROOT / "static" / "js" / "search.js").read_text("utf-8")
    top_bar = main_css.split("#top-bar {", 1)[1].split("}", 1)[0]

    assert "position: relative" in top_bar
    assert "color-swatch-grid" in search_css
    assert "color-swatch" in search_js
    assert "data-color" in search_js


def test_real_interaction_acceptance_covers_media_color_and_tag_hydration():
    source = (
        ROOT / "scripts" / "playwright_gallery_app_interactions.py"
    ).read_text("utf-8")

    assert "successful_original_responses" in source
    assert "successful_thumbnail_responses" in source
    assert "file_tag_posts" in source
    assert "color_swatch_count" in source
    assert "page.screenshot" not in source
    assert "print(source_item" not in source
    assert "json.dumps(source_item" not in source


def test_color_results_and_timeline_keep_dominant_color_swatches():
    search_route = (ROOT / "routes" / "search.py").read_text("utf-8")
    gallery_css = (ROOT / "static" / "css" / "gallery.css").read_text("utf-8")
    browser = (
        ROOT / "scripts" / "playwright_gallery_app_interactions.py"
    ).read_text("utf-8")

    color_route = search_route.split("async def search_by_color", 1)[1].split(
        "@search_router.get", 1
    )[0]
    assert "await enrich_gallery_files_with_colors(files_data)" in color_route
    assert ".justified-group .thumb-colors {" in gallery_css
    timeline_colors = gallery_css.split(
        ".justified-group .thumb-colors {", 1
    )[1].split("}", 1)[0]
    assert "display: flex" in timeline_colors
    assert "position: static" in timeline_colors
    assert "background: var(--bg-card)" in timeline_colors
    assert "color_result_swatches" in browser
    assert "timeline_swatches" in browser
    assert "timeline_colors_below_images" in browser


def test_every_gallery_result_api_enriches_dominant_colors():
    route_contracts = {
        "gallery.py": ("async def get_gallery", "enrich_gallery_files_with_colors"),
        "favorites.py": ("async def get_favorites", "enrich_gallery_files_with_colors"),
        "faces.py": ("async def get_person_files", "enrich_gallery_files_with_colors"),
        "tags.py": ("async def get_tag_files", "enrich_gallery_files_with_colors"),
        "search.py": ("async def search_files", "enrich_gallery_files_with_colors"),
        "image_search.py": ("async def search_by_image", "enrich_gallery_files_with_colors"),
        "video_search.py": ("async def search_video_by_image", "enrich_gallery_files_with_colors"),
    }

    for filename, (endpoint, helper) in route_contracts.items():
        source = (ROOT / "routes" / filename).read_text("utf-8")
        endpoint_source = source.split(endpoint, 1)[1]
        assert helper in endpoint_source, f"{filename}:{endpoint} omits dominant colors"

    search_source = (ROOT / "routes" / "search.py").read_text("utf-8")
    color_endpoint = search_source.split("async def search_by_color", 1)[1].split(
        "async def search_files", 1
    )[0]
    assert "enrich_gallery_files_with_colors" in color_endpoint

    browser = (
        ROOT / "scripts" / "playwright_gallery_app_interactions.py"
    ).read_text("utf-8")
    for result_kind in (
        "person_result_swatches",
        "tag_result_swatches",
        "favorite_result_swatches",
        "filename_result_swatches",
        "image_search_result_swatches",
    ):
        assert result_kind in browser


def test_person_filter_supersedes_inflight_full_gallery_request():
    source = (ROOT / "static" / "js" / "faces.js").read_text("utf-8")
    method = source.split("async _loadPersonFiles(personId, page = 1)", 1)[1]
    method = method.split("_clearActive()", 1)[0]

    assert "App._galleryRequestSeq += 1" in method
    assert method.index("App._galleryRequestSeq += 1") < method.index("await fetch")
    assert "const requestId = ++this._personRequestSeq" in method
    assert "requestId !== this._personRequestSeq" in method
