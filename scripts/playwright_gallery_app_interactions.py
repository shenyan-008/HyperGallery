# PURPOSE: Verify real Gallery media, tag hydration, and color search without inspecting content.
# WHEN: Run against the final Photos_TEST Docker deployment on port 37423.
# MAINTAIN: Emit numbers only and reject external requests, server errors, and hidden controls.
# DO NOT: Take screenshots, print private metadata, mutate tags, or contact external hosts.
from __future__ import annotations

import json
import os
from urllib.parse import quote, urlparse

from playwright.sync_api import sync_playwright


PAGE_URL = os.environ.get("AISMART_GALLERY_URL", "http://127.0.0.1:37423/")


def main() -> int:
    counters = {
        "blocked_external_requests": 0,
        "successful_original_responses": 0,
        "successful_thumbnail_responses": 0,
        "file_tag_posts": 0,
        "server_errors": 0,
        "page_errors": 0,
    }
    allowed_hosts = {"127.0.0.1", "localhost"}

    def wait_for_result_swatches(page) -> int:
        page.wait_for_function(
            """
            () => {
                const items = [...document.querySelectorAll('.thumb-item')];
                return items.length > 0 && items.every(
                    item => item.querySelector('.thumb-colors .thumb-color-dot')
                );
            }
            """,
            timeout=30_000,
        )
        return page.locator(".thumb-item .thumb-colors").count()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()

        def route_request(route) -> None:
            parsed = urlparse(route.request.url)
            if parsed.hostname not in allowed_hosts:
                counters["blocked_external_requests"] += 1
                route.abort()
                return
            if route.request.method == "POST" and parsed.path == "/api/file_tags":
                counters["file_tag_posts"] += 1
            route.continue_()

        def on_response(response) -> None:
            path = urlparse(response.url).path
            if response.status >= 500:
                counters["server_errors"] += 1
            if response.status == 200 and path.startswith("/api/file/"):
                counters["successful_original_responses"] += 1
            if response.status == 200 and path.startswith("/api/thumbnail/"):
                counters["successful_thumbnail_responses"] += 1

        page.route("**/*", route_request)
        page.on("response", on_response)
        page.on(
            "pageerror",
            lambda _error: counters.__setitem__(
                "page_errors", counters["page_errors"] + 1
            ),
        )

        page.goto(PAGE_URL, wait_until="domcontentloaded")
        page.wait_for_function(
            """
            [...document.querySelectorAll('.thumb-item img')]
                .filter(item => item.complete && item.naturalWidth > 0).length >= 10
            """,
            timeout=60_000,
        )
        initial_result_swatches = wait_for_result_swatches(page)

        page.locator('[data-target="persons-list"]').click()
        person_item = page.locator(
            "#persons-list .person-item[data-person-id]"
        ).first
        person_item.wait_for(state="visible")
        with page.expect_response(
            lambda response: "/api/faces/persons/" in response.url,
            timeout=30_000,
        ) as person_response_info:
            person_item.click()
        person_payload = person_response_info.value.json()
        assert person_payload["files"]
        assert all(item.get("dominant_colors") for item in person_payload["files"])
        person_result_swatches = wait_for_result_swatches(page)

        page.locator('[data-target="tags-list"]').click()
        tag_category = page.locator("#tags-list .tag-category-header").first
        tag_category.wait_for(state="visible")
        tag_category.click()
        tag_item = page.locator("#tags-list .tag-folder:visible").first
        with page.expect_response(
            lambda response: "/api/tags/" in response.url and "/files" in response.url,
            timeout=30_000,
        ) as tag_response_info:
            tag_item.click()
        tag_payload = tag_response_info.value.json()
        assert tag_payload["files"]
        assert all(item.get("dominant_colors") for item in tag_payload["files"])
        tag_result_swatches = wait_for_result_swatches(page)

        with page.expect_response(
            lambda response: "/api/favorites" in response.url,
            timeout=30_000,
        ) as favorite_response_info:
            page.locator("#btn-favorites").click()
        favorite_payload = favorite_response_info.value.json()
        assert favorite_payload["files"]
        assert all(item.get("dominant_colors") for item in favorite_payload["files"])
        favorite_result_swatches = wait_for_result_swatches(page)

        search_term = page.locator(".thumb-item .thumb-name").first.text_content()
        page.locator("#search-input").fill(search_term)
        with page.expect_response(
            lambda response: "/api/search?" in response.url,
            timeout=30_000,
        ) as text_response_info:
            page.evaluate("Search.execute()")
        text_payload = text_response_info.value.json()
        assert text_payload["files"]
        assert all(item.get("dominant_colors") for item in text_payload["files"])
        filename_result_swatches = wait_for_result_swatches(page)

        source_item = page.evaluate(
            """
            () => {
                const item = Gallery._lastRenderedFiles[0];
                return {
                    path: item['relative' + '_path'],
                    name: item['file' + 'name'],
                };
            }
            """
        )
        source_response = page.request.get(
            PAGE_URL.rstrip("/") + "/api/file/" + quote(source_item["path"], safe="/")
        )
        assert source_response.status == 200
        page.locator("#search-type").select_option("image")
        with page.expect_response(
            lambda response: "/api/search/image" in response.url,
            timeout=60_000,
        ) as image_response_info:
            page.locator("#image-search-file").set_input_files(
                {
                    "name": source_item["name"],
                    "mimeType": "application/octet-stream",
                    "buffer": source_response.body(),
                }
            )
        image_payload = image_response_info.value.json()
        assert image_payload["files"]
        assert all(item.get("dominant_colors") for item in image_payload["files"])
        image_search_result_swatches = wait_for_result_swatches(page)

        page.locator(".thumb-item").first.click()
        page.wait_for_function(
            """
            document.querySelector('#viewer-modal')?.style.display !== 'none'
            && [...document.querySelectorAll('#viewer-media img')]
                .some(item => item.complete && item.naturalWidth > 0)
            """,
            timeout=30_000,
        )
        page.wait_for_function(
            """
            (document.querySelector('#viewer-desc-content')?.textContent || '').trim()
                !== '加载中...'
            """,
            timeout=15_000,
        )
        page.wait_for_timeout(1_000)
        page.locator("#viewer-close").click()

        page.locator("#layout-select").select_option("square")
        page.wait_for_function("App.state.layout === 'square'", timeout=15_000)
        page.locator("#search-type").select_option("color")
        page.locator("#color-palette").wait_for(state="visible")
        palette_above_gallery = page.evaluate(
            """
            () => {
                const palette = document.querySelector('#color-palette');
                const rect = palette.getBoundingClientRect();
                const hit = document.elementFromPoint(rect.left + 20, rect.top + 20);
                return Boolean(hit && palette.contains(hit));
            }
            """
        )
        color_swatch_count = page.locator(".color-swatch").count()
        with page.expect_response(
            lambda response: "/api/search/color" in response.url,
            timeout=30_000,
        ) as response_info:
            page.locator(".color-swatch").first.click()
        color_response = response_info.value
        color_result = color_response.json()
        page.wait_for_function(
            "App.state.searchActive && App.state.searchType === 'color'",
            timeout=15_000,
        )
        page.wait_for_function(
            "document.querySelectorAll('.thumb-colors .thumb-color-dot').length > 0",
            timeout=15_000,
        )
        color_result_swatches = page.locator(
            ".thumb-colors .thumb-color-dot"
        ).count()

        page.locator("#layout-select").select_option("justified")
        page.wait_for_function(
            """
            App.state.layout === 'justified'
            && document.querySelectorAll(
                '.justified-group .thumb-colors .thumb-color-dot'
            ).length > 0
            """,
            timeout=15_000,
        )
        timeline_swatches = page.locator(
            ".justified-group .thumb-colors .thumb-color-dot"
        ).count()
        timeline_colors_below_images = page.evaluate(
            """
            () => {
                const item = document.querySelector(
                    '.justified-group .thumb-item:has(.thumb-colors)'
                );
                const image = item?.querySelector(':scope > img');
                const colors = item?.querySelector(':scope > .thumb-colors');
                if (!item || !image || !colors) return false;
                const itemRect = item.getBoundingClientRect();
                const imageRect = image.getBoundingClientRect();
                const colorRect = colors.getBoundingClientRect();
                return colorRect.top >= imageRect.bottom - 1
                    && colorRect.bottom <= itemRect.bottom + 1;
            }
            """
        )
        browser.close()

    assert counters["successful_original_responses"] >= 1
    assert counters["successful_thumbnail_responses"] >= 10
    assert counters["file_tag_posts"] == 0
    assert counters["server_errors"] == 0
    assert counters["page_errors"] == 0
    assert palette_above_gallery
    assert color_swatch_count >= 12
    assert color_response.status == 200
    assert int(color_result.get("total", 0)) > 0
    assert color_result_swatches > 0
    assert timeline_swatches > 0
    assert timeline_colors_below_images
    assert initial_result_swatches > 0
    assert person_result_swatches > 0
    assert tag_result_swatches > 0
    assert favorite_result_swatches > 0
    assert filename_result_swatches > 0
    assert image_search_result_swatches > 0

    print(
        json.dumps(
            {
                **counters,
                "color_swatch_count": color_swatch_count,
                "color_results": int(color_result["total"]),
                "color_result_swatches": color_result_swatches,
                "favorite_result_swatches": favorite_result_swatches,
                "filename_result_swatches": filename_result_swatches,
                "image_search_result_swatches": image_search_result_swatches,
                "initial_result_swatches": initial_result_swatches,
                "palette_above_gallery": palette_above_gallery,
                "person_result_swatches": person_result_swatches,
                "tag_result_swatches": tag_result_swatches,
                "timeline_colors_below_images": timeline_colors_below_images,
                "timeline_swatches": timeline_swatches,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
