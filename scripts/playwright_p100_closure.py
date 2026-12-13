# PURPOSE: Run numeric-only WD/RAM or image-search browser acceptance with all media blocked.
# WHEN: Close P100 test-profile UI gates without using persistent Playwright CLI sessions.
# MAINTAIN: Return counts, IDs, similarities, and error counters only.
# DO NOT: Screenshot, print labels or paths, inspect media, or mutate profile data.
from __future__ import annotations

import argparse
import json
import os
from urllib.parse import urlparse

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright


PAGE_URL = "http://127.0.0.1:37423/"


def _install_privacy_routes(page, counters):
    def on_response(response):
        if response.request.resource_type in {"image", "media", "font"}:
            counters["successful_media"] += 1

    def route_request(route):
        request = route.request
        parsed = urlparse(request.url)
        path = parsed.path
        if (
            request.resource_type in {"image", "media", "font"}
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or path.startswith("/api/thumbnail/")
            or "/thumbs/" in path
        ):
            counters["blocked_media"] += 1
            route.abort()
            return
        if path.startswith("/api/gallery"):
            route.fulfill(json={"files": [], "total": 0, "page": 1, "pages": 0})
            return
        if path.startswith("/api/file_tree") or path == "/api/tags":
            route.fulfill(json=[])
            return
        if path.startswith("/api/favorites"):
            route.fulfill(json={"files": [], "total": 0})
            return
        if path == "/static/config/tag_categories.json":
            route.fulfill(json={})
            return
        route.continue_()

    page.on("response", on_response)
    page.route("**/*", route_request)


def _run_tags(page, counters):
    page.goto(PAGE_URL, wait_until="domcontentloaded")
    page.wait_for_function(
        "() => typeof UpdateManager === 'object' && UpdateManager._initialized === true",
        timeout=30000,
    )
    page.locator('.update-action-btn[data-action="all"]').click()
    page.locator("#update-status-panel").wait_for(state="visible")
    page.locator("#impact-query-btn").click()
    try:
        page.wait_for_function(
            "() => ['ready', 'error'].includes(document.querySelector('#impact-tbody')?.dataset.state)",
            timeout=60000,
        )
    except PlaywrightTimeoutError as exc:
        diagnostic = page.evaluate(
            """async () => ({
                rows: document.querySelectorAll('#impact-tbody tr').length,
                source_selects: document.querySelectorAll(
                    '#impact-tbody select.dimension-input-source'
                ).length,
                scope_selects: document.querySelectorAll(
                    '#impact-tbody select.converge-scope'
                ).length,
                task: await fetch('/api/cli/tasks/impact/status').then(response => response.json()),
            })"""
        )
        task = diagnostic.get("task") or {}
        raise RuntimeError(json.dumps({
            "rows": diagnostic.get("rows", 0),
            "source_selects": diagnostic.get("source_selects", 0),
            "scope_selects": diagnostic.get("scope_selects", 0),
            "task_running": bool(task.get("running")),
            "task_return_code": task.get("return_code"),
            "task_status": task.get("status"),
        }, sort_keys=True)) from exc
    state = page.locator("#impact-tbody").get_attribute("data-state")
    if state != "ready":
        error_text = page.locator("#impact-tbody td").first.inner_text()
        raise RuntimeError(f"impact UI ended in state={state}: {error_text}")
    api = page.evaluate("async () => fetch('/api/impact').then(response => response.json())")
    dimensions = api.get("dimensions") or {}
    for name in ("tags_wd", "tags_ram"):
        value = dimensions.get(name) or {}
        if value.get("current") != value.get("total") or value.get("stale") or value.get("missing"):
            raise RuntimeError(f"{name} impact counts are not complete")
    dom = page.evaluate(
        """() => {
            const read = (dimension) => {
                const source = document.querySelector(
                    `#impact-tbody select.dimension-input-source[data-dim="${dimension}"]`
                );
                const cells = source.closest('tr').querySelectorAll('td');
                return {source: source.value, current: Number(cells[2].textContent),
                    stale: Number(cells[3].textContent), missing: Number(cells[4].textContent)};
            };
            return {wd: read('tags_wd'), ram: read('tags_ram')};
        }"""
    )
    if (
        dom["wd"]["current"] != dimensions["tags_wd"]["current"]
        or dom["ram"]["current"] != dimensions["tags_ram"]["current"]
        or any(dom[name][field] for name in ("wd", "ram") for field in ("stale", "missing"))
        or dom["wd"]["source"] not in {"original", "thumbnail"}
        or dom["ram"]["source"] not in {"original", "thumbnail"}
        or counters["successful_media"]
    ):
        raise RuntimeError("WD/RAM impact DOM does not match the numeric API audit")
    return {
        "wd_total": dimensions["tags_wd"]["total"],
        "wd_current": dimensions["tags_wd"]["current"],
        "wd_stale": dimensions["tags_wd"]["stale"],
        "wd_missing": dimensions["tags_wd"]["missing"],
        "ram_total": dimensions["tags_ram"]["total"],
        "ram_current": dimensions["tags_ram"]["current"],
        "ram_stale": dimensions["tags_ram"]["stale"],
        "ram_missing": dimensions["tags_ram"]["missing"],
    }


def _run_search(page, counters):
    query_path = os.environ.get("AISMART_BROWSER_QUERY_PATH")
    expected_id = int(os.environ.get("AISMART_BROWSER_QUERY_FILE_ID", "0"))
    if not query_path or not expected_id:
        raise RuntimeError("numeric browser search sample is required")
    page_errors = []
    page.on("pageerror", lambda _error: page_errors.append(1))
    page.goto(PAGE_URL, wait_until="domcontentloaded")
    page.locator("#image-search-file").wait_for(state="attached")
    page.locator("#search-type").select_option("image")
    with page.expect_response(
        lambda response: urlparse(response.url).path == "/api/search/image"
        and response.request.method == "POST",
        timeout=120000,
    ) as response_info:
        page.locator("#image-search-file").set_input_files(query_path)
    response = response_info.value
    if response.status != 200:
        raise RuntimeError("image search API did not return HTTP 200")
    payload = response.json()
    files = payload.get("files") or []
    api_similarities = [float(item.get("similarity") or 0) for item in files]
    if (
        not files or int(files[0].get("id", -1)) != expected_id or api_similarities[0] < 99
        or any(value > api_similarities[index - 1] for index, value in enumerate(api_similarities) if index)
    ):
        raise RuntimeError("image search API self-match or ordering failed")
    page.wait_for_function(
        "count => document.querySelectorAll('#gallery-grid .thumb-item').length === count",
        arg=len(files),
        timeout=30000,
    )
    dom = page.evaluate(
        """() => {
            const cards = Array.from(document.querySelectorAll('#gallery-grid .thumb-item'));
            return {count: cards.length, first_id: Number(cards[0]?.dataset.fileId || 0),
                similarities: cards.map(card => Number(
                    (card.querySelector('.thumb-sim-badge')?.textContent || '0').replace('%', '')
                )), active: App.state.searchActive === true, type_image: App.state.searchType === 'image'};
        }"""
    )
    if (
        dom["count"] != len(files) or dom["first_id"] != expected_id or dom["similarities"][0] < 99
        or any(value > dom["similarities"][index - 1]
               for index, value in enumerate(dom["similarities"]) if index)
        or not dom["active"] or not dom["type_image"] or counters["successful_media"] or page_errors
    ):
        raise RuntimeError("image search DOM acceptance failed")
    return {
        "query_file_id": expected_id,
        "api_results": len(files),
        "api_first_similarity": api_similarities[0],
        "dom_results": dom["count"],
        "dom_first_similarity": dom["similarities"][0],
        "page_errors": len(page_errors),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tags", "search"), required=True)
    args = parser.parse_args(argv)
    counters = {"blocked_media": 0, "successful_media": 0}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            context = browser.new_context(extra_http_headers={
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
            })
            page = context.new_page()
            _install_privacy_routes(page, counters)
            result = _run_tags(page, counters) if args.mode == "tags" else _run_search(page, counters)
        finally:
            browser.close()
    result.update({
        "blocked_media_requests": counters["blocked_media"],
        "successful_media_responses": counters["successful_media"],
    })
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
