# PURPOSE: Prove the canonical Gallery App loads real Photos_TEST without reading media.
# WHEN: Run against the final public Compose deployment on port 37423.
# MAINTAIN: Return numbers only and keep the fixed 3,977/3,967/51 contract.
# DO NOT: Screenshot, print labels or paths, mutate data, or allow media/external responses.
from __future__ import annotations

import argparse
import json
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


PAGE_URL = "http://127.0.0.1:37423/"
MEDIA_TYPES = {"image", "media", "font"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person-id", type=int)
    parser.add_argument("--expected-person-files", type=int)
    parser.add_argument("--simulate-person-gallery-race", action="store_true")
    args = parser.parse_args(argv)
    counters = {
        "blocked_media_requests": 0,
        "blocked_external_requests": 0,
        "successful_media_responses": 0,
        "page_errors": 0,
    }

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()

            def route_request(route) -> None:
                request = route.request
                if request.resource_type in MEDIA_TYPES:
                    counters["blocked_media_requests"] += 1
                    route.abort()
                    return
                if urlparse(request.url).hostname not in {"127.0.0.1", "localhost"}:
                    counters["blocked_external_requests"] += 1
                    route.abort()
                    return
                route.continue_()

            def on_response(response) -> None:
                if response.request.resource_type in MEDIA_TYPES:
                    counters["successful_media_responses"] += 1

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
                () => document.querySelectorAll('.thumb-item').length > 0
                    && (document.querySelector('#total-info')?.textContent || '').includes('3977')
                """,
                timeout=60_000,
            )
            result = page.evaluate(
                """
                async () => {
                    const [stats, gallery, impact, persons] = await Promise.all([
                        fetch('/api/gallery/stats').then(response => response.json()),
                        fetch('/api/gallery?page=1&per_page=50').then(response => response.json()),
                        fetch('/api/impact').then(response => response.json()),
                        fetch('/api/faces/persons?page=1&page_size=100')
                            .then(response => response.json()),
                    ]);
                    return {
                        stats,
                        galleryTotal: Number(gallery.total || 0),
                        galleryItems: Array.isArray(gallery.files) ? gallery.files.length : 0,
                        impact: impact.dimensions || {},
                        personsTotal: Number(persons.total || 0),
                        domItems: document.querySelectorAll('.thumb-item').length,
                        totalText: document.querySelector('#total-info')?.textContent || '',
                    };
                }
                """
            )
            person_result = None
            if args.person_id is not None:
                gallery_requests = []

                def record_request(request) -> None:
                    if urlparse(request.url).path == "/api/gallery":
                        gallery_requests.append(request.url)

                page.on("request", record_request)
                selector = f'.person-item[data-person-id="{args.person_id}"]'
                page.locator(selector).wait_for(state="visible", timeout=30_000)
                if args.simulate_person_gallery_race:
                    with page.expect_response(
                        lambda response: urlparse(response.url).path == "/api/gallery",
                        timeout=30_000,
                    ):
                        page.evaluate(
                            """
                            () => {
                                const realFetch = window.fetch.bind(window);
                                let delayed = false;
                                window.fetch = (input, init) => {
                                    const raw = typeof input === 'string' ? input : input.url;
                                    const path = new URL(raw, window.location.href).pathname;
                                    if (!delayed && path === '/api/gallery') {
                                        delayed = true;
                                        return new Promise((resolve, reject) => {
                                            setTimeout(() => {
                                                realFetch(input, init).then(resolve, reject);
                                            }, 1500);
                                        });
                                    }
                                    return realFetch(input, init);
                                };
                                App._pageCache.clear();
                                App._inflightPageRequests.clear();
                                App.loadGallery();
                            }
                            """
                        )
                        with page.expect_response(
                            lambda response: urlparse(response.url).path
                            == f"/api/faces/persons/{args.person_id}",
                            timeout=30_000,
                        ) as response_info:
                            page.locator(selector).dispatch_event("click")
                else:
                    with page.expect_response(
                        lambda response: urlparse(response.url).path
                        == f"/api/faces/persons/{args.person_id}",
                        timeout=30_000,
                    ) as response_info:
                        page.locator(selector).dispatch_event("click")
                person_payload = response_info.value.json()
                page.wait_for_timeout(100)
                person_result = page.evaluate(
                    """
                    () => ({
                        domItems: document.querySelectorAll('.thumb-item').length,
                        totalText: document.querySelector('#total-info')?.textContent || '',
                        activePersonId: document.querySelector(
                            '#persons-list .person-item.active'
                        )?.dataset.personId || '',
                        personOverride: typeof App._personPageOverride === 'function',
                    })
                    """
                )
                person_result.update({
                    "apiTotal": int(person_payload.get("total", 0)),
                    "apiFiles": len(person_payload.get("files") or []),
                    "galleryRequestsAfterClick": len(gallery_requests),
                })
        finally:
            browser.close()

    if (
        result["stats"]["total"] != 3977
        or result["stats"]["by_type"]["image"] != 3967
        or result["galleryTotal"] != 3977
        or result["galleryItems"] <= 0
        or result["domItems"] <= 0
        or "3977" not in result["totalText"]
        or result["personsTotal"] != 51
    ):
        raise RuntimeError("real Photos_TEST gallery counts are not visible")
    for name in ("face", "scene", "search", "tags_ram", "tags_wd", "thumbnail"):
        value = result["impact"].get(name) or {}
        if value.get("current") != 3967 or value.get("stale") or value.get("missing"):
            raise RuntimeError(f"{name} is not complete in the real impact API")
    if counters["successful_media_responses"] or counters["page_errors"]:
        raise RuntimeError("browser privacy or page-error acceptance failed")

    acceptance = {
        **counters,
        "registered_files": result["galleryTotal"],
        "images": result["stats"]["by_type"]["image"],
        "people": result["personsTotal"],
        "visible_items": result["domItems"],
    }
    if person_result is not None:
        expected = args.expected_person_files
        if expected is None:
            raise RuntimeError("--expected-person-files is required with --person-id")
        if (
            person_result["apiTotal"] != expected
            or person_result["apiFiles"] != expected
            or person_result["domItems"] != expected
            or str(expected) not in person_result["totalText"]
            or person_result["activePersonId"] != str(args.person_id)
            or not person_result["personOverride"]
        ):
            raise RuntimeError(
                "person filter acceptance failed: "
                + json.dumps(person_result, sort_keys=True)
            )
        acceptance["person_filter"] = person_result
    print(json.dumps(acceptance, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
