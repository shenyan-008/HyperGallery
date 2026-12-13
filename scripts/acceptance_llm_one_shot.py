"""One-shot real-browser acceptance for the unified LLM settings flow."""
from __future__ import annotations

import json
from pathlib import Path
from playwright.sync_api import sync_playwright


URL = "http://127.0.0.1:37425/"


def _accept_generation_entries(page):
    """Verify the single-file and selected-files description entry points.

    This deliberately stubs the batch start call: acceptance must prove the
    button wiring and selected IDs without launching a real background job.
    """
    page.locator("#llm-settings-close").click()
    page.locator(".thumb-item[data-file-id]").first.wait_for(state="visible", timeout=60_000)
    page.wait_for_function(
        "() => document.querySelectorAll('.thumb-item[data-file-id]').length >= 2",
        timeout=60_000,
    )

    # Open a real gallery item and wait for the description request to settle.
    first_item = page.locator(".thumb-item[data-file-id]").first
    first_id = int(first_item.get_attribute("data-file-id"))
    first_item.click()
    page.locator("#viewer-modal").wait_for(state="visible", timeout=30_000)
    page.locator("#viewer-desc-generate").wait_for(state="visible", timeout=30_000)
    page.wait_for_function(
        "() => { const el = document.querySelector('#viewer-desc-generate'); return el && !el.disabled; }",
        timeout=60_000,
    )
    viewer_initial = page.locator("#viewer-desc-generate").evaluate(
        "el => ({text: el.textContent.trim(), has: el.dataset.hasDescription, disabled: el.disabled, onclick: el.getAttribute('onclick')})"
    )

    # Exercise both user-facing states without sending a generation request.
    viewer_labels = page.evaluate(
        """() => {
            Viewer._setDescriptionActionState(false);
            const empty = document.querySelector('#viewer-desc-generate').textContent.trim();
            Viewer._setDescriptionActionState(true);
            const existing = document.querySelector('#viewer-desc-generate').textContent.trim();
            Viewer._setDescriptionActionState(false);
            return {empty, existing};
        }"""
    )
    page.locator("#viewer-close").click()
    page.locator("#viewer-modal").wait_for(state="hidden", timeout=30_000)

    # Select two actual cards, verify the visible text label, then intercept
    # the batch call to prove the exact IDs are forwarded.
    cards = page.locator(".thumb-item[data-file-id]").all()
    selected_ids = [int(cards[i].get_attribute("data-file-id")) for i in range(2)]
    for i in range(2):
        cards[i].locator(".thumb-select-circle").click()
    page.locator("#selection-toolbar").wait_for(state="visible", timeout=30_000)
    selection_before = {
        "count": page.locator("#selection-toolbar .sel-count").inner_text(),
        "label": page.locator('#selection-toolbar [data-action="describe"] .sel-label').inner_text(),
    }
    page.evaluate(
        """() => {
            window.__describeProbe = null;
            BatchDesc.startSelected = async (ids) => {
                window.__describeProbe = Array.from(ids);
                return true;
            };
        }"""
    )
    page.locator('#selection-toolbar [data-action="describe"]').click()
    page.wait_for_function("() => Array.isArray(window.__describeProbe)", timeout=30_000)
    forwarded_ids = page.evaluate("() => window.__describeProbe")
    return {
        "viewer_file_id": first_id,
        "viewer_initial": viewer_initial,
        "viewer_labels": viewer_labels,
        "selection_before": selection_before,
        "selected_ids": selected_ids,
        "forwarded_ids": forwarded_ids,
    }


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page_errors: list[str] = []
        failed_requests: list[str] = []
        llm_errors: list[dict[str, object]] = []

        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("requestfailed", lambda request: failed_requests.append(request.url))

        def on_response(response):
            if "/api/llm/" in response.url and response.status >= 400:
                llm_errors.append({"url": response.url, "status": response.status})

        page.on("response", on_response)
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        page.evaluate("() => window.GalleryI18n?.ready || Promise.resolve()")
        page.locator("#btn-llm-settings").click()
        page.locator("#llm-settings-panel").wait_for(state="visible", timeout=30_000)
        page.locator("#llm-provider-model").wait_for(state="visible", timeout=30_000)
        page.wait_for_function(
            "() => document.querySelector('#llm-provider-id')?.value === 'modelscope'",
            timeout=30_000,
        )

        # The saved ModelScope profile must restore its provider/model values.
        initial = {
            "provider_id": page.locator("#llm-provider-id").input_value(),
            "base_url": page.locator("#llm-provider-base-url").input_value(),
            "model": page.locator("#llm-provider-model").input_value(),
        }

        # Use the saved current model and saved Key to send one image whose
        # colour and shape must be identified correctly.
        with page.expect_response(
            lambda response: "/api/llm/test-multimodal" in response.url,
            timeout=180_000,
        ) as visual_response_info:
            page.locator("#llm-provider-test-multimodal").click()
        visual_response = visual_response_info.value
        visual_result = visual_response.json()
        page.wait_for_function(
            """() => {
                const text = document.querySelector('#llm-provider-test-status')?.textContent || '';
                return text.includes('图片+文字');
            }""",
            timeout=180_000,
        )
        visual_status = page.locator("#llm-provider-test-status").inner_text()

        # Open the editable picker without erasing the current value, then
        # select the Qwen3.8-27B entry from the real cached provider list.
        page.locator("#llm-provider-model").click()
        page.locator("#llm-model-options").wait_for(state="visible", timeout=30_000)
        page.locator("#llm-provider-model").fill("Qwen/Qwen3.8-27B")
        page.locator("#llm-model-options .llm-model-option").filter(
            has_text="Qwen/Qwen3.8-27B"
        ).first.click()
        selected_model = page.locator("#llm-provider-model").input_value()

        # Exercise the actual online-catalog + provider refresh button path.
        page.locator("#llm-provider-refresh-capabilities").click()
        page.locator("#llm-provider-model-status").wait_for(timeout=30_000)
        page.wait_for_function(
            """() => {
                const text = document.querySelector('#llm-provider-model-status')?.textContent || '';
                return text.includes('已从') || text.includes('已更新') || text.includes('未返回');
            }""",
            timeout=180_000,
        )
        status = page.locator("#llm-provider-model-status").inner_text()
        capabilities = {
            "context": page.locator("#llm-cap-context").inner_text(),
            "max_output": page.locator("#llm-cap-max-output").inner_text(),
            "multimodal": page.locator("#llm-cap-multimodal").inner_text(),
            "reasoning": page.locator("#llm-cap-reasoning").inner_text(),
            "reasoning_levels": page.locator("#llm-cap-reasoning-levels").inner_text(),
            "input": page.locator("#llm-cap-input").inner_text(),
            "output": page.locator("#llm-cap-output").inner_text(),
            "source": page.locator("#llm-cap-source").inner_text(),
        }

        # Qwen's budget must not be visible or validated while thinking is
        # disabled.  Enabling thinking reveals a valid integer budget; turning
        # it off again must immediately remove it from native form validation.
        reasoning = page.locator("#llm-provider-reasoning")
        budget_field = page.locator("#llm-qwen-budget-field")
        budget_input = page.locator("#llm-provider-thinking-budget")
        reasoning.select_option("off")
        thinking_off = {
            "field_hidden": budget_field.is_hidden(),
            "input_disabled": budget_input.is_disabled(),
            "form_valid": page.locator("#llm-provider-form").evaluate("form => form.checkValidity()"),
        }
        reasoning.select_option("on")
        thinking_on = {
            "field_visible": budget_field.is_visible(),
            "input_enabled": budget_input.is_enabled(),
            "value": budget_input.input_value(),
            "step": budget_input.get_attribute("step"),
            "input_valid": budget_input.evaluate("input => input.checkValidity()"),
        }
        reasoning.select_option("off")
        thinking_off_again = {
            "field_hidden": budget_field.is_hidden(),
            "input_disabled": budget_input.is_disabled(),
            "form_valid": page.locator("#llm-provider-form").evaluate("form => form.checkValidity()"),
        }

        # The official catalog must expose a first-class custom/self-hosted
        # option and selecting it must clear inherited provider fields.
        page.locator("#llm-catalog-provider").select_option("__custom__")
        page.wait_for_function(
            "() => document.querySelector('#llm-catalog-info')?.textContent.includes('自定义')",
            timeout=30_000,
        )
        custom = {
            "provider_id": page.locator("#llm-provider-id").input_value(),
            "base_url": page.locator("#llm-provider-base-url").input_value(),
            "model": page.locator("#llm-provider-model").input_value(),
            "info": page.locator("#llm-catalog-info").inner_text(),
            "custom_option_count": page.locator(
                '#llm-catalog-provider option[value="__custom__"]'
            ).count(),
        }

        generation_entries = _accept_generation_entries(page)

        result = {
            "initial": initial,
            "visual_test": visual_result,
            "visual_status": visual_status,
            "selected_model": selected_model,
            "status": status,
            "capabilities": capabilities,
            "thinking_off": thinking_off,
            "thinking_on": thinking_on,
            "thinking_off_again": thinking_off_again,
            "custom": custom,
            "generation_entries": generation_entries,
            "page_errors": page_errors,
            "failed_requests": failed_requests,
            "llm_errors": llm_errors,
        }
        browser.close()

    if result["selected_model"] != "Qwen/Qwen3.8-27B":
        raise AssertionError(result)
    if not result["visual_test"].get("ok"):
        raise AssertionError(result)
    if result["visual_test"].get("credential_source") != "saved":
        raise AssertionError(result)
    if not result["visual_test"].get("test", {}).get("ok"):
        raise AssertionError(result)
    expected = {
        "context": "262,144 Token",
        "max_output": "32,768 Token",
        "multimodal": "支持",
        "reasoning": "支持",
        "input": "text / image / video",
        "output": "text",
        "source": "OpenCode 发布者默认参数",
    }
    for key, value in expected.items():
        if result["capabilities"].get(key) != value:
            raise AssertionError(result)
    if result["thinking_off"] != {
        "field_hidden": True, "input_disabled": True, "form_valid": True,
    }:
        raise AssertionError(result)
    if result["thinking_on"] != {
        "field_visible": True, "input_enabled": True, "value": "4096",
        "step": "1", "input_valid": True,
    }:
        raise AssertionError(result)
    if result["thinking_off_again"] != {
        "field_hidden": True, "input_disabled": True, "form_valid": True,
    }:
        raise AssertionError(result)
    if result["custom"]["custom_option_count"] != 1:
        raise AssertionError(result)
    if result["custom"]["base_url"] or result["custom"]["model"]:
        raise AssertionError(result)
    generation = result["generation_entries"]
    if generation["viewer_initial"]["disabled"]:
        raise AssertionError(result)
    if generation["viewer_initial"]["onclick"] != "Viewer.regenerateDescription()":
        raise AssertionError(result)
    if not generation["viewer_labels"]["empty"] or not generation["viewer_labels"]["existing"]:
        raise AssertionError(result)
    if generation["viewer_labels"]["empty"] == generation["viewer_labels"]["existing"]:
        raise AssertionError(result)
    if generation["selected_ids"] != generation["forwarded_ids"] or len(generation["forwarded_ids"]) != 2:
        raise AssertionError(result)
    if "描述" not in generation["selection_before"]["label"]:
        raise AssertionError(result)
    if result["page_errors"] or result["llm_errors"]:
        raise AssertionError(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
