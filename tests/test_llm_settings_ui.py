"""Static contracts for the unified LLM settings panel."""
import json
from pathlib import Path


def test_llm_settings_panel_and_script_are_registered():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/llm_settings.js").read_text(encoding="utf-8")
    assert 'id="btn-llm-settings"' in template
    assert 'id="llm-settings-panel"' in template
    assert '/static/js/llm_settings.js' in template
    for endpoint in (
        "/api/llm/providers",
        "/api/llm/catalog",
        "/api/llm/catalog/refresh",
        "/api/llm/model-cache/",
        "/api/llm/test-multimodal",
    ):
        assert endpoint in script
    assert 'id="llm-provider-refresh-models"' in template
    assert 'id="llm-provider-refresh-capabilities"' in template
    assert 'id="llm-provider-test-multimodal"' in template
    assert 'id="llm-provider-test-status"' in template
    assert 'id="llm-provider-thinking-budget"' in template
    for capability_id in (
        "llm-cap-context",
        "llm-cap-max-output",
        "llm-cap-multimodal",
        "llm-cap-reasoning",
        "llm-cap-reasoning-levels",
        "llm-cap-input",
        "llm-cap-output",
        "llm-cap-source",
    ):
        assert f'id="{capability_id}"' in template
    assert "template.base_url" in script
    assert "applyModelCapabilities" in script


def test_provider_catalog_is_a_compact_dropdown_not_a_listbox():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    catalog_select = template.split('id="llm-catalog-provider"', 1)[1].split(">", 1)[0]

    assert " size=" not in catalog_select


def test_provider_catalog_exposes_a_first_class_custom_self_hosted_path():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/llm_settings.js").read_text(encoding="utf-8")
    resource = json.loads(Path("static/config/ui_i18n.json").read_text(encoding="utf-8"))

    assert 'id="llm-provider-new"' in template
    assert "customCatalogProviderId" in script
    assert "llm.settings.catalog_custom" in script
    assert "providerId === this.customCatalogProviderId" in script
    assert "GET /models" in script
    assert "POST /chat/completions" in script
    for key in ("llm.settings.catalog_custom", "llm.settings.catalog_custom_info"):
        assert resource["strings"][key]["zh"]
        assert resource["strings"][key]["en"]


def test_model_picker_reopens_the_full_list_without_erasing_the_selected_model():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/llm_settings.js").read_text(encoding="utf-8")

    assert 'list="llm-model-options"' not in template
    assert '<datalist id="llm-model-options"' not in template
    assert 'id="llm-model-toggle"' in template
    assert 'id="llm-model-options" class="llm-model-options" role="listbox" hidden' in template
    assert "model.addEventListener('click', () => this.openModelMenu({ showAll: true }))" in script
    assert "this.modelMenuFilter = showAll ? '' : input.value" in script
    assert "input.value = modelId" in script
    assert "model.addEventListener('input'" in script
    assert "refreshCurrentModelCapabilities" in script
    assert "qwen_enable_thinking" in script
    assert "llm-provider-thinking-budget" in script
    assert "if (!qwenModel && adapter.value === 'qwen_enable_thinking')" in script

    refresh_method = script.split("async refreshCurrentModelCapabilities()", 1)[1].split(
        "formData()", 1
    )[0]
    assert refresh_method.index("/api/llm/catalog/refresh") < refresh_method.index(
        "refreshProviderModels({ currentModelId, officialCatalogRefreshed: true })"
    )


def test_qwen_budget_only_participates_when_thinking_is_enabled():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/llm_settings.js").read_text(encoding="utf-8")
    budget_input = template.split('id="llm-provider-thinking-budget"', 1)[1].split(">", 1)[0]

    assert 'step="1"' in budget_input
    assert 'value="4096"' in budget_input
    assert " disabled" in budget_input
    assert "reasoning.addEventListener('change', () => this.applyModelCapabilities())" in script
    assert "const thinkingEnabled = reasoning.value === 'on'" in script
    assert "budgetField.hidden = !thinkingEnabled" in script
    assert "budgetInput.disabled = !thinkingEnabled" in script


def test_viewer_generation_button_has_fallback_labels_and_stateful_action():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/viewer.js").read_text(encoding="utf-8")

    assert "/static/js/viewer.js?v=22" in template
    assert '>生成 LLM 描述</button>' in script
    assert "viewer.regenerate_llm_description" in script
    assert "generate.textContent = GalleryI18n.t(labelKey, labelFallback)" in script


def test_selected_description_progress_uses_selected_scope_and_live_remaining_count():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/batch_desc.js").read_text(encoding="utf-8")

    assert 'id="bd-total-label"' in template
    assert "/static/js/batch_desc.js?v=11" in template
    assert "d.scope === 'selected'" in script
    assert "GalleryI18n.t('batch.stats.selected_files')" in script
    assert "(d.total || 0) - (d.done || 0)" in script


def test_selected_description_start_preserves_the_current_selection():
    template = Path("templates/index.html").read_text(encoding="utf-8")
    script = Path("static/js/selection.js").read_text(encoding="utf-8")
    method = script.split("async _batchDescribe(ids)", 1)[1].split(
        "async _batchItoi(ids)", 1
    )[0]

    assert "/static/js/selection.js?v=6" in template
    assert "BatchDesc.startSelected(ids)" in method
    assert "this.deactivate()" not in method


def test_llm_i18n_resource_is_valid_and_complete_for_panel():
    resource = json.loads(Path("static/config/ui_i18n.json").read_text(encoding="utf-8"))
    strings = resource["strings"]
    for key in (
        "toolbar.llm_settings",
        "llm.settings.title",
        "llm.settings.catalog",
        "llm.settings.refresh",
        "llm.settings.refresh_models",
        "llm.settings.model_open",
        "llm.settings.models_empty",
        "llm.settings.refresh_model_parameters",
        "llm.settings.model_parameters_refreshed",
        "llm.settings.model_parameters_refreshed_latest",
        "llm.settings.model_parameters_unknown_latest",
        "llm.settings.qwen_thinking_budget",
        "llm.settings.test_multimodal",
        "llm.settings.testing_multimodal",
        "llm.settings.test_multimodal_result",
        "llm.settings.test_passed",
        "llm.settings.test_failed",
        "llm.capability.qwen_budget",
        "llm.settings.models_refreshed_key",
        "llm.settings.models_refreshed_public",
        "llm.settings.reasoning",
        "llm.capability.context",
        "llm.capability.max_output",
        "llm.capability.multimodal",
        "llm.capability.reasoning_levels",
        "llm.capability.input_modalities",
        "llm.capability.output_modalities",
        "llm.settings.compatibility",
    ):
        assert strings[key]["zh"] and strings[key]["en"]
