/* Unified LLM provider settings.  Provider credentials never enter localStorage. */
const LLMSettings = {
    customCatalogProviderId: '__custom__',
    config: null,
    catalog: null,
    prompts: null,
    importable: [],
    importableError: false,
    selectedProviderId: null,
    selectedCatalogProviderId: '',
    catalogModels: [],
    cachedModels: [],
    modelCapabilities: new Map(),
    modelChoices: [],
    modelMenuFilter: '',
    modelMenuOpen: false,
    modelLoadVersion: 0,
    _wasQwenMode: false,
    _lastNonQwenReasoning: '',
    _pendingRestoreReasoning: '',

    _el(id) {
        return document.getElementById(id);
    },

    _t(key, fallback) {
        return window.GalleryI18n ? GalleryI18n.t(key, fallback) : fallback;
    },

    _setStatus(message = '', kind = '') {
        const el = this._el('llm-settings-status');
        if (!el) return;
        el.textContent = message;
        el.className = `llm-settings-status${message ? ' visible' : ''}${kind ? ` ${kind}` : ''}`;
    },

    async _json(response) {
        let data = null;
        try { data = await response.json(); } catch (_) { /* handled below */ }
        if (!response.ok) {
            throw new Error((data && (data.detail || data.message)) || `HTTP ${response.status}`);
        }
        return data || {};
    },

    async _request(url, options) {
        return this._json(await apiFetch(url, options));
    },

    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const open = this._el('btn-llm-settings');
        const close = this._el('llm-settings-close');
        const form = this._el('llm-provider-form');
        if (open) open.addEventListener('click', () => this.toggle());
        if (close) close.addEventListener('click', () => this.hide());
        if (form) form.addEventListener('submit', (event) => {
            event.preventDefault();
            this.save();
        });
        const saved = this._el('llm-saved-provider');
        if (saved) saved.addEventListener('change', () => this.selectProvider(saved.value));
        const catalog = this._el('llm-catalog-provider');
        if (catalog) catalog.addEventListener('change', () => this.applyCatalogProvider(catalog.value));
        const search = this._el('llm-catalog-search');
        if (search) search.addEventListener('input', () => this.renderCatalog());
        const refresh = this._el('llm-catalog-refresh');
        if (refresh) refresh.addEventListener('click', () => this.refreshCatalog());
        const refreshModels = this._el('llm-provider-refresh-models');
        if (refreshModels) refreshModels.addEventListener('click', () => this.refreshProviderModels());
        const refreshCapabilities = this._el('llm-provider-refresh-capabilities');
        if (refreshCapabilities) refreshCapabilities.addEventListener('click', () => this.refreshCurrentModelCapabilities());
        const thinkingAdapter = this._el('llm-provider-thinking-adapter');
        if (thinkingAdapter) thinkingAdapter.addEventListener('change', () => this.applyModelCapabilities());
        const reasoning = this._el('llm-provider-reasoning');
        if (reasoning) reasoning.addEventListener('change', () => this.applyModelCapabilities());
        const model = this._el('llm-provider-model');
        if (model) {
            model.addEventListener('focus', () => this.openModelMenu({ showAll: true }));
            model.addEventListener('click', () => this.openModelMenu({ showAll: true }));
            model.addEventListener('input', () => {
                this.applyModelCapabilities();
                this.openModelMenu({ showAll: false });
            });
            model.addEventListener('change', () => this.applyModelCapabilities());
            model.addEventListener('keydown', (event) => {
                if (event.key === 'ArrowDown') {
                    event.preventDefault();
                    this.openModelMenu({ showAll: !this.modelMenuOpen });
                    this._el('llm-model-options')?.querySelector('.llm-model-option')?.focus();
                } else if (event.key === 'Escape') {
                    this.closeModelMenu();
                }
            });
        }
        const modelToggle = this._el('llm-model-toggle');
        if (modelToggle) modelToggle.addEventListener('click', () => {
            if (this.modelMenuOpen) this.closeModelMenu();
            else this.openModelMenu({ showAll: true });
        });
        document.addEventListener('pointerdown', (event) => {
            if (!this._el('llm-model-picker')?.contains(event.target)) this.closeModelMenu();
        });
        const add = this._el('llm-provider-new');
        if (add) add.addEventListener('click', () => this.newProvider());
        const testMultimodal = this._el('llm-provider-test-multimodal');
        if (testMultimodal) testMultimodal.addEventListener('click', () => this.testMultimodalCapability());
        const activate = this._el('llm-provider-activate');
        if (activate) activate.addEventListener('click', () => this.activate());
        const remove = this._el('llm-provider-delete');
        if (remove) remove.addEventListener('click', () => this.remove());
        const importBtn = this._el('llm-provider-import');
        if (importBtn) importBtn.addEventListener('click', () => this.importFromLibrary());
        const savePrompts = this._el('llm-prompts-save');
        if (savePrompts) savePrompts.addEventListener('click', () => this.savePrompts());
        const resetImagePrompt = this._el('llm-prompts-reset-image');
        if (resetImagePrompt) resetImagePrompt.addEventListener('click', () => this.resetPrompt('description_prompt'));
        const resetVideoPrompt = this._el('llm-prompts-reset-video');
        if (resetVideoPrompt) resetVideoPrompt.addEventListener('click', () => this.resetPrompt('video_description_prompt'));
        window.addEventListener('gallery:locale-changed', () => {
            if (this._el('llm-settings-panel')?.style.display !== 'none') this.render();
        });
    },

    async toggle() {
        const panel = this._el('llm-settings-panel');
        if (!panel) return;
        if (panel.style.display !== 'none') {
            this.hide();
            return;
        }
        if (typeof FloatingPanelStack !== 'undefined') {
            if (!FloatingPanelStack.show(panel)) return;
        } else panel.style.display = 'flex';
        this._setStatus(this._t('llm.settings.loading', '正在加载 LLM 配置...'));
        await this.reload();
    },

    hide() {
        this.closeModelMenu();
        const panel = this._el('llm-settings-panel');
        if (!panel) return;
        if (typeof FloatingPanelStack !== 'undefined') FloatingPanelStack.hide(panel);
        else panel.style.display = 'none';
    },

    async reload() {
        try {
            const [config, catalog, prompts] = await Promise.all([
                this._request('/api/llm/providers'),
                this._request('/api/llm/catalog'),
                this._request('/api/llm/prompts'),
            ]);
            this.config = config;
            this.catalog = catalog;
            this.prompts = prompts;
            // 导入列表失败不静默吞掉：标记错误，下拉框明确提示服务版本过旧。
            let importable = null;
            try {
                importable = await this._request('/api/llm/providers/importable');
            } catch (_) {
                importable = null;
            }
            this.importableError = importable === null;
            this.importable = Array.isArray(importable) ? importable : [];
            const known = (config.providers || []).some((item) => item.id === this.selectedProviderId);
            this.selectedProviderId = known ? this.selectedProviderId : config.active_provider_id;
            this.render();
            this._setStatus('');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.load_failed', '加载失败')}: ${error.message}`, 'error');
        }
    },

    render() {
        this.renderProviders();
        this.renderImportSources();
        this.renderCatalog();
        this.renderPrompts();
        if (this.selectedProviderId) this.selectProvider(this.selectedProviderId, false);
        if (window.GalleryI18n) GalleryI18n.apply(this._el('llm-settings-panel'));
    },

    renderPrompts() {
        // Pre-fill the effective prompt: saved override, otherwise the built-in default.
        const saved = this.prompts?.prompts || {};
        const defaults = this.prompts?.defaults || {};
        this._field('llm-prompt-image', saved.description_prompt || defaults.description_prompt || '');
        this._field('llm-prompt-video', saved.video_description_prompt || defaults.video_description_prompt || '');
    },

    renderProviders() {
        const select = this._el('llm-saved-provider');
        const summary = this._el('llm-active-summary');
        if (!select || !this.config) return;
        select.replaceChildren();
        for (const provider of this.config.providers || []) {
            const option = document.createElement('option');
            option.value = provider.id;
            option.textContent = `${provider.active ? '★ ' : ''}${provider.name} — ${provider.model}`;
            select.appendChild(option);
        }
        select.value = this.selectedProviderId || this.config.active_provider_id || '';
        const active = (this.config.providers || []).find((item) => item.id === this.config.active_provider_id);
        if (summary) {
            summary.textContent = active
                ? `${this._t('llm.settings.active', '当前')}: ${active.name} / ${active.model}${active.has_api_key ? ` (${active.api_key_hint})` : ''}`
                : this._t('llm.settings.no_provider', '尚未配置提供商');
        }
    },

    renderImportSources() {
        const select = this._el('llm-import-source');
        const button = this._el('llm-provider-import');
        if (!select) return;
        const sources = (this.importable || []).filter((item) => item.has_providers);
        select.replaceChildren();
        if (this.importableError) {
            const option = document.createElement('option');
            option.value = '';
            option.disabled = true;
            option.textContent = this._t('llm.settings.import_unavailable', '导入不可用：本图库服务仍是旧版本，请重启后重试');
            select.appendChild(option);
        } else if (!sources.length) {
            const option = document.createElement('option');
            option.value = '';
            option.disabled = true;
            option.textContent = this._t('llm.settings.import_empty', '暂无其他图库的配置');
            select.appendChild(option);
        } else {
            for (const source of sources) {
                const option = document.createElement('option');
                option.value = source.profile;
                option.textContent = this._t('llm.settings.import_source_label', '图库 {name}')
                    .replace('{name}', source.profile);
                select.appendChild(option);
            }
        }
        select.disabled = this.importableError || !sources.length;
        if (button) button.disabled = select.disabled;
    },

    async importFromLibrary() {
        const select = this._el('llm-import-source');
        const source = select ? select.value : '';
        if (!source) return;
        if (!window.confirm(this._t(
            'llm.settings.import_confirm',
            '将从图库「{name}」导入整套 LLM 配置（提供商/参数/Key/当前模型/提示词）并覆盖本图库当前配置，确定？',
        ).replace('{name}', source))) return;
        const button = this._el('llm-provider-import');
        if (button) button.disabled = true;
        try {
            this.config = await this._request('/api/llm/providers/import-from', {
                method: 'POST',
                body: JSON.stringify({ source_profile: source }),
            });
            try {
                this.prompts = await this._request('/api/llm/prompts');
            } catch (_) { /* keep current prompts if refresh fails */ }
            const known = (this.config.providers || []).some((item) => item.id === this.selectedProviderId);
            this.selectedProviderId = known ? this.selectedProviderId : this.config.active_provider_id;
            this.render();
            this._setStatus(this._t('llm.settings.import_success', '已从图库「{name}」导入配置。').replace('{name}', source), 'success');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.import_failed', '导入失败')}: ${error.message}`, 'error');
        } finally {
            if (button) button.disabled = this.importableError
                || !(this.importable || []).some((item) => item.has_providers);
        }
    },

    _field(id, value) {
        const el = this._el(id);
        if (el) el.value = value ?? '';
    },

    _setModelStatus(message = '', kind = '') {
        const el = this._el('llm-provider-model-status');
        if (!el) return;
        el.textContent = message;
        el.className = `llm-model-status${kind ? ` ${kind}` : ''}`;
    },

    _setConnectionStatus(message = '', kind = '') {
        const el = this._el('llm-provider-test-status');
        if (!el) return;
        el.textContent = message;
        el.className = `llm-model-status${kind ? ` ${kind}` : ''}`;
    },

    _capabilityValue(id, value) {
        const el = this._el(id);
        if (el) el.textContent = value;
    },

    _unknown() {
        return this._t('llm.capability.unknown', '未知');
    },

    _supportLabel(value) {
        if (value === true) return this._t('llm.capability.yes', '支持');
        if (value === false) return this._t('llm.capability.no', '不支持');
        return this._unknown();
    },

    _tokenLabel(value) {
        const number = Number(value);
        return Number.isFinite(number) && number > 0
            ? `${number.toLocaleString()} Token`
            : this._unknown();
    },

    _resetReasoningOptions() {
        const select = this._el('llm-provider-reasoning');
        if (!select) return;
        for (const option of select.options) option.disabled = false;
    },

    _reasoningOptionList(levels, model) {
        const ladder = (levels || []).map(String).filter((v) => v !== 'none' && v !== 'default');
        // 原生思考模型（grok 等，档位梯不含关闭）没有关闭开关：不提供"关闭"选项
        const nativeOnly = !!(model && model.reasoning_control === 'effort' && ladder.length);
        const options = [];
        if (!nativeOnly) {
            options.push({ value: 'off', label: this._t('llm.reasoning.off', '关闭') });
        }
        if (!levels || !levels.length) {
            if (nativeOnly) return options;
            return [
                ...options,
                { value: 'on', label: this._t('llm.reasoning.on', '开启') },
                { value: 'minimal', label: this._t('llm.reasoning.minimal', '最小') },
                { value: 'low', label: this._t('llm.reasoning.low', '低') },
                { value: 'medium', label: this._t('llm.reasoning.medium', '中') },
                { value: 'high', label: this._t('llm.reasoning.high', '高') },
                { value: 'xhigh', label: this._t('llm.reasoning.xhigh', '极高') },
                { value: 'max', label: this._t('llm.reasoning.max', '最大') },
            ];
        }
        // Native maker ladder: show the model's own effort identifiers verbatim
        // (low / medium / high / xhigh ...).  The maker spelling is authoritative.
        const seen = new Set(options.map((option) => option.value));
        for (const level of levels) {
            const value = level === 'none' ? 'off' : String(level);
            if (value === 'off' || value === 'default' || seen.has(value)) continue;
            seen.add(value);
            options.push({ value, label: value });
        }
        return options;
    },

    _renderReasoningOptions(levels, model) {
        const select = this._el('llm-provider-reasoning');
        if (!select) return;
        const previous = select.value;
        const restored = this._pendingRestoreReasoning;
        this._pendingRestoreReasoning = '';
        const options = this._reasoningOptionList(levels, model);
        select.replaceChildren();
        for (const option of options) {
            const element = document.createElement('option');
            element.value = option.value;
            element.textContent = option.label;
            select.appendChild(element);
        }
        const values = new Set(options.map((option) => option.value));
        if (restored && values.has(restored)) select.value = restored;
        else if (values.has(previous)) select.value = previous;
        else if (values.has('off')) select.value = 'off';
        else select.value = options.length ? options[0].value : 'off';
    },

    _applyThinkingControls(modelId, model) {
        const reasoning = this._el('llm-provider-reasoning');
        const adapter = this._el('llm-provider-thinking-adapter');
        const budgetField = this._el('llm-qwen-budget-field');
        const budgetInput = this._el('llm-provider-thinking-budget');
        const reasoningLabel = this._el('llm-reasoning-label');
        if (!reasoning || !adapter) return false;
        const namedQwen = modelId.toLocaleLowerCase().includes('qwen');
        const qwenModel = namedQwen && model?.supports_reasoning !== false;
        if (!qwenModel && adapter.value === 'qwen_enable_thinking') {
            adapter.value = 'none';
        }
        if (qwenModel && adapter.value !== 'qwen_enable_thinking') {
            adapter.value = 'qwen_enable_thinking';
        }
        const qwenMode = qwenModel;
        if (reasoningLabel) {
            reasoningLabel.textContent = qwenMode
                ? this._t('llm.settings.qwen_thinking_switch', 'Qwen 思考开关')
                : this._t('llm.settings.reasoning', '思考等级');
        }
        if (!qwenMode) {
            if (this._wasQwenMode) {
                this._wasQwenMode = false;
                if (this._lastNonQwenReasoning) {
                    this._pendingRestoreReasoning = this._lastNonQwenReasoning;
                }
            } else if (reasoning.value) {
                this._lastNonQwenReasoning = reasoning.value;
            }
            if (budgetField) budgetField.hidden = true;
            if (budgetInput) budgetInput.disabled = true;
            // effort 档位模型（grok/gpt 等）且兼容方式仍是默认"不传专用参数"时，
            // 自动切换为 OpenAI reasoning_effort，与思考等级下拉原生档位配套
            const levels = model?.reasoning_efforts || [];
            if (model?.reasoning_control === 'effort' && levels.length && adapter.value === 'none') {
                adapter.value = 'openai_reasoning_effort';
            }
            return false;
        }
        const prevReasoning = reasoning.value;
        if (!this._wasQwenMode) {
            if (prevReasoning) this._lastNonQwenReasoning = prevReasoning;
            this._wasQwenMode = true;
        }
        this._pendingRestoreReasoning = '';
        // Qwen natively controls thinking with a token budget: the switch is
        // off/on and the level becomes the budget input below.
        this._renderReasoningOptions(['on']);
        for (const option of reasoning.options) {
            option.disabled = !['off', 'on'].includes(option.value);
        }
        if (!['off', 'on'].includes(prevReasoning)) reasoning.value = 'on';
        const thinkingEnabled = reasoning.value === 'on';
        if (budgetField) budgetField.hidden = !thinkingEnabled;
        if (budgetInput) budgetInput.disabled = !thinkingEnabled;
        this._capabilityValue(
            'llm-cap-reasoning-levels',
            this._t('llm.capability.qwen_budget', '由 thinking_budget Token 控制'),
        );
        return true;
    },

    _renderModelMenu() {
        const menu = this._el('llm-model-options');
        const input = this._el('llm-provider-model');
        if (!menu || !input) return;
        const query = this.modelMenuFilter.trim().toLocaleLowerCase();
        const models = query
            ? this.modelChoices.filter((model) =>
                `${model.id} ${model.name || ''}`.toLocaleLowerCase().includes(query)
            )
            : this.modelChoices;
        menu.replaceChildren();
        if (!models.length) {
            const empty = document.createElement('div');
            empty.className = 'llm-model-empty';
            empty.textContent = this._t(
                'llm.settings.models_empty',
                '没有匹配的模型；仍可手动输入模型名',
            );
            menu.appendChild(empty);
            return;
        }
        for (const model of models) {
            const option = document.createElement('button');
            option.type = 'button';
            option.className = 'llm-model-option';
            option.dataset.modelId = model.id;
            option.setAttribute('role', 'option');
            option.setAttribute('aria-selected', String(model.id === input.value.trim()));
            const capability = model.supports_image === true
                ? ' · image'
                : model.supports_image === false
                    ? ' · text-only'
                    : '';
            option.textContent = `${model.name || model.id}${capability}`;
            option.title = model.id;
            option.addEventListener('click', () => this.selectModel(model.id));
            option.addEventListener('keydown', (event) => {
                if (event.key === 'Escape') {
                    this.closeModelMenu();
                    input.focus();
                }
            });
            menu.appendChild(option);
        }
    },

    openModelMenu({ showAll = true } = {}) {
        const menu = this._el('llm-model-options');
        const input = this._el('llm-provider-model');
        const toggle = this._el('llm-model-toggle');
        if (!menu || !input) return;
        this.modelMenuFilter = showAll ? '' : input.value;
        this.modelMenuOpen = true;
        this._renderModelMenu();
        menu.hidden = false;
        input.setAttribute('aria-expanded', 'true');
        if (toggle) toggle.setAttribute('aria-expanded', 'true');
    },

    closeModelMenu() {
        const menu = this._el('llm-model-options');
        const input = this._el('llm-provider-model');
        const toggle = this._el('llm-model-toggle');
        this.modelMenuOpen = false;
        this.modelMenuFilter = '';
        if (menu) menu.hidden = true;
        if (input) input.setAttribute('aria-expanded', 'false');
        if (toggle) toggle.setAttribute('aria-expanded', 'false');
    },

    selectModel(modelId) {
        const input = this._el('llm-provider-model');
        if (!input) return;
        input.value = modelId;
        this.applyModelCapabilities();
        input.focus({ preventScroll: true });
        this.closeModelMenu();
    },

    applyModelCapabilities() {
        const modelId = (this._el('llm-provider-model')?.value || '').trim();
        const model = this.modelCapabilities.get(modelId);
        const unknown = this._unknown();
        const inputs = model?.input_modalities || [];
        const outputs = model?.output_modalities || [];
        const levels = model?.reasoning_efforts || [];
        this._capabilityValue('llm-cap-context', this._tokenLabel(model?.max_context_tokens));
        this._capabilityValue('llm-cap-max-output', this._tokenLabel(model?.max_output_tokens));
        this._capabilityValue('llm-cap-multimodal', this._supportLabel(model?.supports_multimodal));
        this._capabilityValue('llm-cap-reasoning', this._supportLabel(model?.supports_reasoning));
        this._capabilityValue('llm-cap-input', inputs.length ? inputs.join(' / ') : unknown);
        this._capabilityValue('llm-cap-output', outputs.length ? outputs.join(' / ') : unknown);
        const control = model?.reasoning_control || '';
        const levelLabel = levels.length
            ? levels.join(' / ')
            : control === 'toggle'
                ? this._t('llm.capability.toggle', '开关（关闭/开启）')
                : control === 'budget_tokens'
                    ? this._t('llm.capability.budget_tokens', '思考预算 Token')
                    : unknown;
        this._capabilityValue('llm-cap-reasoning-levels', levelLabel);
        const source = model?.metadata_source || 'unknown';
        this._capabilityValue(
            'llm-cap-source',
            source === 'unknown'
                ? unknown
                : this._t(`llm.capability.source.${source}`, source),
        );

        const reasoning = this._el('llm-provider-reasoning');
        if (!reasoning) return;
        if (this._applyThinkingControls(modelId, model)) return;
        if (!model) {
            this._renderReasoningOptions([]);
            return;
        }
        if (model.supports_reasoning === false) {
            this._pendingRestoreReasoning = '';
            this._renderReasoningOptions([]);
            for (const option of reasoning.options) option.disabled = option.value !== 'off';
            reasoning.value = 'off';
            return;
        }
        // Known native effort levels replace the generic ladder verbatim.
        this._renderReasoningOptions(levels, model);
    },

    _renderModelOptions() {
        const merged = new Map();
        const sourceModels = this.cachedModels.length ? this.cachedModels : this.catalogModels;
        for (const model of sourceModels) {
            const id = String(model?.id || '').trim();
            if (!id) continue;
            const combined = { ...(merged.get(id) || {}), id };
            for (const [key, value] of Object.entries(model)) {
                if (value !== null && value !== undefined && value !== '' && !(Array.isArray(value) && !value.length)) {
                    combined[key] = value;
                }
            }
            merged.set(id, combined);
        }
        const models = [...merged.values()].sort((left, right) =>
            String(left.name || left.id).localeCompare(String(right.name || right.id))
        );
        this.modelChoices = models;
        this.modelCapabilities = new Map(models.map((model) => [model.id, model]));
        const input = this._el('llm-provider-model');
        if (input && !input.value) {
            const preferred = models.find((model) => model.supports_image === true);
            if (preferred) input.value = preferred.id;
        }
        if (this.modelMenuOpen) this._renderModelMenu();
        this.applyModelCapabilities();
    },

    async _loadCachedModels(providerId, baseUrl, version = this.modelLoadVersion) {
        if (!providerId || !baseUrl) return;
        try {
            const cached = await this._request(
                `/api/llm/model-cache/${encodeURIComponent(providerId)}?base_url=${encodeURIComponent(baseUrl)}`,
            );
            if (version !== this.modelLoadVersion) return;
            this.cachedModels = cached.models || [];
            this._renderModelOptions();
            if (cached.source === 'local_cache') {
                this._setModelStatus(
                    `${this.cachedModels.length} ${this._t('llm.settings.models_cached', '个本地缓存模型')}${cached.updated_at ? ` · ${cached.updated_at}` : ''}`,
                );
            }
        } catch (error) {
            if (version === this.modelLoadVersion) {
                this._setModelStatus(`${this._t('llm.settings.models_refresh_failed', '读取本地模型缓存失败')}: ${error.message}`, 'error');
            }
        }
    },

    async loadModelChoices(provider) {
        const version = ++this.modelLoadVersion;
        this.catalogModels = [];
        this.cachedModels = [];
        this.modelCapabilities = new Map();
        this.modelChoices = [];
        this._renderModelOptions();
        this._setModelStatus('');
        const catalogProviderId = provider.catalog_provider_id || '';
        const catalogRequest = catalogProviderId
            ? this._request(`/api/llm/catalog/${encodeURIComponent(catalogProviderId)}/models?vision_only=false`)
            : Promise.resolve({ models: [] });
        try {
            const result = await catalogRequest;
            if (version !== this.modelLoadVersion) return;
            this.catalogModels = result.models || [];
            this._renderModelOptions();
        } catch (_) {
            // A saved custom provider can still use its locally refreshed model list.
        }
        await this._loadCachedModels(provider.id, provider.base_url, version);
    },

    selectProvider(id, rerender = true) {
        const provider = (this.config?.providers || []).find((item) => item.id === id);
        if (!provider) return this.newProvider(false);
        this.selectedProviderId = provider.id;
        this.selectedCatalogProviderId = provider.catalog_provider_id || '';
        this._wasQwenMode = false;
        this._lastNonQwenReasoning = provider.reasoning_effort || 'off';
        this._pendingRestoreReasoning = '';
        this._setConnectionStatus('');
        this._field('llm-provider-id', provider.id);
        this._field('llm-provider-name', provider.name);
        this._field('llm-provider-base-url', provider.base_url);
        this._field('llm-provider-api-key', '');
        this._el('llm-provider-clear-key').checked = false;
        this._field('llm-provider-model', provider.model);
        this._field('llm-provider-reasoning', provider.reasoning_effort);
        this._field('llm-provider-thinking-adapter', provider.thinking_adapter);
        this._field('llm-provider-protocol', provider.request_protocol || 'chat_completions');
        this._field('llm-provider-thinking-budget', provider.thinking_budget || 4096);
        this._field('llm-provider-max-tokens', provider.max_tokens);
        this._field('llm-provider-temperature', provider.temperature);
        this._field('llm-provider-max-image', provider.max_image_size);
        this._field('llm-provider-image-input-mode', provider.image_input_mode || 'original');
        this._field('llm-provider-concurrency', provider.concurrency);
        this._field('llm-provider-timeout', provider.timeout);
        this._field('llm-provider-video-timeout', provider.video_timeout);
        const idInput = this._el('llm-provider-id');
        if (idInput) idInput.readOnly = true;
        const activate = this._el('llm-provider-activate');
        if (activate) activate.disabled = !!provider.active;
        const remove = this._el('llm-provider-delete');
        if (remove) remove.disabled = provider.source === 'environment';
        if (rerender) this.renderProviders();
        this.loadModelChoices(provider);
    },

    newProvider(render = true) {
        this.modelLoadVersion += 1;
        this.catalogModels = [];
        this.cachedModels = [];
        this.modelCapabilities = new Map();
        this.modelChoices = [];
        this._renderModelOptions();
        this._setModelStatus('');
        this._setConnectionStatus('');
        this.selectedProviderId = null;
        this.selectedCatalogProviderId = '';
        this._wasQwenMode = false;
        this._lastNonQwenReasoning = 'off';
        this._pendingRestoreReasoning = '';
        this._field('llm-provider-id', 'custom-provider');
        this._field('llm-provider-name', this._t('llm.settings.custom_name', '自定义提供商'));
        this._field('llm-provider-base-url', '');
        this._field('llm-provider-api-key', '');
        this._el('llm-provider-clear-key').checked = false;
        this._field('llm-provider-model', '');
        this._field('llm-provider-reasoning', 'off');
        this._field('llm-provider-thinking-adapter', 'none');
        this._field('llm-provider-protocol', 'chat_completions');
        this._field('llm-provider-thinking-budget', 4096);
        this._field('llm-provider-max-tokens', 8192);
        this._field('llm-provider-temperature', 0.3);
        this._field('llm-provider-max-image', 2048);
        this._field('llm-provider-image-input-mode', 'original');
        this._field('llm-provider-concurrency', 4);
        this._field('llm-provider-timeout', 180);
        this._field('llm-provider-video-timeout', 600);
        this.applyModelCapabilities();
        const idInput = this._el('llm-provider-id');
        if (idInput) idInput.readOnly = false;
        const activate = this._el('llm-provider-activate');
        if (activate) activate.disabled = true;
        const remove = this._el('llm-provider-delete');
        if (remove) remove.disabled = true;
        if (render) this.renderProviders();
    },

    renderCatalog() {
        const select = this._el('llm-catalog-provider');
        const source = this._el('llm-catalog-source');
        if (!select || !this.catalog) return;
        const query = (this._el('llm-catalog-search')?.value || '').trim().toLocaleLowerCase();
        const prior = this.selectedCatalogProviderId || select.value;
        select.replaceChildren();
        const blank = document.createElement('option');
        blank.value = '';
        blank.textContent = this._t('llm.settings.catalog_choose', '选择官方预设以填充名称和视觉模型');
        select.appendChild(blank);
        const custom = document.createElement('option');
        custom.value = this.customCatalogProviderId;
        custom.textContent = this._t(
            'llm.settings.catalog_custom',
            '自定义 / 自部署（OpenAI 兼容）',
        );
        const customHaystack = `${custom.value} ${custom.textContent}`.toLocaleLowerCase();
        if (!query || customHaystack.includes(query)) select.appendChild(custom);
        for (const provider of this.catalog.providers || []) {
            const haystack = `${provider.id} ${provider.name}`.toLocaleLowerCase();
            if (query && !haystack.includes(query)) continue;
            const option = document.createElement('option');
            option.value = provider.id;
            option.dataset.unsupported = String(provider.transport !== 'openai_compatible');
            option.textContent = `${provider.name} (${provider.vision_model_count}/${provider.model_count} ${this._t('llm.settings.vision_models', '视觉模型')})`;
            select.appendChild(option);
        }
        select.value = prior;
        if (source) {
            const sourceLabel = this.catalog.source === 'cache'
                ? this._t('llm.settings.catalog_cache', '在线缓存')
                : this.catalog.source === 'seed'
                    ? this._t('llm.settings.catalog_seed', '项目根目录 api.json')
                    : this._t('llm.settings.catalog_empty', '尚无目录，请在线刷新');
            source.textContent = `${this._t('llm.settings.catalog_source', '目录来源')}: ${sourceLabel}${this.catalog.updated_at ? ` · ${this.catalog.updated_at}` : ''}`;
        }
    },

    async applyCatalogProvider(providerId) {
        this.selectedCatalogProviderId = providerId || '';
        const info = this._el('llm-catalog-info');
        this.closeModelMenu();
        if (!providerId) {
            if (info) info.textContent = '';
            return;
        }
        if (providerId === this.customCatalogProviderId) {
            this.newProvider(false);
            this.selectedCatalogProviderId = '';
            if (info) {
                info.textContent = this._t(
                    'llm.settings.catalog_custom_info',
                    '自定义/自部署：填写 OpenAI 兼容 Base URL（需支持 GET /models 与 POST /chat/completions），API Key 可留空；模型可从刷新列表选择或手动输入，保存后配置会写入本地 profile JSON。',
                );
            }
            return;
        }
        const requestVersion = ++this.modelLoadVersion;
        try {
            const [template, models] = await Promise.all([
                this._request(`/api/llm/catalog/${encodeURIComponent(providerId)}/template`),
                this._request(`/api/llm/catalog/${encodeURIComponent(providerId)}/models?vision_only=false`),
            ]);
            if (requestVersion !== this.modelLoadVersion) return;
            this.newProvider(false);
            const activeVersion = this.modelLoadVersion;
            const existing = (this.config.providers || []).find(
                (item) => item.id === template.id && item.source !== 'environment'
            );
            this.selectedProviderId = existing?.id || null;
            this.selectedCatalogProviderId = providerId;
            this._field('llm-provider-id', template.id);
            this._field('llm-provider-name', template.name);
            this._field('llm-provider-base-url', template.base_url || '');
            this._field('llm-provider-api-key', '');
            this._el('llm-provider-clear-key').checked = false;
            this._field('llm-provider-model', template.model || '');
            this._field('llm-provider-thinking-adapter', template.thinking_adapter);
            this._field('llm-provider-protocol', template.request_protocol || 'chat_completions');
            this._field('llm-provider-thinking-budget', template.thinking_budget || 4096);
            const idInput = this._el('llm-provider-id');
            if (idInput) idInput.readOnly = !!existing;
            const activate = this._el('llm-provider-activate');
            if (activate) activate.disabled = !existing || !!existing.active;
            const remove = this._el('llm-provider-delete');
            if (remove) remove.disabled = !existing;
            this.catalogModels = models.models || [];
            this.cachedModels = [];
            this._renderModelOptions();
            await this._loadCachedModels(template.id, template.base_url, activeVersion);
            if (info) {
                const transport = template.transport === 'openai_compatible'
                    ? this._t('llm.settings.transport_compatible', '可使用 OpenAI 兼容接口')
                    : this._t('llm.settings.transport_custom', '需填写 OpenAI 兼容网关 Base URL') ;
                const endpoint = template.base_url ? ` · ${template.base_url}` : '';
                info.textContent = `${template.name}: ${(models.models || []).length} ${this._t('llm.settings.vision_models', '视觉模型')} · ${transport}${endpoint}`;
            }
        } catch (error) {
            if (info) info.textContent = `${this._t('llm.settings.catalog_load_failed', '读取模型失败')}: ${error.message}`;
        }
    },

    async refreshProviderModels({ currentModelId = '', officialCatalogRefreshed = false } = {}) {
        const providerId = this._el('llm-provider-id').value.trim();
        const baseUrl = this._el('llm-provider-base-url').value.trim();
        if (!providerId || !baseUrl) {
            this._setModelStatus(this._t('llm.settings.models_required', '请先填写提供商 ID 和 Base URL。'), 'error');
            return;
        }
        const buttons = [
            this._el('llm-provider-refresh-models'),
            this._el('llm-provider-refresh-capabilities'),
        ].filter(Boolean);
        const apiKey = this._el('llm-provider-api-key').value;
        const clearSavedKey = this._el('llm-provider-clear-key').checked;
        for (const button of buttons) button.disabled = true;
        this._setModelStatus(currentModelId
            ? this._t('llm.settings.model_parameters_refreshing', '正在从该提供商更新当前模型参数...')
            : this._t('llm.settings.models_refreshing', '正在从该提供商获取最新模型...'));
        try {
            const result = await this._request(
                `/api/llm/model-cache/${encodeURIComponent(providerId)}/refresh`,
                {
                    method: 'POST',
                    body: JSON.stringify({
                        base_url: baseUrl,
                        api_key: apiKey,
                        use_saved_api_key: !apiKey && !clearSavedKey,
                        timeout: 30,
                        catalog_provider_id: this.selectedCatalogProviderId,
                    }),
                },
            );
            this.cachedModels = result.models || [];
            this._renderModelOptions();
            const offlineNote = result.source === 'offline_cache'
                ? this._t('llm.settings.models_offline_cache', '提供商 API 不可达，已改用本地缓存的模型列表并从官方目录匹配参数。')
                : '';
            const prefix = offlineNote ? `${offlineNote} ` : '';
            if (currentModelId) {
                const model = this.modelCapabilities.get(currentModelId);
                if (!model) {
                    this._setModelStatus(
                        `${prefix}「${currentModelId}」${this._t(
                            'llm.settings.model_parameters_missing',
                            '：模型列表已更新，但提供商没有返回当前模型。',
                        )}`,
                        'error',
                    );
                } else if (model.metadata_source === 'unknown') {
                    this._setModelStatus(
                        `${prefix}「${currentModelId}」${this._t(
                            officialCatalogRefreshed
                                ? 'llm.settings.model_parameters_unknown_latest'
                                : 'llm.settings.model_parameters_unknown',
                            officialCatalogRefreshed
                                ? '：已同步 OpenCode 官方最新目录并刷新提供商，但双方均未返回该模型的基础参数。'
                                : '：已刷新，但提供商与本地官方目录均未返回该模型的基础参数。',
                        )}`,
                    );
                } else {
                    this._setModelStatus(
                        `${prefix}「${currentModelId}」${this._t(
                            officialCatalogRefreshed
                                ? 'llm.settings.model_parameters_refreshed_latest'
                                : 'llm.settings.model_parameters_refreshed',
                            officialCatalogRefreshed
                                ? '：已从提供商与 OpenCode 官方最新目录更新参数并保存到本地。'
                                : '：当前模型参数已更新并保存到本地。',
                        )}`,
                        'success',
                    );
                }
                return result;
            }
            const suffix = result.auth_used
                ? this._t('llm.settings.models_refreshed_key', '个模型已刷新并保存到本地（使用 API Key）')
                : this._t('llm.settings.models_refreshed_public', '个模型已刷新并保存到本地（无需 API Key）');
            this._setModelStatus(`${prefix}${this.cachedModels.length} ${suffix}`, 'success');
            return result;
        } catch (error) {
            this._setModelStatus(`${this._t('llm.settings.models_refresh_failed', '刷新模型列表失败')}: ${error.message}`, 'error');
            return null;
        } finally {
            for (const button of buttons) button.disabled = false;
        }
    },

    async refreshCurrentModelCapabilities() {
        const currentModelId = this._el('llm-provider-model').value.trim();
        if (!currentModelId) {
            this._setModelStatus(
                this._t('llm.settings.model_required', '请先选择或输入模型名。'),
                'error',
            );
            return;
        }
        const buttons = [
            this._el('llm-catalog-refresh'),
            this._el('llm-provider-refresh-models'),
            this._el('llm-provider-refresh-capabilities'),
        ].filter(Boolean);
        for (const button of buttons) button.disabled = true;
        this._setModelStatus(this._t(
            'llm.settings.model_parameters_catalog_refreshing',
            '正在在线同步 OpenCode 官方最新模型目录...',
        ));
        try {
            this.catalog = await this._request('/api/llm/catalog/refresh', { method: 'POST' });
            this.renderCatalog();
            await this.refreshProviderModels({ currentModelId, officialCatalogRefreshed: true });
        } catch (error) {
            this._setModelStatus(
                `${this._t('llm.settings.model_parameters_catalog_failed', 'OpenCode 官方目录在线更新失败')}: ${error.message}`,
                'error',
            );
        } finally {
            for (const button of buttons) button.disabled = false;
        }
    },

    formData() {
        const number = (id) => Number(this._el(id).value);
        return {
            id: this._el('llm-provider-id').value.trim(),
            name: this._el('llm-provider-name').value.trim(),
            api_type: 'openai_compatible',
            base_url: this._el('llm-provider-base-url').value.trim(),
            api_key: this._el('llm-provider-api-key').value,
            clear_api_key: this._el('llm-provider-clear-key').checked,
            model: this._el('llm-provider-model').value.trim(),
            catalog_provider_id: this.selectedCatalogProviderId,
            reasoning_effort: this._el('llm-provider-reasoning').value,
            thinking_adapter: this._el('llm-provider-thinking-adapter').value,
            request_protocol: this._el('llm-provider-protocol').value,
            thinking_budget: number('llm-provider-thinking-budget'),
            max_tokens: number('llm-provider-max-tokens'),
            temperature: number('llm-provider-temperature'),
            max_image_size: number('llm-provider-max-image'),
            image_input_mode: (this._el('llm-provider-image-input-mode')?.value || 'original'),
            concurrency: number('llm-provider-concurrency'),
            timeout: number('llm-provider-timeout'),
            video_timeout: number('llm-provider-video-timeout'),
        };
    },

    _multimodalTestDetail(test) {
        if (!test) return this._t('llm.settings.test_not_run', '未执行');
        if (test.ok) {
            const preview = test.response_preview ? `「${test.response_preview}」` : '';
            return `${this._t('llm.settings.test_passed', '通过')} ${test.elapsed_ms} ms ${preview}`.trim();
        }
        const status = test.http_status ? `HTTP ${test.http_status} ` : '';
        const message = test.message ? ` ${test.message}` : '';
        return `${this._t('llm.settings.test_failed', '失败')} ${status}${test.category}${message}`.trim();
    },

    async testMultimodalCapability() {
        const form = this._el('llm-provider-form');
        if (!form?.checkValidity()) {
            form?.reportValidity();
            this._setConnectionStatus(
                this._t('llm.settings.test_invalid', '请先填写完整且有效的提供商配置。'),
                'error',
            );
            return;
        }
        const button = this._el('llm-provider-test-multimodal');
        if (button) button.disabled = true;
        this._setConnectionStatus(
            this._t('llm.settings.testing_multimodal', '正在发送图片并验证模型识别结果...'),
        );
        try {
            const result = await this._request('/api/llm/test-multimodal', {
                method: 'POST',
                body: JSON.stringify(this.formData()),
            });
            const detail = this._multimodalTestDetail(result.test);
            const message = `${this._t('llm.settings.test_multimodal_result', '图片+文字')}：${detail}`;
            this._setConnectionStatus(message, result.ok ? 'success' : 'error');
        } catch (error) {
            this._setConnectionStatus(
                `${this._t('llm.settings.test_failed', '测试失败')}: ${error.message}`,
                'error',
            );
        } finally {
            if (button) button.disabled = false;
        }
    },

    async save() {
        const data = this.formData();
        if (!data.id || !data.name || !data.base_url || !data.model) {
            this._setStatus(this._t('llm.settings.required', '请填写提供商 ID、名称、Base URL 和模型。'), 'error');
            return;
        }
        const existingId = this.selectedProviderId;
        try {
            const result = await this._request(
                existingId ? `/api/llm/providers/${encodeURIComponent(existingId)}` : '/api/llm/providers',
                { method: existingId ? 'PUT' : 'POST', body: JSON.stringify(data) },
            );
            this.selectedProviderId = result.id;
            await this.reload();
            this.selectProvider(result.id);
            this._setStatus(this._t('llm.settings.saved', '提供商已保存。'), 'success');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.save_failed', '保存失败')}: ${error.message}`, 'error');
        }
    },

    async activate() {
        if (!this.selectedProviderId) return;
        try {
            await this._request(`/api/llm/providers/${encodeURIComponent(this.selectedProviderId)}/activate`, { method: 'POST' });
            await this.reload();
            this._setStatus(this._t('llm.settings.activated', '当前提供商已切换；后续任务会使用它。'), 'success');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.activate_failed', '切换失败')}: ${error.message}`, 'error');
        }
    },

    _setPromptsStatus(message = '', kind = '') {
        const el = this._el('llm-prompts-status');
        if (!el) return;
        el.textContent = message;
        el.className = `llm-model-status${kind ? ` ${kind}` : ''}`;
    },

    async savePrompts() {
        const button = this._el('llm-prompts-save');
        if (button) button.disabled = true;
        this._setPromptsStatus(this._t('llm.settings.prompts_saving', '正在保存描述提示词...'));
        try {
            this.prompts = await this._request('/api/llm/prompts', {
                method: 'PUT',
                body: JSON.stringify({
                    description_prompt: this._el('llm-prompt-image').value,
                    video_description_prompt: this._el('llm-prompt-video').value,
                }),
            });
            this.renderPrompts();
            this._setPromptsStatus(
                this._t(
                    'llm.settings.prompts_saved',
                    '提示词已保存。已生成的描述不会立即变化；下次批量任务按新提示词重新生成过期项。',
                ),
                'success',
            );
        } catch (error) {
            this._setPromptsStatus(`${this._t('llm.settings.prompts_save_failed', '保存提示词失败')}: ${error.message}`, 'error');
        } finally {
            if (button) button.disabled = false;
        }
    },

    async resetPrompt(key) {
        const button = this._el(key === 'description_prompt' ? 'llm-prompts-reset-image' : 'llm-prompts-reset-video');
        if (button) button.disabled = true;
        this._setPromptsStatus(this._t('llm.settings.prompts_resetting', '正在恢复内置提示词...'));
        try {
            const defaultText = this.prompts?.defaults?.[key] ?? '';
            this.prompts = await this._request('/api/llm/prompts', {
                method: 'PUT',
                body: JSON.stringify({ [key]: defaultText }),
            });
            this.renderPrompts();
            this._setPromptsStatus(this._t('llm.settings.prompts_reset_done', '已恢复内置提示词。'), 'success');
        } catch (error) {
            this._setPromptsStatus(`${this._t('llm.settings.prompts_save_failed', '保存提示词失败')}: ${error.message}`, 'error');
        } finally {
            if (button) button.disabled = false;
        }
    },

    async remove() {
        if (!this.selectedProviderId) return;
        const provider = (this.config?.providers || []).find((item) => item.id === this.selectedProviderId);
        if (!provider || provider.source === 'environment') return;
        if (!window.confirm(this._t('llm.settings.delete_confirm', `删除提供商「${provider.name}」？`))) return;
        try {
            await this._request(`/api/llm/providers/${encodeURIComponent(provider.id)}`, { method: 'DELETE' });
            this.selectedProviderId = null;
            await this.reload();
            this._setStatus(this._t('llm.settings.deleted', '提供商已删除。'), 'success');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.delete_failed', '删除失败')}: ${error.message}`, 'error');
        }
    },

    async refreshCatalog() {
        const button = this._el('llm-catalog-refresh');
        if (button) button.disabled = true;
        this._setStatus(this._t('llm.settings.refreshing', '正在在线刷新官方目录...'));
        try {
            this.catalog = await this._request('/api/llm/catalog/refresh', { method: 'POST' });
            this.renderCatalog();
            this._setStatus(this._t('llm.settings.refreshed', '官方目录已刷新并缓存。'), 'success');
        } catch (error) {
            this._setStatus(`${this._t('llm.settings.refresh_failed', '在线刷新失败')}: ${error.message}`, 'error');
        } finally {
            if (button) button.disabled = false;
        }
    },
};

document.addEventListener('DOMContentLoaded', () => {
    const init = () => LLMSettings.init();
    if (window.GalleryI18n) GalleryI18n.ready.then(init);
    else init();
});
