// PURPOSE: Verify Milestone 4 single-pass /api/impact, 3-lane parallel quick-converge trigger,
//          live throughput/ETA/lane/cluster telemetry, scene task integration, and BatchTag/Faces live counters.
// WHEN: Any static/js/app.js, batch_tag.js, faces.js, templates/index.html, or static/config/ui_i18n.json changes.
// MAINTAIN: Pure Node built-in test runner + vm with synthetic DOM only; never contact a live server or touch database/.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');

function readAsset(relPath) {
    return fs.readFileSync(path.join(ROOT, relPath), 'utf8');
}

function makeI18nStub() {
    return {
        ready: Promise.resolve(),
        getLocale: () => 'zh',
        t: (key) => key,
        format: (key, params = {}) => {
            if (key === 'converge.progress') return `${params.progress || ''}${params.plan || ''}`;
            if (key === 'converge.plan') return ` · Plan ${params.plan || ''}`;
            return `${key}:${JSON.stringify(params)}`;
        },
        apply: () => {},
    };
}

function parseImpactSelectsFromHtml(html) {
    const selects = [];
    const re = /<select\s+class="converge-scope"([^>]*)>/g;
    let m;
    while ((m = re.exec(html)) !== null) {
        const attrs = m[1];
        const getAttr = (name) => {
            const am = new RegExp(`${name}="([^"]*)"`).exec(attrs);
            return am ? am[1] : undefined;
        };
        const disabled = /\sdisabled(?:\s|$|>)/.test(attrs + '>');
        const listeners = {};
        selects.push({
            tagName: 'SELECT',
            className: 'converge-scope',
            disabled,
            value: 'skip',
            dataset: {
                dim: getAttr('data-dim'),
                stale: getAttr('data-stale'),
                missing: getAttr('data-missing'),
            },
            addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
            dispatchChange() { (listeners.change || []).forEach(fn => fn()); },
        });
    }
    return selects;
}

function makeUpdateTestHarness(fetchImpl, savedStorage = {}) {
    const elements = new Map();
    const storage = new Map(Object.entries(savedStorage));
    const panels = [];

    const makeElement = (id) => {
        let html = '';
        let parsedSelects = [];
        const handlers = {};
        const el = {
            id,
            dataset: {},
            value: '',
            disabled: false,
            textContent: '',
            handlers,
            attributes: {},
            style: { display: 'none', width: '', setProperty(k, v) { this[k] = String(v); } },
            classList: {
                values: new Set(),
                add(...n) { n.forEach(x => this.values.add(x)); },
                remove(...n) { n.forEach(x => this.values.delete(x)); },
                contains(x) { return this.values.has(x); },
                toggle(x, v) {
                    const next = v === undefined ? !this.values.has(x) : Boolean(v);
                    if (next) this.values.add(x); else this.values.delete(x);
                    return next;
                },
            },
            get innerHTML() { return html; },
            set innerHTML(v) {
                html = String(v ?? '');
                if (id.startsWith('impact-tbody')) {
                    parsedSelects = parseImpactSelectsFromHtml(html);
                }
            },
            setAttribute(k, v) { this.attributes[k] = String(v); },
            addEventListener(type, fn) { (handlers[type] ||= []).push(fn); },
            appendChild(child) { child.parentElement = this; return child; },
            querySelector(selector) {
                const scoped = /data-panel-id="([^"]+)"/.exec(selector);
                if (scoped) return getEl(`${scoped[1]}--${this.dataset.panelAction || 'all'}`);
                return null;
            },
            querySelectorAll(selector) {
                if (selector === 'select.converge-scope' && id.startsWith('impact-tbody')) {
                    return parsedSelects;
                }
                if (selector.includes('select.converge-scope') && this.dataset.panelAction) {
                    return getEl(`impact-tbody--${this.dataset.panelAction}`).querySelectorAll('select.converge-scope');
                }
                return [];
            },
            getBoundingClientRect() {
                return { left: 20, top: 60, width: 420, height: 300, bottom: 360 };
            },
        };
        return el;
    };

    const getEl = (id) => {
        if (!elements.has(id)) elements.set(id, makeElement(id));
        return elements.get(id);
    };

    const buttons = [];
    for (const action of ['all', 'scan', 'thumbnail', 'description', 'colors', 'itoi', 'video_itoi', 'integrity']) {
        const btn = getEl(`btn-${action}`);
        btn.dataset.action = action;
        buttons.push(btn);
    }

    const document = {
        body: getEl('body'),
        documentElement: getEl('doc-root'),
        getElementById: getEl,
        createElement: (tag) => getEl(`created-${tag}-${elements.size + 1}`),
        addEventListener() {},
        querySelectorAll(sel) {
            if (sel === '.batch-desc-panel') return panels;
            if (sel === '.update-action-btn:not(.build-action-btn)') return buttons;
            return [];
        },
        querySelector(sel) {
            const m = /data-action="([^"]+)"/.exec(sel);
            return m ? getEl(`btn-${m[1]}`) : null;
        },
    };

    const ctx = vm.createContext({
        AbortController,
        URLSearchParams,
        console,
        document,
        PanelColumns: require(path.join(ROOT, 'static/js/panel_layout.js')),
        window: { innerWidth: 1600, innerHeight: 900, addEventListener() {} },
        localStorage: {
            getItem: k => storage.get(k) ?? null,
            setItem: (k, v) => storage.set(k, String(v)),
        },
        setInterval: () => 1,
        clearInterval: () => {},
        setTimeout: (cb, ms) => (ms >= 2000 ? 1 : setImmediate(cb)),
        clearTimeout: clearImmediate,
        requestAnimationFrame: cb => cb(),
        fetch: fetchImpl,
        GalleryI18n: makeI18nStub(),
    });

    vm.runInContext(
        `${readAsset('static/js/app.js')}\nglobalThis.__parts = { UpdateManager, TaskPanelFactory, FloatingPanelStack, App };`,
        ctx,
    );
    const { UpdateManager: updates, TaskPanelFactory: factory, FloatingPanelStack: stack, App } = ctx.__parts;
    factory.create = (action) => {
        const panel = getEl(`update-status-panel--${action}`);
        panel.dataset.panelAction = action;
        panels.push(panel);
        return panel;
    };
    stack.layout = () => {};
    stack._bounds = () => ({ width: 1600, height: 900, top: 0, footer: 0 });
    App._showToast = () => {};
    App._reloadCurrentView = () => {};
    updates.init();
    return { ctx, updates, getEl, storage };
}

// ── 1. Instant Single-Pass queryImpact() ────────────────────────────────────

test('queryImpact fetches /api/settings and /api/impact directly without CLI impact polling', async () => {
    const requestedUrls = [];
    const { updates } = makeUpdateTestHarness(async (url) => {
        requestedUrls.push(url);
        if (url === '/api/settings') {
            return { ok: true, json: async () => ({ dimension_inputs: { tags_wd: 'thumbnail', search: 'original' } }) };
        }
        if (url === '/api/impact') {
            return {
                ok: true,
                json: async () => ({
                    status: 'ok',
                    dimensions: {
                        thumbnail: { current: 4500000, stale: 120, missing: 80 },
                        tags_wd: { current: 4520000, stale: 0, missing: 0 },
                        llm: { current: 1000, stale: 0, missing: 4519000 },
                    },
                }),
            };
        }
        throw new Error(`Unexpected URL: ${url}`);
    });

    const panel = updates.forAction('all');
    await panel.queryImpact();

    assert.equal(requestedUrls.some(u => u.includes('/api/cli/tasks/impact')), false, 'must never start or poll CLI impact task');
    assert.deepEqual(requestedUrls.sort(), ['/api/impact', '/api/settings']);

    const tbody = panel._el('impact-tbody');
    assert.equal(tbody.dataset.state, 'ready');
    const selects = tbody.querySelectorAll('select.converge-scope');
    assert.equal(selects.length, 3);
    assert.equal(selects[0].dataset.dim, 'thumbnail');
    assert.equal(selects[0].disabled, false);
    assert.equal(selects[1].dataset.dim, 'tags_wd');
    assert.equal(selects[1].disabled, true);
    assert.equal(selects[2].dataset.dim, 'llm');
    assert.equal(selects[2].disabled, false);
});

// ── 2. Live Telemetry Formatting (_formatLiveTelemetrySuffix, _fmtResult, _pollConverge) ──

test('_formatLiveTelemetrySuffix formats throughput, compact ETA, active 3-lane badge, and cluster load', () => {
    const { updates } = makeUpdateTestHarness(async () => ({ ok: true, json: async () => ({}) }));

    // Empty / absent fields preserve identical empty suffix
    assert.equal(updates._formatLiveTelemetrySuffix(null), '');
    assert.equal(updates._formatLiveTelemetrySuffix({ done: 42, total: 100 }), '');

    // Seconds, minutes+seconds, hours+minutes ETA variants
    assert.equal(updates._formatLiveTelemetrySuffix({ eta_seconds: 0 }), ' · ETA 0s');
    assert.equal(updates._formatLiveTelemetrySuffix({ items_per_sec: 38.46, eta_seconds: 45 }), ' · 38.5/s · ETA 45s');
    assert.equal(updates._formatLiveTelemetrySuffix({ items_per_sec: 120, eta_seconds: 125 }), ' · 120.0/s · ETA 2m5s');
    assert.equal(updates._formatLiveTelemetrySuffix({ eta_seconds: 3725 }), ' · ETA 1h2m');

    // Full 3-lane + cluster load badge
    const full = updates._formatLiveTelemetrySuffix({
        items_per_sec: 92.34,
        eta_seconds: 185,
        active_lanes: { hdd: 'search+face', nvme_cpu: 'color', nvme_gpu: 'tags_ram' },
        cluster_telemetry: { inflight_total: 14, active_nodes: 2 },
    });
    assert.equal(full, ' · 92.3/s · ETA 3m5s · [HDD:search+face | CPU:color | GPU:tags_ram] · ⚡14');

    // _fmtResult preserves legacy output without telemetry, and appends telemetry when present
    assert.equal(
        updates._fmtResult('colors', { status: 'running', result: { done: 7, total: 10 } }),
        '7/10',
    );
    assert.equal(
        updates._fmtResult('colors', {
            status: 'running',
            result: {
                done: 700,
                total: 1000,
                items_per_sec: 50.0,
                eta_seconds: 6,
                active_lanes: { nvme_cpu: 'color' },
                cluster_telemetry: { inflight_total: 4 },
            },
        }),
        '700/1000 · 50.0/s · ETA 6s · [CPU:color] · ⚡4',
    );
});

// ── 3. One-Click Parallel Quick Converge + Live _pollConverge Telemetry ─────

test('quickStartParallelConverge selects all actionable non-LLM dimensions and streams live lane telemetry', async () => {
    const postedBodies = [];
    let pollCount = 0;
    const receipt = { key: 'converge', task_id: 'cli-conv-parallel-1', execution_generation: 2 };

    const { updates } = makeUpdateTestHarness(async (url, options = {}) => {
        if (url === '/api/settings') {
            return { ok: true, json: async () => ({ dimension_inputs: {} }) };
        }
        if (url === '/api/impact') {
            return {
                ok: true,
                json: async () => ({
                    status: 'ok',
                    dimensions: {
                        thumbnail: { current: 1000, stale: 0, missing: 0 },
                        tags_wd: { current: 900, stale: 50, missing: 50 },
                        tags_ram: { current: 800, stale: 0, missing: 200 },
                        color: { current: 950, stale: 50, missing: 0 },
                        scene: { current: 700, stale: 100, missing: 200 },
                        search: { current: 600, stale: 0, missing: 400 },
                        face: { current: 1000, stale: 0, missing: 0 },
                        llm: { current: 10, stale: 5, missing: 985 },
                    },
                }),
            };
        }
        if (url === '/api/cli/tasks/converge/start' && options.method === 'POST') {
            postedBodies.push(JSON.parse(options.body));
            return { ok: true, json: async () => ({ ...receipt, status: 'started', running: true }) };
        }
        if (url.startsWith('/api/cli/tasks/converge/status?')) {
            pollCount += 1;
            if (pollCount === 1) {
                return {
                    ok: true,
                    json: async () => ({
                        ...receipt,
                        status: 'running',
                        running: true,
                        done: false,
                        progress: {
                            done: 450,
                            total: 1000,
                            items_per_sec: 75.6,
                            eta_seconds: 7,
                            active_lanes: { hdd: 'search', nvme_cpu: 'color', nvme_gpu: 'tags_wd+tags_ram+scene' },
                            cluster_telemetry: { inflight_total: 11 },
                            dimension_progress: {
                                tags_wd: { done: 100, total: 100 },
                                color: { done: 50, total: 50 },
                            },
                        },
                    }),
                };
            }
            return {
                ok: true,
                json: async () => ({
                    ...receipt,
                    status: 'done',
                    running: false,
                    done: true,
                    return_code: 0,
                    progress: { done: 1000, total: 1000, success: 1000 },
                }),
            };
        }
        throw new Error(`Unexpected URL: ${url}`);
    });

    const panel = updates.forAction('all');
    const seenProgressTexts = [];
    const origConvProgress = panel._convProgress.bind(panel);
    panel._convProgress = (txt) => {
        seenProgressTexts.push(txt);
        origConvProgress(txt);
    };

    // Invoke quickStartParallelConverge BEFORE manual queryImpact — it should auto-query first!
    await panel.quickStartParallelConverge();

    assert.equal(postedBodies.length, 1);
    assert.deepEqual(postedBodies[0], {
        scopes: {
            tags_wd: 'stale_missing',
            tags_ram: 'stale_missing',
            color: 'stale_missing',
            scene: 'stale_missing',
            search: 'stale_missing',
        },
    });
    assert.equal('llm' in postedBodies[0].scopes, false, 'quick-start must never auto-enable billed LLM dimension');
    assert.equal('thumbnail' in postedBodies[0].scopes, false, 'up-to-date dimensions must stay skipped');

    assert.ok(
        seenProgressTexts.some(t =>
            t.includes('450/1000 · 75.6/s · ETA 7s · [HDD:search | CPU:color | GPU:tags_wd+tags_ram+scene] · ⚡11')
        ),
        `expected live 3-lane telemetry in converge progress, saw: ${JSON.stringify(seenProgressTexts)}`,
    );
});

test('quickStartParallelConverge reports up_to_date without starting when only LLM has pending items', async () => {
    const postedUrls = [];
    const { updates } = makeUpdateTestHarness(async (url, options = {}) => {
        if (options.method === 'POST') postedUrls.push(url);
        if (url === '/api/settings') return { ok: true, json: async () => ({}) };
        if (url === '/api/impact') {
            return {
                ok: true,
                json: async () => ({
                    status: 'ok',
                    dimensions: {
                        thumbnail: { current: 100, stale: 0, missing: 0 },
                        llm: { current: 0, stale: 0, missing: 100 },
                    },
                }),
            };
        }
        return { ok: true, json: async () => ({}) };
    });

    const panel = updates.forAction('all');
    await panel.quickStartParallelConverge();
    assert.deepEqual(postedUrls, []);
    assert.equal(panel._el('converge-progress').textContent, 'common.up_to_date');
});

// ── 4. scene Task in UpdateManager.TASKS & UpdateManager.SEQ ────────────────

test('scene is registered in UpdateManager.TASKS and SEQ while preserving DEFAULT_SELECTION', async () => {
    const calls = [];
    const receipt = { key: 'converge', task_id: 'cli-scene-run-1', execution_generation: 4 };
    const { updates } = makeUpdateTestHarness(async (url, options = {}) => {
        calls.push({ url, options });
        if (url === '/api/cli/tasks/converge/start' && options.method === 'POST') {
            return { ok: true, json: async () => ({ ...receipt, status: 'started', running: true }) };
        }
        if (url.startsWith('/api/cli/tasks/converge/status?')) {
            return {
                ok: true,
                json: async () => ({
                    ...receipt,
                    status: 'done',
                    running: false,
                    done: true,
                    return_code: 0,
                    progress: { done: 32, total: 32, success: 32 },
                }),
            };
        }
        if (url === '/api/settings') return { ok: true, json: async () => ({}) };
        if (url === '/api/impact') return { ok: true, json: async () => ({ status: 'ok', dimensions: {} }) };
        return { ok: true, json: async () => ({ status: 'not_found' }) };
    });

    assert.deepEqual(
        Array.from(updates.DEFAULT_SELECTION),
        ['scan', 'thumbnail', 'tags', 'colors', 'itoi', 'video_itoi', 'integrity'],
    );
    assert.equal(updates.SEQ.includes('scene'), true);
    assert.equal(updates.TASKS.scene.scopeDimension, 'scene');
    assert.equal(updates.TASKS.scene.api, '/api/cli/tasks/converge/start');

    const scenePanel = updates.forAction('scene');
    scenePanel.queryImpact = async () => {};
    await scenePanel.runSingle('scene');

    const startCall = calls.find(c => c.options.method === 'POST');
    assert.equal(startCall.url, '/api/cli/tasks/converge/start');
    assert.deepEqual(JSON.parse(startCall.options.body), { scopes: { scene: 'stale_missing' } });
    assert.equal(scenePanel._state.scene.status, 'done');
    assert.match(scenePanel._fmtResult('scene', scenePanel._state.scene), /update\.result\.scene_work/);
});

// ── 5. BatchTag Live WD / RAM Progress Counters + Throughput / ETA ──────────

test('BatchTag.updateUI updates WD/RAM counters from dimension_progress (with per_dimension fallback) and shows rate/ETA', () => {
    const els = new Map();
    const getEl = (id) => {
        if (!els.has(id)) els.set(id, { id, textContent: '', disabled: false, style: { width: '' } });
        return els.get(id);
    };
    const ctx = vm.createContext({
        console,
        URLSearchParams,
        GalleryI18n: makeI18nStub(),
        document: { getElementById: getEl, addEventListener() {} },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/batch_tag.js')}\nglobalThis.__BT = BatchTag;`, ctx);
    const bt = ctx.__BT;
    bt._taskId = 'cli-tags-1';
    bt._executionGeneration = 1;

    // Live dimension_progress with items_per_sec and eta_seconds (and boolean CLI done: false)
    bt.updateUI({
        running: true,
        done: false,
        progress: {
            done: 350,
            total: 1000,
            success: 348,
            errors: 2,
            current_dimension: 'tags_wd',
            items_per_sec: 58.33,
            eta_seconds: 11,
            dimension_progress: {
                tags_wd: { done: 350, total: 600 },
                tags_ram: { done: 0, total: 400 },
            },
        },
    });
    assert.equal(getEl('bt-wd-progress').textContent, '350/600');
    assert.equal(getEl('bt-ram-progress').textContent, '0/400');
    assert.equal(getEl('bt-done').textContent, 350);
    assert.equal(getEl('bt-total').textContent, 1000);
    assert.equal(getEl('bt-tagged').textContent, 348);
    assert.equal(getEl('bt-errors').textContent, 2);
    assert.equal(getEl('bt-current').textContent, 'tags_wd · 58.3/s · ETA 11s');

    // Fallback to per_dimension when dimension_progress is absent
    bt.updateUI({
        running: true,
        progress: {
            done: 120,
            total: 200,
            per_dimension: {
                tags_wd: { done: 80, total: 100 },
                tags_ram: 100,
            },
            dimension_done: { tags_ram: 40 },
            items_per_sec: 20,
            eta_seconds: 125,
        },
    });
    assert.equal(getEl('bt-wd-progress').textContent, '80/100');
    assert.equal(getEl('bt-ram-progress').textContent, '40/100');
    assert.equal(getEl('bt-current').textContent, 'common.processing · 20.0/s · ETA 2m5s');
});

// ── 6. Faces Live faces_found & status_text / items_per_sec / eta_seconds ───

test('Faces._updateScanProgress updates #fs-faces and #fs-current from nested progress telemetry', () => {
    const els = new Map();
    const getEl = (id) => {
        if (!els.has(id)) els.set(id, { id, textContent: '', disabled: false, style: { width: '' } });
        return els.get(id);
    };
    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        document: { getElementById: getEl, addEventListener() {} },
        window: { addEventListener() {} },
        setTimeout,
        clearTimeout,
    });
    vm.runInContext(`${readAsset('static/js/faces.js')}\nglobalThis.__Faces = Faces;`, ctx);
    const faces = ctx.__Faces;

    // Nested progress object with faces_found, status_text, items_per_sec, eta_seconds
    faces._applyRestoredScanStatus({
        status: 'running',
        running: true,
        done: false,
        progress: {
            done: 250,
            total: 1000,
            faces_found: 143,
            errors: 1,
            status_text: 'face (250/1000)',
            items_per_sec: 31.25,
            eta_seconds: 24,
        },
    });
    assert.equal(getEl('fs-percent').textContent, '25%');
    assert.equal(getEl('fs-done').textContent, 250);
    assert.equal(getEl('fs-total').textContent, 1000);
    assert.equal(getEl('fs-faces').textContent, 143);
    assert.equal(getEl('fs-errors').textContent, 1);
    assert.equal(getEl('fs-current').textContent, 'face (250/1000) · 31.3/s · ETA 24s');

    // Completed snapshot updates #fs-faces from nested progress too
    faces._applyRestoredScanStatus({
        status: 'done',
        running: false,
        done: true,
        progress: {
            done: 1000,
            total: 1000,
            faces_found: 512,
        },
    });
    assert.equal(getEl('fs-faces').textContent, 512);
    assert.match(getEl('fs-current').textContent, /512/);
});

// ── 7. HTML Cache-Busting & i18n Resource Completeness ──────────────────────

test('index.html and ui_i18n.json contain localized parallel quick-converge and scene keys with bumped asset versions', () => {
    const html = readAsset('templates/index.html');
    const i18n = JSON.parse(readAsset('static/config/ui_i18n.json'));
    const strings = i18n.strings || {};

    assert.match(html, /id="converge-parallel-btn"/);
    assert.match(html, /data-i18n="impact\.parallel_quick_start"/);
    assert.match(html, /data-i18n-title="impact\.parallel_quick_start_title"/);
    assert.match(html, /\/static\/js\/app\.js\?v=\d+/);
    assert.match(html, /\/static\/css\/themes\.css\?v=23/);
    assert.match(html, /\/static\/css\/main\.css\?v=68/);
    assert.match(html, /\/static\/js\/liquid_select\.js\?v=1/);
    const batchTagVer = html.match(/\/static\/js\/batch_tag\.js\?v=(\d+)/);
    assert.ok(batchTagVer && Number(batchTagVer[1]) >= 9, 'batch_tag.js cache-bust version should be >= 9');
    const facesVer = html.match(/\/static\/js\/faces\.js\?v=(\d+)/);
    assert.ok(facesVer && Number(facesVer[1]) >= 13, 'faces.js cache-bust version should be >= 13');

    for (const key of [
        'update.task.scene',
        'update.result.scene_work',
        'impact.parallel_quick_start',
        'impact.parallel_quick_start_title',
    ]) {
        assert.ok(strings[key], `missing i18n key: ${key}`);
        assert.ok(typeof strings[key].zh === 'string' && strings[key].zh.trim().length > 0, `empty zh for ${key}`);
        assert.ok(typeof strings[key].en === 'string' && strings[key].en.trim().length > 0, `empty en for ${key}`);
    }
});
