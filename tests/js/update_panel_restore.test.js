// PURPOSE: Verify independent panel controls, retained progress, dragging and shared transparency.
// Geometry packing is covered in panel_layout.test.js and the real browser acceptance.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const appSource = fs.readFileSync(path.resolve(__dirname, '../../static/js/app.js'), 'utf8');

function makeContext(statusFor = () => ({status: 'not_found'}), saved = {}) {
    const elements = new Map(), storage = new Map(Object.entries(saved)), panels = [];
    const buttons = [], buildButtons = [];
    let serial = 0;
    const make = id => ({
        id, dataset: {}, value: '', checked: false, disabled: false, textContent: '', innerHTML: '',
        scrollLeft: 0, handlers: {}, attributes: {},
        style: {display: 'none', width: '', setProperty(name, value) { this[name] = String(value); }},
        classList: {
            values: new Set(),
            add(...names) { names.forEach(name => this.values.add(name)); },
            remove(...names) { names.forEach(name => this.values.delete(name)); },
            contains(name) { return this.values.has(name); },
            toggle(name, value) {
                const active = value === undefined ? !this.values.has(name) : value;
                if (active) this.values.add(name); else this.values.delete(name);
                return active;
            },
        },
        setAttribute(name, value) { this.attributes[name] = String(value); },
        addEventListener(type, handler) { (this.handlers[type] ||= []).push(handler); },
        appendChild(child) { child.parentElement = this; return child; },
        querySelector(selector) {
            const scoped = /data-panel-id="([^"]+)"/.exec(selector);
            if (scoped) return get(scoped[1] + '--' + this.dataset.panelAction);
            const suffix = {'.batch-desc-header': 'header', '.panel-transparency': 'transparency',
                '.panel-transparency-value': 'transparency-value'}[selector];
            return suffix ? get(id + '-' + suffix) : null;
        },
        querySelectorAll() { return []; },
        closest(selector) { return selector === '.toolbar' ? get('toolbar') : null; },
        setPointerCapture(pointerId) { this.capturedPointer = pointerId; },
        getBoundingClientRect() {
            return {left: parseFloat(this.style.left || '20'), top: parseFloat(this.style.top || '60'),
                width: 360, height: 240, bottom: 300};
        },
    });
    const get = id => {
        if (!elements.has(id)) elements.set(id, make(id));
        return elements.get(id);
    };
    for (const action of ['all', 'scan', 'thumbnail', 'description', 'colors', 'itoi', 'video_itoi', 'integrity', 'build', 'rebuild']) {
        const button = get('button-' + action);
        button.dataset.action = action;
        (['build', 'rebuild'].includes(action) ? buildButtons : buttons).push(button);
    }
    for (const id of ['batch-desc-panel', 'llm-settings-panel', 'batch-tag-panel', 'face-scan-panel']) panels.push(get(id));
    const document = {
        body: get('body'), documentElement: get('document-root'), getElementById: get,
        createElement() { return get('created-' + (++serial)); }, addEventListener() {},
        querySelectorAll(selector) {
            if (selector === '.batch-desc-panel') return panels;
            if (selector === '.update-action-btn:not(.build-action-btn)') return buttons;
            if (selector === '.build-action-btn') return buildButtons;
            return [];
        },
        querySelector(selector) {
            const action = /data-action="([^"]+)"/.exec(selector);
            return action ? get('button-' + action[1]) : null;
        },
    };
    const context = vm.createContext({
        AbortController, URLSearchParams, console, document,
        PanelColumns: require('../../static/js/panel_layout.js'),
        window: {innerWidth: 1600, innerHeight: 900, addEventListener() {}},
        localStorage: {getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, String(value))},
        setInterval() { return 1; }, clearInterval() {}, setTimeout, clearTimeout,
        requestAnimationFrame: callback => callback(),
        fetch: async (url, options) => ({ok: true, json: async () => statusFor(url, options)}),
        GalleryI18n: {ready: Promise.resolve(), t: key => key,
            format: (key, values) => key + ':' + JSON.stringify(values || {})},
    });
    vm.runInContext(appSource + '\nglobalThis.parts = {UpdateManager, BuildRebuildControls, FloatingPanelStack, TaskPanelFactory, App};', context);
    const {UpdateManager: updates, BuildRebuildControls: builds, FloatingPanelStack: stack, TaskPanelFactory: factory, App} = context.parts;
    factory.create = action => {
        const panel = get('update-status-panel--' + action);
        panel.dataset.panelAction = action;
        panels.push(panel);
        return panel;
    };
    // Keep control tests independent of fabricated layout measurements.
    const layout = stack.layout;
    stack.layout = () => {};
    stack._bounds = () => ({width: context.window.innerWidth, height: context.window.innerHeight, top: 0, footer: 0});
    App._showToast = () => {};
    App._reloadCurrentView = () => {};
    updates.init();
    builds.init();
    return {context, elements, storage, panels, get, updates, builds, stack, layout};
}
const flush = () => new Promise(resolve => setImmediate(resolve));
const identity = (key, task_id = 'cli-' + key, execution_generation = 1) => ({key, task_id, execution_generation});
async function click(element) { for (const handler of element.handlers.click || []) await handler(); await flush(); }
function assertOpen(panel, button, open) {
    assert.equal(panel.style.display, open ? 'flex' : 'none');
    assert.equal(button.classList.contains('panel-active'), open);
    assert.equal(button.attributes['aria-pressed'], String(open));
}
function pointer(header, type, x, y, overrides = {}) {
    const event = {clientX: x, clientY: y, pointerId: 1, button: 0, isPrimary: true,
        target: {closest: () => null}, preventDefault() {}, ...overrides};
    for (const handler of header.handlers[type] || []) handler(event);
}

test('closing and reopening a task retains progress and never mutates another panel', async () => {
    const {updates, get} = makeContext();
    const thumbnail = updates.forAction('thumbnail'), scan = updates.forAction('scan');
    await click(get('button-thumbnail'));
    thumbnail._state = {thumbnail: {status: 'done', result: {done: 65, total: 100}}};
    thumbnail._render();
    await click(get('button-scan'));
    scan._el('update-elapsed').textContent = 'scan only';
    await click(get('button-thumbnail'));
    await click(get('button-thumbnail'));
    assert.equal(thumbnail._el('update-progress-pct').textContent, '65%');
    assert.equal(scan._el('update-elapsed').textContent, 'scan only');
    assertOpen(scan._panel, get('button-scan'), true);
    assertOpen(thumbnail._panel, get('button-thumbnail'), true);
});

test('CLI boolean done does not overwrite nested completed counts', async () => {
    const {updates} = makeContext(() => ({...identity('thumbnail'), status: 'done', done: true, running: false, return_code: 0,
        progress: {done: 42, total: 100, success: 42}}));
    const instance = updates.forAction('thumbnail');
    instance.toggle();
    await flush();
    assert.equal(instance._el('update-progress-pct').textContent, '42%');
    assert.equal(instance._state.thumbnail.result.done, 42);
});

for (const action of ['all','scan','thumbnail','description','colors','itoi','video_itoi','integrity','build','rebuild']) {
    test(action + ' has an independent toggle and both close controls clear its highlight', async () => {
        const {updates, builds, get} = makeContext();
        const owner = (['build','rebuild'].includes(action) ? builds : updates).forAction(action);
        const button = get('button-' + action);
        await click(button);
        assertOpen(owner._panel, button, true);
        await click(button);
        assertOpen(owner._panel, button, false);
        for (const id of ['update-status-close', 'update-btn-cancel']) {
            await click(button);
            assertOpen(owner._panel, button, true);
            await click(owner._el(id));
            assertOpen(owner._panel, button, false);
        }
    });
}

test('ten task entries rotate between two sides and never leave more than two highlights', async () => {
    const {updates, builds, stack, get} = makeContext();
    const actions = ['all','scan','thumbnail','description','colors','itoi','video_itoi','integrity','build','rebuild'];
    for (const [index, action] of actions.entries()) {
        await click(get('button-' + action));
        const visible = stack._visiblePanels();
        assert.equal(visible.length, Math.min(index + 1, 2));
        assert.equal(visible.at(-1).dataset.panelSide, index % 2 ? 'right' : 'left');
        for (const previous of actions.slice(0, index + 1)) {
            const owner = (['build','rebuild'].includes(previous) ? builds : updates).forAction(previous);
            assertOpen(owner._panel, get('button-' + previous), actions.indexOf(previous) >= index - 1);
        }
    }
    assert.equal(updates._instances.size + builds._instances.size, 10);
});

for (const state of ['running','done','error']) {
    test(state + ' panel hides/reopens without cancelling or clearing its progress', async () => {
        const {updates, get} = makeContext();
        const owner = updates.forAction('thumbnail'), button = get('button-thumbnail');
        await click(button);
        owner._state = {thumbnail: {status: state, result: {done: 65, total: 100}}};
        owner._running = state === 'running';
        owner._activeAction = state === 'running' ? 'thumbnail' : null;
        owner._render();
        owner._cancelRunning = () => assert.fail('closing must not cancel');
        await click(button);
        assertOpen(owner._panel, button, false);
        await click(button);
        assertOpen(owner._panel, button, true);
        assert.equal(owner._el('update-progress-pct').textContent, '65%');
        assert.equal(owner._running, state === 'running');
    });
}

test('independent update panels preserve the existing single-task execution gate', async () => {
    const {updates, get} = makeContext();
    const scan = updates.forAction('scan'), thumbnail = updates.forAction('thumbnail');
    await click(get('button-scan'));
    scan._running = true;
    scan._activeAction = 'scan';
    scan._state = {scan: {status: 'running'}};
    scan._render();
    await click(get('button-thumbnail'));
    assertOpen(thumbnail._panel, get('button-thumbnail'), true);
    assert.equal(thumbnail._btnStart.disabled, true);
    await thumbnail.runSingle('thumbnail');
    assert.equal(thumbnail._running, false);
    scan._running = false;
    updates._syncTaskButtons();
    assert.equal(thumbnail._btnStart.disabled, false);
});

test('a completed restored task releases other panel start buttons', async () => {
    const {updates} = makeContext(() => ({...identity('scan'), status: 'done', running: false, done: true, return_code: 0, progress: {done: 10, total: 10}}));
    const scan = updates.forAction('scan'), thumbnail = updates.forAction('thumbnail');
    scan._running = true;
    scan._restoredRunning = true;
    scan._activeAction = 'scan';
    await scan._restorePendingStatus('scan', scan._restoreSeq);
    assert.equal(scan._running, false);
    assert.equal(thumbnail._btnStart.disabled, false);
});

test('build and rebuild preserve separate plans and form values', async () => {
    const {builds, get} = makeContext();
    const build = builds.forAction('build'), rebuild = builds.forAction('rebuild');
    await click(get('button-build'));
    build._output.textContent = 'build plan';
    build._el('build-stage').value = 'tags';
    await click(get('button-rebuild'));
    rebuild._output.textContent = 'rebuild plan';
    rebuild._el('build-stage').value = 'all';
    build._running = true;
    await click(get('button-build'));
    await click(get('button-build'));
    assert.equal(build._output.textContent, 'build plan');
    assert.equal(build._el('build-stage').value, 'tags');
    assert.equal(rebuild._output.textContent, 'rebuild plan');
    assert.equal(rebuild._el('build-stage').value, 'all');
    assert.equal(build._running, true);
});

test('header drag survives render and reopening and is bound only once', async () => {
    const {updates, get} = makeContext();
    const owner = updates.forAction('scan');
    await click(get('button-scan'));
    const header = owner._panel.querySelector('.batch-desc-header');
    pointer(header, 'pointerdown', 40, 70);
    pointer(header, 'pointermove', 200, 180);
    pointer(header, 'pointerup', 200, 180);
    assert.equal(owner._panel.style.left, '180px');
    assert.equal(owner._panel.style.top, '170px');
    owner._state = {scan: {status: 'done', result: {done: 6, total: 10}}};
    owner._render();
    await click(get('button-scan'));
    await click(get('button-scan'));
    assert.equal(owner._panel.style.left, '180px');
    assert.equal(owner._el('update-progress-pct').textContent, '60%');
    assert.equal(header.handlers.pointerdown.length, 1);
});

test('drag bounds, pointer cancellation and interactive title controls are respected', async () => {
    const {updates, get} = makeContext();
    const owner = updates.forAction('scan');
    await click(get('button-scan'));
    const panel = owner._panel, header = panel.querySelector('.batch-desc-header');
    for (const overrides of [{button: 2}, {isPrimary: false}, {target: {closest: () => ({})}}]) {
        pointer(header, 'pointerdown', 40, 70, overrides);
        pointer(header, 'pointermove', 200, 180);
        assert.equal(panel.dataset.dragLeft, undefined);
    }
    pointer(header, 'pointerdown', 40, 70);
    pointer(header, 'pointermove', 3000, 2000);
    assert.equal(panel.style.left, '1240px');
    assert.equal(panel.style.top, '660px');
    pointer(header, 'pointercancel', 3000, 2000);
    pointer(header, 'pointermove', 100, 100);
    assert.equal(panel.style.left, '1240px');
    assert.equal(panel.classList.contains('panel-dragging'), false);
});

test('a vacant side is filled without moving the other panel and closing both resets to the left', async () => {
    const {updates, stack, get} = makeContext();
    await click(get('button-scan'));
    await click(get('button-thumbnail'));
    const thumbnail = updates.forAction('thumbnail');
    thumbnail._panel.dataset.dragLeft = '700';
    await click(get('button-scan'));
    await click(get('button-colors'));
    assert.equal(updates.forAction('colors')._panel.dataset.panelSide, 'left');
    assert.equal(thumbnail._panel.dataset.dragLeft, '700');
    assert.equal(thumbnail._panel.dataset.panelSide, 'right');
    await click(get('button-thumbnail'));
    await click(get('button-description'));
    assert.equal(updates.forAction('description')._panel.dataset.panelSide, 'right');
    await click(get('button-colors'));
    await click(get('button-description'));
    assert.equal(stack._visiblePanels().length, 0);
    await click(get('button-itoi'));
    assert.equal(updates.forAction('itoi')._panel.dataset.panelSide, 'left');
});

for (const state of ['running', 'done', 'error']) {
    test('replacing a ' + state + ' panel retains progress and never cancels its task', async () => {
        const {updates, get} = makeContext();
        await click(get('button-scan'));
        const scan = updates.forAction('scan');
        scan._state = {scan: {status: state, result: {done: 65, total: 100}}};
        scan._running = state === 'running';
        scan._activeAction = scan._running ? 'scan' : null;
        scan._cancelRunning = () => assert.fail('replacement must not cancel');
        scan._render();
        await click(get('button-thumbnail'));
        await click(get('button-itoi'));
        assertOpen(scan._panel, get('button-scan'), false);
        assert.equal(scan._el('update-progress-pct').textContent, '65%');
        await click(get('button-scan'));
        assertOpen(scan._panel, get('button-scan'), true);
        assert.equal(scan._panel.dataset.panelSide, 'right');
        assert.equal(scan._el('update-progress-pct').textContent, '65%');
        assert.equal(scan._running, state === 'running');
    });
}

test('shared transparency applies to existing and newly created independent panels and reloads', async () => {
    const {updates, get, storage, panels} = makeContext();
    await click(get('button-scan'));
    const slider = updates.forAction('scan')._panel.querySelector('.panel-transparency');
    slider.value = '60';
    slider.handlers.input[0]();
    await click(get('button-thumbnail'));
    for (const panel of panels) assert.equal(panel.querySelector('.panel-transparency').value, '60');
    const fresh = makeContext(undefined, Object.fromEntries(storage));
    await click(fresh.get('button-colors'));
    assert.equal(fresh.updates.forAction('colors')._panel.querySelector('.panel-transparency').value, '60');
    assert.equal(fresh.get('document-root').style['--panel-opacity'], '0.4');
});

test('transparency restores zero and validates stored values without touching progress', async () => {
    for (const [saved, value] of [['0',0],['100',100],['-1',0],['101',100],['bad',25]]) {
        const {updates, get} = makeContext(undefined, {'aismart-panel-transparency': saved});
        await click(get('button-scan'));
        const owner = updates.forAction('scan'), slider = owner._panel.querySelector('.panel-transparency');
        assert.equal(slider.value, String(value));
        owner._state = {scan: {status: 'running', result: {done: 65, total: 100}}};
        owner._running = true;
        owner._render();
        slider.value = '45';
        slider.handlers.input[0]();
        assert.equal(owner._el('update-progress-pct').textContent, '65%');
        assert.equal(owner._running, true);
    }
});

test('all fourteen entries share the same two-panel rotation and retain their close controls', async () => {
    const {context, stack, get} = makeContext();
    for (const [file, name] of [['batch_desc','BatchDesc'],['batch_tag','BatchTag'],['faces','Faces'],['llm_settings','LLMSettings']]) {
        vm.runInContext(fs.readFileSync(path.resolve(__dirname, '../../static/js/' + file + '.js'), 'utf8') + '\nglobalThis.__' + name + ' = ' + name + ';', context);
    }
    context.__BatchDesc.pollStatus = async () => {};
    context.__BatchDesc._loadActiveProvider = async () => {};
    context.__BatchTag.pollStatus = async () => {};
    context.__Faces._restoreScanStatus = async () => {};
    context.__LLMSettings.reload = async () => {};
    context.__BatchDesc.init(); context.__BatchTag.init();
    context.__Faces._bindScanPanel(); context.__LLMSettings.init();
    const entries = [['batch-desc-panel','btn-batch-desc','batch-desc-close'],['batch-tag-panel','btn-batch-tag','batch-tag-close'],
        ['face-scan-panel','btn-face-scan','face-scan-close'],['llm-settings-panel','btn-llm-settings','llm-settings-close']];
    for (const action of ['all','scan','thumbnail','description','colors','itoi','video_itoi','integrity','build','rebuild']) {
        await click(get('button-' + action));
    }
    for (const [index, [panelId, buttonId]] of entries.entries()) {
        await click(get(buttonId));
        assertOpen(get(panelId), get(buttonId), true);
        assert.equal(stack._visiblePanels().length, 2);
        assert.equal(get(panelId).dataset.panelSide, index % 2 ? 'right' : 'left');
    }
    for (const [index, [panelId, buttonId]] of entries.entries()) {
        assertOpen(get(panelId), get(buttonId), index >= 2);
    }
    await click(get('face-scan-close'));
    await click(get('llm-settings-close'));
    for (const [panelId, buttonId, closeId] of entries) {
        await click(get(buttonId)); assertOpen(get(panelId), get(buttonId), true);
        await click(get(buttonId)); assertOpen(get(panelId), get(buttonId), false);
        await click(get(buttonId)); await click(get(closeId)); assertOpen(get(panelId), get(buttonId), false);
    }
});

test('horizontal panel wheel input is consumed at the boundary and never reaches the page', async () => {
    const {stack, get} = makeContext();
    await click(get('button-scan'));
    const bar = stack._scrollbar;
    assert.equal(bar.parentElement, stack._layer);
    bar.style.display = 'block';
    let scroll = 0;
    Object.defineProperty(bar, 'scrollLeft', {
        get: () => scroll,
        set: value => { scroll = Math.max(0, Math.min(200, value)); },
    });
    let prevented = 0, stopped = 0;
    const wheel = overrides => ({deltaX: 100, deltaY: 0, deltaMode: 0,
        preventDefault() { prevented++; }, stopPropagation() { stopped++; }, ...overrides});
    stack._layer.handlers.wheel[0](wheel());
    assert.equal(scroll, 100);
    assert.equal(stack._canvas.style.transform, 'translateX(-100px)');
    stack._scrollbar.handlers.wheel[0](wheel({deltaX: 0, deltaY: 10, shiftKey: true, deltaMode: 1}));
    assert.equal(scroll, 200);
    stack._layer.handlers.wheel[0](wheel());
    assert.equal(scroll, 200);
    assert.equal(prevented, 3);
    assert.equal(stopped, 3);
    assert.equal(get('body').scrollLeft, 0);
    assert.equal(get('document-root').scrollLeft, 0);
    assert.equal(get('gallery-container').scrollLeft, 0);
});

test('vertical wheel and browser zoom keep their normal handling', async () => {
    const {stack, get} = makeContext();
    await click(get('button-scan'));
    stack._scrollbar.style.display = 'block';
    for (const event of [{deltaX: 0, deltaY: 50}, {deltaX: 50, deltaY: 0, ctrlKey: true}]) {
        stack._onHorizontalWheel({...event, preventDefault() { assert.fail('must not cancel'); }, stopPropagation() { assert.fail('must not stop'); }});
    }
    assert.equal(stack._scrollbar.scrollLeft, 0);
});

test('focusing an offscreen panel reveals it using only its own horizontal scrollbar', async () => {
    const {stack, updates, get} = makeContext();
    await click(get('button-scan'));
    const panel = updates.forAction('scan')._panel;
    panel.style.left = '2200px';
    stack._layer.handlers.focusin[0]({target: {closest: () => panel}});
    assert.equal(stack._scrollbar.scrollLeft, 980);
    assert.equal(stack._canvas.style.transform, 'translateX(-980px)');
    assert.equal(stack._layer.scrollLeft, 0);
    assert.equal(get('body').scrollLeft, 0);
    assert.equal(get('gallery-container').scrollLeft, 0);
});

test('an oversized panel opens at its left edge while a partially clipped fitting panel is fully revealed', async () => {
    const {stack, updates, get} = makeContext();
    await click(get('button-scan'));
    const panel = updates.forAction('scan')._panel;
    stack._bounds = () => ({width: 320, height: 600, top: 0, footer: 0});
    stack._scrollbar.style.display = 'block';
    let scroll = 0;
    Object.defineProperty(stack._scrollbar, 'scrollLeft', {
        get: () => scroll,
        set: value => { scroll = Math.max(0, value); },
    });
    panel.style.left = '20px';
    stack._revealPanel(panel);
    assert.equal(scroll, 0);
    stack._bounds = () => ({width: 1600, height: 600, top: 0, footer: 0});
    panel.style.left = '1300px';
    stack._revealPanel(panel);
    assert.equal(scroll, 80);
});

test('real layout keeps left and right slots ordered when a wider right panel survives replacement', () => {
    const {stack, get, layout} = makeContext();
    stack.layout = layout;
    const left = get('batch-desc-panel'), right = get('llm-settings-panel'), next = get('batch-tag-panel');
    for (const [panel, width] of [[left,720],[right,860],[next,720]]) {
        panel.getBoundingClientRect = () => ({width, height: 300});
    }
    stack.show(left);
    stack.show(right);
    assert.equal(left.style.left, '20px');
    assert.equal(right.style.left, '752px');
    assert.equal(stack._scrollbar.scrollLeft, 32);
    stack.show(next);
    assert.equal(left.style.display, 'none');
    assert.equal(next.style.left, '20px');
    assert.equal(right.style.left, '752px');
    assert.equal(stack._canvasWidth, 1632);
    assert.equal(stack._scrollbar.scrollLeft, 0);
});

test('an open task still closes with one toolbar click even when horizontally offscreen', async () => {
    const {stack, updates, get} = makeContext();
    const owner = updates.forAction('itoi');
    await click(get('button-itoi'));
    const panel = owner._panel;
    stack._bounds = () => ({width: 320, height: 600, top: 0, bottom: 0});
    stack._scrollbar.style.display = 'block';
    let scroll = 0;
    Object.defineProperty(stack._scrollbar, 'scrollLeft', {
        get: () => scroll,
        set: value => { scroll = Math.max(0, value); },
    });
    panel.style.left = '700px';
    panel.getBoundingClientRect = () => ({
        left: 700 - scroll, right: 1060 - scroll, top: 0, bottom: 240,
        width: 360, height: 240,
    });
    await click(get('button-itoi'));
    assertOpen(panel, get('button-itoi'), false);
    assert.equal(scroll, 0);
});

test('toolbar menus remain outside the scroll clip and close when the toolbar moves', async () => {
    const {context, get} = makeContext();
    const button = get('menu-button'), menu = get('menu');
    button.getBoundingClientRect = () => ({left: 1580, bottom: 44});
    context.bindToolbarMenu(button, menu);
    assert.equal(menu.parentElement, get('body'));
    assert.equal(menu.classList.contains('toolbar-popover'), true);
    menu.classList.add('show');
    await click(button);
    assert.equal(menu.style.left, '1232px');
    assert.equal(menu.style.top, '48px');
    get('toolbar').handlers.scroll[0]();
    assert.equal(menu.classList.contains('show'), false);
});

// Task IDs own status: a global convergence snapshot cannot prove this task succeeded.
function prepareTaskRun(updates, context, action) {
    const owner = updates.forAction(action);
    owner.queryImpact = async () => {};
    owner._saveThumbSettings = async () => {};
    context.setTimeout = (callback, delay) => delay === 3000 ? 1 : setImmediate(callback);
    context.clearTimeout = clearImmediate;
    return owner;
}

for (const [action, dimension] of [['thumbnail', 'thumbnail'], ['colors', 'color'], ['itoi', 'search']]) {
    test(action + ' single resume submits the canonical dimension and polls its exact CLI task', async () => {
        const calls = [];
        const taskId = 'cli-current-' + action;
        const {updates, context} = makeContext((url, options = {}) => {
            calls.push({url, options});
            if (options.method === 'POST') return {...identity(action, taskId), status: 'started', running: true};
            return {...identity(action, taskId), status: 'done', running: false, done: true, return_code: 0,
                progress: {done: 7, total: 7, success: 7}};
        });
        const owner = prepareTaskRun(updates, context, action);
        await owner.runSingle(action);
        const submitted = calls.find(call => call.options.method === 'POST');
        assert.equal(submitted.url, '/api/cli/tasks/' + action + '/start');
        assert.deepEqual(JSON.parse(submitted.options.body), {scopes: {[dimension]: 'stale_missing'}});
        assert.equal(calls[1].url, '/api/cli/tasks/' + action + '/status?task_id=' + taskId + '&execution_generation=1');
        assert.equal(calls.some(call => call.url.includes('/api/converge/status')), false);
        assert.equal(owner._state[action].status, 'done');
        assert.equal(owner._state[action].result.done, 7);
        if (action !== 'thumbnail') {
            assert.match(owner._fmtResult(action, owner._state[action]), /7/);
        }
    });
}

test('all-update resume uses the same mapping and never submits video_itoi as a dimension', async () => {
    const submitted = [];
    const {updates, context} = makeContext((url, options = {}) => {
        const action = url.split('/')[4];
        if (options.method === 'POST') {
            submitted.push({action, payload: JSON.parse(options.body)});
            return {...identity(action, 'cli-all-' + action), status: 'started', running: true};
        }
        return {...identity(action, 'cli-all-' + action), status: 'done', running: false, done: true, return_code: 0};
    });
    const owner = prepareTaskRun(updates, context, 'all');
    await owner._runAll();
    assert.deepEqual(submitted, [
        {action: 'scan', payload: {}},
        {action: 'thumbnail', payload: {scopes: {thumbnail: 'stale_missing'}}},
        {action: 'tags', payload: {}},
        {action: 'colors', payload: {scopes: {color: 'stale_missing'}}},
        {action: 'itoi', payload: {scopes: {search: 'stale_missing'}}},
        {action: 'video_itoi', payload: {}},
        {action: 'integrity', payload: {}},
    ]);
    assert.equal(Object.values(owner._state).every(state => state.status === 'done'), true);
});

test('force mode remains explicit and only applies to rebuild-capable tasks', () => {
    const {updates} = makeContext();
    for (const action of ['thumbnail', 'colors', 'itoi', 'video_itoi']) {
        assert.deepEqual(JSON.parse(JSON.stringify(updates._taskPayload(action, {forceFull: true}))), {force: true});
    }
    for (const action of ['scan', 'description', 'integrity']) {
        assert.deepEqual(JSON.parse(JSON.stringify(updates._taskPayload(action, {forceFull: true}))), {});
    }
});

test('startup failure stays visible immediately and after reopening, with escaped backend text', async () => {
    const error = "ValueError: unknown dimension '<colors>&'";
    const {updates, context} = makeContext((url, options = {}) => options.method === 'POST'
        ? {...identity('colors', 'cli-failed'), status: 'started', running: true}
        : {...identity('colors', 'cli-failed'), status: 'error', running: false, done: true, return_code: 1, error});
    const owner = prepareTaskRun(updates, context, 'colors');
    await owner.runSingle('colors');
    assert.equal(owner._state.colors.status, 'error');
    assert.equal(owner._state.colors.result.message, error);
    assert.match(owner._taskListEl.innerHTML, /unknown dimension/);
    assert.match(owner._taskListEl.innerHTML, /&lt;colors&gt;&amp;/);
    assert.equal(owner._taskListEl.innerHTML.includes('<colors>'), false);
    await owner._restorePendingStatus('colors', owner._restoreSeq);
    assert.equal(owner._state.colors.status, 'error');
    assert.equal(owner._state.colors.result.message, error);
});

for (const status of ['not_found', 'cancelled']) {
    test(status + ' exact task status never becomes a false success', async () => {
        const {updates, context} = makeContext(() => ({...identity('itoi', 'cli-missing'), status, running: false}));
        const owner = prepareTaskRun(updates, context, 'itoi');
        owner._running = true;
        const result = await owner._pollTaskStatus('itoi', identity('itoi', 'cli-missing'));
        assert.equal(result.status, 'error');
        assert.notEqual(result.cancel_confirmed, true);
    });
}

test('the CLI running flag wins over a completed nested progress snapshot', async () => {
    let polls = 0;
    const requests = [];
    const {updates, context} = makeContext(url => {
        requests.push(url);
        return {...identity('thumbnail', 'cli-own'), status: ++polls === 1 ? 'running' : 'done', running: polls === 1,
            done: polls !== 1, return_code: polls === 1 ? null : 0,
            progress: {running: false, done: 9, total: 9, success: 9}};
    });
    const owner = prepareTaskRun(updates, context, 'thumbnail');
    owner._running = true;
    const result = await owner._pollTaskStatus('thumbnail', identity('thumbnail', 'cli-own'));
    assert.equal(polls, 2);
    assert.deepEqual(requests, Array(2).fill('/api/cli/tasks/thumbnail/status?task_id=cli-own&execution_generation=1'));
    assert.equal(result.done, 9);
    assert.equal(result.running, false);
    assert.equal(result.status, 'done');
});


test('an HTTP status-query error is displayed as failure rather than success', async () => {
    const {updates, context} = makeContext();
    context.fetch = async (url, options = {}) => options.method === 'POST'
        ? {ok: true, json: async () => ({...identity('colors','cli-http-error'), status: 'started', running: true})}
        : {ok: false, status: 500, json: async () => ({detail: 'status query unavailable'})};
    const owner = prepareTaskRun(updates, context, 'colors');
    await owner.runSingle('colors');
    assert.equal(owner._state.colors.status, 'error');
    assert.equal(owner._state.colors.result.message, 'status query unavailable');
});

const deferred = () => { let resolve; const promise = new Promise(r => {resolve=r;}); return {promise,resolve}; };

for (const [action, confirmed] of [['video_itoi', true], ['thumbnail', false]]) {
    test(action + ' waits for the submission and an actual stop, including completion races', async () => {
        const submission=deferred(), terminal=deferred(), seen=[];
        const id=identity(action,'cli-cancel-me',7);
        const {updates,context}=makeContext((url,options={}) => {
            seen.push([url,options]);
            if (url.endsWith('/start')) return submission.promise;
            if (url.includes('/cancel?')) return {...id, status:'cancelling', running:true, cancel_requested:true,
                cancel_confirmed:false, cancel_receipt:{stopped:false,timed_out:true}};
            return terminal.promise;
        });
        const owner=prepareTaskRun(updates,context,action);
        const run=owner.runSingle(action);
        await flush(); // fetch has returned a response, but its task receipt is still gated.
        const stop=owner._cancelRunning();
        assert.equal(seen.length,1);
        assert.equal(seen[0][1].signal,undefined);
        submission.resolve({...id,status:'started',running:true});
        await stop;
        assert.equal(owner._running,true);
        assert.match(owner._taskListEl.innerHTML,/update.cancel_wait_timeout/);
        assert.doesNotMatch(owner._taskListEl.innerHTML,/common.cancelled/);
        assert.equal(seen[1][0], '/api/cli/tasks/'+action+'/cancel?task_id=cli-cancel-me&execution_generation=7');
        terminal.resolve({...id,status:confirmed?'cancelled':'done',running:false,done:true,return_code:confirmed?130:0,
            cancel_requested:true,cancel_confirmed:confirmed,cancel_receipt:{stopped:true,timed_out:false}});
        await run;
        assert.equal(owner._running,false);
        assert.equal(owner._state[action].status,confirmed?'error':'done');
        assert.equal(owner._state[action].result.cancel_confirmed,confirmed);
        assert.equal(seen[2][0], '/api/cli/tasks/'+action+'/status?task_id=cli-cancel-me&execution_generation=7');
    });
}

test('restored video cancellation uses its command receipt and never follows a replacement generation', async () => {
    const id=identity('video_itoi','cli-restored',3), seen=[];
    const {updates,context}=makeContext((url,options={}) => {
        seen.push(url);
        if (url.includes('/cancel?')) return {...id,status:'cancelling',running:true,cancel_requested:true};
        if (url.includes('?')) return {...id,execution_generation:4,status:'done',running:false,done:true,return_code:0};
        return {...id,status:'running',running:true};
    });
    const owner=prepareTaskRun(updates,context,'video_itoi');
    const waitPoll=deferred();
    context.setTimeout=(cb)=>{void waitPoll.promise.then(cb);return 1;};
    await owner._restorePendingStatus('video_itoi',owner._restoreSeq);
    assert.equal(owner._restoredRunning,true);
    await owner._cancelRunning();
    assert.equal(seen[1], '/api/cli/tasks/video_itoi/cancel?task_id=cli-restored&execution_generation=3');
    waitPoll.resolve(); await flush();
    assert.match(owner._taskListEl.innerHTML,/update.task_identity_lost/);
    assert.doesNotMatch(owner._taskListEl.innerHTML,/common.cancelled/);
});

test('missing identity never sends a cancel; failed scan never submits later actions', async () => {
    const called=[];
    const {updates,context}=makeContext((url,options={})=>{
        called.push(url);
        if(url.endsWith('/start')) return {...identity('scan'),status:'started',running:true};
        return {...identity('scan'),status:'error',running:false,done:true,return_code:1,progress:{message:'incomplete scan'}};
    });
    const owner=prepareTaskRun(updates,context,'all');
    await owner._runAll();
    assert.equal(called.filter(x=>x.endsWith('/start')).length,1);
    assert.equal(owner._state.thumbnail.status,'pending');
    owner._running=true;owner._launchPhase='restored';owner._taskReceipts={};
    owner._state.scan.status='running';
    assert.equal(await owner._cancelRunning(),false);
    assert.equal(called.some(x=>x.includes('/cancel')),false);
});

test('external exact search cancellation never launches video or integrity', async () => {
    const submitted = [];
    const {updates,context} = makeContext((url, options={}) => {
        const key = url.split('/')[4];
        if (options.method === 'POST') {
            submitted.push(key);
            return {...identity(key),status:'started',running:true};
        }
        return key === 'itoi'
            ? {...identity(key),status:'cancelled',running:false,done:true,return_code:130,
                cancel_confirmed:true,cancel_receipt:{stopped:true}}
            : {...identity(key),status:'done',running:false,done:true,return_code:0};
    });
    const owner = prepareTaskRun(updates,context,'all');
    await owner._runAll();
    assert.deepEqual(submitted,['scan','thumbnail','tags','colors','itoi']);
    assert.equal(owner._state.itoi.result.cancel_confirmed,true);
    assert.equal(owner._running,false);
});
// ── 「全部更新」步骤勾选：默认七步，可加打标/人脸/LLM 描述，且只跑勾选项 ──
function allRun(updates, context) {
    const submitted = [];
    context.fetch = async (url, options = {}) => {
        const key = url.split('/')[4];
        if (options.method === 'POST') {
            submitted.push({key, payload: JSON.parse(options.body)});
            return {ok: true, json: async () => ({...identity(key, 'cli-pick-' + key), status: 'started', running: true})};
        }
        return {ok: true, json: async () => ({...identity(key, 'cli-pick-' + key), status: 'done', running: false, done: true, return_code: 0})};
    };
    const owner = prepareTaskRun(updates, context, 'all');
    return {owner, submitted};
}

test('step selection defaults to the seven production steps and is ordered by dependency', () => {
    const {updates} = makeContext();
    const owner = updates.forAction('all');
    assert.deepEqual(Array.from(owner._selectedActions()), ['scan', 'thumbnail', 'tags', 'colors', 'itoi', 'video_itoi', 'integrity']);
    assert.equal(owner.SEQ.includes('face'), true);
    assert.equal(owner.SEQ.includes('caption'), true);
    assert.equal(owner.SEQ.includes('description'), true);
});

test('a saved selection runs only the ticked steps, including tagging, faces and LLM', async () => {
    const {updates, context} = makeContext(undefined, {
        'aismart-update-steps': JSON.stringify(['scan', 'tags', 'face', 'caption']),
    });
    const {owner, submitted} = allRun(updates, context);
    await owner._runAll();
    assert.deepEqual(submitted.map(item => item.key), ['scan', 'tags', 'face', 'caption']);
    assert.deepEqual(submitted[2].payload, {scopes: {face: 'stale_missing'}});
    assert.deepEqual(submitted[3].payload, {});
    assert.deepEqual(Array.from(Object.keys(owner._state)).sort(), ['caption', 'face', 'scan', 'tags']);
    assert.equal(Object.values(owner._state).every(state => state.status === 'done'), true);
});

test('an empty selection submits nothing and keeps the panel idle', async () => {
    const {updates, context} = makeContext(undefined, {'aismart-update-steps': JSON.stringify([])});
    const {owner, submitted} = allRun(updates, context);
    await owner._runAll();
    assert.deepEqual(submitted, []);
    assert.equal(owner._running, false);
    assert.equal(owner._selectedActions().length, 0);
});

test('ticking a step persists it and never runs while another task is active', () => {
    const {updates, storage} = makeContext();
    const owner = updates.forAction('all');
    owner._toggleStep('caption');
    assert.deepEqual(JSON.parse(storage.get('aismart-update-steps')),
        ['scan', 'thumbnail', 'tags', 'colors', 'itoi', 'video_itoi', 'integrity', 'caption']);
    owner._toggleStep('caption');
    assert.equal(JSON.parse(storage.get('aismart-update-steps')).includes('caption'), false);
    owner._running = true;
    owner._toggleStep('face');
    assert.deepEqual(JSON.parse(storage.get('aismart-update-steps')).includes('face'), false);
});

test('the selection is only shown for the all-update panel', () => {
    const {updates} = makeContext();
    const all = updates.forAction('all'), single = updates.forAction('scan');
    all._renderSelection();
    single._renderSelection();
    const allBox = all._stepSelectEl, singleBox = single._stepSelectEl;
    assert.notEqual(allBox.style.display, 'none');
    assert.equal(singleBox.style.display, 'none');
    assert.match(allBox.innerHTML, /data-step="tags"/);
    assert.match(allBox.innerHTML, /data-step="face"/);
    assert.match(allBox.innerHTML, /data-step="caption"/);
    assert.match(allBox.innerHTML, /update.select_hint/);
});
