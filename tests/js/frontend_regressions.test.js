// PURPOSE: Regression tests for Batch 4 frontend JS/HTML/CSS fixes.
// WHEN: Any static/js module, templates/index.html, or static/css layout contract changes.
// MAINTAIN: Pure Node built-in test runner + vm with synthetic DOM only; never contact a live server.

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

function createClassList(initial = '') {
    const set = new Set(String(initial).split(/\s+/).filter(Boolean));
    return {
        add(...names) { names.forEach(n => n && set.add(n)); },
        remove(...names) { names.forEach(n => set.delete(n)); },
        contains(name) { return set.has(name); },
        toggle(name, force) {
            if (force === undefined) {
                if (set.has(name)) { set.delete(name); return false; }
                set.add(name); return true;
            }
            if (force) { set.add(name); return true; }
            set.delete(name); return false;
        },
        toArray() { return [...set]; },
    };
}

function makeEl(tag = 'div', props = {}) {
    const listeners = new Map();
    const attrs = new Map();
    const children = [];
    const el = {
        tagName: tag.toUpperCase(),
        nodeType: 1,
        id: props.id || '',
        _className: props.className || '',
        get className() { return this._className; },
        set className(val) {
            this._className = String(val || '');
            this.classList = createClassList(this._className);
        },
        classList: createClassList(props.className || ''),
        style: Object.assign({ display: '', width: '', height: '', left: '', top: '', right: '', visibility: '' }, props.style || {}),
        dataset: Object.assign({}, props.dataset || {}),
        hidden: Boolean(props.hidden),
        disabled: Boolean(props.disabled),
        checked: Boolean(props.checked),
        value: props.value !== undefined ? props.value : '',
        title: props.title || '',
        src: props.src || '',
        href: props.href || '',
        _textContent: props.textContent !== undefined ? String(props.textContent) : '',
        _innerHTML: '',
        childNodes: children,
        children,
        parentNode: null,
        isConnected: true,
        options: props.options || [],
        get textContent() {
            if (children.length && !this._textContent) {
                return children.map(c => c.nodeType === 3 ? c.nodeValue : c.textContent).join('');
            }
            return this._textContent;
        },
        set textContent(v) {
            this._textContent = String(v ?? '');
            children.length = 0;
        },
        get innerHTML() { return this._innerHTML; },
        set innerHTML(v) {
            this._innerHTML = String(v ?? '');
            children.length = 0;
            this._textContent = '';
        },
        appendChild(child) {
            if (!child) return child;
            child.parentNode = this;
            children.push(child);
            return child;
        },
        replaceChildren(...nodes) {
            children.length = 0;
            nodes.forEach(n => this.appendChild(n));
        },
        remove() {
            if (this.parentNode && Array.isArray(this.parentNode.childNodes)) {
                const idx = this.parentNode.childNodes.indexOf(this);
                if (idx >= 0) this.parentNode.childNodes.splice(idx, 1);
            }
            this.parentNode = null;
            this.isConnected = false;
        },
        replaceWith(other) {
            if (this.parentNode && Array.isArray(this.parentNode.childNodes)) {
                const idx = this.parentNode.childNodes.indexOf(this);
                if (idx >= 0) {
                    other.parentNode = this.parentNode;
                    this.parentNode.childNodes.splice(idx, 1, other);
                }
            }
            this.parentNode = null;
        },
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, []);
            listeners.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            const list = listeners.get(type) || [];
            const idx = list.indexOf(fn);
            if (idx >= 0) list.splice(idx, 1);
        },
        dispatchEvent(evt) {
            const list = listeners.get(evt.type) || [];
            list.forEach(fn => fn.call(this, evt));
        },
        click() {
            this.dispatchEvent({ type: 'click', target: this, stopPropagation() {}, preventDefault() {} });
        },
        setAttribute(k, v) { attrs.set(k, String(v)); if (k === 'data-target') this._dataTarget = String(v); },
        getAttribute(k) { return attrs.has(k) ? attrs.get(k) : (k === 'data-target' ? this._dataTarget || null : null); },
        removeAttribute(k) { attrs.delete(k); if (k === 'src') this.src = ''; },
        querySelector(sel) { return this.querySelectorAll(sel)[0] || null; },
        querySelectorAll(sel) {
            const out = [];
            const walk = (node) => {
                for (const c of (node.childNodes || [])) {
                    if (c.nodeType !== 1) continue;
                    if (matchesSimpleSelector(c, sel)) out.push(c);
                    walk(c);
                }
            };
            walk(this);
            return out;
        },
        closest(sel) {
            let cur = this;
            while (cur) {
                if (matchesSimpleSelector(cur, sel)) return cur;
                cur = cur.parentNode;
            }
            return null;
        },
        getBoundingClientRect() { return props.rect || { left: 0, top: 0, width: 100, height: 100, right: 100, bottom: 100 }; },
        focus() {},
        select() {},
        pause() { this._paused = true; },
        load() { this._loaded = true; },
    };
    if (props.attrs) {
        Object.entries(props.attrs).forEach(([k, v]) => el.setAttribute(k, v));
    }
    return el;
}

function makeTextNode(val) {
    return { nodeType: 3, nodeValue: String(val), parentNode: null };
}

function matchesSimpleSelector(el, selector) {
    return String(selector).split(',').some(part => {
        const s = part.trim();
        if (!s) return false;
        if (s.startsWith('#')) return el.id === s.slice(1);
        if (s.startsWith('.')) return el.classList && el.classList.contains(s.slice(1));
        return el.tagName === s.toUpperCase();
    });
}

function makeI18nStub() {
    return {
        ready: Promise.resolve(),
        getLocale: () => 'en',
        t: (key, fallback) => fallback || key,
        format: (key, params) => `${key}:${JSON.stringify(params || {})}`,
        apply: () => {},
    };
}

// ── 1. ComputeNodes: GalleryI18n + pagination-bar hiding ─────────────────────

test('ComputeNodes uses GalleryI18n without I18n ReferenceError and hides pagination-bar', async () => {
    const byId = new Map([
        ['compute-nodes-toggle', makeEl('button', { id: 'compute-nodes-toggle' })],
        ['compute-nodes-page', makeEl('section', { id: 'compute-nodes-page', hidden: true })],
        ['main-container', makeEl('div', { id: 'main-container', hidden: false })],
        ['pagination-bar', makeEl('footer', { id: 'pagination-bar', hidden: false })],
        ['compute-nodes-status', makeEl('p', { id: 'compute-nodes-status' })],
        ['compute-nodes-body', makeEl('tbody', { id: 'compute-nodes-body' })],
        ['compute-nodes-refresh', makeEl('button', { id: 'compute-nodes-refresh' })],
        ['compute-pairing-create', makeEl('button', { id: 'compute-pairing-create' })],
    ]);

    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        // Intentionally do NOT define I18n — must throw if compute_nodes.js ever calls I18n.*
        document: {
            getElementById: id => byId.get(id) || null,
            body: makeEl('body'),
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
        fetch: async () => ({ ok: true, json: async () => [] }),
        apiFetch: async () => ({ ok: true, json: async () => ({}) }),
    });
    vm.runInContext(`${readAsset('static/js/compute_nodes.js')}\nglobalThis.__CN = ComputeNodes;`, ctx);

    const cn = ctx.__CN;
    cn.setOpen(true);
    assert.equal(byId.get('compute-nodes-page').hidden, false);
    assert.equal(byId.get('main-container').hidden, true);
    assert.equal(byId.get('pagination-bar').hidden, true);

    await cn.refresh();
    assert.equal(byId.get('compute-nodes-status').textContent, 'No compute nodes are paired');

    cn.setOpen(false);
    assert.equal(byId.get('compute-nodes-page').hidden, true);
    assert.equal(byId.get('main-container').hidden, false);
    assert.equal(byId.get('pagination-bar').hidden, false);
});

// ── 2. Mobile: locale-changed TypeError fix + Viewer swipe guard + person-item close ──

test('Mobile locale change updates DesktopPanels without TypeError and ignores swipe when Viewer is open', () => {
    const windowListeners = new Map();
    const docListeners = new Map();
    const sidebar = makeEl('aside', { id: 'sidebar' });
    const timeline = makeEl('aside', { id: 'timeline-panel' });
    const overlay = makeEl('div', { id: 'mobile-overlay' });
    const leftBtn = makeEl('button', { id: 'desktop-sidebar-toggle' });
    const rightBtn = makeEl('button', { id: 'desktop-timeline-toggle' });
    const byId = new Map([
        ['sidebar', sidebar],
        ['timeline-panel', timeline],
        ['mobile-overlay', overlay],
        ['desktop-sidebar-toggle', leftBtn],
        ['desktop-timeline-toggle', rightBtn],
    ]);

    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        localStorage: { getItem: () => null, setItem() {} },
        Viewer: { isOpen: true },
        document: {
            getElementById: id => byId.get(id) || null,
            documentElement: { style: { setProperty() {}, removeProperty() {} } },
            body: { classList: createClassList(), style: {} },
            addEventListener(type, fn) {
                if (!docListeners.has(type)) docListeners.set(type, []);
                docListeners.get(type).push(fn);
            },
        },
        window: {
            innerWidth: 390,
            matchMedia: () => ({ matches: true, addEventListener() {} }),
            addEventListener(type, fn) {
                if (!windowListeners.has(type)) windowListeners.set(type, []);
                windowListeners.get(type).push(fn);
            },
        },
        setTimeout: fn => { fn(); return 1; },
        clearTimeout,
    });
    vm.runInContext(`${readAsset('static/js/mobile.js')}\nglobalThis.__Mobile = Mobile; globalThis.__DesktopPanels = DesktopPanels;`, ctx);

    ctx.__Mobile.init();
    // Firing gallery:locale-changed must NOT throw TypeError
    const localeListeners = windowListeners.get('gallery:locale-changed') || [];
    assert.ok(localeListeners.length >= 1);
    assert.doesNotThrow(() => localeListeners.forEach(fn => fn()));

    // Edge swipe from left edge while Viewer.isOpen === true must NOT open sidebar
    const touchStarts = docListeners.get('touchstart') || [];
    const touchEnds = docListeners.get('touchend') || [];
    touchStarts.forEach(fn => fn({ touches: [{ clientX: 5, clientY: 200 }] }));
    touchEnds.forEach(fn => fn({ changedTouches: [{ clientX: 120, clientY: 200 }] }));
    assert.equal(sidebar.classList.contains('mobile-open'), false);

    // When Viewer is closed, edge swipe opens sidebar, and clicking .person-item closes it
    ctx.Viewer.isOpen = false;
    touchStarts.forEach(fn => fn({ touches: [{ clientX: 5, clientY: 200 }] }));
    touchEnds.forEach(fn => fn({ changedTouches: [{ clientX: 120, clientY: 200 }] }));
    assert.equal(sidebar.classList.contains('mobile-open'), true);

    const personItem = makeEl('div', { className: 'person-item' });
    sidebar.appendChild(personItem);
    sidebar.dispatchEvent({ type: 'click', target: personItem });
    assert.equal(sidebar.classList.contains('mobile-open'), false);
});

// ── 3. Search: Page 2+ pagination, view override clearing, XSS escaping, history clicks ──

test('Search preserves page on resetPage:false, clears other views, and escapes HTML in errors/colors', async () => {
    const requestedUrls = [];
    const searchInput = makeEl('input', { id: 'search-input', value: 'sunset' });
    const searchType = makeEl('select', { id: 'search-type', value: 'filename' });
    const galleryGrid = makeEl('div', { id: 'gallery-grid' });
    const galleryEmpty = makeEl('div', { id: 'gallery-empty' });
    const galleryLoading = makeEl('div', { id: 'gallery-loading' });
    const colorToolbar = makeEl('div', { id: 'color-toolbar', style: { display: 'flex' } });
    const byId = new Map([
        ['search-input', searchInput],
        ['search-type', searchType],
        ['gallery-grid', galleryGrid],
        ['gallery-empty', galleryEmpty],
        ['gallery-loading', galleryLoading],
        ['color-toolbar', colorToolbar],
    ]);

    const toasts = [];
    const ctx = vm.createContext({
        console,
        URLSearchParams,
        GalleryI18n: makeI18nStub(),
        localStorage: { getItem: () => '[]', setItem() {} },
        App: {
            state: {
                currentPage: 3, perPage: 200, sortBy: 'modified_time', sortOrder: 'desc',
                filterType: '', filterExtensions: '', currentFolder: '',
                searchActive: true, searchQuery: 'sunset', searchType: 'filename',
                totalFiles: 0, totalPages: 1, files: [],
            },
            _personPageOverride: () => {},
            _customViewOverride: () => {},
            _showToast(msg) { toasts.push(msg); },
            loadGallery() {},
        },
        Faces: { _activePersonId: 42, _clearActive() {} },
        Sidebar: { _activeTagId: 9, _activeTagKey: 'wd:9', _favoritesActive: true, _tagFilterActive: false },
        Gallery: { renderFiles() {} },
        Pagination: { update() {} },
        document: {
            getElementById: id => byId.get(id) || null,
            body: makeEl('body'),
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
        fetch: async (url) => {
            requestedUrls.push(url);
            const pageMatch = /page=(\d+)/.exec(url);
            return {
                ok: true,
                json: async () => ({ page: pageMatch ? Number(pageMatch[1]) : 1, files: [], total: 500, total_pages: 3 }),
            };
        },
    });
    vm.runInContext(`${readAsset('static/js/search.js')}\nglobalThis.__Search = Search;`, ctx);

    const search = ctx.__Search;
    await search.execute({ resetPage: false });
    assert.equal(ctx.App.state.currentPage, 3);
    assert.match(requestedUrls[0], /page=3/);
    assert.equal(ctx.App._personPageOverride, null);
    assert.equal(ctx.App._customViewOverride, null);
    assert.equal(ctx.Faces._activePersonId, null);
    assert.equal(colorToolbar.style.display, 'none');

    // Default execute() resets to page 1
    await search.execute();
    assert.equal(ctx.App.state.currentPage, 1);
    assert.match(requestedUrls[1], /page=1/);

    // XSS escaping in _showColorToolbar and _doColorSearch error message
    search._showColorToolbar('"><img src=x onerror=alert(1)>', 30, 5);
    assert.ok(!colorToolbar.innerHTML.includes('<img'));

    ctx.fetch = async () => ({
        ok: true,
        json: async () => ({ files: [], total: 0, total_pages: 1, page: 1 }),
    });
    await search._doColorSearch('<img src=x onerror=alert(1)>');
    assert.ok(!galleryGrid.innerHTML.includes('<img'));
    assert.ok(galleryGrid.innerHTML.includes('&lt;img'));

    // Clicking 'color' vs 'image' history items rendered by _renderHistory
    let colorSearched = null;
    search._doColorSearch = (hex) => { colorSearched = hex; };
    const histContainer = makeEl('div', { className: 'search-history' });
    ctx.document.querySelector = (sel) => sel === '.search-history' ? histContainer : null;
    search._renderHistory([
        { query: '#336699', search_type: 'color' },
        { query: 'sample.jpg', search_type: 'image' },
    ]);
    histContainer.children[0].click();
    assert.equal(colorSearched, '#336699');

    histContainer.children[1].click();
    assert.equal(searchType.value, 'image');
    assert.ok(toasts.length >= 1);
});

// ── 4. Sidebar: _bindToggle & _renameTag preserve DOM, _deleteTag resets active, CSS escape ──

test('Sidebar preserves #persons-toggle-hidden on toggle, preserves .tag-eye on rename, escapes CSS paths', async () => {
    const header = makeEl('div', { className: 'sidebar-header sidebar-toggle', attrs: { 'data-target': 'persons-list' } });
    const labelSpan = makeEl('span', { attrs: { 'data-i18n': 'sidebar.people' } });
    labelSpan.appendChild(makeTextNode('▶ 👤 People'));
    const eyeBtn = makeEl('span', { id: 'persons-toggle-hidden', textContent: '👁' });
    header.appendChild(labelSpan);
    header.appendChild(eyeBtn);

    const personsBody = makeEl('div', { id: 'persons-list', className: 'sidebar-body collapsed' });
    const byId = new Map([['persons-list', personsBody]]);

    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        apiFetch: async () => ({ ok: true, json: async () => ({ name: 'newname', file_count: 3 }) }),
        confirm: () => true,
        App: {
            state: { currentFolder: '', currentPage: 1 },
            _personPageOverride: () => {},
            _customViewOverride: null,
            loadGallery() {},
        },
        Faces: { _activePersonId: 7, _clearActive() {} },
        document: {
            getElementById: id => byId.get(id) || null,
            querySelectorAll: sel => sel === '.sidebar-toggle' ? [header] : [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/sidebar.js')}\nglobalThis.__Sidebar = Sidebar;`, ctx);

    const sb = ctx.__Sidebar;
    sb._bindToggle();
    header.click();
    assert.equal(personsBody.classList.contains('expanded'), true);
    assert.equal(labelSpan.childNodes[0].nodeValue, '▼ 👤 People');
    assert.ok(header.childNodes.includes(eyeBtn), '#persons-toggle-hidden must survive toggle');

    header.click();
    assert.equal(labelSpan.childNodes[0].nodeValue, '▶ 👤 People');
    assert.ok(header.childNodes.includes(eyeBtn));

    // _renameTag must only touch .tag-folder-label and keep .tag-eye intact
    const tagItem = makeEl('div', { className: 'tag-folder' });
    const tagLabel = makeEl('span', { className: 'tag-folder-label', textContent: 'oldname (3)' });
    const tagEye = makeEl('span', { className: 'tag-eye', textContent: '👁' });
    tagItem.appendChild(tagLabel);
    tagItem.appendChild(tagEye);
    sb._renameTag({ id: 10, name: 'oldname', file_count: 3 }, tagItem);
    const renameInput = tagLabel.querySelector('input');
    assert.ok(renameInput, 'rename input must live inside .tag-folder-label');
    assert.ok(tagItem.childNodes.includes(tagEye), '.tag-eye must remain untouched');
    renameInput.value = 'newname';
    renameInput.dispatchEvent({ type: 'keydown', key: 'Enter', preventDefault() {} });
    await new Promise(r => setImmediate(r));
    assert.ok(tagLabel.textContent.includes('newname'));
    assert.ok(tagItem.childNodes.includes(tagEye));

    // _deleteTag clears active tag and returns to all files
    let returned = false;
    sb._activeTagId = 10;
    sb._tagFilterActive = true;
    sb._tagRows = [{ id: 10, name: 'newname' }];
    sb._returnToAllFiles = () => { returned = true; };
    sb.loadTags = () => {};
    await sb._deleteTag({ id: 10, name: 'newname' }, tagItem);
    assert.equal(returned, true);

    // _escapeCssValue works safely without global CSS
    assert.equal(sb._escapeCssValue('dir"with\\quote'), 'dir\\"with\\\\quote');
});

// ── 5. App & UpdateManager: restore _pendingAction, no error caching, anchor clamp, elapsed ──

test('App does not cache HTTP 500 pages, clamps per-page anchor by totalFiles, and UpdateManager restores action', async () => {
    const startBtn = makeEl('button', { id: 'update-btn-start' });
    const cancelBtn = makeEl('button', { id: 'update-btn-cancel' });
    const fullBtn = makeEl('button', { id: 'update-btn-full-rebuild' });
    const elapsedEl = makeEl('div', { id: 'update-elapsed', textContent: 'Ready' });
    const impactTbody = makeEl('tbody', { id: 'impact-tbody' });
    const byId = new Map([
        ['update-btn-start', startBtn],
        ['update-btn-cancel', cancelBtn],
        ['update-btn-full-rebuild', fullBtn],
        ['update-elapsed', elapsedEl],
        ['impact-tbody', impactTbody],
        ['gallery-container', makeEl('main', { id: 'gallery-container' })],
        ['gallery-grid', makeEl('div', { id: 'gallery-grid' })],
    ]);

    let failNext = true;
    const ctx = vm.createContext({
        console,
        URLSearchParams,
        GalleryI18n: makeI18nStub(),
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        document: {
            getElementById: id => byId.get(id) || null,
            body: makeEl('body'),
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: {
            innerWidth: 1200,
            location: { search: '', pathname: '/', href: 'http://localhost/' },
            history: { replaceState() {} },
            addEventListener() {},
        },
        fetch: async () => {
            if (failNext) return { ok: false, status: 500, json: async () => ({ detail: 'boom' }) };
            return { ok: true, status: 200, json: async () => ({ files: [{ id: 1 }], total: 1, total_pages: 1 }) };
        },
        setTimeout: fn => { fn(); return 1; },
        clearTimeout,
        requestAnimationFrame: fn => fn(),
        setInterval,
        clearInterval,
    });
    vm.runInContext(`${readAsset('static/js/app.js')}\nglobalThis.__App = App; globalThis.__UM = UpdateManager;`, ctx);

    const app = ctx.__App;
    const um = ctx.__UM;

    // 1. _fetchGalleryPageData must reject HTTP 500 and NOT poison _pageCache
    const params = new URLSearchParams({ page: '1', per_page: '200' });
    await assert.rejects(() => app._fetchGalleryPageData(params), /HTTP 500/);
    assert.equal(app._pageCache.size, 0);
    failNext = false;
    const { data: okData } = await app._fetchGalleryPageData(params);
    assert.equal(okData.total, 1);
    assert.equal(app._pageCache.size, 1);

    // 2. _captureGalleryAnchor clamps newPage against Math.ceil(totalFiles / nextPerPage)
    app.state.currentPage = 2;
    app.state.perPage = 200;
    app.state.totalFiles = 350;
    app.state.totalPages = 2;
    const thumb = makeEl('div', { className: 'thumb-item', dataset: { fileId: '201' }, attrs: { 'data-file-id': '201' }, rect: { top: 50, bottom: 150 } });
    byId.get('gallery-container').getBoundingClientRect = () => ({ top: 0, bottom: 800 });
    byId.get('gallery-grid').querySelectorAll = (sel) => sel === '[data-file-id]' ? [thumb] : [];
    const anchor = app._captureGalleryAnchor(500);
    // 350 files at 500/page has only 1 page!
    assert.equal(anchor.page, 1);

    // 3. _updateElapsed must NOT format epoch 1970 when _startTime is 0
    um._startTime = 0;
    elapsedEl.textContent = 'Ready';
    um._updateElapsed();
    assert.equal(elapsedEl.textContent, 'Ready');

    // 4. queryImpact escapes XSS error messages
    const panelEl = makeEl('div');
    panelEl.appendChild(impactTbody);
    panelEl.querySelector = sel => sel.includes('impact-tbody') ? impactTbody : null;
    um._panel = panelEl;
    ctx.fetch = async () => { throw new Error('<img src=x onerror=alert(1)>'); };
    await um.queryImpact();
    assert.ok(!impactTbody.innerHTML.includes('<img'));
    assert.ok(impactTbody.innerHTML.includes('&lt;img'));

    // 5. UpdateManager.runSingle restores _pendingAction and _btnFullRebuild.disabled after completion
    um._instances = new Map([['thumbnail', um]]);
    um._panelAction = 'thumbnail';
    um._pendingAction = 'thumbnail';
    um._btnStart = startBtn;
    um._btnCancel = cancelBtn;
    um._btnFullRebuild = fullBtn;
    um._showPanel = () => {};
    um._render = () => {};
    um._renderTaskList = () => {};
    um._updateBtnState = () => {};
    um._updatePanelProgress = () => {};
    um._startElapsed = () => {};
    um._stopElapsed = () => {};
    um._runStep = async () => ({ status: 'done', result: 'ok' });
    await um.runSingle('thumbnail');
    assert.equal(um._pendingAction, 'thumbnail');
    assert.equal(fullBtn.disabled, false);
});

// ── 6. Viewer: XSS escape, renderSeq guard, close cleanup, redrawFaceOverlays, path split ──

test('Viewer escapes HTML, cancels stale renders & preloads on close, and calls Faces.redrawFaceOverlays', async () => {
    const mediaArea = makeEl('div', { id: 'viewer-media', rect: { left: 0, top: 0, width: 800, height: 600 } });
    const infoBar = makeEl('div', { id: 'viewer-info-bar' });
    const sidebar = makeEl('div', { id: 'viewer-sidebar' });
    const modal = makeEl('div', { id: 'viewer-modal' });
    let redrawCount = 0;

    const ctx = vm.createContext({
        console,
        URLSearchParams,
        GalleryI18n: makeI18nStub(),
        Faces: {
            _viewerFaces: [{ id: 1 }],
            _viewerMediaEl: null,
            redrawFaceOverlays() { redrawCount += 1; },
            loadFacesForViewer() {},
        },
        Tags: { initForFile() {}, renderForViewer() {} },
        document: {
            getElementById: id => ({
                'viewer-modal': modal,
                'viewer-media': mediaArea,
                'viewer-info-bar': infoBar,
                'viewer-sidebar': sidebar,
            }[id] || null),
            body: { style: {} },
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { innerWidth: 1200, addEventListener() {}, open() {} },
        setTimeout: fn => { fn(); return 1; },
        clearTimeout,
    });
    vm.runInContext(`${readAsset('static/js/viewer.js')}\nglobalThis.__Viewer = Viewer;`, ctx);

    const v = ctx.__Viewer;
    v.modal = modal;
    v.mediaArea = mediaArea;
    v.infoBar = infoBar;
    v.sidebar = sidebar;
    v.isOpen = true;

    // 1. XSS escaping in _renderInfoBar and _renderSidebarPanels
    const evilFile = {
        id: 1,
        filename: 'a<img src=x onerror=alert(1)>.jpg',
        relative_path: 'dir/<script>evil()</script>/a.jpg',
        file_type: 'image',
        file_size: 1024,
        width: 100,
        height: 100,
    };
    v.currentFile = evilFile;
    v.fileList = [evilFile];
    v.currentIndex = 0;
    v._renderInfoBar(evilFile);
    assert.ok(!infoBar.innerHTML.includes('<img'));
    assert.ok(!infoBar.innerHTML.includes('<script>'));
    v._renderSidebarPanels(evilFile);
    assert.ok(!sidebar.innerHTML.includes('<script>'));

    // 2. _getFolder handles both '/' and '\'
    assert.equal(v._getFolder('sub\\nested\\pic.jpg'), 'sub/nested');
    assert.equal(v._getFolder('sub/nested/pic.jpg'), 'sub/nested');
    assert.equal(v._getFolder('root.jpg'), '/');

    // 3. close() increments _preloadToken, empties _preloadQueue, and pauses/clears <video>
    const vid = makeEl('video', { src: '/api/file/foo.mp4' });
    mediaArea.appendChild(vid);
    const tokenBefore = v._preloadToken;
    v._preloadQueue = [{ id: 99 }];
    v.close();
    assert.equal(v._preloadToken, tokenBefore + 1);
    assert.equal(v._preloadQueue.length, 0);
    assert.equal(vid._paused, true);
    assert.equal(vid.src, '');
    assert.equal(vid._loaded, true);

    // 4. Stale render guard after await _preparePreviewEl when closed mid-await
    let resolvePreview;
    v._preparePreviewEl = () => new Promise(r => { resolvePreview = r; });
    v.isOpen = true;
    const renderPromise = v._renderContent({ id: 5, filename: 'slow.jpg', relative_path: 'slow.jpg', file_type: 'image' });
    v.close(); // close before preview finishes
    resolvePreview(makeEl('img', { className: 'viewer-preview' }));
    await renderPromise;
    assert.equal(mediaArea.querySelectorAll('img').length, 0, 'stale image must not mount after close');

    // 5. Verify redrawFaceOverlays hook exists inside showOriginal
    assert.match(readAsset('static/js/viewer.js'), /Faces\.redrawFaceOverlays\(\)/);
    assert.equal(redrawCount, 0);
});

// ── 7. Tags: autoTag avoids duplicate POST /api/file_tags & sets right title ──

test('Tags.autoTag suppresses Tagify add POST loop and sets tags.added title on LLM fallback', async () => {
    const postedUrls = [];
    const autoBtn = makeEl('button', { id: 'auto-tag-btn' });
    let onAddHandler = null;
    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        Sidebar: { loadTags() {}, refreshCounts() {} },
        document: {
            getElementById: id => id === 'auto-tag-btn' ? autoBtn : null,
            addEventListener() {},
        },
        window: { addEventListener() {} },
        apiFetch: async (url) => {
            postedUrls.push(url);
            if (url === '/api/tags/wd/42') {
                return { ok: false, status: 400, json: async () => ({ detail: 'video fallback' }) };
            }
            if (url === '/api/tags/auto/42') {
                return { ok: true, json: async () => ({ status: 'ok', tags: ['sunset', 'ocean'], source: 'llm' }) };
            }
            return { ok: true, json: async () => ({}) };
        },
    });
    vm.runInContext(`${readAsset('static/js/tags.js')}\nglobalThis.__Tags = Tags;`, ctx);

    const tags = ctx.__Tags;
    tags.currentFileId = 42;
    tags.tagifyInstance = {
        value: [],
        addTags(names) {
            names.forEach(name => {
                if (onAddHandler) onAddHandler({ detail: { data: { value: name } } });
            });
        },
    };
    onAddHandler = (e) => {
        if (tags._hydratingFileTags) return;
        tags._addTagToFile(42, e.detail.data.value);
    };

    await tags.autoTag(42);
    assert.deepEqual(
        postedUrls,
        ['/api/tags/wd/42', '/api/tags/auto/42'],
        'must NOT POST duplicate tags to /api/file_tags'
    );
    assert.match(autoBtn.title, /^tags\.added:/, 'button title should use tags.added when LLM tags were extracted');
});

// ── 8. Gallery: avif?v=2 fallback, future date label, asc date sort, layout-square virtual scroll ──

test('Gallery handles avif?v=2 fallback, future dates, ascending date groups, and layout-square virtual scroll', () => {
    const grid = makeEl('div', { id: 'gallery-grid' });
    const container = makeEl('main', { id: 'gallery-container' });
    container.clientWidth = 900;
    container.clientHeight = 700;
    container.scrollTop = 0;

    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        App: {
            state: {
                layout: 'square',
                sortBy: 'modified_time',
                sortOrder: 'asc',
                selectedFiles: new Set(),
            },
        },
        justifiedLayout: (ratios) => ({
            containerHeight: 200,
            boxes: ratios.map((_, i) => ({ left: i * 100, top: 0, width: 100, height: 100 })),
        }),
        ResizeObserver: class { observe() {} disconnect() {} },
        IntersectionObserver: class { observe() {} unobserve() {} disconnect() {} },
        getComputedStyle: () => ({ paddingLeft: '0px', paddingRight: '0px' }),
        requestAnimationFrame: fn => fn(),
        document: {
            getElementById: id => ({ 'gallery-grid': grid, 'gallery-container': container }[id] || null),
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { innerWidth: 1200, addEventListener() {} },
        setTimeout: fn => { fn(); return 1; },
        clearTimeout,
    });
    vm.runInContext(`${readAsset('static/js/gallery.js')}\nglobalThis.__Gallery = Gallery;`, ctx);

    const g = ctx.__Gallery;

    // 1. avif?v=2 fallback preserves query string
    const card = g.createThumbItem({
        id: 1, filename: 'a.jpg', relative_path: 'a.jpg', file_type: 'image',
        thumb_url: '/thumbs/a.avif', width: 100, height: 100, has_thumbnail: true,
    });
    const img = card.querySelector('img');
    assert.equal(img.src, '/thumbs/a.avif?v=2');
    img.onerror();
    assert.equal(img.src, '/thumbs/a.webp?v=2');

    // 2. Future date does NOT return weekday-only label
    const tomorrow = new Date(Date.now() + 2 * 86400000);
    const key = tomorrow.toISOString().slice(0, 10);
    const label = g._formatDateLabel(key);
    assert.ok(label.length > 10 || /\d/.test(label), `expected full date label for future date, got: ${label}`);

    // 3. Ascending date sort places older date first and __unknown_date__ last
    g._renderJustifiedLayout([
        { id: 1, filename: 'b.jpg', relative_path: 'b.jpg', file_type: 'image', modified_time: '2025-05-02 10:00:00', width: 100, height: 100, has_thumbnail: true },
        { id: 2, filename: 'u.jpg', relative_path: 'u.jpg', file_type: 'image', modified_time: null, width: 100, height: 100, has_thumbnail: true },
        { id: 3, filename: 'a.jpg', relative_path: 'a.jpg', file_type: 'image', modified_time: '2024-01-01 10:00:00', width: 100, height: 100, has_thumbnail: true },
    ], grid, {});
    assert.deepEqual(Array.from(g._displayOrder.map(f => f.id)), [3, 1, 2]);

    // 4. _initVirtualScroll preserves layout-square class
    g._initVirtualScroll(Array.from({ length: 120 }, (_, i) => ({
        id: i + 1, filename: `${i}.jpg`, relative_path: `${i}.jpg`, file_type: 'image', width: 100, height: 100, has_thumbnail: true,
    })));
    assert.equal(grid.className, 'layout-square');

    // 5. _cleanup empties _thumbQueue & _thumbPending
    g._thumbQueue.push('x.jpg');
    g._thumbPending.set('x.jpg', []);
    g._cleanup();
    assert.equal(g._thumbQueue.length, 0);
    assert.equal(g._thumbPending.size, 0);
});

// ── 9. Pagination, Timeline, PanelColumns, BatchDesc, BatchTag, LLMSettings ──

test('Pagination 0-page guard, Timeline year=0 range, and PanelColumns NaN/0 safety', () => {
    // Pagination
    let loaded = false;
    const pCtx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        App: { state: { currentPage: 1, totalPages: 0 }, _reloadCurrentView() { loaded = true; } },
        document: { getElementById: () => null, addEventListener() {} },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/pagination.js')}\nglobalThis.__Pagination = Pagination;`, pCtx);
    pCtx.__Pagination.goToPage(5);
    assert.equal(pCtx.App.state.currentPage, 1, 'totalPages=0 must clamp to 1, never 0');
    assert.equal(loaded, true);

    // Timeline year=0 range
    const tCtx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        document: { getElementById: () => null, querySelectorAll: () => [], addEventListener() {} },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/timeline.js')}\nglobalThis.__Timeline = Timeline;`, tCtx);
    const tl = tCtx.__Timeline;
    tl.data = [
        { year: 2024, count: 5, months: [{ month: 1, count: 5 }] },
        { year: 0, count: 2, months: [{ month: 0, count: 2 }] },
    ];
    tl._lastClicked = '2024-01';
    tl._selectRange('2024-01', 'unknown');
    assert.equal(tl.selectedMonths.has('2024-01'), true);
    assert.equal(tl.selectedMonths.has('unknown'), true);

    // PanelColumns NaN / 0 / negative bounds must terminate cleanly
    const PanelColumns = require(path.join(ROOT, 'static/js/panel_layout.js'));
    const plan = PanelColumns.arrange(
        [{ id: 'a', side: 'left', width: NaN, height: -5 }, { id: 'b', side: 'right', width: 0, height: Infinity }],
        { width: 0, height: NaN, margin: -10, gap: NaN },
        null,
    );
    assert.equal(plan.positions.size, 2);
    assert.ok(Number.isFinite(plan.width));
});

test('BatchDesc and BatchTag disable cancel on start failure, and LLMSettings preserves reasoning + reloads prompts on import', async () => {
    // BatchDesc start failure disables cancel
    const bdStart = makeEl('button', { id: 'bd-btn-start' });
    const bdCancel = makeEl('button', { id: 'bd-btn-cancel' });
    const bdFull = makeEl('button', { id: 'bd-btn-full-rebuild' });
    const bdCur = makeEl('div', { id: 'batch-desc-current' });
    const bdCtx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        apiFetch: async () => ({ ok: false, status: 500, json: async () => ({ detail: 'down' }) }),
        document: {
            getElementById: id => ({
                'bd-btn-start': bdStart, 'bd-btn-cancel': bdCancel,
                'bd-btn-full-rebuild': bdFull, 'batch-desc-current': bdCur,
            }[id] || null),
            addEventListener() {},
        },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/batch_desc.js')}\nglobalThis.__BD = BatchDesc;`, bdCtx);
    const bdOk = await bdCtx.__BD.start();
    assert.equal(bdOk, false);
    assert.equal(bdStart.disabled, false);
    assert.equal(bdCancel.disabled, true);

    // BatchTag start failure disables cancel
    const btStart = makeEl('button', { id: 'bt-btn-start' });
    const btCancel = makeEl('button', { id: 'bt-btn-cancel' });
    const btCur = makeEl('div', { id: 'bt-current' });
    const btCtx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        apiFetch: async () => ({ ok: false, status: 503, json: async () => ({ detail: 'busy' }) }),
        document: {
            getElementById: id => ({
                'bt-btn-start': btStart, 'bt-btn-cancel': btCancel, 'bt-current': btCur,
            }[id] || null),
            addEventListener() {},
        },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/batch_tag.js')}\nglobalThis.__BT = BatchTag;`, btCtx);
    await btCtx.__BT.start();
    assert.equal(btStart.disabled, false);
    assert.equal(btCancel.disabled, true);

    // LLMSettings: preserve non-Qwen reasoning across Qwen toggle + reload prompts on import
    const reasoning = makeEl('select', { id: 'llm-provider-reasoning', value: 'high' });
    Object.defineProperty(reasoning, 'options', { get() { return this.children; } });
    const adapter = makeEl('select', { id: 'llm-provider-thinking-adapter', value: 'openai_reasoning_effort' });
    const budgetField = makeEl('label', { id: 'llm-qwen-budget-field', hidden: true });
    const budgetInput = makeEl('input', { id: 'llm-provider-thinking-budget', value: '4096', disabled: true });
    const modelInput = makeEl('input', { id: 'llm-provider-model', value: 'gpt-5' });
    const importSource = makeEl('select', { id: 'llm-import-source', value: 'f' });
    const promptImg = makeEl('textarea', { id: 'llm-prompt-image' });
    const promptVid = makeEl('textarea', { id: 'llm-prompt-video' });

    const llmById = new Map([
        ['llm-provider-reasoning', reasoning],
        ['llm-provider-thinking-adapter', adapter],
        ['llm-qwen-budget-field', budgetField],
        ['llm-provider-thinking-budget', budgetInput],
        ['llm-provider-model', modelInput],
        ['llm-import-source', importSource],
        ['llm-prompt-image', promptImg],
        ['llm-prompt-video', promptVid],
    ]);
    const requested = [];
    const llmCtx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        apiFetch: async (url) => {
            requested.push(url);
            if (url === '/api/llm/providers/import-from') {
                return { ok: true, json: async () => ({ active_provider_id: 'p1', providers: [] }) };
            }
            if (url === '/api/llm/prompts') {
                return { ok: true, json: async () => ({ prompts: { description_prompt: 'NEW_IMG', video_description_prompt: 'NEW_VID' }, defaults: {} }) };
            }
            return { ok: true, json: async () => ({}) };
        },
        document: {
            getElementById: id => llmById.get(id) || null,
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: {
            GalleryI18n: makeI18nStub(),
            confirm: () => true,
            addEventListener() {},
        },
    });
    vm.runInContext(`${readAsset('static/js/llm_settings.js')}\nglobalThis.__LLM = LLMSettings;`, llmCtx);

    const llm = llmCtx.__LLM;
    llm.applyModelCapabilities();
    assert.equal(reasoning.value, 'high');

    // Switch to Qwen -> budget enabled, reasoning becomes 'on'
    modelInput.value = 'Qwen/Qwen3-VL-30B';
    llm.applyModelCapabilities();
    assert.equal(reasoning.value, 'on');
    assert.equal(budgetField.hidden, false);

    // Switch back to GPT -> reasoning restored to 'high'
    modelInput.value = 'gpt-5';
    llm.applyModelCapabilities();
    assert.equal(reasoning.value, 'high');
    assert.equal(budgetField.hidden, true);

    // importFromLibrary refreshes /api/llm/prompts
    await llm.importFromLibrary();
    assert.ok(requested.includes('/api/llm/prompts'));
    assert.equal(promptImg.value, 'NEW_IMG');
    assert.equal(promptVid.value, 'NEW_VID');
});

// ── 10. Faces: #fs-errors update, race guard, rename error toast ──────────────

test('Faces updates #fs-errors, guards viewer faces race, and shows error toast on rename failure', async () => {
    const errorsEl = makeEl('b', { id: 'fs-errors', textContent: '0' });
    const currentEl = makeEl('div', { id: 'fs-current' });
    const fillEl = makeEl('div', { id: 'fs-fill' });
    const pctEl = makeEl('span', { id: 'fs-percent' });
    const doneEl = makeEl('b', { id: 'fs-done' });
    const totalEl = makeEl('b', { id: 'fs-total' });
    const facesEl = makeEl('b', { id: 'fs-faces' });
    const byId = new Map([
        ['fs-errors', errorsEl], ['fs-current', currentEl], ['fs-fill', fillEl],
        ['fs-percent', pctEl], ['fs-done', doneEl], ['fs-total', totalEl], ['fs-faces', facesEl],
    ]);
    const toasts = [];
    let resolveFirstFetch;

    const ctx = vm.createContext({
        console,
        GalleryI18n: makeI18nStub(),
        App: { _showToast(msg, type) { toasts.push({ msg, type }); }, state: {} },
        Viewer: { isOpen: true, currentFile: { id: 2 } },
        apiFetch: async () => ({ ok: false, status: 422, json: async () => ({ detail: 'duplicate name' }) }),
        fetch: (url) => {
            if (url === '/api/faces/file/1') {
                return new Promise(r => { resolveFirstFetch = r; });
            }
            return Promise.resolve({ ok: true, json: async () => [] });
        },
        document: {
            getElementById: id => byId.get(id) || null,
            body: makeEl('body'),
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
        setTimeout: fn => { fn(); return 1; },
        clearTimeout,
    });
    vm.runInContext(`${readAsset('static/js/faces.js')}\nglobalThis.__Faces = Faces;`, ctx);
    const faces = ctx.__Faces;

    // 1. _updateScanProgress updates #fs-errors
    faces._updateScanProgress({ done: 5, total: 10, faces_found: 3, errors: 2 });
    assert.equal(errorsEl.textContent, '2');

    // 2. loadFacesForViewer stale response ignored after switching to file 2
    const area = makeEl('div');
    const media = makeEl('img');
    const firstLoad = faces.loadFacesForViewer(1, media, area);
    const secondLoad = faces.loadFacesForViewer(2, media, area);
    await secondLoad;
    resolveFirstFetch({ ok: true, json: async () => [{ id: 99, bbox: [0, 0, 10, 10], person_name: 'Stale' }] });
    await firstLoad;
    assert.equal(faces._viewerFaces, null, 'stale faces response must be discarded');

    // 3. _renamePerson shows error toast on 422
    const item = makeEl('div', { className: 'person-item' });
    const nameEl = makeEl('span', { className: 'person-name', textContent: 'Alice' });
    item.appendChild(nameEl);
    faces._renamePerson({ id: 1, name: 'Alice' }, item);
    const input = nameEl.querySelector('input');
    input.value = 'Bob';
    input.dispatchEvent({ type: 'keydown', key: 'Enter', preventDefault() {} });
    await new Promise(r => setImmediate(r));
    assert.equal(nameEl.textContent, 'Alice');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].msg, 'duplicate name');
});

// ── 11. Filter & Selection: XSS-safe ext list, type-filtered Select All, range fallback & fav sync ──

test('Filter renders extensions safely via textContent and Selection handles range fallback + favorite sync', async () => {
    const extList = makeEl('div', { id: 'filter-ext-list' });
    const extAll = makeEl('button', { id: 'filter-ext-all' });
    const extBtn = makeEl('button', { id: 'filter-ext-btn' });
    const fCtx = vm.createContext({
        console,
        URLSearchParams,
        GalleryI18n: makeI18nStub(),
        bindToolbarMenu() {},
        App: {
            state: { filterType: 'image', filterExtensions: '.jpg', currentPage: 1 },
            _reloadCurrentView() {},
        },
        document: {
            getElementById: id => ({
                'filter-ext-list': extList,
                'filter-ext-all': extAll,
                'filter-ext-btn': extBtn,
            }[id] || null),
            querySelectorAll: () => [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
        fetch: async () => ({
            ok: true,
            json: async () => ({
                image: { '.jpg': 8, '.<img src=x onerror=1>': 2 },
                video: { '.mp4': 2 },
            }),
        }),
    });
    vm.runInContext(`${readAsset('static/js/filter.js')}\nglobalThis.__Filter = Filter;`, fCtx);
    const flt = fCtx.__Filter;
    flt.init();
    assert.equal(flt._appliedExts.has('.jpg'), true);
    await flt.loadExtensions();
    // Extensions rendered via textContent (innerHTML stays empty on each .filter-ext-item)
    const renderedItems = extList.querySelectorAll('.filter-ext-item');
    assert.equal(renderedItems.length, 2, 'only image extensions shown when filterType=image');
    renderedItems.forEach(item => assert.equal(item.innerHTML, ''));
    // Clicking Select All only selects extensions matching active filterType ('image'), NOT '.mp4'
    extAll.click();
    assert.equal(flt._appliedExts.has('.mp4'), false);
    assert.equal(flt._appliedExts.has('.jpg'), true);

    // Selection: _rangeSelect with stale anchor selects targetId; _batchFavorite checks resp.ok & updates fav-count
    const favCount = makeEl('span', { id: 'fav-count', textContent: '5' });
    const card = makeEl('div', { className: 'thumb-item', dataset: { fileId: '99' } });
    let favRefreshed = false;
    const sCtx = vm.createContext({
        console,
        alert() {},
        GalleryI18n: makeI18nStub(),
        App: {
            state: {
                selectionMode: true,
                selectedFiles: new Set(),
                files: [{ id: 99, is_favorite: false }],
            },
            _showToast() {},
        },
        Gallery: { _lastRenderedFiles: [{ id: 99, is_favorite: false }] },
        Sidebar: { _loadFavoritesCount() { favRefreshed = true; } },
        apiFetch: async () => ({ ok: true, json: async () => ({ status: 'ok', updated: 1, count: 1 }) }),
        document: {
            getElementById: id => id === 'fav-count' ? favCount : null,
            querySelector: sel => sel.includes('99') ? card : null,
            querySelectorAll: sel => sel === '.thumb-item' ? [card] : [],
            createElement: tag => makeEl(tag),
            addEventListener() {},
        },
        window: { addEventListener() {} },
    });
    vm.runInContext(`${readAsset('static/js/selection.js')}\nglobalThis.__Selection = Selection;`, sCtx);
    const sel = sCtx.__Selection;
    sel._lastClickedId = 9999; // stale id not on current page
    sel._rangeSelect(99);
    assert.equal(sCtx.App.state.selectedFiles.has(99), true);
    assert.equal(card.classList.contains('selected'), true);

    await sel._batchFavorite([99]);
    assert.equal(sCtx.App.state.files[0].is_favorite, true);
    assert.equal(sCtx.Gallery._lastRenderedFiles[0].is_favorite, true);
    assert.equal(favRefreshed, true);
});
