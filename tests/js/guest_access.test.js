const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '..', '..');

function loadScript(ctx, relPath) {
    const src = fs.readFileSync(path.join(ROOT, relPath), 'utf8');
    vm.runInContext(src, ctx, { filename: relPath });
}

function getLexical(ctx, expr) {
    return vm.runInContext(`(${expr})`, ctx);
}

function makeMockEl(id, extra = {}) {
    const classes = new Set();
    const listeners = {};
    const attrs = {};
    const children = [];
    const el = {
        id,
        hidden: false,
        disabled: false,
        checked: false,
        value: '',
        textContent: '',
        innerHTML: '',
        title: '',
        type: 'text',
        placeholder: '',
        style: {},
        dataset: {},
        className: '',
        children,
        classList: {
            add(name) { classes.add(name); },
            remove(name) { classes.delete(name); },
            toggle(name, force) {
                if (force === undefined) {
                    if (classes.has(name)) classes.delete(name); else classes.add(name);
                } else if (force) classes.add(name); else classes.delete(name);
            },
            contains(name) { return classes.has(name); },
        },
        setAttribute(k, v) { attrs[k] = String(v); },
        getAttribute(k) { return attrs[k]; },
        appendChild(child) { children.push(child); return child; },
        append(...nodes) { children.push(...nodes); },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        dispatch(type, ev = {}) { (listeners[type] || []).forEach(fn => fn(ev)); },
        ...extra,
    };
    return el;
}

test('GuestAccess evaluates policy flags and hides disabled areas from DOM', () => {
    const els = {
        'sidebar-favorites': makeMockEl('sidebar-favorites'),
        'sidebar-tags': makeMockEl('sidebar-tags'),
        'sidebar-persons': makeMockEl('sidebar-persons'),
        'sidebar-tree': makeMockEl('sidebar-tree'),
        'sidebar': makeMockEl('sidebar'),
        'sidebar-resize-handle': makeMockEl('sidebar-resize-handle'),
        'mobile-sidebar-toggle': makeMockEl('mobile-sidebar-toggle'),
        'timeline-panel': makeMockEl('timeline-panel'),
        'timeline-resize-handle': makeMockEl('timeline-resize-handle'),
        'mobile-timeline-toggle': makeMockEl('mobile-timeline-toggle'),
    };
    const searchArea = makeMockEl('search-area');
    const opsDropdown = makeMockEl('ops-dropdown');
    const body = makeMockEl('body');

    const fakeWindow = {
        __CONFIG__: {
            AUTH_ENABLED: true,
            AUTH_ROLE: 'guest',
            AUTH_USER: 'family',
            AUTH_DISPLAY_NAME: '家人相册',
            GUEST_POLICY: {
                areas: { folders: true, favorites: false, tags: true, persons: false, search: false, timeline: false },
                search_modes: { filename: true, description: false, color: false, image: false, video_image: false },
                capabilities: { allow_download: false, allow_description: true },
                folder_scope: 'selected',
                allowed_folders: ['Trips/2026'],
                tag_scope: 'all',
                allowed_tags: [],
            },
        },
        location: { origin: 'http://127.0.0.1:37424', pathname: '/', search: '' },
        addEventListener() {},
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    };

    const ctx = vm.createContext({
        window: fakeWindow,
        globalThis: {},
        document: {
            body,
            addEventListener() {},
            getElementById: (id) => els[id] || null,
            querySelector: (sel) => {
                if (sel === '.search-area') return searchArea;
                if (sel === '.ops-dropdown') return opsDropdown;
                return null;
            },
            querySelectorAll: () => [],
        },
        localStorage: { getItem: () => null, setItem() {} },
        URL,
        URLSearchParams,
        console,
        setTimeout,
        clearTimeout,
    });
    ctx.fetch = fakeWindow.fetch;
    ctx.globalThis = ctx;

    loadScript(ctx, 'static/js/app.js');
    const GuestAccess = getLexical(ctx, 'GuestAccess');

    assert.equal(GuestAccess.isGuest(), true);
    assert.equal(GuestAccess.canArea('folders'), true);
    assert.equal(GuestAccess.canArea('favorites'), false);
    assert.equal(GuestAccess.canArea('tags'), true);
    assert.equal(GuestAccess.canArea('persons'), false);
    assert.equal(GuestAccess.canArea('search'), false);
    assert.equal(GuestAccess.canSearchMode('filename'), false); // search area itself is off
    assert.equal(GuestAccess.canCapability('allow_download'), false);
    assert.equal(GuestAccess.canCapability('allow_description'), true);

    GuestAccess.applyDomRestrictions();
    assert.equal(body.dataset.authRole, 'guest');
    assert.equal(els['sidebar-favorites'].hidden, true);
    assert.equal(els['sidebar-persons'].hidden, true);
    assert.equal(els['sidebar-tree'].hidden, false);
    assert.equal(els['sidebar-tags'].hidden, false);
    assert.equal(searchArea.hidden, true);
    assert.equal(els['timeline-panel'].hidden, true);
    assert.equal(opsDropdown.hidden, true);
});

test('AuthPortal in guest mode renders read-only badge and never calls admin settings API', async () => {
    const els = {
        'btn-auth-portal': makeMockEl('btn-auth-portal'),
        'auth-portal-dot': makeMockEl('auth-portal-dot'),
        'auth-portal-label': makeMockEl('auth-portal-label'),
        'btn-logout': makeMockEl('btn-logout', { hidden: true }),
        'auth-settings-modal': makeMockEl('auth-settings-modal', { hidden: true }),
    };
    const apiCalls = [];
    const fakeWindow = {
        __CONFIG__: {
            AUTH_ENABLED: true,
            AUTH_ROLE: 'guest',
            AUTH_USER: 'family',
            AUTH_DISPLAY_NAME: '家人相册',
        },
        location: { origin: 'http://127.0.0.1:37424', pathname: '/', search: '' },
        addEventListener() {},
    };
    const ctx = vm.createContext({
        window: fakeWindow,
        globalThis: {},
        document: {
            addEventListener() {},
            getElementById: (id) => els[id] || null,
            querySelectorAll: () => [],
        },
        GalleryI18n: { ready: Promise.resolve(), t: (_k, fb) => fb || _k, format: (k) => k },
        AuthGuard: { logout: async () => {} },
        apiFetch: async (url) => { apiCalls.push(url); return { ok: false, status: 403 }; },
        console,
        setTimeout,
        clearTimeout,
    });
    ctx.globalThis = ctx;

    loadScript(ctx, 'static/js/auth_portal.js');
    const AuthPortal = getLexical(ctx, 'AuthPortal');
    AuthPortal.init();
    await AuthPortal.openModal();

    assert.equal(apiCalls.length, 0);
    assert.equal(els['auth-settings-modal'].hidden, true);
    assert.equal(els['btn-auth-portal'].classList.contains('is-guest'), true);
    assert.equal(els['btn-logout'].hidden, false);
    assert.ok(els['auth-portal-label'].textContent.includes('家人相册'));
});

test('AuthPortal admin creates, lists, revokes, and deletes guests cleanly', async () => {
    const ids = [
        'btn-auth-portal', 'auth-portal-dot', 'auth-portal-label', 'btn-logout',
        'auth-settings-modal', 'auth-modal-close', 'auth-modal-backdrop',
        'auth-tab-admin', 'auth-tab-guests', 'auth-panel-admin', 'auth-panel-guests',
        'auth-guest-count-badge', 'guest-auth-off-banner', 'guest-list-view',
        'guest-list-feedback', 'guest-list-container', 'guest-editor-form',
        'guest-editor-title', 'guest-editor-feedback', 'btn-guest-add', 'btn-guest-back',
        'guest-edit-cancel', 'guest-edit-save', 'guest-edit-username', 'guest-edit-display-name',
        'guest-edit-password', 'guest-edit-enabled',
        'guest-area-folders', 'guest-area-favorites', 'guest-area-tags', 'guest-area-persons',
        'guest-area-search', 'guest-area-timeline', 'guest-search-modes-box',
        'guest-search-filename', 'guest-search-description', 'guest-search-color',
        'guest-search-image', 'guest-search-video-image',
        'guest-cap-download', 'guest-cap-description',
        'guest-folder-scope-selected', 'guest-folder-scope-all', 'guest-folder-picker-wrap',
        'guest-selected-folders', 'guest-folder-manual-input', 'guest-folder-manual-add', 'guest-folder-browser',
        'guest-tag-scope-all', 'guest-tag-scope-selected', 'guest-tag-picker-wrap',
        'guest-selected-tags', 'guest-tag-search-input', 'guest-tag-browser',
    ];
    const els = {};
    ids.forEach(id => { els[id] = makeMockEl(id); });

    const createdRequests = [];
    let guestsDb = [];

    const ctx = vm.createContext({
        window: {
            __CONFIG__: { AUTH_ENABLED: true, AUTH_ROLE: 'admin' },
            location: { origin: 'http://127.0.0.1:37424', pathname: '/', search: '' },
            addEventListener() {},
        },
        globalThis: {},
        document: {
            addEventListener() {},
            getElementById: (id) => els[id] || null,
            querySelectorAll: () => [],
            createElement: (tag) => makeMockEl(tag),
        },
        confirm: () => true,
        GalleryI18n: { ready: Promise.resolve(), t: (k, fb) => fb || k, format: (k) => k },
        AuthGuard: { logout: async () => {} },
        apiFetch: async (url, opts = {}) => {
            const method = (opts.method || 'GET').toUpperCase();
            const body = opts.body ? JSON.parse(opts.body) : null;
            if (url === '/api/auth/settings' && method === 'GET') {
                return { ok: true, json: async () => ({ enabled: true, username: 'admin', guest_count: guestsDb.length }) };
            }
            if (url === '/api/auth/guests' && method === 'GET') {
                return { ok: true, json: async () => ({ guests: guestsDb, auth_enabled: true }) };
            }
            if (url === '/api/auth/guests' && method === 'POST') {
                createdRequests.push(body);
                const rec = { id: 'g_1', ...body, has_password: true, session_epoch: 1 };
                guestsDb = [rec];
                return { ok: true, json: async () => ({ status: 'ok', guest: rec }) };
            }
            if (url === '/api/auth/guests/g_1/revoke' && method === 'POST') {
                return { ok: true, json: async () => ({ status: 'ok', session_epoch: 2 }) };
            }
            if (url === '/api/auth/guests/g_1' && method === 'DELETE') {
                guestsDb = [];
                return { ok: true, json: async () => ({ status: 'ok', id: 'g_1' }) };
            }
            if (url.startsWith('/api/file_tree')) {
                return { ok: true, json: async () => [] };
            }
            return { ok: false, status: 404, json: async () => ({}) };
        },
        console,
        setTimeout,
        clearTimeout,
    });
    ctx.globalThis = ctx;

    loadScript(ctx, 'static/js/auth_portal.js');
    const AuthPortal = getLexical(ctx, 'AuthPortal');
    AuthPortal.init();

    AuthPortal.switchTab('guests');
    AuthPortal.openGuestEditor(null);

    els['guest-edit-username'].value = 'visitor1';
    els['guest-edit-display-name'].value = '测试访客';
    els['guest-edit-password'].value = 'VisitorPass!1';
    els['guest-area-favorites'].checked = true;
    els['guest-cap-download'].checked = true;
    AuthPortal._addSelectedFolder('Trips\\2026\\');
    AuthPortal._addSelectedTag('user:1');
    els['guest-tag-scope-selected'].checked = true;

    await AuthPortal.saveGuest();
    assert.equal(createdRequests.length, 1);
    assert.equal(createdRequests[0].username, 'visitor1');
    assert.deepEqual(createdRequests[0].policy.allowed_folders, ['Trips/2026']);
    assert.equal(createdRequests[0].policy.tag_scope, 'selected');
    assert.deepEqual(createdRequests[0].policy.allowed_tags, ['user:1']);
    assert.equal(createdRequests[0].policy.capabilities.allow_download, true);
    assert.equal(els['auth-guest-count-badge'].textContent, '1');

    await AuthPortal.revokeGuest(guestsDb[0]);
    await AuthPortal.deleteGuest(guestsDb[0]);
    assert.equal(guestsDb.length, 0);
    assert.equal(els['auth-guest-count-badge'].textContent, '0');
});

test('Selection module is completely inert in guest mode', () => {
    const ctx = vm.createContext({
        window: { addEventListener() {} },
        document: {
            body: makeMockEl('body'),
            addEventListener() {},
            querySelectorAll: () => [],
            createElement: (tag) => makeMockEl(tag),
        },
        GuestAccess: { isGuest: () => true },
        App: { state: { selectionMode: false, selectedFiles: new Set() } },
        GalleryI18n: { t: (k) => k },
        console,
    });
    loadScript(ctx, 'static/js/selection.js');
    const Selection = getLexical(ctx, 'Selection');

    Selection.init();
    assert.equal(Selection._toolbar, null);
    Selection.activate();
    assert.equal(Selection.isActive, false);
    Selection.toggle(123, null, null);
    assert.equal(Selection.selectedIds.size, 0);
});

test('Tags renders read-only chips in guest mode without Tagify or write requests', async () => {
    const readonlyHost = makeMockEl('viewer-readonly-tags');
    const container = makeMockEl('viewer-tags-container');
    const calls = [];
    let tagifyConstructed = false;

    const ctx = vm.createContext({
        window: { addEventListener() {} },
        document: {
            addEventListener() {},
            getElementById: (id) => (id === 'viewer-readonly-tags' ? readonlyHost : null),
            createElement: (tag) => makeMockEl(tag),
        },
        GuestAccess: { isGuest: () => true },
        GalleryI18n: { apply() {}, t: (k, fb) => fb || k, format: (k) => k },
        Tagify: function () { tagifyConstructed = true; },
        apiFetch: async (url, opts = {}) => {
            calls.push({ url, method: (opts.method || 'GET').toUpperCase() });
            if (url === '/api/file_info/42') {
                return {
                    ok: true,
                    json: async () => ({
                        tags: [{ name: 'beach', display_name: '海滩' }, { name: 'summer', display_name: '夏天' }],
                    }),
                };
            }
            return { ok: false, status: 403, json: async () => ({}) };
        },
        console,
        setTimeout,
        clearTimeout,
    });
    loadScript(ctx, 'static/js/tags.js');
    const Tags = getLexical(ctx, 'Tags');

    Tags.initForFile(42, container);
    await new Promise(r => setImmediate(r));
    await Tags._addTag(42, 'hacked');
    await Tags._removeTag(42, 'beach');
    await Tags.autoTag(42);

    assert.equal(tagifyConstructed, false);
    assert.deepEqual(calls, [{ url: '/api/file_info/42', method: 'GET' }]);
    assert.equal(readonlyHost.children.length, 2);
    assert.equal(readonlyHost.children[0].textContent, '海滩');
    assert.equal(readonlyHost.children[1].textContent, '夏天');
});

test('Search hides disabled modes and skips search history in guest mode', () => {
    const options = ['filename', 'description', 'image', 'color'].map((v) => {
        const opt = makeMockEl(`opt-${v}`, { value: v });
        opt.remove = () => {
            const idx = options.indexOf(opt);
            if (idx >= 0) options.splice(idx, 1);
        };
        return opt;
    });
    const select = makeMockEl('search-type', {
        value: 'description',
        get options() { return options; },
        querySelector: (sel) => {
            const m = sel.match(/value="([^"]+)"/);
            return m ? options.find(o => o.value === m[1]) || null : null;
        },
        querySelectorAll: (sel) => (sel === 'option' ? [...options] : []),
        appendChild(opt) {
            opt.remove = () => {
                const idx = options.indexOf(opt);
                if (idx >= 0) options.splice(idx, 1);
            };
            options.push(opt);
            return opt;
        },
        insertBefore(opt, ref) {
            opt.remove = () => {
                const idx = options.indexOf(opt);
                if (idx >= 0) options.splice(idx, 1);
            };
            const idx = options.indexOf(ref);
            if (idx >= 0) options.splice(idx, 0, opt);
            else options.push(opt);
            return opt;
        },
    });
    const imgBtn = makeMockEl('btn-image-search');
    const input = makeMockEl('search-input');
    const historyCalls = [];

    const ctx = vm.createContext({
        window: { addEventListener() {} },
        document: {
            addEventListener() {},
            getElementById: (id) => {
                if (id === 'search-type') return select;
                if (id === 'btn-image-search') return imgBtn;
                if (id === 'search-input') return input;
                return null;
            },
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: (tag) => makeMockEl(tag),
        },
        GuestAccess: {
            isGuest: () => true,
            canArea: (a) => a === 'search',
            hasAnySearchMode: () => true,
            canSearchMode: (m) => m === 'filename',
        },
        GalleryI18n: { t: (k, fb) => fb || k, format: (k) => k },
        apiFetch: async (url) => { historyCalls.push(url); return { ok: true, json: async () => [] }; },
        console,
        setTimeout,
        clearTimeout,
    });
    loadScript(ctx, 'static/js/search.js');
    const Search = getLexical(ctx, 'Search');
    Search.init();

    assert.deepEqual(options.map(o => o.value), ['filename']);
    assert.equal(select.value, 'filename');
    assert.equal(imgBtn.style.display, 'none');
    assert.equal(historyCalls.length, 0);
});
