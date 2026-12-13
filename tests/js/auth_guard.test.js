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

test('AuthGuard handles 401 single-flight, stops pollers, and redirects with next=', async () => {
    const assigned = [];
    const dispatched = [];
    let stoppedPollers = 0;

    const fakeWindow = {
        __CONFIG__: { AUTH_ENABLED: true, DEFAULT_PAGE_SIZE: 200 },
        location: {
            origin: 'http://127.0.0.1:37424',
            pathname: '/',
            search: '?page=2&folder=trip',
            assign(url) { assigned.push(url); },
        },
        dispatchEvent(ev) { dispatched.push(ev.type); },
        addEventListener() {},
        fetch: async () => ({ status: 401, ok: false }),
    };

    const ctx = vm.createContext({
        window: fakeWindow,
        globalThis: {},
        document: {
            addEventListener() {},
            getElementById() { return null; },
            querySelectorAll() { return []; },
        },
        localStorage: { getItem: () => null, setItem() {} },
        CustomEvent: class CustomEvent { constructor(type) { this.type = type; } },
        URL,
        URLSearchParams,
        console,
        setTimeout,
        clearTimeout,
        requestAnimationFrame: fn => fn(),
        UpdateManager: { _stopPoll() { stoppedPollers += 1; } },
        BatchDesc: { _stopPolling() { stoppedPollers += 1; } },
        BatchTag: { _stopPolling() { stoppedPollers += 1; } },
        Faces: { _stopScanPolling() { stoppedPollers += 1; } },
        Viewer: { _clearDescriptionPoll() { stoppedPollers += 1; } },
        Sidebar: {},
    });
    ctx.fetch = (...args) => fakeWindow.fetch(...args);
    ctx.globalThis = ctx;

    loadScript(ctx, 'static/js/app.js');
    const { AuthGuard, UpdateManager } = getLexical(ctx, '{ AuthGuard, UpdateManager }');
    UpdateManager._stopRequested = false;
    AuthGuard._installFetchInterceptor();

    // Two concurrent 401s must redirect only once
    await Promise.all([
        ctx.apiFetch('/api/gallery?page=1'),
        fakeWindow.fetch('/api/timeline'),
    ]);

    assert.equal(assigned.length, 1);
    assert.equal(assigned[0], '/login?next=%2F%3Fpage%3D2%26folder%3Dtrip');
    assert.deepEqual(dispatched, ['gallery:auth-expired']);
    assert.equal(UpdateManager._stopRequested, true);
    assert.equal(stoppedPollers, 4);
});

test('Gallery._fetchThumbBatch aborts without 24-image fallback storm on 401', async () => {
    let authCalls = 0;
    const img1 = { isConnected: true, dataset: { src: '/api/thumbnail/a.jpg' }, src: '' };
    const img2 = { isConnected: true, dataset: { src: '/api/thumbnail/b.jpg' }, src: '' };

    const ctx = vm.createContext({
        window: { addEventListener() {}, innerWidth: 1280, innerHeight: 800 },
        document: { addEventListener() {}, getElementById() { return null; } },
        AuthGuard: { handleUnauthorized() { authCalls += 1; } },
        fetch: async () => ({ status: 401, ok: false }),
        GalleryI18n: { t: (_k, f) => f || '' },
        URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
        console,
        setTimeout,
        clearTimeout,
    });

    loadScript(ctx, 'static/js/gallery.js');
    const Gallery = getLexical(ctx, 'Gallery');
    Gallery._thumbQueue = ['c.jpg'];
    Gallery._thumbPending.set('a.jpg', [img1]);
    Gallery._thumbPending.set('b.jpg', [img2]);

    await Gallery._fetchThumbBatch(['a.jpg', 'b.jpg']);

    assert.equal(authCalls, 1);
    assert.equal(img1.src, '');
    assert.equal(img2.src, '');
    assert.equal(Gallery._thumbQueue.length, 0);
    assert.equal(Gallery._thumbPending.size, 0);
});

test('AuthGuard.logout revokes caches, posts /api/auth/logout, and redirects to /login', async () => {
    const calls = [];
    const revoked = [];
    const assigned = [];
    let tagCleared = false;

    const fakeWindow = {
        __CONFIG__: { AUTH_ENABLED: true },
        location: { origin: 'http://127.0.0.1:37424', pathname: '/', search: '', assign(u) { assigned.push(u); } },
        addEventListener() {},
        fetch: async (url, opts) => {
            calls.push({ url, method: opts && opts.method, csrf: opts && opts.headers && opts.headers['X-Requested-With'] });
            return { status: 200, ok: true };
        },
    };

    const ctx = vm.createContext({
        window: fakeWindow,
        globalThis: {},
        document: { addEventListener() {}, getElementById() { return null; }, querySelectorAll() { return []; } },
        localStorage: { getItem: () => null, setItem() {} },
        URL: { revokeObjectURL(u) { revoked.push(u); } },
        URLSearchParams,
        console,
        setTimeout,
        clearTimeout,
        Gallery: { _thumbUrlCache: new Map([['a.jpg', 'blob:thumb1']]) },
        Viewer: { _imageCache: new Map([['a', {}]]), _releaseOriginalObjectUrl() {} },
    });
    ctx.fetch = (...args) => fakeWindow.fetch(...args);
    ctx.globalThis = ctx;
    ctx.__AISmartTagCatalogStore = { clear() { tagCleared = true; } };

    loadScript(ctx, 'static/js/app.js');
    const { AuthGuard, App } = getLexical(ctx, '{ AuthGuard, App }');
    App._pageCache.set('k', { files: [] });
    await AuthGuard.logout();

    assert.deepEqual(revoked, ['blob:thumb1']);
    assert.equal(ctx.Gallery._thumbUrlCache.size, 0);
    assert.equal(ctx.Viewer._imageCache.size, 0);
    assert.equal(App._pageCache.size, 0);
    assert.equal(tagCleared, true);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/api/auth/logout');
    assert.equal(calls[0].method, 'POST');
    assert.equal(calls[0].csrf, 'XMLHttpRequest');
    assert.deepEqual(assigned, ['/login']);
});

test('AuthPortal hot-enables login protection, updates pinned top-bar, and revokes other devices', async () => {
    const elements = {};
    function makeEl(id, extra = {}) {
        const classes = new Set();
        const listeners = {};
        const el = {
            id,
            hidden: false,
            disabled: false,
            checked: false,
            value: '',
            textContent: '',
            type: 'text',
            placeholder: '',
            dataset: {},
            className: '',
            classList: {
                toggle(name, force) {
                    if (force === undefined) {
                        if (classes.has(name)) classes.delete(name); else classes.add(name);
                    } else if (force) classes.add(name); else classes.delete(name);
                },
                contains(name) { return classes.has(name); },
            },
            addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
            dispatch(type, ev = {}) { (listeners[type] || []).forEach(fn => fn(ev)); },
            ...extra,
        };
        elements[id] = el;
        return el;
    }

    makeEl('btn-auth-portal');
    makeEl('auth-portal-dot');
    makeEl('auth-portal-label');
    makeEl('btn-logout', { hidden: true });
    makeEl('auth-settings-modal', { hidden: true });
    makeEl('auth-modal-close');
    makeEl('auth-modal-backdrop');
    makeEl('auth-settings-form');
    makeEl('auth-status-card');
    makeEl('auth-modal-status-dot');
    makeEl('auth-modal-status-text');
    makeEl('auth-modal-status-meta', { hidden: true });
    makeEl('auth-env-locked-banner', { hidden: true });
    makeEl('auth-portal-url-code');
    makeEl('auth-set-enabled', { checked: false });
    makeEl('auth-set-username', { value: 'admin' });
    makeEl('auth-current-pw-field', { hidden: true });
    makeEl('auth-set-current-password', { value: '' });
    makeEl('auth-set-new-password', { value: '', type: 'password' });
    makeEl('auth-set-confirm-password', { value: '', type: 'password' });
    makeEl('auth-strength-wrap', { hidden: true });
    makeEl('auth-strength-fill');
    makeEl('auth-strength-text');
    makeEl('auth-set-ttl-hours', { value: '168' });
    makeEl('auth-set-allow-public-ip', { checked: false, disabled: true });
    makeEl('auth-public-switch-row');
    makeEl('auth-settings-feedback', { hidden: true });
    makeEl('auth-set-save');
    makeEl('auth-set-revoke-all', { hidden: true });
    makeEl('auth-set-lock-now', { hidden: true });
    makeEl('auth-copy-url-btn');

    const apiCalls = [];
    const fakeWindow = {
        __CONFIG__: { AUTH_ENABLED: false },
        location: { origin: 'http://127.0.0.1:37424', pathname: '/', search: '' },
        addEventListener() {},
    };

    const ctx = vm.createContext({
        window: fakeWindow,
        globalThis: {},
        document: {
            addEventListener() {},
            getElementById: (id) => elements[id] || null,
            querySelectorAll: () => [],
        },
        navigator: { clipboard: { writeText: async () => {} } },
        GalleryI18n: {
            ready: Promise.resolve(),
            t: (k) => k,
            format: (k, p) => `${k}:${JSON.stringify(p || {})}`,
        },
        AuthGuard: { logout: async () => {} },
        apiFetch: async (url, opts = {}) => {
            apiCalls.push({ url, method: opts.method, body: opts.body ? JSON.parse(opts.body) : null });
            if (url === '/api/auth/settings' && opts.method === 'GET') {
                return {
                    ok: true,
                    json: async () => ({
                        enabled: false, username: 'admin', has_password: false,
                        session_ttl_hours: 168, allow_public_ip: false,
                        env_locked: false, env_locked_fields: [],
                    }),
                };
            }
            if (url === '/api/auth/settings' && opts.method === 'POST') {
                return {
                    ok: true,
                    json: async () => ({
                        status: 'ok', enabled: true, username: 'owner', has_password: true,
                        session_ttl_hours: 72, allow_public_ip: true, current_user: 'owner',
                        env_locked: false, env_locked_fields: [],
                    }),
                };
            }
            if (url === '/api/auth/revoke-all' && opts.method === 'POST') {
                return { ok: true, json: async () => ({ status: 'ok', session_epoch: 2 }) };
            }
            return { ok: false, json: async () => ({}) };
        },
        setTimeout,
        clearTimeout,
        console,
    });
    ctx.globalThis = ctx;
    loadScript(ctx, 'static/js/auth_portal.js');
    const AuthPortal = getLexical(ctx, 'AuthPortal');
    AuthPortal.init();

    await AuthPortal.openModal();
    assert.equal(elements['auth-settings-modal'].hidden, false);
    assert.equal(elements['auth-portal-url-code'].textContent, 'http://127.0.0.1:37424/login');

    // Password mismatch rejected client-side before POST
    elements['auth-set-enabled'].checked = true;
    elements['auth-set-username'].value = 'owner';
    elements['auth-set-new-password'].value = 'StrongPass!1';
    elements['auth-set-confirm-password'].value = 'Mismatch!1';
    await AuthPortal.saveSettings();
    assert.equal(elements['auth-settings-feedback'].textContent, 'auth.err_password_mismatch');

    // Matching password saves, flips top-bar badge to protected, reveals logout button
    elements['auth-set-confirm-password'].value = 'StrongPass!1';
    elements['auth-set-ttl-hours'].value = '72';
    elements['auth-set-allow-public-ip'].checked = true;
    await AuthPortal.saveSettings();

    assert.equal(fakeWindow.__CONFIG__.AUTH_ENABLED, true);
    assert.equal(elements['btn-auth-portal'].classList.contains('is-protected'), true);
    assert.equal(elements['auth-portal-label'].textContent, 'owner');
    assert.equal(elements['btn-logout'].hidden, false);
    assert.equal(elements['auth-set-revoke-all'].hidden, false);

    // Revoke all other devices works
    await AuthPortal.revokeAllOtherSessions();
    assert.equal(elements['auth-settings-feedback'].textContent, 'auth.revoke_all_success');
    assert.ok(apiCalls.some(c => c.url === '/api/auth/revoke-all' && c.method === 'POST'));
});
