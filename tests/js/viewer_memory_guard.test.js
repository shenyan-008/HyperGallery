'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');
const viewerSource = fs.readFileSync(path.join(ROOT, 'static/js/viewer.js'), 'utf8');
const gallerySource = fs.readFileSync(path.join(ROOT, 'static/js/gallery.js'), 'utf8');

test('Viewer tightens image cache budget on <=8GB device and evicts cache when tab stays hidden', () => {
    const docListeners = {};
    const timers = new Map();
    let nextTimerId = 1;

    const doc = {
        hidden: false,
        addEventListener(type, fn) {
            (docListeners[type] = docListeners[type] || []).push(fn);
        },
        getElementById() { return null; },
    };

    const ctx = {
        console,
        navigator: { deviceMemory: 8 },
        document: doc,
        window: { addEventListener() {} },
        setTimeout(fn, delay) {
            const id = nextTimerId++;
            timers.set(id, { fn, delay });
            return id;
        },
        clearTimeout(id) {
            timers.delete(id);
        },
    };

    vm.runInNewContext(`${viewerSource}\nthis.Viewer = Viewer;`, ctx);
    const Viewer = ctx.Viewer;

    Viewer._applyDeviceMemoryBudget();
    assert.equal(Viewer._imageCacheMaxBytes, 128 * 1024 * 1024);
    assert.equal(Viewer._imageCacheMaxEntries, 12);

    Viewer._bindMemoryGuard();
    Viewer._imageCache.set('a.jpg', { img: {}, bytes: 20 * 1024 * 1024 });
    Viewer._imageCacheBytes = 20 * 1024 * 1024;

    // Tab hidden -> schedules 30s eviction; returning visible before timeout cancels eviction
    doc.hidden = true;
    docListeners.visibilitychange.forEach(fn => fn());
    assert.equal(timers.size, 1);

    doc.hidden = false;
    docListeners.visibilitychange.forEach(fn => fn());
    assert.equal(timers.size, 0);
    assert.equal(Viewer._imageCache.size, 1);

    // Tab hidden and timer fires -> cache evicted cleanly
    doc.hidden = true;
    docListeners.visibilitychange.forEach(fn => fn());
    const pending = Array.from(timers.values())[0];
    assert.equal(pending.delay, 30000);
    pending.fn();

    assert.equal(Viewer._imageCache.size, 0);
    assert.equal(Viewer._imageCacheBytes, 0);
});

test('Gallery adapts THUMB_CACHE_MAX to 800 on <=8GB devices and 2000 on high-memory hosts', () => {
    const lowCtx = { console, navigator: { deviceMemory: 8 }, window: { addEventListener() {} } };
    vm.runInNewContext(`${gallerySource}\nthis.Gallery = Gallery;`, lowCtx);
    assert.equal(lowCtx.Gallery.THUMB_CACHE_MAX, 800);

    const highCtx = { console, navigator: { deviceMemory: 32 }, window: { addEventListener() {} } };
    vm.runInNewContext(`${gallerySource}\nthis.Gallery = Gallery;`, highCtx);
    assert.equal(highCtx.Gallery.THUMB_CACHE_MAX, 2000);
});

test('Viewer._previewUrlFor reuses Gallery in-memory blob cache and _preparePreviewEl times out instead of hanging', async () => {
    const ctx = {
        console,
        setTimeout,
        clearTimeout,
        Gallery: {
            _thumbCacheGet(rel) {
                return rel === 'M\\a.jpg' ? 'blob:http://127.0.0.1/cached-thumb' : undefined;
            },
        },
        document: {
            addEventListener() {},
            createElement() {
                return {
                    style: {},
                    decode() {
                        // Simulate a hung network thumbnail decode
                        return new Promise(() => {});
                    },
                };
            },
        },
    };

    vm.runInNewContext(`${viewerSource}\nthis.Viewer = Viewer;`, ctx);
    const Viewer = ctx.Viewer;

    // 1. Reuses Gallery._thumbCacheGet blob URL directly (zero extra network round-trip)
    assert.equal(
        Viewer._previewUrlFor({ relative_path: 'M\\a.jpg' }),
        'blob:http://127.0.0.1/cached-thumb',
    );
    // 2. Falls back to /api/thumbnail/... when uncached
    assert.equal(
        Viewer._previewUrlFor({ relative_path: 'M\\uncached.jpg' }),
        '/api/thumbnail/M/uncached.jpg',
    );

    // 3. Stalled decode returns null within timeout instead of freezing modal visibility
    Viewer._previewDecodeTimeoutMs = 20;
    Viewer._fitToDimensions = () => {};
    const t0 = Date.now();
    const el = await Viewer._preparePreviewEl({ relative_path: 'M\\uncached.jpg', width: 800, height: 600 });
    const elapsed = Date.now() - t0;
    assert.equal(el, null);
    assert.ok(elapsed < 200, `Expected timeout <200ms, got ${elapsed}ms`);
});

test('Viewer middle-click shows 100%, middle-drag pans, and right-click resets rotation for both image and video', () => {
    const mediaListeners = {};
    const docListeners = {};

    const mediaArea = {
        style: {},
        addEventListener(type, fn) {
            (mediaListeners[type] = mediaListeners[type] || []).push(fn);
        },
    };
    const doc = {
        addEventListener(type, fn) {
            (docListeners[type] = docListeners[type] || []).push(fn);
        },
        getElementById() { return null; },
    };

    const ctx = {
        console,
        document: doc,
        window: { addEventListener() {} },
    };
    vm.runInNewContext(`${viewerSource}\nthis.Viewer = Viewer;`, ctx);
    const Viewer = ctx.Viewer;
    Viewer.mediaArea = mediaArea;
    Viewer.isOpen = true;
    Viewer._bindEvents();

    for (const tag of ['IMG', 'VIDEO']) {
        const mediaEl = { tagName: tag, style: {}, closest: () => null };
        Viewer.mediaEl = mediaEl;
        Viewer.zoomLabel = { textContent: '' };
        Viewer._rasterBase = 0.25; // e.g. 4K media fitted to 25% of viewport
        Viewer.scale = 1;
        Viewer.translateX = 30;
        Viewer.translateY = -20;
        Viewer.rotation = 90;

        // 1. Middle-button click -> 100% actual pixels (scale = 1 / 0.25 = 4)
        let prevented = false;
        mediaListeners.mousedown.forEach(fn => fn({
            button: 1, clientX: 200, clientY: 200, target: mediaEl,
            preventDefault() { prevented = true; },
        }));
        assert.equal(prevented, true);
        docListeners.mouseup.forEach(fn => fn({ button: 1, clientX: 201, clientY: 200, target: mediaEl }));
        assert.equal(Viewer.scale, 4);
        assert.equal(Viewer.zoomLabel.textContent, '100%');
        assert.equal(Viewer.translateX, 0);
        assert.equal(Viewer.translateY, 0);
        assert.equal(Viewer.rotation, 90); // rotation preserved

        // 2. Middle-button press & drag -> pans like left button, does NOT reset scale/position
        Viewer.scale = 2;
        mediaListeners.mousedown.forEach(fn => fn({
            button: 1, clientX: 100, clientY: 100, target: mediaEl,
            preventDefault() {},
        }));
        assert.equal(Viewer.isDragging, true);
        docListeners.mousemove.forEach(fn => fn({ clientX: 160, clientY: 145 }));
        docListeners.mouseup.forEach(fn => fn({ button: 1, clientX: 160, clientY: 145, target: mediaEl }));
        assert.equal(Viewer.isDragging, false);
        assert.equal(Viewer.scale, 2); // did NOT jump to 100%
        assert.equal(Viewer.translateX, 60);
        assert.equal(Viewer.translateY, 45);

        // 3. Right-click -> resets rotation to 0° and prevents native contextmenu
        let ctxPrevented = false;
        mediaListeners.contextmenu.forEach(fn => fn({
            target: mediaEl,
            preventDefault() { ctxPrevented = true; },
        }));
        assert.equal(ctxPrevented, true);
        mediaListeners.mousedown.forEach(fn => fn({
            button: 2, clientX: 200, clientY: 200, target: mediaEl,
            preventDefault() {},
        }));
        docListeners.mouseup.forEach(fn => fn({ button: 2, clientX: 200, clientY: 200, target: mediaEl }));
        assert.equal(Viewer.rotation, 0);
        assert.equal(Viewer.scale, 2);
        assert.equal(Viewer.translateX, 60);
    }
});
