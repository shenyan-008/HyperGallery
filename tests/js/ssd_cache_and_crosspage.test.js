// PURPOSE: Verify Phase 1 frontend features: cross-page seamless viewer navigation,
//          giant-image 2K viewport proxy + seamless zoom upgrade, and SSDCacheUI / Sidebar prewarm wiring.
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const MB = 1024 * 1024;
const ROOT = path.resolve(__dirname, '../..');
const viewerSource = fs.readFileSync(path.join(ROOT, 'static/js/viewer.js'), 'utf8').replace(/\r\n/g, '\n');
const ssdUiSource = fs.readFileSync(path.join(ROOT, 'static/js/ssd_cache.js'), 'utf8').replace(/\r\n/g, '\n');
const sidebarSource = fs.readFileSync(path.join(ROOT, 'static/js/sidebar.js'), 'utf8').replace(/\r\n/g, '\n');


function makeFile(id, size = 2 * MB, w = 1920, h = 1080) {
    return {
        id,
        relative_path: `album/pic_${id}.jpg`,
        filename: `pic_${id}.jpg`,
        file_type: 'image',
        extension: '.jpg',
        size,
        width: w,
        height: h,
    };
}


test('Viewer seamlessly crosses pagination boundaries forward and backward via App.loadPageForViewer', async () => {
    const pages = {
        1: [makeFile(1), makeFile(2)],
        2: [makeFile(3), makeFile(4)],
    };
    const appState = { currentPage: 1, totalPages: 2 };
    const loadedPages = [];

    const ctx = {
        AbortController,
        App: {
            state: appState,
            async loadPageForViewer(targetPage) {
                loadedPages.push(targetPage);
                appState.currentPage = targetPage;
                return pages[targetPage] || null;
            },
        },
        GalleryI18n: { ready: Promise.resolve(), t: (_k, fb) => fb || '', apply() {}, format: () => '' },
        console,
        document: {
            addEventListener() {},
            getElementById: () => null,
            createElement: () => ({ style: {}, classList: { add() {}, remove() {} } }),
        },
        window: { addEventListener() {}, __CONFIG__: { DEFAULT_PAGE_SIZE: 200 }, location: { origin: 'http://x' } },
        localStorage: { getItem: () => null, setItem() {} },
        setTimeout,
        clearTimeout,
    };
    vm.runInNewContext(`${viewerSource}\n;globalThis.__Viewer = Viewer;`, ctx);
    const Viewer = ctx.__Viewer;
    Viewer.isOpen = true;
    Viewer.mediaArea = {
        children: [],
        querySelector: () => null,
        appendChild() {},
        classList: { add() {}, remove() {} },
    };
    Viewer.currentFileList = pages[1];
    Viewer.currentIndex = 1; // last item on page 1
    Viewer.currentFile = pages[1][1];
    Viewer._renderContent = () => {};
    Viewer._preloadSurrounding = () => {};
    Viewer._rescheduleSlideshow = () => {};
    Viewer.resetTransform = () => {};

    // Pressing next at end of page 1 crosses cleanly into page 2 index 0
    Viewer.next();
    await new Promise(r => setTimeout(r, 10));
    assert.deepEqual(loadedPages, [2]);
    assert.equal(Viewer.currentIndex, 0);
    assert.equal(Viewer.currentFile.id, 3);

    // Pressing prev at start of page 2 crosses cleanly back to page 1 last index
    Viewer.prev();
    await new Promise(r => setTimeout(r, 10));
    assert.deepEqual(loadedPages, [2, 1]);
    assert.equal(Viewer.currentIndex, 1);
    assert.equal(Viewer.currentFile.id, 2);
});


test('Giant images use 2K viewport proxy first and auto-upgrade to lossless original when zoomed >108%', () => {
    const ctx = {
        console,
        document: { addEventListener() {}, getElementById: () => null },
        window: { addEventListener() {} },
    };
    vm.runInNewContext(`${viewerSource}\n;globalThis.__Viewer = Viewer;`, ctx);
    const Viewer = ctx.__Viewer;

    // Normal photo (<12MB & <20MP) skips proxy; giant photo (>=12MB or >=20MP) uses proxy; GIF skips proxy
    assert.equal(Viewer._shouldUseViewportProxy(makeFile(1, 5 * MB, 4000, 3000)), false);
    assert.equal(Viewer._shouldUseViewportProxy(makeFile(2, 18 * MB, 4000, 3000)), true);
    assert.equal(Viewer._shouldUseViewportProxy(makeFile(3, 6 * MB, 6000, 4000)), true);
    assert.equal(Viewer._shouldUseViewportProxy({ ...makeFile(4, 20 * MB, 6000, 4000), extension: '.gif' }), false);

    // Zooming past 1.08x triggers seamless original upgrade once
    let upgraded = 0;
    Viewer.mediaEl = { style: {} };
    Viewer._updateZoomLabel = () => {};
    Viewer._viewportUpgradeFn = () => { upgraded += 1; };
    Viewer.scale = 1.05;
    Viewer._applyTransform();
    assert.equal(upgraded, 0);

    Viewer.scale = 1.25;
    Viewer._applyTransform();
    assert.equal(upgraded, 1);
    Viewer.scale = 2.0;
    Viewer._applyTransform();
    assert.equal(upgraded, 1);
});


test('SSDCacheUI syncs viewport config to Viewer and Sidebar wires folder/favorites SSD prewarm menu', () => {
    const fakeViewer = { _viewportProxyEnabled: true, _viewportMaxEdge: 2560 };
    const ctx = {
        Viewer: fakeViewer,
        console,
        document: { addEventListener() {}, getElementById: () => null },
    };
    vm.runInNewContext(`${ssdUiSource}\n;globalThis.__SSD = SSDCacheUI;`, ctx);
    ctx.__SSD._applyConfigToViewer({
        enabled: true,
        cache_viewport_enabled: true,
        viewport_max_edge: 3200,
        viewport_trigger_mb: 15,
        viewport_trigger_mp: 24,
    });
    assert.equal(fakeViewer._viewportMaxEdge, 3200);
    assert.equal(fakeViewer._viewportTriggerBytes, 15 * MB);
    assert.equal(fakeViewer._viewportTriggerPixels, 24_000_000);

    assert.ok(sidebarSource.includes('_showFolderContextMenu'));
    assert.ok(sidebarSource.includes('SSDCacheUI.startPrewarm'));
});
