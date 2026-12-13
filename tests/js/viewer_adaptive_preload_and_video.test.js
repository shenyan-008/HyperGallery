// PURPOSE: Verify directional adaptive preload, AbortController cancellation, hover-intent in-flight coalescing,
//          fast-switch debounce, and video player stream disconnect / lazy sprite generation.
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const MB = 1024 * 1024;
const ROOT = path.resolve(__dirname, '../..');
const viewerSource = fs.readFileSync(path.join(ROOT, 'static/js/viewer.js'), 'utf8').replace(/\r\n/g, '\n');
const videoPlayerSource = fs.readFileSync(path.join(ROOT, 'static/js/video_player.js'), 'utf8').replace(/\r\n/g, '\n');
const gallerySource = fs.readFileSync(path.join(ROOT, 'static/js/gallery.js'), 'utf8').replace(/\r\n/g, '\n');


function makeFile(index, size, type = 'image', ext = null) {
    const extension = ext || (type === 'video' ? '.mp4' : '.jpg');
    return {
        id: index + 1,
        relative_path: `dir/file_${index}${extension}`,
        filename: `file_${index}${extension}`,
        file_type: type,
        extension,
        size,
        width: 1920,
        height: 1080,
    };
}


const flushMicrotasks = async (rounds = 200) => {
    for (let i = 0; i < rounds; i += 1) await Promise.resolve();
};


function createViewerHarness(opts = {}) {
    const fileRequests = [];
    const prewarmRequests = [];
    const abortedUrls = [];
    const deferredFetches = [];
    let fetchSeq = 0;

    class FakeImage {
        constructor() {
            this.tagName = 'IMG';
            this.complete = false;
            this.naturalWidth = 1920;
            this.naturalHeight = 1080;
            this.style = {};
            this.classList = { add() {}, remove() {} };
            this.listeners = {};
        }
        addEventListener(type, fn) {
            (this.listeners[type] = this.listeners[type] || []).push(fn);
        }
        decode() {
            this.complete = true;
            return Promise.resolve();
        }
    }

    const fakeFetch = async (url, init = {}) => {
        const strUrl = String(url);
        const signal = init && init.signal;
        if (signal) {
            signal.addEventListener('abort', () => abortedUrls.push(strUrl), { once: true });
        }

        if (strUrl === '/api/media/prewarm') {
            prewarmRequests.push(JSON.parse(init.body || '{}'));
            return { ok: true, status: 200, json: async () => ({ status: 'scheduled' }) };
        }

        if (strUrl.startsWith('/api/file/')) {
            fileRequests.push({ url: strUrl, signal });
            if (opts.holdFetch) {
                let release;
                const gate = new Promise((resolve, reject) => {
                    release = resolve;
                    if (signal) {
                        signal.addEventListener('abort', () => {
                            const err = new Error('Aborted');
                            err.name = 'AbortError';
                            reject(err);
                        }, { once: true });
                    }
                });
                deferredFetches.push({ url: strUrl, release, signal });
                await gate;
            } else {
                await Promise.resolve();
            }
            if (signal && signal.aborted) {
                const err = new Error('Aborted');
                err.name = 'AbortError';
                throw err;
            }
            const payload = new Uint8Array(opts.payloadBytes || 3);
            const headersMap = {
                'Content-Length': String(payload.length),
                'Content-Type': 'image/jpeg',
                'X-IO-Load': opts.ioLoadHeader || 'idle',
            };
            return {
                ok: true,
                status: 200,
                headers: { get: name => headersMap[name] || null },
                body: {
                    getReader() {
                        let done = false;
                        return {
                            cancel: async () => {},
                            read: async () => {
                                if (signal && signal.aborted) {
                                    const err = new Error('Aborted');
                                    err.name = 'AbortError';
                                    throw err;
                                }
                                if (done) return { done: true };
                                done = true;
                                return { done: false, value: payload };
                            },
                        };
                    },
                },
            };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    };

    const makeEl = (tag) => ({
        tagName: String(tag || 'DIV').toUpperCase(),
        style: {},
        children: [],
        dataset: {},
        classList: {
            _set: new Set(),
            add(c) { this._set.add(c); },
            remove(c) { this._set.delete(c); },
            contains(c) { return this._set.has(c); },
        },
        appendChild(child) { this.children.push(child); child.parentNode = this; return child; },
        remove() { this.parentNode = null; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        addEventListener() {},
        getBoundingClientRect: () => ({ width: 1200, height: 800 }),
    });

    const context = {
        AbortController,
        App: { state: {} },
        GalleryI18n: { ready: Promise.resolve(), t: (_k, fb) => fb || '', apply() {}, format: () => '' },
        URLSearchParams,
        URL: {
            createObjectURL: () => `blob:fake-${++fetchSeq}`,
            revokeObjectURL() {},
        },
        Blob: class { constructor(parts) { this.parts = parts; } },
        navigator: opts.navigator || { deviceMemory: 16 },
        console,
        document: {
            addEventListener() {},
            getElementById: () => null,
            querySelectorAll: () => [],
            createElement: (tag) => (tag === 'img' ? new FakeImage() : makeEl(tag)),
        },
        window: { addEventListener() {}, __CONFIG__: { DEFAULT_PAGE_SIZE: 200 }, location: { origin: 'http://x' } },
        localStorage: { getItem: () => null, setItem() {} },
        sessionStorage: { _m: new Map(), getItem(k) { return this._m.get(k) || null; }, setItem(k, v) { this._m.set(k, v); } },
        setTimeout,
        clearTimeout,
        requestAnimationFrame: cb => cb(),
        fetch: fakeFetch,
        Image: FakeImage,
    };

    vm.runInNewContext(`${viewerSource}\n;globalThis.__Viewer = Viewer;`, context);
    const Viewer = context.__Viewer;
    Viewer.mediaEl = { tagName: 'IMG', complete: true, style: {}, addEventListener() {} };
    return { Viewer, fileRequests, prewarmRequests, abortedUrls, deferredFetches, makeEl };
}


test('directional prefetch concentrates IO budget ahead of navigation direction', async () => {
    const { Viewer, fileRequests } = createViewerHarness();
    Viewer.currentFileList = Array.from({ length: 10 }, (_, i) => makeFile(i, 4 * MB));
    Viewer.currentIndex = 4;
    Viewer.currentFile = Viewer.currentFileList[4];

    // Forward direction (+1): +1, +2, +3, +4, then -1
    Viewer._navDirection = 1;
    Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.deepEqual(
        fileRequests.map(r => r.url.split('/').pop()),
        ['file_5.jpg', 'file_6.jpg', 'file_7.jpg', 'file_8.jpg', 'file_3.jpg'],
    );

    // Backward direction (-1): -1, -2, -3, -4, then +1
    fileRequests.length = 0;
    Viewer._clearImageCache();
    Viewer._navDirection = -1;
    Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.deepEqual(
        fileRequests.map(r => r.url.split('/').pop()),
        ['file_3.jpg', 'file_2.jpg', 'file_1.jpg', 'file_0.jpg', 'file_5.jpg'],
    );
});


test('adaptive profile scales down on server X-IO-Load busy/heavy, slow throughput, and saveData', async () => {
    // 1. Server busy -> balanced (+2 forward, -1 backward, <=16MB)
    const busyH = createViewerHarness();
    busyH.Viewer.currentFileList = [
        makeFile(0, 4 * MB), makeFile(1, 4 * MB), makeFile(2, 4 * MB),
        makeFile(3, 18 * MB), // skipped in balanced (>16MB)
        makeFile(4, 4 * MB), makeFile(5, 4 * MB),
    ];
    busyH.Viewer.currentIndex = 2;
    busyH.Viewer.currentFile = busyH.Viewer.currentFileList[2];
    busyH.Viewer._navDirection = 1;
    busyH.Viewer._recordTransferSample(0, 0, 'busy');
    busyH.Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.deepEqual(
        busyH.fileRequests.map(r => r.url.split('/').pop()),
        ['file_4.jpg', 'file_1.jpg'],
    );

    // 2. Server heavy -> conservative (only +1 forward, 0 backward, <=10MB)
    const heavyH = createViewerHarness();
    heavyH.Viewer.currentFileList = Array.from({ length: 8 }, (_, i) => makeFile(i, 4 * MB));
    heavyH.Viewer.currentIndex = 3;
    heavyH.Viewer.currentFile = heavyH.Viewer.currentFileList[3];
    heavyH.Viewer._navDirection = 1;
    heavyH.Viewer._recordTransferSample(0, 0, 'heavy');
    heavyH.Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.deepEqual(
        heavyH.fileRequests.map(r => r.url.split('/').pop()),
        ['file_4.jpg'],
    );

    // 3. saveData -> paused (zero prefetch requests)
    const saveH = createViewerHarness({ navigator: { deviceMemory: 16, connection: { saveData: true } } });
    saveH.Viewer.currentFileList = Array.from({ length: 8 }, (_, i) => makeFile(i, 4 * MB));
    saveH.Viewer.currentIndex = 3;
    saveH.Viewer.currentFile = saveH.Viewer.currentFileList[3];
    saveH.Viewer._navDirection = 1;
    saveH.Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.equal(saveH.fileRequests.length, 0);
});


test('preload skips video files as images and only OS-prewarms adjacent native MP4/WebM', async () => {
    const { Viewer, fileRequests, prewarmRequests } = createViewerHarness();
    Viewer.currentFileList = [
        makeFile(0, 4 * MB, 'image'),
        makeFile(1, 10 * MB, 'video', '.mp4'),  // adjacent native video -> prewarm, NOT /api/file
        makeFile(2, 10 * MB, 'video', '.mkv'),  // transcode video -> neither /api/file nor prewarm
        makeFile(3, 4 * MB, 'image'),
    ];
    Viewer.currentIndex = 0;
    Viewer.currentFile = Viewer.currentFileList[0];
    Viewer._navDirection = 1;
    Viewer._preloadSurrounding();
    await flushMicrotasks();

    assert.deepEqual(fileRequests.map(r => r.url.split('/').pop()), ['file_3.jpg']);
    assert.deepEqual(prewarmRequests, [{ relative_path: 'dir/file_1.mp4' }]);
});


test('hover intent is single-flight abortable and seamlessly coalesces when viewer opens the same file', async () => {
    const { Viewer, fileRequests, abortedUrls, deferredFetches } = createViewerHarness({ holdFetch: true });
    const f1 = makeFile(1, 5 * MB);
    const f2 = makeFile(2, 5 * MB);

    // Hover f1 -> starts fetch #1
    Viewer.prefetchOnIntent(f1);
    assert.equal(fileRequests.length, 1);

    // Hover f2 before f1 finishes -> immediately aborts f1, starts f2
    Viewer.prefetchOnIntent(f2);
    assert.equal(fileRequests.length, 2);
    assert.ok(abortedUrls.some(u => u.endsWith('file_1.jpg')));

    // Viewer claims in-flight prefetch for f2 -> MUST NOT abort f2, returns the live promise
    const claimed = Viewer._takeInflightPrefetch(f2.relative_path);
    assert.ok(claimed && claimed.promise);
    assert.equal(abortedUrls.some(u => u.endsWith('file_2.jpg')), false);

    // Finish f2 download -> lands in _imageCache with zero duplicate fetch
    deferredFetches[1].release();
    await claimed.promise;
    assert.equal(fileRequests.length, 2);
    assert.ok(Viewer._getCachedImage(f2));
});


test('fast video switching debounces intermediate videos and includes sid on mounted video', async () => {
    const { Viewer, makeEl } = createViewerHarness();
    const mountedVideos = [];
    const mediaArea = makeEl('div');
    Viewer.mediaArea = mediaArea;
    Viewer.isOpen = true;
    Viewer._renderInfoBar = () => {};
    Viewer._createZoomLabel = () => {};
    Viewer._renderSidebarPanels = () => {};
    Viewer._updateAmbilight = () => {};
    Viewer._preparePreviewEl = async () => null;
    Viewer._videoFastSwitchDebounceMs = 40;
    Viewer._videoFastSwitchIntervalMs = 500;

    // Intercept created video elements
    const origCreate = Viewer._buildVideoUrl.bind(Viewer);
    Viewer._buildVideoUrl = (rel) => {
        const u = origCreate(rel);
        mountedVideos.push(u);
        return u;
    };

    Viewer.currentFileList = [
        makeFile(0, 20 * MB, 'video', '.mp4'),
        makeFile(1, 20 * MB, 'video', '.mp4'),
        makeFile(2, 20 * MB, 'video', '.mp4'),
        makeFile(3, 20 * MB, 'video', '.mp4'),
    ];
    Viewer.currentIndex = 0;
    Viewer.currentFile = Viewer.currentFileList[0];
    Viewer._lastNavAt = Date.now(); // simulate recent nav -> fast switching active

    // Rapidly press next 3 times
    Viewer.next();
    Viewer.next();
    Viewer.next();
    await flushMicrotasks(20);
    // Intermediate videos 1 and 2 must NOT have mounted or requested streams
    assert.equal(mountedVideos.length, 0);

    // Wait past debounce window -> only final video 3 mounts, with sid query param
    await new Promise(r => setTimeout(r, 80));
    assert.equal(mountedVideos.length, 1);
    assert.match(mountedVideos[0], /\/api\/video\/dir\/file_3\.mp4\?sid=/);
});


test('VideoPlayer lazy-loads sprite sheet and forcibly disconnects video stream on unmount', async () => {
    const fetchedUrls = [];
    const timers = new Map();
    let timerId = 1;

    const makeEl = () => {
        const listeners = {};
        return {
            style: {},
            dataset: {},
            innerHTML: '',
            textContent: '',
            hidden: false,
            value: '1',
            children: [],
            listeners,
            classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
            appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
            removeChild(c) { c.parentNode = null; },
            querySelector() { return makeEl(); },
            querySelectorAll() { return []; },
            addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
            removeEventListener(ev, fn) {
                if (listeners[ev]) listeners[ev] = listeners[ev].filter(f => f !== fn);
            },
        };
    };

    const progressWrap = makeEl();
    const shell = makeEl();
    shell.querySelector = (sel) => {
        if (sel === '.vp-progress-wrap') return progressWrap;
        return makeEl();
    };

    const videoOps = [];
    const video = makeEl();
    video.duration = 120;
    video.currentTime = 15;
    video.paused = false;
    video.volume = 1;
    video.muted = false;
    video.pause = () => videoOps.push('pause');
    video.removeAttribute = (k) => videoOps.push(`removeAttribute:${k}`);
    video.load = () => videoOps.push('load');

    const container = makeEl();
    const ctx = {
        AbortController,
        console,
        localStorage: { getItem: () => null, setItem() {} },
        document: {
            addEventListener() {},
            removeEventListener() {},
            createElement: () => shell,
        },
        fetch: async (url) => {
            fetchedUrls.push(String(url));
            return { ok: true, status: 200, json: async () => ({ available: false, qualities: [], subtitles: [] }) };
        },
        setTimeout(fn, delay) {
            const id = timerId++;
            timers.set(id, { fn, delay });
            return id;
        },
        clearTimeout(id) { timers.delete(id); },
        setInterval: () => 999,
        clearInterval() {},
        Image: class {},
    };

    vm.runInNewContext(`${videoPlayerSource}\n;globalThis.__VP = VideoPlayer;`, ctx);
    const VP = ctx.__VP;

    VP.mount(container, video, makeFile(9, 50 * MB, 'video', '.mkv'), { sessionId: 'tab-xyz' });
    // At 0ms: video-meta is fetched, sprite-meta MUST NOT be fetched yet
    assert.ok(fetchedUrls.some(u => u.includes('/api/video-meta/')));
    assert.equal(fetchedUrls.some(u => u.includes('/api/video-sprite-meta/')), false);

    // Unmounting before 2.5s cancels sprite delay timer AND disconnects <video> stream
    VP.unmount();
    assert.equal(timers.size, 0, 'sprite delay timer must be cleared on unmount');
    assert.ok(videoOps.includes('pause'));
    assert.ok(videoOps.includes('removeAttribute:src'));
    assert.equal(video.src, '');
    assert.ok(videoOps.includes('load'));

    // Re-mount and hover progress bar -> sprite triggers on demand (once)
    fetchedUrls.length = 0;
    VP.mount(container, video, makeFile(9, 50 * MB, 'video', '.mkv'), { sessionId: 'tab-xyz' });
    assert.equal(fetchedUrls.some(u => u.includes('/api/video-sprite-meta/')), false);
    (progressWrap.listeners.pointerenter || []).forEach(fn => fn());
    assert.equal(fetchedUrls.filter(u => u.includes('/api/video-sprite-meta/')).length, 1);

    // Switching quality passes sid so backend kills prior transcode immediately
    VP._loadStreamAt(VP._state, '720p', 30, true);
    assert.match(video.src, /\/api\/video-stream\/dir\/file_9\.mkv\?q=720p&start=30\.00&sid=tab-xyz$/);
    VP.unmount();
});


test('Gallery wires hover intent and pointerdown hooks for image cards only', () => {
    assert.ok(gallerySource.includes('HOVER_INTENT_DELAY_MS: 150'));
    assert.ok(gallerySource.includes("if (file.file_type !== 'video')"));
    assert.ok(gallerySource.includes("item.addEventListener('pointerenter'"));
    assert.ok(gallerySource.includes("item.addEventListener('pointerdown'"));
    assert.ok(gallerySource.includes('Viewer.prefetchOnIntent(file)'));
});


test('16MP DSLR images fit desktop cache, <=8GB tightens back to 50MB, and giant rasters skip wasted prefetch', async () => {
    const desk = createViewerHarness({ navigator: { deviceMemory: 32 } });
    desk.Viewer._applyDeviceMemoryBudget();
    assert.equal(desk.Viewer._imageCacheMaxSizePerFile, 96 * MB);

    const dslr16mp = { ...makeFile(1, 10 * MB), width: 4928, height: 3280 }; // 61.6MB RGBA -> fits 96MB
    const giant150mp = { ...makeFile(2, 18 * MB), width: 14204, height: 10652 }; // ~577MB RGBA -> exceeds 96MB
    assert.equal(desk.Viewer._exceedsDecodedCacheLimit(dslr16mp), false);
    assert.equal(desk.Viewer._exceedsDecodedCacheLimit(giant150mp), true);

    desk.Viewer.currentFileList = [makeFile(0, 4 * MB), dslr16mp, giant150mp, makeFile(3, 4 * MB)];
    desk.Viewer.currentIndex = 0;
    desk.Viewer.currentFile = desk.Viewer.currentFileList[0];
    desk.Viewer._navDirection = 1;
    desk.Viewer._preloadSurrounding();
    await flushMicrotasks();
    // 16MP DSLR IS prefetched; 150MP uncacheable raster is skipped without wasted decode
    assert.deepEqual(desk.fileRequests.map(r => r.url.split('/').pop()), ['file_1.jpg', 'file_3.jpg']);

    const low = createViewerHarness({ navigator: { deviceMemory: 8 } });
    low.Viewer._applyDeviceMemoryBudget();
    assert.equal(low.Viewer._imageCacheMaxSizePerFile, 50 * MB);
    assert.equal(low.Viewer._exceedsDecodedCacheLimit(dslr16mp), true);
});

