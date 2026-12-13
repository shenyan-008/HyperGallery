// PURPOSE: Lock the viewer prefetch policy: never compete with the image being viewed.
// WHEN: viewer.js _preloadSurrounding / _drainPreloadQueue changes.
// MAINTAIN: Synthetic DOM + fake Image only; no browser, no service.
// EVIDENCE: HDD measured 165MB/s single stream, 23-31MB/s per stream with 7 concurrent.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const MB = 1024 * 1024;
const viewerSource = fs.readFileSync(
    path.resolve(__dirname, '../../static/js/viewer.js'), 'utf8'
).replace(/\r\n/g, '\n');


function makeFile(index, size, type = 'image') {
    return {
        id: index + 1,
        relative_path: `dir\\file_${index}.jpg`,
        filename: `file_${index}.jpg`,
        file_type: type,
        size,
    };
}


function loadViewer() {
    // 预取现在走 fetch（img 直连实测最慢 ~9MB/s），所以桩要能喂 /api/file 请求：
    // 记录请求顺序 + 跟踪在途数量（用于断言「一次只读一张」）。
    const requests = [];
    const cached = [];
    const inflight = {current: 0, max: 0};
    let fetchSeq = 0;

    class FakeImage {
        constructor() {
            this.tagName = 'IMG';
            this.complete = false;
            this.naturalWidth = 10;
            this.naturalHeight = 10;
            FakeImage.instances.push(this);
        }
        set src(value) {
            this._src = value;
            // 只有真正去取原图的请求才计数；blob: 是本地位图，不算一次网络读取
            if (String(value).startsWith('/api/file/')) {
                requests.push({src: value, img: this});
            }
        }
        get src() { return this._src; }
        decode() { this.complete = true; return Promise.resolve(); }
    }
    FakeImage.instances = [];

    const fakeFetch = async (url) => {
        if (String(url).startsWith('/api/file/')) {
            requests.push({src: String(url), img: null});
            inflight.current += 1;
            inflight.max = Math.max(inflight.max, inflight.current);
            await Promise.resolve();
            const body = new Uint8Array([1, 2, 3]);
            return {
                ok: true,
                status: 200,
                headers: {get: name => (name === 'Content-Length' ? '3' : name === 'Content-Type' ? 'image/jpeg' : null)},
                body: {
                    getReader() {
                        let done = false;
                        return {
                            read: async () => {
                                if (done) { inflight.current -= 1; return {done: true}; }
                                done = true;
                                return {done: false, value: body};
                            },
                        };
                    },
                },
            };
        }
        return {ok: true, status: 200, json: async () => ({})};
    };

    const handlers = [];
    const document = {
        addEventListener() {},
        getElementById: () => null,
        querySelectorAll: () => [],
        createElement: () => ({style: {}, classList: {add() {}, remove() {}}, appendChild() {}}),
    };
    const context = {
        AbortController,
        App: {state: {}},
        GalleryI18n: {ready: Promise.resolve(), t: key => key, apply() {}, format: () => ''},
        URLSearchParams,
        URL: {
            createObjectURL: () => `blob:fake-${++fetchSeq}`,
            revokeObjectURL() {},
        },
        Blob: class { constructor(parts) { this.parts = parts; } },
        console,
        document,
        window: {addEventListener() {}, __CONFIG__: {DEFAULT_PAGE_SIZE: 200}, location: {origin: 'http://x'}},
        localStorage: {getItem: () => null, setItem() {}},
        setTimeout,
        clearTimeout,
        requestAnimationFrame: callback => callback(),
        fetch: fakeFetch,
        Image: FakeImage,
    };
    vm.runInNewContext(`${viewerSource}\n;globalThis.__Viewer = Viewer;`, context);
    const Viewer = context.__Viewer;
    Viewer._getCachedImage = () => null;
    Viewer._cacheImage = (file) => { cached.push(file.relative_path); };
    Viewer.mediaEl = {
        tagName: 'IMG',
        complete: false,
        addEventListener(type, handler) { handlers.push({type, handler}); },
    };
    return {Viewer, requests, cached, FakeImage, handlers, inflight};
}




test('viewer shows the cached thumbnail instantly, then swaps in the original', () => {
    const {Viewer} = loadViewer();
    assert.equal(Viewer._previewUrlFor({thumb_url: '/api/thumbnail/a.jpg'}), '/api/thumbnail/a.jpg');
    assert.equal(
        Viewer._previewUrlFor({relative_path: 'D\\E\\f.jpg'}),
        '/api/thumbnail/D/E/f.jpg',
    );
    assert.equal(Viewer._previewUrlFor({}), null);

    // 即点即开契约：预览元素先上屏，原图离屏加载并在 decode() 后才上屏
    assert.ok(viewerSource.includes('async _preparePreviewEl(file) {'));
    assert.ok(viewerSource.includes("el.className = 'viewer-preview'"));
    // 先离屏解码、再清屏：解码期间旧图（或未露面的查看器）保持在屏幕上
    assert.ok(viewerSource.includes('preparedPreview = await this._preparePreviewEl(file);'));
    assert.ok(viewerSource.includes('await el.decode()'));
    // 首次露面之前查看器保持不可见（布局仍可测量），避免黑底几帧
    assert.ok(viewerSource.includes("this.modal.style.visibility = 'hidden';"));
    assert.ok(viewerSource.includes("this.modal.style.visibility = '';"));
    assert.ok(viewerSource.includes("loadingWrap.classList.add('viewer-loading-mini')"));
    assert.ok(viewerSource.includes("chipLabel.dataset.i18n = 'viewer.original_loading'"));
    assert.ok(viewerSource.includes('img.onload = revealOriginal;'));
    assert.ok(viewerSource.includes('img.decode()'));
    // 绝不在可见元素上换 src：必须先摘预览、再挂原图（同一任务内，浏览器只绘制一次）
    const removeIndex = viewerSource.indexOf('if (previewEl && previewEl.parentNode) previewEl.remove();');
    const appendIndex = viewerSource.indexOf('this.mediaArea.appendChild(img);', removeIndex);
    assert.ok(removeIndex > 0 && appendIndex > removeIndex, '先摘预览再挂原图');
    assert.ok(viewerSource.includes('startOriginal();'));
    // 预览阶段用 DB 宽高定位，替换原图时不跳位
    assert.ok(viewerSource.includes('this._fitToDimensions('));

    // 小胶囊不铺满媒体区（否则会挡住刚显示的画面）
    const css = fs.readFileSync(path.resolve(__dirname, '../../static/css/viewer.css'), 'utf8');
    assert.ok(css.includes('.viewer-video-loading.viewer-loading-mini'));
    assert.ok(css.includes('pointer-events: none;'));
    const i18n = JSON.parse(fs.readFileSync(
        path.resolve(__dirname, '../../static/config/ui_i18n.json'), 'utf8'
    ))["strings"];
    assert.ok(i18n['viewer.original_loading'].zh && i18n['viewer.original_loading'].en);
});


function pathsOf(requests) {
    return requests.map(entry => decodeURIComponent(entry.src.split('/').pop()));
}




test('layout box always equals the fitted size (no flicker, bounded raster cost)', () => {
    const {Viewer} = loadViewer();
    const el = {style: {}};
    Viewer.mediaArea = {getBoundingClientRect: () => ({width: 1500, height: 900})};
    Viewer.mediaEl = el;
    Viewer.zoomLabel = null;

    // 1.51 亿像素：布局盒 = 适应窗口尺寸（≤ 视口），scale=1，缩放率显示真实像素比
    Viewer._fitToDimensions(10652, 14204, el);
    assert.equal(el.style.width, '675px');
    assert.equal(el.style.height, '900px');
    assert.equal(Viewer.scale, 1);
    assert.ok(Math.abs(Viewer._rasterBase - 900 / 14204) < 1e-9);
    // 缩放极限按真实像素比换算，保持改造前语义（最小 10%、最大 5000%）
    assert.ok(Math.abs(Viewer.minScale - 0.1 / Viewer._rasterBase) < 1e-9);
    assert.ok(Math.abs(Viewer.maxScale - 50 / Viewer._rasterBase) < 1e-9);

    // 普通图同样：盒子按比例缩到视口内，绝不按固有尺寸布局
    const small = {style: {}};
    Viewer._fitToDimensions(4000, 3000, small);
    assert.equal(small.style.width, '1200px');
    assert.equal(small.style.height, '900px');
    // 小于视口的图不放大
    const tiny = {style: {}};
    Viewer._fitToDimensions(800, 600, tiny);
    assert.equal(tiny.style.width, '800px');
    assert.equal(tiny.style.height, '600px');

    // 源码契约：布局盒按物理像素 1:1 (natural / dpr) + ratio 写入 + scale=1 + 缩放率显示 scale*ratio
    assert.ok(viewerSource.includes('this._rasterBase = ratio'));
    assert.ok(viewerSource.includes('this.scale = 1;'));
    assert.ok(viewerSource.includes('containerRect.width / cssNaturalW'));
    assert.ok(viewerSource.includes('this.scale * base * 100'));
    // 预览与原图共用同一个盒子：src 之前就按 DB 宽高定盒
    const srcIndex = viewerSource.indexOf("const directUrl = this._buildFileUrl(relPath);");
    const preIndex = viewerSource.indexOf('this._fitToDimensions(knownW, knownH, img);');
    assert.ok(preIndex > 0 && preIndex < srcIndex, '布局盒必须在设置 src 之前确定');
    // 大图走 fetch→blob→objectURL：查看器里 <img> 直连实测 1.6~3.9s，fetch 只要 153ms
    // 原图一律走 fetch→Blob（实测 img 直连最慢 ~9MB/s，fetch 只要 153ms）
    assert.ok(viewerSource.includes('_fetchLoadThresholdBytes: 0,'));
    // 预取也走 fetch：解码后进内存缓存，并立刻释放 Blob URL
    assert.ok(viewerSource.includes('async _prefetchFile(file, token) {'));
    assert.ok(viewerSource.includes('await this._prefetchFile(file, token);'));
    // 原图上屏后立刻释放 Blob 源数据
    const releaseAfterShow = viewerSource.indexOf("// 原图已解码上屏，Blob 源数据可以立刻释放");
    assert.ok(releaseAfterShow > 0);
    assert.ok(viewerSource.includes('_fetchOriginalBlob(relPath, ratio => {'));
    assert.ok(viewerSource.includes('URL.createObjectURL(new Blob(chunks'));
    assert.ok(viewerSource.includes('URL.revokeObjectURL(this._originalObjectUrl)'));
    // 取字节失败必须退回直连，不能让这条优化把图打不开
    assert.ok(viewerSource.includes('img.src = directUrl;'));
    assert.ok(viewerSource.includes('close() {\n        if (!this.isOpen) return;\n        this.stopSlideshow();\n        this._clearDescriptionPoll();\n        this._releaseOriginalObjectUrl();'));
});


function fakeTarget(tagName, closest) {
    return {tagName, closest: selector => (closest && closest[selector]) || null};
}


test('blank media clicks close the viewer even under the loading/error overlay', () => {
    const {Viewer} = loadViewer();
    Viewer.mediaArea = {tagName: 'DIV'};
    const loadingNode = {className: 'viewer-video-loading'};
    const blankInsideOverlay = fakeTarget('DIV', {
        'button, a, input, select, textarea, img, video': null,
        '.viewer-video-loading': loadingNode,
    });

    // 媒体区本身 = 空白处（原有行为）
    assert.equal(Viewer._isBlankMediaTarget(Viewer.mediaArea), true);
    // 加载中/失败提示覆盖层内部（铺满媒体区）也算空白处：否则点空白无法退出
    assert.equal(Viewer._isBlankMediaTarget(blankInsideOverlay), true);
    // 图片/视频/按钮/链接/输入控件一律不算空白
    assert.equal(Viewer._isBlankMediaTarget(fakeTarget('IMG', {
        'button, a, input, select, textarea, img, video': {tagName: 'IMG'},
        '.viewer-video-loading': loadingNode,
    })), false);
    assert.equal(Viewer._isBlankMediaTarget(fakeTarget('BUTTON', {
        'button, a, input, select, textarea, img, video': {tagName: 'BUTTON'},
        '.viewer-video-loading': loadingNode,
    })), false);
    assert.equal(Viewer._isBlankMediaTarget(fakeTarget('A', {
        'button, a, input, select, textarea, img, video': {tagName: 'A'},
        '.viewer-video-loading': loadingNode,
    })), false);
    // 覆盖层之外的元素不算空白
    assert.equal(Viewer._isBlankMediaTarget(fakeTarget('DIV', {})), false);
    assert.equal(Viewer._isBlankMediaTarget(null), false);

    // 事件接线必须用这个判定（防止回退成只认 mediaArea 本身）
    assert.match(viewerSource, /this\._isBlankMediaTarget\(this\._mouseDownTarget\)/);
});


const flushMicrotasks = async (rounds = 400) => {
    for (let i = 0; i < rounds; i += 1) await Promise.resolve();
};


test('prefetch starts only after the current image loads and stays serial', async () => {
    const {Viewer, requests, handlers, inflight} = loadViewer();
    Viewer.currentFileList = Array.from({length: 7}, (_, i) => makeFile(i, 4 * MB));
    Viewer.currentIndex = 3;
    Viewer.currentFile = Viewer.currentFileList[3];

    Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.equal(requests.length, 0, '当前原图未加载完成前不得发起任何预取请求');

    handlers.find(h => h.type === 'load').handler();
    await flushMicrotasks();
    assert.deepEqual(
        pathsOf(requests),
        ['file_4.jpg', 'file_2.jpg', 'file_5.jpg', 'file_1.jpg', 'file_6.jpg', 'file_0.jpg'],
        '按距离由近到远、上下交替预取（最多 6 张）',
    );
    assert.equal(inflight.max, 1, '预取必须串行：同时最多一张在途');
    assert.equal(requests.length, 6, '队列空后不再发请求');
});


test('oversized originals are never prefetched', async () => {
    const {Viewer, requests, handlers} = loadViewer();
    const sizes = [4, 4, 4, 4, 500, 4, 4].map(v => v * MB);
    Viewer.currentFileList = sizes.map((size, i) => makeFile(i, size));
    Viewer.currentIndex = 3;
    Viewer.currentFile = Viewer.currentFileList[3];

    Viewer._preloadSurrounding();
    handlers.find(h => h.type === 'load').handler();
    await flushMicrotasks();
    assert.ok(
        !pathsOf(requests).includes('file_4.jpg'),
        '500MB 的原图不得预取（会抢走当前图的 HDD 带宽）',
    );
    assert.deepEqual(
        pathsOf(requests),
        ['file_2.jpg', 'file_5.jpg', 'file_1.jpg', 'file_6.jpg', 'file_0.jpg'],
    );
});


test('prefetch respects the total byte budget', async () => {
    const {Viewer, requests, handlers} = loadViewer();
    Viewer.currentFileList = Array.from({length: 7}, (_, i) => makeFile(i, 20 * MB));
    Viewer.currentIndex = 3;
    Viewer.currentFile = Viewer.currentFileList[3];

    Viewer._preloadSurrounding();
    handlers.find(h => h.type === 'load').handler();
    await flushMicrotasks();
    assert.ok(requests.length * 20 * MB <= Viewer._preloadTotalBytes, '预取总量不得超过预算');
    assert.equal(requests.length, 3);
});


test('navigation invalidates the old queue and videos are not prefetched', async () => {
    const {Viewer, requests, handlers} = loadViewer();
    Viewer.currentFileList = Array.from({length: 7}, (_, i) => makeFile(i, 4 * MB));
    Viewer.currentIndex = 3;
    Viewer.currentFile = Viewer.currentFileList[3];

    Viewer._preloadSurrounding();
    Viewer._preloadSurrounding();
    const loadHandlers = handlers.filter(h => h.type === 'load');
    loadHandlers[0].handler();
    await flushMicrotasks();
    assert.equal(requests.length, 0, '上一轮导航的 kick 不得再发请求');
    loadHandlers[1].handler();
    await flushMicrotasks();
    assert.equal(requests.length, 6);

    const video = loadViewer();
    video.Viewer.currentFileList = Array.from({length: 7}, (_, i) => makeFile(i, 4 * MB));
    video.Viewer.currentIndex = 3;
    video.Viewer.currentFile = makeFile(3, 4 * MB, 'video');
    video.Viewer._preloadSurrounding();
    await flushMicrotasks();
    assert.equal(video.requests.length, 0, '正在播放视频时不得预取图片抢盘');
});
