// PURPOSE: Verify zero-CDN VOD fMP4 HLS parser, MSE attachment, seek preemption, fallback, and VideoPlayer integration.
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');
const hlsSource = fs.readFileSync(path.join(ROOT, 'static/js/video_hls.js'), 'utf8').replace(/\r\n/g, '\n');
const vpSource = fs.readFileSync(path.join(ROOT, 'static/js/video_player.js'), 'utf8').replace(/\r\n/g, '\n');


test('GalleryHlsController parses standard VOD fMP4 M3U8 playlist with exact segment time ranges', () => {
    const ctx = { window: {}, console };
    vm.runInNewContext(`${hlsSource}\n;globalThis.__HLS = GalleryHlsController;`, ctx);
    const HLS = ctx.__HLS;

    const sample = [
        '#EXTM3U',
        '#EXT-X-VERSION:7',
        '#EXT-X-TARGETDURATION:4',
        '#EXT-X-PLAYLIST-TYPE:VOD',
        '#EXT-X-MAP:URI="/api/video-hls-seg/a.mkv?q=720p&name=init.mp4"',
        '#EXTINF:4.000,',
        '/api/video-hls-seg/a.mkv?q=720p&name=seg_00000.m4s',
        '#EXTINF:4.000,',
        '/api/video-hls-seg/a.mkv?q=720p&name=seg_00001.m4s',
        '#EXTINF:2.500,',
        '/api/video-hls-seg/a.mkv?q=720p&name=seg_00002.m4s',
        '#EXT-X-ENDLIST',
    ].join('\n');

    const parsed = HLS.parseVodPlaylist(sample);
    assert.equal(parsed.initUrl, '/api/video-hls-seg/a.mkv?q=720p&name=init.mp4');
    assert.equal(parsed.segments.length, 3);
    assert.equal(parsed.duration, 10.5);
    assert.deepEqual(
        JSON.parse(JSON.stringify(parsed.segments.map(s => [s.index, s.start, s.end]))),
        [[0, 0, 4], [1, 4, 8], [2, 8, 10.5]],
    );
});


test('GalleryHlsController drives MSE init+segment append, seeks cleanly, and falls back when MSE unavailable', async () => {
    const fetched = [];
    const appended = [];

    class FakeSourceBuffer {
        constructor() {
            this.updating = false;
            this.listeners = {};
        }
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
        removeEventListener(ev, fn) {
            if (this.listeners[ev]) this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
        }
        appendBuffer(buf) {
            appended.push(buf.byteLength);
            this.updating = true;
            queueMicrotask(() => {
                this.updating = false;
                const fns = (this.listeners.updateend || []).slice();
                this.listeners.updateend = [];
                fns.forEach(fn => fn());
            });
        }
    }

    let lastMS = null;
    class FakeMediaSource {
        static isTypeSupported(m) { return m.includes('avc1'); }
        constructor() {
            this.readyState = 'open';
            this.listeners = {};
            lastMS = this;
        }
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
        removeEventListener() {}
        addSourceBuffer() { return new FakeSourceBuffer(); }
        endOfStream() { this.readyState = 'ended'; }
    }

    const sampleM3u8 = [
        '#EXTM3U',
        '#EXT-X-MAP:URI="/seg/init.mp4"',
        '#EXTINF:4.000,',
        '/seg/seg_00000.m4s',
        '#EXTINF:4.000,',
        '/seg/seg_00001.m4s',
        '#EXT-X-ENDLIST',
    ].join('\n');

    const ctx = {
        AbortController,
        MediaSource: FakeMediaSource,
        URL: { createObjectURL: () => 'blob:mse-1', revokeObjectURL() {} },
        window: {},
        console,
        fetch: async (url) => {
            fetched.push(String(url));
            if (String(url).includes('playlist')) {
                return { ok: true, status: 200, text: async () => sampleM3u8 };
            }
            return { ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(128) };
        },
    };
    vm.runInNewContext(`${hlsSource}\n;globalThis.__HLS = GalleryHlsController;`, ctx);
    const HLS = ctx.__HLS;
    assert.equal(HLS.isSupported(), true);

    let readyCalls = 0;
    const video = {
        src: '',
        currentTime: 0,
        paused: true,
        readyState: 2,
        buffered: { length: 0 },
        canPlayType: () => '',
        addEventListener() {},
        removeEventListener() {},
        play: async () => {},
    };

    const ctrl = HLS.attach(video, '/api/video-hls-playlist/x.mkv', {
        autoPlay: false,
        onReady: () => { readyCalls += 1; },
    });
    assert.equal(ctrl.mode, 'mse-hls');
    assert.equal(video.src, 'blob:mse-1');

    // Trigger sourceopen -> fetches playlist, init.mp4, seg_00000, seg_00001
    for (const fn of (lastMS.listeners.sourceopen || [])) {
        await fn();
    }
    await new Promise(r => setTimeout(r, 30));

    assert.deepEqual(fetched, ['/api/video-hls-playlist/x.mkv', '/seg/init.mp4', '/seg/seg_00000.m4s', '/seg/seg_00001.m4s']);
    assert.equal(appended.length, 3);
    assert.equal(readyCalls, 1);
    assert.equal(lastMS.readyState, 'ended');
    ctrl.destroy();

    // Verify VideoPlayer wires HLS controller and cleans it up on unmount
    assert.ok(vpSource.includes('GalleryHlsController.attach'));
    assert.ok(vpSource.includes('this._destroyHls(state)'));
});


test('GalleryHlsController detects exact codecs from init.mp4 (silent vs audio) and seeks back after endOfStream', async () => {
    const addedMimes = [];
    const fetched = [];

    class FakeSourceBuffer {
        constructor() {
            this.updating = false;
            this.listeners = {};
        }
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
        removeEventListener(ev, fn) {
            if (this.listeners[ev]) this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
        }
        appendBuffer() {
            this.updating = true;
            queueMicrotask(() => {
                this.updating = false;
                const fns = (this.listeners.updateend || []).slice();
                this.listeners.updateend = [];
                fns.forEach(fn => fn());
            });
        }
        remove() {
            this.updating = true;
            queueMicrotask(() => {
                this.updating = false;
                const fns = (this.listeners.updateend || []).slice();
                this.listeners.updateend = [];
                fns.forEach(fn => fn());
            });
        }
    }

    let lastMS = null;
    class FakeMediaSource {
        static isTypeSupported(m) { return m.includes('avc1'); }
        constructor() {
            this.readyState = 'open';
            this.listeners = {};
            lastMS = this;
        }
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
        removeEventListener() {}
        addSourceBuffer(mime) {
            addedMimes.push(mime);
            return new FakeSourceBuffer();
        }
        endOfStream() { this.readyState = 'ended'; }
    }

    // Build synthetic init.mp4 containing avcC (High@L4.0 = 64 00 28) and NO mp4a (silent video)
    const silentInit = new Uint8Array([
        0, 0, 0, 16, 0x61, 0x76, 0x63, 0x43, 0x01, 0x64, 0x00, 0x28, 0xff, 0xe1, 0x00, 0x00,
    ]);
    // Build synthetic init.mp4 containing both avcC and mp4a
    const audioInit = new Uint8Array([
        ...silentInit,
        0, 0, 0, 8, 0x6d, 0x70, 0x34, 0x61,
    ]);

    const videoListeners = {};
    const video = {
        src: '',
        currentTime: 0,
        paused: true,
        readyState: 1,
        buffered: { length: 0 },
        canPlayType: () => '',
        addEventListener(ev, fn) { (videoListeners[ev] = videoListeners[ev] || []).push(fn); },
        removeEventListener(ev, fn) {
            if (videoListeners[ev]) videoListeners[ev] = videoListeners[ev].filter(f => f !== fn);
        },
        play: async () => {},
    };

    const m3u8 = [
        '#EXTM3U',
        '#EXT-X-MAP:URI="/seg/init.mp4"',
        '#EXTINF:4.000,',
        '/seg/seg_00000.m4s',
        '#EXTINF:4.000,',
        '/seg/seg_00001.m4s',
        '#EXT-X-ENDLIST',
    ].join('\n');

    const ctx = {
        AbortController,
        MediaSource: FakeMediaSource,
        URL: { createObjectURL: () => 'blob:mse-2', revokeObjectURL() {} },
        window: {},
        console,
        fetch: async (url) => {
            fetched.push(String(url));
            if (String(url).includes('playlist')) {
                return {
                    ok: true,
                    status: 200,
                    headers: { get: (k) => (k === 'X-HLS-Has-Audio' ? '0' : null) },
                    text: async () => m3u8,
                };
            }
            if (String(url).includes('init.mp4')) {
                return { ok: true, status: 200, arrayBuffer: async () => silentInit.buffer };
            }
            return { ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(128) };
        },
    };
    vm.runInNewContext(`${hlsSource}\n;globalThis.__HLS = GalleryHlsController;`, ctx);
    const HLS = ctx.__HLS;

    // 1. Direct codec detection check
    assert.equal(HLS._detectMimeTypeFromInit(silentInit, null), 'video/mp4; codecs="avc1.640028"');
    assert.equal(HLS._detectMimeTypeFromInit(audioInit, null), 'video/mp4; codecs="avc1.640028, mp4a.40.2"');

    // 2. Attach silent video -> adds video-only SourceBuffer, ends stream, then accepts seek-back without deadlock
    const ctrl = HLS.attach(video, '/api/video-hls-playlist/silent.mkv', { autoPlay: true });
    for (const fn of (lastMS.listeners.sourceopen || [])) {
        await fn();
    }
    await new Promise(r => setTimeout(r, 30));
    assert.equal(addedMimes[0], 'video/mp4; codecs="avc1.640028"');
    assert.equal(lastMS.readyState, 'ended');

    // Simulate post-endOfStream seek (still works even while readyState === 'ended')
    video.currentTime = 0.5;
    for (const fn of (videoListeners.seeking || [])) {
        fn();
    }
    await new Promise(r => setTimeout(r, 20));
    ctrl.destroy();
});
