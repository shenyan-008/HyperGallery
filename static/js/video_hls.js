/**
 * AISmart Gallery - 零外部依赖原生 VOD fMP4 HLS 播放器引擎
 * 优先策略：
 * 1. Safari / iOS 原生支持 application/vnd.apple.mpegurl -> 直接加载 M3U8；
 * 2. Chrome / Edge / Firefox -> 纯原生 MediaSource (MSE) 装载 init.mp4 + 4s .m4s 分片，
 *    支持任意拖拽进度条秒跳、复看已转 SSD 分片 0ms 响应、前瞻 16s 缓冲、自动释放 60s 前旧内存缓冲；
 * 3. 若浏览器不支持 MSE 或遇到异常 -> 自动回调 onFallback() 无缝降级至 /api/video-stream/。
 */
const GalleryHlsController = {
    isSupported() {
        if (typeof window === 'undefined') return false;
        if (typeof MediaSource !== 'undefined' && typeof MediaSource.isTypeSupported === 'function') {
            return Boolean(this._pickMimeType(false));
        }
        if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
            try {
                const v = document.createElement('video');
                if (v && typeof v.canPlayType === 'function' && v.canPlayType('application/vnd.apple.mpegurl')) {
                    return true;
                }
            } catch (_) {}
        }
        return false;
    },

    _pickMimeType(hasAudio = true) {
        if (typeof MediaSource === 'undefined' || typeof MediaSource.isTypeSupported !== 'function') {
            return null;
        }
        const candidates = hasAudio
            ? [
                'video/mp4; codecs="avc1.640028, mp4a.40.2"',
                'video/mp4; codecs="avc1.4d401f, mp4a.40.2"',
                'video/mp4; codecs="avc1.42E01E, mp4a.40.2"',
                'video/mp4; codecs="avc1.640028"',
                'video/mp4; codecs="avc1.42E01E"',
            ]
            : [
                'video/mp4; codecs="avc1.640028"',
                'video/mp4; codecs="avc1.4d401f"',
                'video/mp4; codecs="avc1.42E01E"',
            ];
        return candidates.find(m => MediaSource.isTypeSupported(m)) || null;
    },

    /**
     * Inspect `init.mp4` ISO BMFF bytes to extract exact H.264 profile/level (`avcC`) and
     * whether an AAC audio track (`mp4a`) is present. Prevents Chrome MSE fatal rejection on
     * silent videos (no audio track) and 4K/high-level H.264 streams.
     */
    _detectMimeTypeFromInit(initBuf, hasAudioHint = null) {
        if (typeof MediaSource === 'undefined' || typeof MediaSource.isTypeSupported !== 'function') {
            return null;
        }
        const bytes = initBuf instanceof Uint8Array ? initBuf : new Uint8Array(initBuf || 0);
        let avcCodec = null;
        let foundAudio = false;

        // Scan for 4CC boxes 'avcC' (followed by version=1, profile, compat, level) and 'mp4a'
        for (let i = 4; i + 4 <= bytes.length; i += 1) {
            const b0 = bytes[i];
            const b1 = bytes[i + 1];
            const b2 = bytes[i + 2];
            const b3 = bytes[i + 3];
            // 'avcC' = 0x61 0x76 0x63 0x43
            if (!avcCodec && b0 === 0x61 && b1 === 0x76 && b2 === 0x63 && b3 === 0x43 && i + 8 <= bytes.length) {
                if (bytes[i + 4] === 1) {
                    const hex = (n) => n.toString(16).padStart(2, '0');
                    avcCodec = `avc1.${hex(bytes[i + 5])}${hex(bytes[i + 6])}${hex(bytes[i + 7])}`;
                }
            }
            // 'mp4a' = 0x6d 0x70 0x34 0x61
            if (!foundAudio && b0 === 0x6d && b1 === 0x70 && b2 === 0x34 && b3 === 0x61) {
                foundAudio = true;
            }
        }

        const useAudio = avcCodec ? foundAudio : (hasAudioHint !== null ? Boolean(hasAudioHint) : true);
        if (avcCodec) {
            const exact = useAudio
                ? `video/mp4; codecs="${avcCodec}, mp4a.40.2"`
                : `video/mp4; codecs="${avcCodec}"`;
            if (MediaSource.isTypeSupported(exact)) return exact;
        }
        return this._pickMimeType(useAudio);
    },

    parseVodPlaylist(text) {
        const lines = String(text || '').split(/\r?\n/).map(l => l.trim()).filter(Boolean);
        let initUrl = null;
        const segments = [];
        let cursor = 0;
        let pendingDur = null;

        for (const line of lines) {
            if (line.startsWith('#EXT-X-MAP:')) {
                const m = /URI="([^"]+)"/.exec(line);
                if (m) initUrl = m[1];
                continue;
            }
            if (line.startsWith('#EXTINF:')) {
                const raw = line.slice(8).split(',')[0];
                const d = parseFloat(raw);
                pendingDur = Number.isFinite(d) && d > 0 ? d : 4.0;
                continue;
            }
            if (line.startsWith('#')) continue;
            const dur = pendingDur != null ? pendingDur : 4.0;
            segments.push({
                index: segments.length,
                url: line,
                start: cursor,
                end: cursor + dur,
                duration: dur,
            });
            cursor += dur;
            pendingDur = null;
        }
        return { initUrl, segments, duration: cursor };
    },

    attach(video, playlistUrl, options = {}) {
        const startSec = Math.max(0, Number(options.startSec) || 0);
        const autoPlay = Boolean(options.autoPlay);
        let hasAudioHint = options.hasAudio !== undefined ? Boolean(options.hasAudio) : null;
        const onFallback = typeof options.onFallback === 'function' ? options.onFallback : null;
        const onReady = typeof options.onReady === 'function' ? options.onReady : null;

        let destroyed = false;
        let activeAbort = null;
        let mediaSource = null;
        let objectUrl = null;
        let sourceBuffer = null;
        let playlist = null;
        let initAppended = false;
        let playTriggered = false;
        let busy = false;
        let pendingSeekIdx = null;
        let loadedSegments = new Set();
        const listeners = [];

        const listen = (target, ev, fn) => {
            if (!target || typeof target.addEventListener !== 'function') return;
            target.addEventListener(ev, fn);
            listeners.push(() => target.removeEventListener(ev, fn));
        };

        const abortActiveFetch = () => {
            if (activeAbort) {
                try { activeAbort.abort(); } catch (_) {}
                activeAbort = null;
            }
        };

        const destroy = () => {
            if (destroyed) return;
            destroyed = true;
            abortActiveFetch();
            listeners.forEach(off => { try { off(); } catch (_) {} });
            listeners.length = 0;
            if (mediaSource && mediaSource.readyState === 'open') {
                try { mediaSource.endOfStream(); } catch (_) {}
            }
            if (objectUrl) {
                try { URL.revokeObjectURL(objectUrl); } catch (_) {}
                objectUrl = null;
            }
            sourceBuffer = null;
            mediaSource = null;
        };

        // 路径选择（与 hls.js 同款最佳实践）：
        // 1. 桌面 Chrome/Edge/Firefox 优先使用可控 MSE 引擎（支持 16s 前瞻、60s 内存回收、AbortController 秒断）；
        // 2. 不支持 MSE 的浏览器（如 iPhone Safari / iOS WebKit）或显式无 MSE 环境使用原生 HLS + 异常回退。
        const hasMse = typeof MediaSource !== 'undefined' && Boolean(this._pickMimeType(false));
        const hasNativeHls = typeof video.canPlayType === 'function'
            && Boolean(video.canPlayType('application/vnd.apple.mpegurl'));
        const preferNativeHls = Boolean(options.preferNativeHls) || (!hasMse && hasNativeHls);

        if (preferNativeHls && hasNativeHls) {
            video.src = playlistUrl;
            listen(video, 'loadedmetadata', () => {
                if (destroyed) return;
                if (startSec > 0.2) {
                    try { video.currentTime = startSec; } catch (_) {}
                }
                if (onReady) onReady();
                if (autoPlay) video.play().catch(() => {});
            });
            listen(video, 'error', () => {
                if (destroyed) return;
                destroy();
                if (onFallback) onFallback('native_hls_error');
            });
            video.load();
            return { destroy, mode: 'native-hls' };
        }

        // 路径 2：浏览器原生 MediaSource (MSE) fMP4 控制器
        if (!hasMse) {
            if (onFallback) onFallback('mse_unsupported');
            return { destroy, mode: 'fallback' };
        }

        const isMediaSourceUsable = () => Boolean(
            mediaSource && (mediaSource.readyState === 'open' || mediaSource.readyState === 'ended'),
        );

        const waitUpdateEnd = (sb) => new Promise((resolve) => {
            if (!sb || !sb.updating) {
                resolve();
                return;
            }
            sb.addEventListener('updateend', () => resolve(), { once: true });
        });

        const appendBufferSafe = async (sb, buf) => {
            if (destroyed || !sb || !isMediaSourceUsable()) return false;
            await waitUpdateEnd(sb);
            if (destroyed || !sb || !isMediaSourceUsable()) return false;
            return new Promise((resolve) => {
                const onEnd = () => {
                    sb.removeEventListener('error', onErr);
                    resolve(true);
                };
                const onErr = () => {
                    sb.removeEventListener('updateend', onEnd);
                    resolve(false);
                };
                sb.addEventListener('updateend', onEnd, { once: true });
                sb.addEventListener('error', onErr, { once: true });
                try {
                    sb.appendBuffer(buf);
                } catch (_) {
                    sb.removeEventListener('updateend', onEnd);
                    sb.removeEventListener('error', onErr);
                    resolve(false);
                }
            });
        };

        const isTimeBuffered = (sec) => {
            if (!video.buffered) return false;
            for (let i = 0; i < video.buffered.length; i += 1) {
                if (sec >= video.buffered.start(i) - 0.15 && sec <= video.buffered.end(i) - 0.1) {
                    return true;
                }
            }
            return false;
        };

        const findSegmentIndexForTime = (sec) => {
            if (!playlist || !playlist.segments.length) return 0;
            const clamped = Math.max(0, Math.min(playlist.duration - 0.05, sec));
            for (let i = 0; i < playlist.segments.length; i += 1) {
                if (clamped < playlist.segments[i].end) return i;
            }
            return playlist.segments.length - 1;
        };

        const evictOldBuffer = async () => {
            if (destroyed || !sourceBuffer || sourceBuffer.updating || !video.buffered || !video.buffered.length) return;
            const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
            const evictBefore = cur - 60;
            if (evictBefore <= 4) return;
            const firstStart = video.buffered.start(0);
            if (firstStart < evictBefore - 4) {
                try {
                    sourceBuffer.remove(firstStart, evictBefore);
                    await waitUpdateEnd(sourceBuffer);
                    // Mark evicted segments unloaded so seeking far back re-fetches from SSD cache cleanly
                    if (playlist) {
                        playlist.segments.forEach(seg => {
                            if (seg.end <= evictBefore) loadedSegments.delete(seg.index);
                        });
                    }
                } catch (_) {}
            }
        };

        const fetchBinary = async (url) => {
            abortActiveFetch();
            const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
            activeAbort = ac;
            try {
                const resp = await fetch(url, ac ? { signal: ac.signal } : undefined);
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                return await resp.arrayBuffer();
            } finally {
                if (activeAbort === ac) activeAbort = null;
            }
        };

        const pickNextNeededSegment = () => {
            if (!playlist || !playlist.segments.length) return null;
            if (pendingSeekIdx != null) {
                const idx = pendingSeekIdx;
                pendingSeekIdx = null;
                if (!loadedSegments.has(idx)) return playlist.segments[idx];
            }
            const cur = Number.isFinite(video.currentTime) ? video.currentTime : startSec;
            const baseIdx = findSegmentIndexForTime(cur);
            // Keep current + next 3 segments (~16s lookahead) buffered in browser RAM
            const maxAhead = Math.min(playlist.segments.length - 1, baseIdx + 3);
            for (let i = baseIdx; i <= maxAhead; i += 1) {
                if (!loadedSegments.has(i)) return playlist.segments[i];
            }
            return null;
        };

        const pump = async () => {
            if (destroyed || busy || !playlist || !sourceBuffer || !isMediaSourceUsable()) {
                return;
            }
            busy = true;
            let shouldRepump = false;
            try {
                if (!initAppended && playlist.initUrl) {
                    const initBuf = await fetchBinary(playlist.initUrl);
                    if (destroyed) return;
                    const ok = await appendBufferSafe(sourceBuffer, initBuf);
                    if (!ok) throw new Error('append_init_failed');
                    initAppended = true;
                }

                await evictOldBuffer();
                let seg = pickNextNeededSegment();
                let firstLoaded = false;
                while (seg && !destroyed) {
                    let segBuf;
                    try {
                        segBuf = await fetchBinary(seg.url);
                    } catch (fetchErr) {
                        // 极少数 VFR 视频尾部碎片段落被 FFmpeg 合并进前一片：若尾片 404 且时长 <1s 则平滑收尾而非报错降级
                        const isTinyTail404 = seg.index > 0
                            && seg.index === playlist.segments.length - 1
                            && seg.duration < 1.0
                            && fetchErr && String(fetchErr.message || '').includes('HTTP 404');
                        if (isTinyTail404) {
                            loadedSegments.add(seg.index);
                            break;
                        }
                        throw fetchErr;
                    }
                    if (destroyed) return;
                    const ok = await appendBufferSafe(sourceBuffer, segBuf);
                    if (!ok) throw new Error(`append_seg_${seg.index}_failed`);
                    loadedSegments.add(seg.index);
                    if (!firstLoaded) {
                        firstLoaded = true;
                        if (onReady) onReady();
                        if (autoPlay && !playTriggered) {
                            playTriggered = true;
                            if (video.paused) {
                                video.play().catch(() => {});
                            }
                        }
                    }
                    await evictOldBuffer();
                    seg = pickNextNeededSegment();
                }

                // Close MediaSource stream only when the final segment is appended
                if (
                    !destroyed
                    && mediaSource
                    && mediaSource.readyState === 'open'
                    && playlist.segments.length > 0
                    && loadedSegments.has(playlist.segments.length - 1)
                ) {
                    await waitUpdateEnd(sourceBuffer);
                    try { mediaSource.endOfStream(); } catch (_) {}
                }
            } catch (err) {
                if (destroyed) return;
                if (err && err.name === 'AbortError') {
                    // Aborted due to user seeking -> fall through finally so `busy` resets BEFORE re-pumping!
                    shouldRepump = true;
                } else {
                    destroy();
                    if (onFallback) onFallback(err && err.message ? err.message : 'hls_error');
                }
            } finally {
                busy = false;
            }
            if (shouldRepump && !destroyed) {
                void pump();
            }
        };

        mediaSource = new MediaSource();
        objectUrl = URL.createObjectURL(mediaSource);
        video.src = objectUrl;

        if (autoPlay) {
            listen(video, 'canplay', () => {
                if (destroyed || !autoPlay) return;
                if (video.paused && playTriggered) {
                    video.play().catch(() => {});
                }
            });
        }

        listen(mediaSource, 'sourceopen', async () => {
            if (destroyed) return;
            try {
                const resp = await fetch(playlistUrl);
                if (!resp.ok) throw new Error(`playlist HTTP ${resp.status}`);
                if (resp.headers && typeof resp.headers.get === 'function') {
                    const ha = resp.headers.get('X-HLS-Has-Audio');
                    if (ha === '0' || ha === '1') hasAudioHint = ha === '1';
                }
                const text = await resp.text();
                if (destroyed) return;
                playlist = this.parseVodPlaylist(text);
                if (!playlist.segments.length || !playlist.initUrl) {
                    throw new Error('empty_hls_playlist');
                }
                // Fetch init.mp4 BEFORE addSourceBuffer so exact codecs (audio vs silent + H.264 profile/level) match 100%
                const initBuf = await fetchBinary(playlist.initUrl);
                if (destroyed || !isMediaSourceUsable()) return;
                const exactMime = this._detectMimeTypeFromInit(initBuf, hasAudioHint);
                if (!exactMime) throw new Error('mse_mime_unsupported');
                sourceBuffer = mediaSource.addSourceBuffer(exactMime);
                try { sourceBuffer.mode = 'segments'; } catch (_) {}
                if (playlist.duration > 0) {
                    try { mediaSource.duration = playlist.duration; } catch (_) {}
                }
                const initOk = await appendBufferSafe(sourceBuffer, initBuf);
                if (!initOk) throw new Error('append_init_failed');
                initAppended = true;
                if (startSec > 0.2) {
                    pendingSeekIdx = findSegmentIndexForTime(startSec);
                    try { video.currentTime = startSec; } catch (_) {}
                }
                void pump();
            } catch (err) {
                if (destroyed) return;
                destroy();
                if (onFallback) onFallback(err && err.message ? err.message : 'playlist_error');
            }
        });

        listen(video, 'timeupdate', () => {
            if (!destroyed && !busy) void pump();
        });
        listen(video, 'seeking', () => {
            if (destroyed || !playlist) return;
            const target = Number.isFinite(video.currentTime) ? video.currentTime : 0;
            if (isTimeBuffered(target)) return; // 0ms instant hit inside existing browser buffer!
            const targetIdx = findSegmentIndexForTime(target);
            pendingSeekIdx = targetIdx;
            if (busy) {
                abortActiveFetch();
            } else {
                void pump();
            }
        });

        return { destroy, mode: 'mse-hls' };
    },
};
