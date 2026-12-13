/**
 * AISmart Gallery — 旗舰级自定义视频播放器 (YouTube / Bilibili 体验)
 * 功能：自定义主题化控制栏（自动隐身+迷你进度条）、拖拽进度条+时间戳预览、
 * 长按 → 临时 2x/3x 倍速、完整快捷键（Space/K/J/L/←/→/↑/↓/M/F/P/R/,/./0-9）、
 * 音量/倍速/循环持久化、断点续播记忆、逐帧步进、90°旋转、一键高清截帧 PNG、画中画。
 */
const VideoPlayer = {
    VOLUME_KEY: 'aismart-vp-volume',
    MUTED_KEY: 'aismart-vp-muted',
    RATE_KEY: 'aismart-vp-rate',
    LOOP_KEY: 'aismart-vp-loop',
    AUTO_NEXT_KEY: 'aismart-vp-autonext',
    QUALITY_KEY: 'aismart-vp-quality',
    RESUME_KEY: 'aismart-vp-resume',
    SPEED_OPTIONS: [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4],

    _state: null,

    isActive() {
        return Boolean(this._state && this._state.video);
    },

    _formatTime(sec) {
        if (!Number.isFinite(sec) || sec < 0) return '00:00';
        const total = Math.floor(sec);
        const h = Math.floor(total / 3600);
        const m = Math.floor((total % 3600) / 60);
        const s = total % 60;
        const mm = String(m).padStart(2, '0');
        const ss = String(s).padStart(2, '0');
        return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
    },

    _loadResumeMap() {
        try {
            const raw = localStorage.getItem(this.RESUME_KEY);
            const parsed = raw ? JSON.parse(raw) : {};
            return parsed && typeof parsed === 'object' ? parsed : {};
        } catch (_) {
            return {};
        }
    },

    _saveResumeTime(fileKey, timeSec, duration) {
        if (!fileKey || !Number.isFinite(duration) || duration < 15) return;
        const map = this._loadResumeMap();
        if (!Number.isFinite(timeSec) || timeSec < 3 || timeSec >= duration - 4) {
            delete map[fileKey];
        } else {
            map[fileKey] = { t: Math.round(timeSec * 10) / 10, ts: Date.now() };
            const keys = Object.keys(map);
            if (keys.length > 300) {
                keys.sort((a, b) => (map[a].ts || 0) - (map[b].ts || 0));
                keys.slice(0, keys.length - 300).forEach(k => delete map[k]);
            }
        }
        try { localStorage.setItem(this.RESUME_KEY, JSON.stringify(map)); } catch (_) { }
    },

    _getResumeTime(fileKey) {
        if (!fileKey) return null;
        const entry = this._loadResumeMap()[fileKey];
        return entry && Number.isFinite(entry.t) && entry.t >= 3 ? entry.t : null;
    },

    _svg(name) {
        const attrs = 'width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
        switch (name) {
            case 'play': return `<svg ${attrs} fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
            case 'pause': return `<svg ${attrs} fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`;
            case 'vol-high': return `<svg ${attrs}><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>`;
            case 'vol-mute': return `<svg ${attrs}><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;
            case 'loop': return `<svg ${attrs}><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>`;
            case 'autonext': return `<svg ${attrs}><polygon points="4 6 13 12 4 18 4 6" fill="currentColor"/><polygon points="13 6 20 12 13 18 13 6" fill="currentColor"/><line x1="21" y1="6" x2="21" y2="18"/></svg>`;
            case 'prev-frame': return `<svg ${attrs}><line x1="5" y1="5" x2="5" y2="19"/><polygon points="19 6 9 12 19 18 19 6" fill="currentColor"/></svg>`;
            case 'next-frame': return `<svg ${attrs}><line x1="19" y1="5" x2="19" y2="19"/><polygon points="5 6 15 12 5 18 5 6" fill="currentColor"/></svg>`;
            case 'rotate': return `<svg ${attrs}><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>`;
            case 'camera': return `<svg ${attrs}><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>`;
            case 'pip': return `<svg ${attrs}><rect x="2" y="3" width="20" height="14" rx="2"/><rect x="12" y="9" width="8" height="6" rx="1" fill="currentColor"/></svg>`;
            case 'fullscreen': return `<svg ${attrs}><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>`;
            case 'exit-fullscreen': return `<svg ${attrs}><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/></svg>`;
            case 'help': return `<svg ${attrs}><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
            default: return '';
        }
    },

    mount(container, video, file, options = {}) {
        this.unmount();

        video.controls = false;
        video.classList.add('vp-video');

        // 恢复持久化的音量 / 静音 / 倍速 / 循环
        const savedVol = parseFloat(localStorage.getItem(this.VOLUME_KEY));
        if (Number.isFinite(savedVol) && savedVol >= 0 && savedVol <= 1) video.volume = savedVol;
        video.muted = localStorage.getItem(this.MUTED_KEY) === '1';
        const savedRate = parseFloat(localStorage.getItem(this.RATE_KEY));
        const baseRate = Number.isFinite(savedRate) && savedRate >= 0.25 && savedRate <= 4 ? Math.round(savedRate * 100) / 100 : 1;
        video.defaultPlaybackRate = baseRate;
        video.playbackRate = baseRate;
        const savedLoop = localStorage.getItem(this.LOOP_KEY) === '1';
        const savedAutoNext = !savedLoop && localStorage.getItem(this.AUTO_NEXT_KEY) === '1';
        video.loop = savedLoop;

        const shell = document.createElement('div');
        shell.className = 'vp-shell vp-loading';
        shell.innerHTML = `
            <div class="vp-stage"></div>
            <div class="vp-boost-badge" aria-live="polite"><span class="vp-boost-arrows">»</span><span class="vp-boost-text">2.0x 快进中</span></div>
            <div class="vp-osd" aria-live="polite"></div>
            <button type="button" class="vp-big-play" title="播放 (Space)" aria-label="播放">${this._svg('play')}</button>
            <div class="vp-mini-progress"><div class="vp-mini-progress-fill"></div></div>
            <div class="vp-controls">
                <div class="vp-progress-wrap" role="slider" aria-label="播放进度">
                    <div class="vp-progress-track">
                        <div class="vp-progress-buffered"></div>
                        <div class="vp-progress-played"></div>
                        <div class="vp-progress-thumb"></div>
                    </div>
                    <div class="vp-time-tooltip"><div class="vp-preview-thumb"></div><span class="vp-preview-time">00:00</span></div>
                </div>
                <div class="vp-row">
                    <div class="vp-group">
                        <button type="button" class="vp-btn vp-btn-prev" data-tip="上一个  ←" aria-label="上一个 (←)">${this._svg('prev-frame')}</button>
                        <button type="button" class="vp-btn vp-btn-play" data-tip="播放 / 暂停  Space · K" aria-label="播放 / 暂停 (Space / K)">${this._svg('play')}</button>
                        <button type="button" class="vp-btn vp-btn-next" data-tip="下一个  →" aria-label="下一个 (→)">${this._svg('next-frame')}</button>
                        <div class="vp-volume-box">
                            <button type="button" class="vp-btn vp-btn-mute" data-tip="静音  M（音量 ↑ / ↓）" aria-label="静音 (M)">${this._svg('vol-high')}</button>
                            <input type="range" class="vp-volume-slider" min="0" max="1" step="0.02" value="${video.muted ? 0 : video.volume}" title="音量 (↑ / ↓)" aria-label="音量" />
                        </div>
                        <span class="vp-time-display">
                            <span class="vp-time-cur">00:00</span>
                            <span class="vp-time-sep"> / </span>
                            <span class="vp-time-dur">00:00</span>
                        </span>
                    </div>
                    <div class="vp-group">
                        <div class="vp-quality-wrap">
                            <button type="button" class="vp-btn vp-btn-quality" data-tip="清晰度切换（支持任意拖动）" aria-label="清晰度切换">原画</button>
                            <div class="vp-quality-menu">
                                <button type="button" class="vp-speed-item active" data-quality="original">原画</button>
                            </div>
                        </div>
                        <div class="vp-sub-wrap" hidden>
                            <button type="button" class="vp-btn vp-btn-sub" data-tip="外挂字幕  CC" aria-label="外挂字幕">CC</button>
                            <div class="vp-sub-menu"></div>
                        </div>
                        <div class="vp-speed-wrap">
                            <button type="button" class="vp-btn vp-btn-speed" data-tip="倍速  C 加速 · X 减速 · Z 重置" aria-label="倍速播放">${baseRate === 1 ? '倍速' : `${baseRate}x`}</button>
                            <div class="vp-speed-menu">
                                ${this.SPEED_OPTIONS.slice().reverse().map(r => `<button type="button" class="vp-speed-item${r === baseRate ? ' active' : ''}" data-rate="${r}">${r}x</button>`).join('')}
                            </div>
                        </div>
                        <button type="button" class="vp-btn vp-btn-autonext${savedAutoNext ? ' active' : ''}" data-tip="自动连播下一个  N" aria-label="自动连播下一个视频 (N)">${this._svg('autonext')}</button>
                        <button type="button" class="vp-btn vp-btn-loop${savedLoop ? ' active' : ''}" data-tip="单曲循环  R" aria-label="单曲循环 (R)">${this._svg('loop')}</button>
                        <button type="button" class="vp-btn vp-btn-rotate" data-tip="旋转 90°" aria-label="旋转 90°">${this._svg('rotate')}</button>
                        <button type="button" class="vp-btn vp-btn-shot" data-tip="高清截帧 PNG  S" aria-label="高清截帧 (S)">${this._svg('camera')}</button>
                        <button type="button" class="vp-btn vp-btn-pip" data-tip="画中画  P" aria-label="画中画 (P)">${this._svg('pip')}</button>
                        <div class="vp-help-wrap">
                            <button type="button" class="vp-btn vp-btn-help" data-tip="全部快捷键  ?" aria-label="快捷键说明 (?)">${this._svg('help')}</button>
                            <div class="vp-help-panel">
                                <div class="vp-help-title">⌨️ 视频播放器快捷键</div>
                                <div class="vp-help-grid">
                                    <div class="vp-help-row"><span class="vp-help-label">播放 / 暂停</span><kbd>Space / K</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">上 / 下一个</span><kbd>← / →</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">快退 / 快进 5s</span><kbd>A / D</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">快退 / 快进 10s</span><kbd>J / L</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">长按临时 2x</span><kbd>长按 D / L</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">进度微调 5s</span><kbd>Shift+←/→</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">加速 / 减速</span><kbd>C / X</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">重置 / 切回倍速</span><kbd>Z</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">逐帧步进</span><kbd>, / .</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">百分比秒跳</span><kbd>0 ~ 9</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">音量 / 静音</span><kbd>↑↓ / M</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">单曲循环 / 连播</span><kbd>R / N</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">高清截帧</span><kbd>S</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">画中画 / 全屏</span><kbd>P / F</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">缩放 / 拖拽平移</span><kbd>滚轮 / 拖拽</kbd></div>
                                    <div class="vp-help-row"><span class="vp-help-label">打开 / 关闭帮助</span><kbd>? / H</kbd></div>
                                </div>
                            </div>
                        </div>
                        <button type="button" class="vp-btn vp-btn-fs" data-tip="全屏  F（双击画面）" aria-label="全屏 (F)">${this._svg('fullscreen')}</button>
                    </div>
                </div>
            </div>
        `;

        const stage = shell.querySelector('.vp-stage');
        stage.appendChild(video);
        container.appendChild(shell);

        const state = {
            shell,
            stage,
            video,
            file,
            fileKey: file ? (file.relative_path || String(file.id || '')) : '',
            baseRate,
            lastCustomRate: baseRate !== 1 ? baseRate : 1.5,
            onPrev: options.onPrev || null,
            onNext: options.onNext || null,
            onNextVideo: options.onNextVideo || null,
            onRotate: options.onRotate || null,
            autoNext: savedAutoNext,
            autoNextTimer: null,
            rotation: 0,
            osdTimer: null,
            idleTimer: null,
            resumeTimer: null,
            boostTimer: null,
            boostActive: false,
            boostKey: null,
            scrubbing: false,
            clickTimer: null,
            videoDownX: 0,
            videoDownY: 0,
            spriteMeta: null,
            spriteAbort: null,
            spriteRequested: false,
            spriteDelayTimer: null,
            metaAbort: null,
            sessionId: options.sessionId || (typeof Viewer !== 'undefined' && typeof Viewer._getTabSessionId === 'function' ? Viewer._getTabSessionId() : ''),
            realDuration: 0,
            streamOffsetSec: 0,
            isTranscodeStream: false,
            isHlsStream: false,
            hlsController: null,
            hlsAvailable: false,
            preferHls: false,
            hasAudio: true,
            initialSeekSec: options.seekSec != null ? Math.max(0, Number(options.seekSec) || 0) : null,
            currentQuality: 'original',
            needsTranscode: false,
            encodedRel: file && file.relative_path
                ? encodeURIComponent(file.relative_path).replace(/%2F/g, '/').replace(/%5C/g, '/')
                : '',
            els: {
                boostBadge: shell.querySelector('.vp-boost-badge'),
                boostText: shell.querySelector('.vp-boost-text'),
                osd: shell.querySelector('.vp-osd'),
                bigPlay: shell.querySelector('.vp-big-play'),
                miniFill: shell.querySelector('.vp-mini-progress-fill'),
                controls: shell.querySelector('.vp-controls'),
                progressWrap: shell.querySelector('.vp-progress-wrap'),
                buffered: shell.querySelector('.vp-progress-buffered'),
                played: shell.querySelector('.vp-progress-played'),
                thumb: shell.querySelector('.vp-progress-thumb'),
                tooltip: shell.querySelector('.vp-time-tooltip'),
                previewThumb: shell.querySelector('.vp-preview-thumb'),
                previewTime: shell.querySelector('.vp-preview-time'),
                btnPrev: shell.querySelector('.vp-btn-prev'),
                btnPlay: shell.querySelector('.vp-btn-play'),
                btnNext: shell.querySelector('.vp-btn-next'),
                btnMute: shell.querySelector('.vp-btn-mute'),
                volSlider: shell.querySelector('.vp-volume-slider'),
                timeCur: shell.querySelector('.vp-time-cur'),
                timeDur: shell.querySelector('.vp-time-dur'),
                btnQuality: shell.querySelector('.vp-btn-quality'),
                qualityMenu: shell.querySelector('.vp-quality-menu'),
                subWrap: shell.querySelector('.vp-sub-wrap'),
                btnSub: shell.querySelector('.vp-btn-sub'),
                subMenu: shell.querySelector('.vp-sub-menu'),
                btnSpeed: shell.querySelector('.vp-btn-speed'),
                speedMenu: shell.querySelector('.vp-speed-menu'),
                btnAutoNext: shell.querySelector('.vp-btn-autonext'),
                btnLoop: shell.querySelector('.vp-btn-loop'),
                btnRotate: shell.querySelector('.vp-btn-rotate'),
                btnShot: shell.querySelector('.vp-btn-shot'),
                btnPip: shell.querySelector('.vp-btn-pip'),
                btnHelp: shell.querySelector('.vp-btn-help'),
                helpPanel: shell.querySelector('.vp-help-panel'),
                btnFs: shell.querySelector('.vp-btn-fs'),
            },
            cleanups: [],
        };
        this._state = state;

        const on = (el, ev, fn, opts) => {
            if (!el) return;
            el.addEventListener(ev, fn, opts);
            state.cleanups.push(() => el.removeEventListener(ev, fn, opts));
        };

        const syncPlayUI = () => {
            const paused = video.paused;
            shell.classList.toggle('vp-paused', paused);
            state.els.btnPlay.innerHTML = this._svg(paused ? 'play' : 'pause');
            if (paused) {
                shell.classList.remove('vp-idle');
                if (state.idleTimer) clearTimeout(state.idleTimer);
            } else {
                bumpIdle();
            }
        };

        const getDuration = () => {
            if (state.realDuration > 0) return state.realDuration;
            return Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
        };

        const getCurrentTime = () => {
            const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
            return state.isTranscodeStream ? (state.streamOffsetSec + cur) : cur;
        };

        const seekTo = (targetSec) => {
            const dur = getDuration();
            const clamped = dur > 0 ? Math.max(0, Math.min(dur - 0.1, targetSec)) : Math.max(0, targetSec);
            if (state.isTranscodeStream) {
                this._loadStreamAt(state, state.currentQuality, clamped, !video.paused);
            } else {
                try { video.currentTime = clamped; } catch (_) { }
            }
        };
        state.getDuration = getDuration;
        state.getCurrentTime = getCurrentTime;
        state.seekTo = seekTo;

        const syncTimeUI = () => {
            const dur = getDuration();
            const cur = getCurrentTime();
            const pct = dur > 0 ? Math.max(0, Math.min(100, (cur / dur) * 100)) : 0;
            state.els.timeCur.textContent = this._formatTime(cur);
            state.els.timeDur.textContent = this._formatTime(dur);
            if (!state.scrubbing) {
                state.els.played.style.width = `${pct}%`;
                state.els.thumb.style.left = `${pct}%`;
            }
            state.els.miniFill.style.width = `${pct}%`;
        };

        const syncBufferUI = () => {
            const dur = getDuration();
            if (dur <= 0 || !video.buffered || video.buffered.length === 0) return;
            const end = (state.isTranscodeStream ? state.streamOffsetSec : 0) + video.buffered.end(video.buffered.length - 1);
            const pct = Math.max(0, Math.min(100, (end / dur) * 100));
            state.els.buffered.style.width = `${pct}%`;
        };

        const syncVolUI = () => {
            const muted = video.muted || video.volume === 0;
            state.els.btnMute.innerHTML = this._svg(muted ? 'vol-mute' : 'vol-high');
            state.els.volSlider.value = String(muted ? 0 : video.volume);
        };

        const bumpIdle = () => {
            shell.classList.remove('vp-idle');
            if (state.idleTimer) clearTimeout(state.idleTimer);
            if (!video.paused && !state.scrubbing && !shell.classList.contains('vp-menu-open')) {
                state.idleTimer = setTimeout(() => shell.classList.add('vp-idle'), 2800);
            }
        };

        const enforceRate = () => {
            if (!state.boostActive && Math.abs(video.playbackRate - state.baseRate) > 0.005) {
                video.defaultPlaybackRate = state.baseRate;
                video.playbackRate = state.baseRate;
            }
        };

        // ─── 视频事件 ───
        on(video, 'canplay', () => {
            shell.classList.remove('vp-loading');
            enforceRate();
            syncPlayUI();
            syncTimeUI();
            syncBufferUI();
        });
        on(video, 'loadedmetadata', () => {
            enforceRate();
            syncTimeUI();
            // 断点续播（若未显式传入视频搜图 seekSec 且未在 HLS 启动阶段已定位）
            if (options.seekSec == null && !state.isHlsStream) {
                const savedSec = this._getResumeTime(state.fileKey);
                if (savedSec != null && Number.isFinite(video.duration) && savedSec < video.duration - 4) {
                    try {
                        video.currentTime = savedSec;
                        this._showOsd(`↻ 已从 ${this._formatTime(savedSec)} 续播`);
                    } catch (_) { }
                }
            }
        });
        on(video, 'play', () => {
            enforceRate();
            syncPlayUI();
        });
        on(video, 'pause', () => {
            syncPlayUI();
            this._saveResumeTime(state.fileKey, video.currentTime, video.duration);
        });
        on(video, 'ended', () => {
            syncPlayUI();
            this._saveResumeTime(state.fileKey, video.duration, video.duration);
            if (state.autoNext && !video.loop) {
                if (state.autoNextTimer) clearTimeout(state.autoNextTimer);
                this._showOsd('⏭ 即将自动播放下一个视频...');
                state.autoNextTimer = setTimeout(() => {
                    state.autoNextTimer = null;
                    if (this._state !== state || !state.autoNext) return;
                    const switched = typeof state.onNextVideo === 'function'
                        ? state.onNextVideo()
                        : (typeof state.onNext === 'function' ? (state.onNext(), true) : false);
                    if (!switched) {
                        this._showOsd('已是当前页最后一个视频');
                    }
                }, 450);
            }
        });
        on(video, 'timeupdate', syncTimeUI);
        on(video, 'progress', syncBufferUI);
        on(video, 'volumechange', () => {
            syncVolUI();
            try {
                localStorage.setItem(this.VOLUME_KEY, String(video.volume));
                localStorage.setItem(this.MUTED_KEY, video.muted ? '1' : '0');
            } catch (_) { }
        });

        // 每 3 秒保存断点续播
        state.resumeTimer = setInterval(() => {
            if (!video.paused && Number.isFinite(video.duration)) {
                this._saveResumeTime(state.fileKey, video.currentTime, video.duration);
            }
        }, 3000);

        // ─── 视频画面点击：仅非拖拽时单击播放/暂停、双击全屏（拖拽平移视频不误触暂停） ───
        on(video, 'mousedown', (e) => {
            state.videoDownX = e.clientX;
            state.videoDownY = e.clientY;
        });
        on(video, 'click', (e) => {
            e.stopPropagation();
            if (state.touchHandled) {
                state.touchHandled = false;
                return;
            }
            const moved = Math.abs(e.clientX - state.videoDownX) >= 5 || Math.abs(e.clientY - state.videoDownY) >= 5;
            if (moved) return;
            if (state.clickTimer) {
                clearTimeout(state.clickTimer);
                state.clickTimer = null;
                this.toggleFullscreen();
                return;
            }
            state.clickTimer = setTimeout(() => {
                state.clickTimer = null;
                this.togglePlay();
            }, 210);
        });

        // ─── 手机端触屏手势：长按画面 2x 倍速快进（松手恢复）、双击左/右 ±10s、双击中央播放/暂停 ───
        let touchHoldTimer = null;
        let lastTapTime = 0;
        let touchStartX = 0;
        let touchStartY = 0;
        let touchMoved = false;
        on(video, 'touchstart', (e) => {
            if (e.touches.length !== 1) return;
            const t = e.touches[0];
            touchStartX = t.clientX;
            touchStartY = t.clientY;
            touchMoved = false;
            if (touchHoldTimer) clearTimeout(touchHoldTimer);
            touchHoldTimer = setTimeout(() => {
                touchHoldTimer = null;
                if (!touchMoved) {
                    state.touchHandled = true;
                    this._startBoost();
                }
            }, 350);
        }, { passive: true });
        on(video, 'touchmove', (e) => {
            if (e.touches.length !== 1) return;
            const t = e.touches[0];
            if (Math.abs(t.clientX - touchStartX) > 10 || Math.abs(t.clientY - touchStartY) > 10) {
                touchMoved = true;
                if (touchHoldTimer) {
                    clearTimeout(touchHoldTimer);
                    touchHoldTimer = null;
                }
            }
        }, { passive: true });
        on(video, 'touchend', (e) => {
            if (touchHoldTimer) {
                clearTimeout(touchHoldTimer);
                touchHoldTimer = null;
            }
            if (state.boostActive) {
                this._endBoost();
                state.touchHandled = true;
                return;
            }
            if (touchMoved) return;
            const now = Date.now();
            if (now - lastTapTime < 280) {
                lastTapTime = 0;
                state.touchHandled = true;
                if (state.clickTimer) {
                    clearTimeout(state.clickTimer);
                    state.clickTimer = null;
                }
                const rect = video.getBoundingClientRect();
                const ratioX = rect.width > 0 ? (touchStartX - rect.left) / rect.width : 0.5;
                if (ratioX < 0.35) {
                    this.seekBy(-10);
                } else if (ratioX > 0.65) {
                    this.seekBy(10);
                } else {
                    this.togglePlay();
                }
            } else {
                lastTapTime = now;
                bumpIdle();
            }
        }, { passive: true });
        on(video, 'touchcancel', () => {
            if (touchHoldTimer) {
                clearTimeout(touchHoldTimer);
                touchHoldTimer = null;
            }
            if (state.boostActive) this._endBoost();
        }, { passive: true });

        on(shell, 'mousemove', bumpIdle);
        on(shell, 'mouseenter', bumpIdle);
        on(shell, 'mouseleave', () => {
            if (!video.paused && !state.scrubbing) shell.classList.add('vp-idle');
        });

        on(state.els.bigPlay, 'click', (e) => { e.stopPropagation(); this.togglePlay(); });
        on(state.els.btnPlay, 'click', (e) => { e.stopPropagation(); this.togglePlay(); });
        on(state.els.btnMute, 'click', (e) => { e.stopPropagation(); this.toggleMute(); });
        on(state.els.volSlider, 'input', (e) => {
            e.stopPropagation();
            const v = parseFloat(e.target.value);
            video.volume = v;
            video.muted = v === 0;
            this._showOsd(v === 0 ? '🔇 静音' : `🔊 ${Math.round(v * 100)}%`);
        });

        // ─── 进度条拖拽 & 悬停时间戳 ───
        const ratioFromEvent = (e) => {
            const rect = state.els.progressWrap.getBoundingClientRect();
            return rect.width > 0 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : 0;
        };
        const updateTooltip = (ratio) => {
            const dur = getDuration();
            const targetSec = dur * ratio;
            state.els.previewTime.textContent = this._formatTime(targetSec);

            const meta = state.spriteMeta;
            if (meta && meta.url && meta.count > 0 && meta.cols > 0) {
                const idx = Math.max(0, Math.min(meta.count - 1, Math.floor(targetSec / meta.interval)));
                const col = idx % meta.cols;
                const row = Math.floor(idx / meta.cols);
                state.els.previewThumb.style.backgroundPosition = `${-col * meta.tile_w}px ${-row * meta.tile_h}px`;
            }

            // 防止预览卡片在进度条最左/最右端被裁切
            const wrapW = state.els.progressWrap.clientWidth || 1;
            const tipW = state.els.tooltip.offsetWidth || (meta ? meta.tile_w + 10 : 48);
            const rawX = ratio * wrapW;
            const clampedX = Math.max(tipW / 2, Math.min(wrapW - tipW / 2, rawX));
            state.els.tooltip.style.left = `${clampedX.toFixed(1)}px`;
        };
        let pendingScrubRatio = null;
        on(state.els.progressWrap, 'pointermove', (e) => {
            const r = ratioFromEvent(e);
            updateTooltip(r);
            if (state.scrubbing) {
                pendingScrubRatio = r;
                state.els.played.style.width = `${r * 100}%`;
                state.els.thumb.style.left = `${r * 100}%`;
                const dur = getDuration();
                // 实时转码流与按需 HLS 均在松手时提交一次最终 seek，避免拖动过程中每秒发 60 次分片抢占
                if (!state.isTranscodeStream && !state.isHlsStream && dur > 0) {
                    video.currentTime = dur * r;
                }
            }
        });
        on(state.els.progressWrap, 'pointerdown', (e) => {
            e.stopPropagation();
            state.scrubbing = true;
            shell.classList.add('vp-scrubbing');
            try { state.els.progressWrap.setPointerCapture(e.pointerId); } catch (_) { }
            const r = ratioFromEvent(e);
            pendingScrubRatio = r;
            updateTooltip(r);
            state.els.played.style.width = `${r * 100}%`;
            state.els.thumb.style.left = `${r * 100}%`;
            const dur = getDuration();
            if (!state.isTranscodeStream && !state.isHlsStream && dur > 0) {
                video.currentTime = dur * r;
            }
        });
        on(state.els.progressWrap, 'pointerup', (e) => {
            if (!state.scrubbing) return;
            state.scrubbing = false;
            shell.classList.remove('vp-scrubbing');
            try { state.els.progressWrap.releasePointerCapture(e.pointerId); } catch (_) { }
            if ((state.isTranscodeStream || state.isHlsStream) && pendingScrubRatio != null) {
                const dur = getDuration();
                if (dur > 0) seekTo(dur * pendingScrubRatio);
            }
            pendingScrubRatio = null;
            bumpIdle();
        });

        // ─── 上一个/下一个、倍速 / 循环 / 旋转 / 截帧 / 画中画 / 全屏 ───
        on(state.els.btnPrev, 'click', (e) => { e.stopPropagation(); if (state.onPrev) state.onPrev(); });
        on(state.els.btnNext, 'click', (e) => { e.stopPropagation(); if (state.onNext) state.onNext(); });

        const closeMenus = () => {
            state.els.speedMenu.classList.remove('show');
            state.els.qualityMenu.classList.remove('show');
            state.els.subMenu.classList.remove('show');
            state.els.helpPanel.classList.remove('show');
            shell.classList.remove('vp-menu-open');
        };
        state.closeMenus = closeMenus;

        on(state.els.btnHelp, 'click', (e) => {
            e.stopPropagation();
            const willOpen = !state.els.helpPanel.classList.contains('show');
            closeMenus();
            if (willOpen) {
                state.els.helpPanel.classList.add('show');
                shell.classList.add('vp-menu-open');
            }
        });

        on(state.els.btnQuality, 'click', (e) => {
            e.stopPropagation();
            const willOpen = !state.els.qualityMenu.classList.contains('show');
            closeMenus();
            if (willOpen) {
                state.els.qualityMenu.classList.add('show');
                shell.classList.add('vp-menu-open');
            }
        });

        on(state.els.btnSub, 'click', (e) => {
            e.stopPropagation();
            const willOpen = !state.els.subMenu.classList.contains('show');
            closeMenus();
            if (willOpen) {
                state.els.subMenu.classList.add('show');
                shell.classList.add('vp-menu-open');
            }
        });

        on(state.els.btnSpeed, 'click', (e) => {
            e.stopPropagation();
            const willOpen = !state.els.speedMenu.classList.contains('show');
            closeMenus();
            if (willOpen) {
                state.els.speedMenu.classList.add('show');
                shell.classList.add('vp-menu-open');
            }
        });
        state.els.speedMenu.querySelectorAll('.vp-speed-item').forEach(btn => {
            on(btn, 'click', (e) => {
                e.stopPropagation();
                const rate = parseFloat(btn.dataset.rate) || 1;
                this.setRate(rate);
                closeMenus();
            });
        });
        on(document, 'click', (e) => {
            if (!e.target.closest('.vp-speed-wrap, .vp-quality-wrap, .vp-sub-wrap, .vp-help-wrap')) {
                closeMenus();
            }
        });

        on(state.els.btnAutoNext, 'click', (e) => { e.stopPropagation(); this.toggleAutoNext(); });
        on(state.els.btnLoop, 'click', (e) => { e.stopPropagation(); this.toggleLoop(); });
        on(state.els.btnRotate, 'click', (e) => { e.stopPropagation(); this.rotateVideo(); });
        on(state.els.btnShot, 'click', (e) => { e.stopPropagation(); this.captureFrame(); });
        on(state.els.btnPip, 'click', (e) => { e.stopPropagation(); this.togglePiP(); });
        on(state.els.btnFs, 'click', (e) => { e.stopPropagation(); this.toggleFullscreen(); });

        on(document, 'fullscreenchange', () => {
            const isFs = document.fullscreenElement === shell;
            state.els.btnFs.innerHTML = this._svg(isFs ? 'exit-fullscreen' : 'fullscreen');
        });

        // 长按 D / L 松开恢复倍速（短按则快进 5s / 10s）
        on(document, 'keyup', (e) => {
            const k = (e.key || '').toLowerCase();
            if (state.boostKey && k === state.boostKey) {
                const step = state.boostKey === 'l' ? 10 : 5;
                state.boostKey = null;
                if (state.boostTimer) {
                    clearTimeout(state.boostTimer);
                    state.boostTimer = null;
                }
                if (state.boostActive) {
                    this._endBoost();
                } else {
                    this.seekBy(step);
                }
            }
        });

        syncVolUI();
        syncPlayUI();

        // 后台非阻塞加载：清晰度档位/真实时长/外挂字幕立即可查；
        // 雪碧图全片 FFmpeg 抽帧改为懒加载（鼠标移入进度条或停留满 2.5s 后才触发），避免快切视频打爆机械盘。
        if (file && file.relative_path) {
            this._loadVideoMeta(state, file.relative_path);
            const requestSprite = () => {
                if (this._state !== state || state.spriteRequested) return;
                state.spriteRequested = true;
                if (state.spriteDelayTimer) {
                    clearTimeout(state.spriteDelayTimer);
                    state.spriteDelayTimer = null;
                }
                this._loadSpritePreview(state, file.relative_path);
            };
            on(state.els.progressWrap, 'pointerenter', requestSprite, { once: true });
            state.spriteDelayTimer = setTimeout(requestSprite, 2500);
        }
    },

    async _loadVideoMeta(state, relPath) {
        try {
            const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
            state.metaAbort = ac;
            const resp = await fetch(`/api/video-meta/${state.encodedRel}`, ac ? { signal: ac.signal } : undefined);
            if (!resp.ok || this._state !== state) return;
            const meta = await resp.json();
            if (!meta || this._state !== state) return;
            if (Number.isFinite(meta.duration) && meta.duration > 0) {
                state.realDuration = meta.duration;
                state.els.timeDur.textContent = this._formatTime(meta.duration);
            }
            state.needsTranscode = Boolean(meta.needs_transcode);
            state.hlsAvailable = Boolean(meta.hls_available);
            state.preferHls = Boolean(meta.prefer_hls);
            if (meta.has_audio !== undefined) state.hasAudio = Boolean(meta.has_audio);
            if (state.needsTranscode) {
                state.isTranscodeStream = true;
                // 长片非原生视频：若浏览器支持 HLS/MSE，自动平滑切换为按需 4s HLS 分片播放，支持任意毫秒拖拽！
                if (state.preferHls && typeof GalleryHlsController !== 'undefined' && GalleryHlsController.isSupported()) {
                    const curSec = Number.isFinite(state.video.currentTime) ? state.video.currentTime : 0;
                    const resumeSec = state.initialSeekSec != null
                        ? state.initialSeekSec
                        : (curSec > 0.2 ? curSec : (this._getResumeTime(state.fileKey) || 0));
                    const wantAutoPlay = !state.video.paused || Boolean(state.video.autoplay);
                    this._loadStreamAt(state, state.currentQuality, resumeSec, wantAutoPlay);
                }
            }
            // 填充清晰度菜单
            if (Array.isArray(meta.qualities) && meta.qualities.length > 0) {
                const menu = state.els.qualityMenu;
                menu.innerHTML = '';
                meta.qualities.forEach(q => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = `vp-speed-item${q.id === state.currentQuality ? ' active' : ''}`;
                    btn.dataset.quality = q.id;
                    btn.textContent = q.label;
                    btn.addEventListener('click', (e) => {
                        e.stopPropagation();
                        this._switchQuality(state, q.id, q.label);
                        menu.classList.remove('show');
                        state.shell.classList.remove('vp-menu-open');
                    });
                    menu.appendChild(btn);
                });
            }
            // 填充外挂字幕轨道
            if (Array.isArray(meta.subtitles) && meta.subtitles.length > 0) {
                this._attachSubtitles(state, meta.subtitles);
            }
        } catch (_) { }
    },

    _switchQuality(state, qualityId, label) {
        if (this._state !== state || state.currentQuality === qualityId) return;
        const curSec = state.getCurrentTime ? state.getCurrentTime() : (state.video.currentTime || 0);
        const wasPlaying = !state.video.paused;
        state.currentQuality = qualityId;
        state.els.btnQuality.textContent = label || qualityId;
        state.els.qualityMenu.querySelectorAll('.vp-speed-item').forEach(el => {
            el.classList.toggle('active', el.dataset.quality === qualityId);
        });
        try { localStorage.setItem(this.QUALITY_KEY, qualityId); } catch (_) { }
        this._showOsd(`🎬 切换画质：${label || qualityId}`);
        this._loadStreamAt(state, qualityId, curSec, wasPlaying);
    },

    _destroyHls(state) {
        if (state && state.hlsController) {
            try { state.hlsController.destroy(); } catch (_) { }
            state.hlsController = null;
        }
        if (state) state.isHlsStream = false;
    },

    _loadStreamAt(state, qualityId, startSec, autoPlay) {
        if (this._state !== state || !state.encodedRel) return;
        const video = state.video;
        this._destroyHls(state);
        const isNativeOriginal = qualityId === 'original' && !state.needsTranscode;
        const sidParam = state.sessionId ? `sid=${encodeURIComponent(state.sessionId)}` : '';
        if (isNativeOriginal) {
            state.isTranscodeStream = false;
            state.streamOffsetSec = 0;
            video.src = `/api/video/${state.encodedRel}${sidParam ? `?${sidParam}` : ''}`;
            video.addEventListener('loadedmetadata', () => {
                if (this._state !== state) return;
                if (startSec > 0.2) {
                    try { video.currentTime = startSec; } catch (_) { }
                }
                video.playbackRate = state.baseRate;
                if (autoPlay) video.play().catch(() => { });
            }, { once: true });
            video.load();
            return;
        }

        // 优先尝试按需 4s fMP4 HLS（拖拽保留 SSD 已转分片、往回拖 0ms 秒回），不支持或异常自动回退 /api/video-stream/
        const useHls = Boolean(
            state.hlsAvailable
            && typeof GalleryHlsController !== 'undefined'
            && GalleryHlsController.isSupported()
            && (state.preferHls || qualityId !== 'original')
        );
        if (useHls) {
            const hlsUrl = `/api/video-hls-playlist/${state.encodedRel}?q=${encodeURIComponent(qualityId)}${sidParam ? `&${sidParam}` : ''}`;
            state.isHlsStream = true;
            state.isTranscodeStream = false;
            state.streamOffsetSec = 0;
            state.hlsController = GalleryHlsController.attach(video, hlsUrl, {
                startSec,
                autoPlay,
                hasAudio: state.hasAudio,
                onReady: () => {
                    if (this._state !== state) return;
                    video.playbackRate = state.baseRate;
                },
                onFallback: () => {
                    if (this._state !== state) return;
                    state.hlsAvailable = false;
                    this._loadLegacySeekableStream(state, qualityId, startSec, autoPlay);
                },
            });
            return;
        }

        this._loadLegacySeekableStream(state, qualityId, startSec, autoPlay);
    },

    _loadLegacySeekableStream(state, qualityId, startSec, autoPlay) {
        if (this._state !== state || !state.encodedRel) return;
        const video = state.video;
        this._destroyHls(state);
        const sidParam = state.sessionId ? `sid=${encodeURIComponent(state.sessionId)}` : '';
        state.isTranscodeStream = true;
        state.streamOffsetSec = Math.max(0, startSec);
        video.src = `/api/video-stream/${state.encodedRel}?q=${encodeURIComponent(qualityId)}&start=${state.streamOffsetSec.toFixed(2)}${sidParam ? `&${sidParam}` : ''}`;
        video.addEventListener('canplay', () => {
            if (this._state !== state) return;
            video.playbackRate = state.baseRate;
            if (autoPlay) video.play().catch(() => { });
        }, { once: true });
        video.load();
    },

    _attachSubtitles(state, subtitles) {
        const video = state.video;
        const menu = state.els.subMenu;
        menu.innerHTML = '';
        state.els.subWrap.hidden = false;

        const tracks = [];
        subtitles.forEach((sub, idx) => {
            const trackEl = document.createElement('track');
            trackEl.kind = 'subtitles';
            trackEl.label = sub.label;
            trackEl.srclang = sub.lang || 'zh';
            trackEl.src = sub.url;
            if (idx === 0) trackEl.default = true;
            video.appendChild(trackEl);
            tracks.push({ sub, trackEl });
        });

        const selectTrack = (activeIdx) => {
            Array.from(video.textTracks || []).forEach((tt, idx) => {
                tt.mode = idx === activeIdx ? 'showing' : 'disabled';
            });
            state.els.btnSub.classList.toggle('active', activeIdx >= 0);
            menu.querySelectorAll('.vp-speed-item').forEach(btn => {
                btn.classList.toggle('active', Number(btn.dataset.subIdx) === activeIdx);
            });
            this._showOsd(activeIdx >= 0 ? `💬 字幕：${subtitles[activeIdx].label}` : '💬 字幕已关闭');
        };

        const offBtn = document.createElement('button');
        offBtn.type = 'button';
        offBtn.className = 'vp-speed-item';
        offBtn.dataset.subIdx = '-1';
        offBtn.textContent = '关闭字幕';
        offBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            selectTrack(-1);
            menu.classList.remove('show');
            state.shell.classList.remove('vp-menu-open');
        });
        menu.appendChild(offBtn);

        subtitles.forEach((sub, idx) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `vp-speed-item${idx === 0 ? ' active' : ''}`;
            btn.dataset.subIdx = String(idx);
            btn.textContent = sub.label;
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                selectTrack(idx);
                menu.classList.remove('show');
                state.shell.classList.remove('vp-menu-open');
            });
            menu.appendChild(btn);
        });
        state.els.btnSub.classList.add('active');
    },

    async _loadSpritePreview(state, relPath) {
        try {
            const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
            state.spriteAbort = ac;
            const encoded = encodeURIComponent(relPath).replace(/%2F/g, '/').replace(/%5C/g, '/');
            const resp = await fetch(`/api/video-sprite-meta/${encoded}`, ac ? { signal: ac.signal } : undefined);
            if (!resp.ok || this._state !== state) return;
            const meta = await resp.json();
            if (!meta || !meta.available || !meta.url || this._state !== state) return;
            const img = new Image();
            img.onload = () => {
                if (this._state !== state) return;
                state.spriteMeta = meta;
                const thumb = state.els.previewThumb;
                thumb.style.width = `${meta.tile_w}px`;
                thumb.style.height = `${meta.tile_h}px`;
                thumb.style.backgroundImage = `url("${meta.url}")`;
                thumb.style.backgroundSize = `${meta.cols * meta.tile_w}px ${meta.rows * meta.tile_h}px`;
                state.els.tooltip.classList.add('has-sprite');
            };
            img.src = meta.url;
        } catch (_) {
            // 静默降级为纯时间戳提示
        }
    },

    unmount() {
        const state = this._state;
        if (!state) return;
        this._destroyHls(state);
        if (state.spriteDelayTimer) {
            clearTimeout(state.spriteDelayTimer);
            state.spriteDelayTimer = null;
        }
        if (state.spriteAbort) {
            try { state.spriteAbort.abort(); } catch (_) { }
        }
        if (state.metaAbort) {
            try { state.metaAbort.abort(); } catch (_) { }
        }
        if (state.video && Number.isFinite(state.video.duration)) {
            this._saveResumeTime(state.fileKey, state.video.currentTime, state.video.duration);
        }
        // 彻底中断视频流连接与解码器（防止 detached <video> 继续占连接、啃机械盘和拖住后端转码）
        if (state.video) {
            try {
                state.video.pause();
                if (typeof state.video.removeAttribute === 'function') state.video.removeAttribute('src');
                state.video.src = '';
                if (typeof state.video.load === 'function') state.video.load();
            } catch (_) { }
        }
        if (state.osdTimer) clearTimeout(state.osdTimer);
        if (state.idleTimer) clearTimeout(state.idleTimer);
        if (state.resumeTimer) clearInterval(state.resumeTimer);
        if (state.boostTimer) clearTimeout(state.boostTimer);
        if (state.clickTimer) clearTimeout(state.clickTimer);
        if (state.autoNextTimer) clearTimeout(state.autoNextTimer);
        state.cleanups.forEach(fn => { try { fn(); } catch (_) { } });
        if (state.shell && state.shell.parentNode) {
            state.shell.parentNode.removeChild(state.shell);
        }
        this._state = null;
    },

    _showOsd(text) {
        const state = this._state;
        if (!state || !state.els.osd) return;
        state.els.osd.textContent = text;
        state.els.osd.classList.add('show');
        if (state.osdTimer) clearTimeout(state.osdTimer);
        state.osdTimer = setTimeout(() => {
            if (this._state === state) state.els.osd.classList.remove('show');
        }, 820);
    },

    togglePlay() {
        const state = this._state;
        if (!state) return;
        if (state.video.paused) {
            state.video.play().catch(() => { });
            this._showOsd('▶ 播放');
        } else {
            state.video.pause();
            this._showOsd('⏸ 暂停');
        }
    },

    seekBy(delta) {
        const state = this._state;
        if (!state) return;
        const cur = state.getCurrentTime ? state.getCurrentTime() : state.video.currentTime;
        if (state.seekTo) {
            state.seekTo(cur + delta);
        } else {
            const dur = Number.isFinite(state.video.duration) ? state.video.duration : Infinity;
            state.video.currentTime = Math.max(0, Math.min(dur, cur + delta));
        }
        this._showOsd(delta > 0 ? `» +${delta}s` : `« ${delta}s`);
    },

    stepFrame(dir) {
        const state = this._state;
        if (!state) return;
        if (!state.video.paused) state.video.pause();
        const dur = Number.isFinite(state.video.duration) ? state.video.duration : Infinity;
        state.video.currentTime = Math.max(0, Math.min(dur, state.video.currentTime + dir * (1 / 30)));
        this._showOsd(dir > 0 ? '⏭ 下一帧' : '⏮ 上一帧');
    },

    setRate(rate) {
        const state = this._state;
        if (!state) return;
        const clean = Math.max(0.25, Math.min(4, Math.round(Number(rate) * 100) / 100));
        if (clean !== 1) state.lastCustomRate = clean;
        state.baseRate = clean;
        state.video.defaultPlaybackRate = clean;
        state.video.playbackRate = clean;
        const label = clean === 1 ? '倍速' : `${clean}x`;
        state.els.btnSpeed.textContent = label;
        state.els.speedMenu.querySelectorAll('.vp-speed-item').forEach(el => {
            el.classList.toggle('active', Math.abs(parseFloat(el.dataset.rate) - clean) < 0.01);
        });
        try { localStorage.setItem(this.RATE_KEY, String(clean)); } catch (_) { }
        this._showOsd(`⚡ ${clean.toFixed(clean % 1 === 0 ? 1 : (Math.round(clean * 100) % 10 === 0 ? 1 : 2))}x`);
    },

    nudgeRate(delta) {
        const state = this._state;
        if (!state) return;
        const next = Math.max(0.25, Math.min(4, Math.round((state.baseRate + delta) * 10) / 10));
        this.setRate(next);
    },

    toggleResetRate() {
        const state = this._state;
        if (!state) return;
        if (Math.abs(state.baseRate - 1) > 0.01) {
            state.lastCustomRate = state.baseRate;
            this.setRate(1);
        } else {
            this.setRate(state.lastCustomRate || 1.5);
        }
    },

    _startBoost() {
        const state = this._state;
        if (!state || state.boostActive) return;
        const target = state.baseRate >= 2 ? 3 : 2;
        state.boostActive = true;
        state.video.playbackRate = target;
        if (state.video.paused) state.video.play().catch(() => { });
        state.els.boostText.textContent = `${target.toFixed(1)}x 快进中`;
        state.els.boostBadge.classList.add('show');
    },

    _endBoost() {
        const state = this._state;
        if (!state || !state.boostActive) return;
        state.boostActive = false;
        state.video.playbackRate = state.baseRate;
        state.els.boostBadge.classList.remove('show');
    },

    toggleMute() {
        const state = this._state;
        if (!state) return;
        state.video.muted = !state.video.muted;
        if (!state.video.muted && state.video.volume === 0) state.video.volume = 0.5;
        this._showOsd(state.video.muted ? '🔇 静音' : `🔊 ${Math.round(state.video.volume * 100)}%`);
    },

    adjustVolume(delta) {
        const state = this._state;
        if (!state) return;
        const next = Math.max(0, Math.min(1, Math.round((state.video.volume + delta) * 20) / 20));
        state.video.volume = next;
        state.video.muted = next === 0;
        this._showOsd(next === 0 ? '🔇 静音' : `🔊 ${Math.round(next * 100)}%`);
    },

    toggleAutoNext() {
        const state = this._state;
        if (!state) return;
        state.autoNext = !state.autoNext;
        if (state.autoNext && state.video.loop) {
            state.video.loop = false;
            if (state.els.btnLoop) state.els.btnLoop.classList.remove('active');
            try { localStorage.setItem(this.LOOP_KEY, '0'); } catch (_) { }
        }
        if (state.els.btnAutoNext) state.els.btnAutoNext.classList.toggle('active', state.autoNext);
        try { localStorage.setItem(this.AUTO_NEXT_KEY, state.autoNext ? '1' : '0'); } catch (_) { }
        this._showOsd(state.autoNext ? '⏭ 自动连播：开' : '⏭ 自动连播：关');
    },

    toggleLoop() {
        const state = this._state;
        if (!state) return;
        state.video.loop = !state.video.loop;
        if (state.video.loop && state.autoNext) {
            state.autoNext = false;
            if (state.els.btnAutoNext) state.els.btnAutoNext.classList.remove('active');
            try { localStorage.setItem(this.AUTO_NEXT_KEY, '0'); } catch (_) { }
        }
        state.els.btnLoop.classList.toggle('active', state.video.loop);
        try { localStorage.setItem(this.LOOP_KEY, state.video.loop ? '1' : '0'); } catch (_) { }
        this._showOsd(state.video.loop ? '🔁 单曲循环：开' : '🔁 单曲循环：关');
    },

    rotateVideo() {
        const state = this._state;
        if (!state) return;
        if (typeof state.onRotate === 'function') {
            state.onRotate();
            this._showOsd('📐 旋转 90°');
            return;
        }
        state.rotation = (state.rotation + 90) % 360;
        const v = state.video;
        let scale = 1;
        if ((state.rotation === 90 || state.rotation === 270) && v.clientWidth && v.clientHeight) {
            const boxW = state.stage.clientWidth || v.clientWidth;
            const boxH = state.stage.clientHeight || v.clientHeight;
            scale = Math.min(boxW / v.clientHeight, boxH / v.clientWidth, 1);
        }
        v.style.transform = state.rotation === 0 ? '' : `rotate(${state.rotation}deg) scale(${scale.toFixed(3)})`;
        this._showOsd(`📐 旋转 ${state.rotation}°`);
    },

    captureFrame() {
        const state = this._state;
        if (!state || !state.video.videoWidth) return;
        const canvas = document.createElement('canvas');
        canvas.width = state.video.videoWidth;
        canvas.height = state.video.videoHeight;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(state.video, 0, 0, canvas.width, canvas.height);
        const base = (state.file && state.file.filename ? state.file.filename : 'frame').replace(/\.[^.]+$/, '');
        const ts = this._formatTime(state.video.currentTime).replace(/:/g, '-');
        const a = document.createElement('a');
        a.download = `${base}_${ts}.png`;
        a.href = canvas.toDataURL('image/png');
        a.click();
        this._showOsd(`📸 已截帧 ${ts}`);
    },

    async togglePiP() {
        const state = this._state;
        if (!state || !document.pictureInPictureEnabled) {
            this._showOsd('当前浏览器不支持画中画');
            return;
        }
        try {
            if (document.pictureInPictureElement) {
                await document.exitPictureInPicture();
            } else {
                await state.video.requestPictureInPicture();
            }
        } catch (_) {
            this._showOsd('无法开启画中画');
        }
    },

    toggleFullscreen() {
        const state = this._state;
        if (!state) return;
        if (document.fullscreenElement === state.shell) {
            document.exitFullscreen?.().catch(() => { });
        } else {
            state.shell.requestFullscreen?.().catch(() => { });
        }
    },

    /**
     * 拦截视频专属快捷键；返回 true 表示已消费，false 交给 Viewer 原逻辑
     */
    handleKeyDown(e, isTypingTarget) {
        const state = this._state;
        if (!state || isTypingTarget) return false;

        if (e.key === 'Escape' && document.fullscreenElement === state.shell) {
            e.preventDefault();
            document.exitFullscreen?.().catch(() => { });
            return true;
        }
        // 纯 ← / → 归还给 Viewer 切换上一个/下一个文件；Shift + ← / → 用于快退/快进 5s
        if (e.key === 'ArrowLeft') {
            if (e.shiftKey) {
                e.preventDefault();
                this.seekBy(-5);
                return true;
            }
            return false;
        }
        if (e.key === 'ArrowRight') {
            if (e.shiftKey) {
                e.preventDefault();
                this.seekBy(5);
                return true;
            }
            return false;
        }

        switch (e.key) {
            case ' ':
            case 'k':
            case 'K':
                e.preventDefault();
                this.togglePlay();
                return true;
            case 'a':
            case 'A':
                e.preventDefault();
                this.seekBy(-5);
                return true;
            case 'd':
            case 'D':
                e.preventDefault();
                if (!e.repeat && !state.boostKey) {
                    state.boostKey = 'd';
                    state.boostTimer = setTimeout(() => this._startBoost(), 240);
                }
                return true;
            case 'j':
            case 'J':
                e.preventDefault();
                this.seekBy(-10);
                return true;
            case 'l':
            case 'L':
                e.preventDefault();
                if (!e.repeat && !state.boostKey) {
                    state.boostKey = 'l';
                    state.boostTimer = setTimeout(() => this._startBoost(), 240);
                }
                return true;
            // PotPlayer 同款倍速快捷键：C 加速 / X 减速 / Z 重置 1.0x（同时支持 [ / ]）
            case 'c':
            case 'C':
            case ']':
                e.preventDefault();
                this.nudgeRate(0.1);
                return true;
            case 'x':
            case 'X':
            case '[':
                e.preventDefault();
                this.nudgeRate(-0.1);
                return true;
            case 'z':
            case 'Z':
                e.preventDefault();
                this.toggleResetRate();
                return true;
            case 'ArrowUp':
                e.preventDefault();
                this.adjustVolume(0.05);
                return true;
            case 'ArrowDown':
                e.preventDefault();
                this.adjustVolume(-0.05);
                return true;
            case 'm':
            case 'M':
                e.preventDefault();
                this.toggleMute();
                return true;
            case ',':
                e.preventDefault();
                this.stepFrame(-1);
                return true;
            case '.':
                e.preventDefault();
                this.stepFrame(1);
                return true;
            case 'r':
            case 'R':
                e.preventDefault();
                this.toggleLoop();
                return true;
            case 'n':
            case 'N':
                e.preventDefault();
                this.toggleAutoNext();
                return true;
            case 'f':
            case 'F':
                e.preventDefault();
                this.toggleFullscreen();
                return true;
            case 'p':
            case 'P':
                e.preventDefault();
                this.togglePiP();
                return true;
            case 's':
            case 'S':
                e.preventDefault();
                this.captureFrame();
                return true;
            case '?':
            case 'h':
            case 'H':
                e.preventDefault();
                if (state.els.helpPanel) {
                    const willOpen = !state.els.helpPanel.classList.contains('show');
                    if (state.closeMenus) state.closeMenus();
                    if (willOpen) {
                        state.els.helpPanel.classList.add('show');
                        state.shell.classList.add('vp-menu-open');
                    }
                }
                return true;
            default:
                if (/^[0-9]$/.test(e.key)) {
                    const dur = state.getDuration ? state.getDuration() : state.video.duration;
                    if (Number.isFinite(dur) && dur > 0) {
                        e.preventDefault();
                        const pct = Number(e.key) * 10;
                        if (state.seekTo) {
                            state.seekTo((dur * pct) / 100);
                        } else {
                            state.video.currentTime = (dur * pct) / 100;
                        }
                        this._showOsd(`⏩ 跳转 ${pct}%`);
                        return true;
                    }
                }
                return false;
        }
    },
};
