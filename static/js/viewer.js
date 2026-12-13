/**
 * AISmart Gallery - 查看器窗口模块
 * 实现：Modal弹窗、缩放（鼠标中心）、旋转（无限累加）、平移（拖拽）
 * 参考：Viewer.js 缩放/旋转/平移算法
 */

const Viewer = {
    // 状态
    isOpen: false,
    currentFile: null,
    currentFileList: [],
    currentIndex: -1,
    slideshowEnabled: false,
    slideshowTimer: null,
    slideshowIntervalMs: 3000,
    pendingSeekSec: null,

    // Transform 参数
    scale: 1,
    rotation: 0,
    translateX: 0,
    translateY: 0,

    // 拖拽状态
    isDragging: false,
    dragStartX: 0,
    dragStartY: 0,
    dragStartTransX: 0,
    dragStartTransY: 0,

    // 缩放参数
    minScale: 0.1,
    maxScale: 50,
    zoomStep: 0.1,

    // DOM 引用
    modal: null,
    mediaArea: null,
    mediaEl: null,
    infoBar: null,
    zoomLabel: null,

    // 侧边栏状态
    sidebarCollapsed: false,
    sidebarWidth: 280,
    _isResizingSidebar: false,
    _resizeStartX: 0,
    _resizeStartWidth: 0,

    // 图片缓存（已打开过的原图，避免重复请求；大图依赖浏览器 HTTP must-revalidate 缓存）
    _imageCache: new Map(),
    _imageCacheBytes: 0,
    _imageCacheMaxBytes: 256 * 1024 * 1024,  // 256MB 内存上限（<=8GB 设备自动收紧至 128MB）
    _imageCacheMaxEntries: 24,
    _imageCacheMaxSizePerFile: 96 * 1024 * 1024,  // 单图解码上限 96MB（覆盖 24MP 常见单反图；<=8GB 设备收紧至 50MB）
    _bgEvictTimer: null,
    _bgEvictDelayMs: 30000,
    _memoryGuardBound: false,
    // 预加载策略（2026-09-14 实测：HDD 单流顺序读 165MB/s，7 条并发流时每条只剩 23~31MB/s，
    // 总带宽不变 —— 并发预取会直接把正在看的那张图拖慢 6 倍）
    _preloadMaxFileBytes: 24 * 1024 * 1024,  // 超过 24MB 的原图不预取
    // 超大图的栅格化基准：元素布局尺寸最长边限制到 2048px。
    // 不限制时 10652×14204 的图会让浏览器每帧对 10000px 级图层做 layout/栅格化：
    // 实测打开卡 1.6s、拖动单帧最长卡 6.0s（LoAF 显示 scripts 为空、全是 layout）；
    // 限制后拖动 layout 卡顿 0ms；缩放时 Chrome 仍按所需比例重新解码，清晰度不变。
    // 超过这个大小就走 fetch→blob→objectURL（见 _fetchOriginalBlob 注释里的实测数据）
    _fetchLoadThresholdBytes: 0,   // 0 = 原图一律走 fetch→Blob（实测 img 直连最慢只有 ~9MB/s）
    _originalObjectUrl: null,
    _rasterBase: 1,
    // 实测 Chromium 对 49152x30720（15.1 亿像素）直接解码失败（onerror/naturalWidth=0）。
    // 超过此像素数且加载失败时，明确告诉用户「超出浏览器解码上限」而不是模糊的加载失败。
    _browserDecodeLimitMegapixels: 500,
    _preloadTotalBytes: 64 * 1024 * 1024,    // 单次导航的预取总量上限
    _preloadToken: 0,
    _preloadQueue: [],
    _preloadStartFn: null,
    _currentOriginalLoading: false,
    _videoMounting: false,
    _videoFlushMountFn: null,
    _pageTransitioning: false,
    _viewportProxyEnabled: true,
    _viewportTriggerBytes: 12 * 1024 * 1024, // >=12MB 或 >=20MP 巨图自动启用 2K 视口秒清层
    _viewportTriggerPixels: 20 * 1000 * 1000,
    _viewportMaxEdge: 2560,
    _viewportUpgradeFn: null,
    _viewportUpgrading: false,
    _viewportObjectUrl: null,
    _viewportBadgeEl: null,
    _renderSeq: 0,

    // 自适应预加载、中断控制、连切防抖与单飞意图抢跑状态
    _tabSessionId: null,
    _navDirection: 0,                        // 0=首开对称，1=前进方向，-1=后退方向
    _lastNavAt: 0,
    _navWasFastImage: false,
    _navWasFastVideo: false,
    _imageFastSwitchIntervalMs: 350,
    _imageFastSwitchDebounceMs: 120,
    _videoFastSwitchIntervalMs: 400,
    _videoFastSwitchDebounceMs: 220,
    _imageDebounceTimer: null,
    _videoDebounceTimer: null,
    _currentFetchAbort: null,
    _preloadFetchAbort: null,
    _inflightPreload: null,                  // { relPath, promise, controller }
    _hoverPrefetch: null,                    // { relPath, promise, controller }
    _hoverMaxFileBytes: 16 * 1024 * 1024,
    _serverIoLoad: 'idle',                   // 服务端 X-IO-Load: idle | busy | heavy
    _serverIoLoadAt: 0,
    _throughputMbps: null,                   // 客户端实测端到端 EWMA 吞吐（MB/s）
    _videoPrewarmSent: new Map(),            // relPath -> timestampMs（45s 冷却）
    _nativeVideoExtensions: new Set(['.mp4', '.webm', '.ogg', '.ogv']),

    _escapeHtml(value) {
        return String(value ?? '').replace(/[&<>\x22\x27]/g, char => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '\x22': '&quot;', '\x27': '&#39;',
        }[char]));
    },

    /**
     * 初始化查看器
     */
    init() {
        this.modal = document.getElementById('viewer-modal');
        this.mediaArea = document.getElementById('viewer-media');
        this.infoBar = document.getElementById('viewer-info-bar');
        this._sidebar = document.getElementById('viewer-sidebar');
        this._resizeHandle = document.getElementById('viewer-resize-handle');
        this._sidebarToggle = document.getElementById('viewer-sidebar-toggle');

        if (!this.modal) return;

        this._applyDeviceMemoryBudget();
        this._bindMemoryGuard();
        this._bindEvents();
        this._bindSidebarEvents();
        window.addEventListener('gallery:locale-changed', () => {
            GalleryI18n.apply(this.modal);
            if (this.isOpen && this.currentFile) this._renderInfoBar(this.currentFile);
        });
    },

    _applyDeviceMemoryBudget() {
        const memGb = (typeof navigator !== 'undefined' && Number(navigator.deviceMemory)) || 0;
        if (memGb > 0 && memGb <= 8) {
            this._imageCacheMaxBytes = Math.min(this._imageCacheMaxBytes, 128 * 1024 * 1024);
            this._imageCacheMaxEntries = Math.min(this._imageCacheMaxEntries, 12);
            this._imageCacheMaxSizePerFile = Math.min(this._imageCacheMaxSizePerFile, 50 * 1024 * 1024);
        }
    },

    _clearImageCache() {
        this._imageCache.clear();
        this._imageCacheBytes = 0;
    },

    _bindMemoryGuard() {
        if (this._memoryGuardBound || typeof document === 'undefined' || typeof document.addEventListener !== 'function') {
            return;
        }
        this._memoryGuardBound = true;
        document.addEventListener('visibilitychange', () => {
            if (document.hidden) {
                if (this._bgEvictTimer) clearTimeout(this._bgEvictTimer);
                this._bgEvictTimer = setTimeout(() => {
                    this._bgEvictTimer = null;
                    if (document.hidden) {
                        this._clearImageCache();
                    }
                }, this._bgEvictDelayMs);
            } else if (this._bgEvictTimer) {
                clearTimeout(this._bgEvictTimer);
                this._bgEvictTimer = null;
            }
        });
    },

    getFullscreenTarget() {
        return this.modal ? (this.modal.querySelector('.modal-content') || this.modal) : null;
    },

    isFullscreen() {
        const target = this.getFullscreenTarget();
        return !!target && document.fullscreenElement === target;
    },

    async toggleFullscreen() {
        if (this.isFullscreen()) {
            await this.exitFullscreen();
            return;
        }
        const target = this.getFullscreenTarget();
        if (!target || !target.requestFullscreen) return;
        try {
            await target.requestFullscreen();
        } catch (error) {
            console.error('全屏失败:', error);
        }
    },

    async exitFullscreen() {
        if (!document.fullscreenElement || !document.exitFullscreen) return;
        try {
            await document.exitFullscreen();
        } catch (error) {
            console.error('退出全屏失败:', error);
        }
    },

    /**
     * 绑定事件
     */
    _bindEvents() {
        // 关闭按钮
        const closeBtn = document.getElementById('viewer-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', () => this.close());
        }

        // 遮罩层点击关闭
        const overlay = document.getElementById('viewer-overlay');
        if (overlay) {
            overlay.addEventListener('click', () => this.close());
        }

        // 键盘事件
        document.addEventListener('keydown', (e) => {
            if (!this.isOpen) return;

            const target = e.target;
            const isTypingTarget = target && (
                target.tagName === 'INPUT' ||
                target.tagName === 'TEXTAREA' ||
                target.tagName === 'SELECT' ||
                target.isContentEditable
            );

            if (typeof VideoPlayer !== 'undefined' && VideoPlayer.isActive()
                && VideoPlayer.handleKeyDown(e, isTypingTarget)) {
                return;
            }

            switch (e.key) {
                case 'Escape':
                    if (typeof document.querySelector === 'function' && document.querySelector(
                        '.person-picker-backdrop, .face-action-menu, .person-context-menu, .tag-context-menu'
                    )) {
                        return;
                    }
                    if (this.isFullscreen()) {
                        this.exitFullscreen();
                    } else {
                        this.close();
                    }
                    break;
                case 'ArrowLeft':
                    if (isTypingTarget) return;
                    this.prev();
                    break;
                case 'ArrowRight':
                    if (isTypingTarget) return;
                    this.next();
                    break;
                case '+':
                case '=':
                    if (isTypingTarget) return;
                    this.zoomIn();
                    break;
                case '-':
                    if (isTypingTarget) return;
                    this.zoomOut();
                    break;
                case 'r':
                    if (isTypingTarget) return;
                    this.rotateClockwise();
                    break;
                case '0':
                    if (isTypingTarget) return;
                    this.resetTransform();
                    break;
                case ' ':
                    if (isTypingTarget) return;
                    e.preventDefault();
                    // 若当前是正在防抖等待的视频，按空格应立刻取消防抖并开播，绝不误触图片幻灯片
                    if (this.currentFile && this.currentFile.file_type === 'video') {
                        if (typeof this._videoFlushMountFn === 'function') {
                            const flush = this._videoFlushMountFn;
                            this._videoFlushMountFn = null;
                            if (this._videoDebounceTimer) {
                                clearTimeout(this._videoDebounceTimer);
                                this._videoDebounceTimer = null;
                            }
                            flush();
                        }
                        return;
                    }
                    this.toggleSlideshow();
                    break;
                case 'f':
                case 'F':
                    if (isTypingTarget) return;
                    e.preventDefault();
                    this.toggleFullscreen();
                    break;
            }
        });

        document.addEventListener('fullscreenchange', () => {
            if (this.isOpen && this.currentFile) {
                this._renderInfoBar(this.currentFile);
            }
        });

        // 媒体区域的鼠标事件
        if (this.mediaArea) {
            this.mediaArea.addEventListener('wheel', (e) => {
                if (!this.isOpen) return;
                e.preventDefault();
                this._onWheel(e);
            }, { passive: false });

            this.mediaArea.addEventListener('mousedown', (e) => {
                if (!this.isOpen) return;
                if (e.target && typeof e.target.closest === 'function'
                    && e.target.closest('button, a, input, select, textarea, .vp-controls, .vp-big-play, .vp-speed-menu, .vp-quality-menu, .vp-sub-menu, .vp-help-panel')) {
                    return;
                }
                if (e.button === 1) {
                    // 阻止浏览器默认中键自动滚屏图标
                    e.preventDefault();
                }
                // 记录按下位置与按键，用于区分左/中/右键的点击与拖拽
                this._mouseDownX = e.clientX;
                this._mouseDownY = e.clientY;
                this._mouseDownTarget = e.target;
                this._mouseDownButton = e.button;
                this._onDragStart(e);
            });

            this.mediaArea.addEventListener('auxclick', (e) => {
                if (!this.isOpen) return;
                if (e.button === 1) {
                    e.preventDefault();
                }
            });

            this.mediaArea.addEventListener('contextmenu', (e) => {
                if (!this.isOpen) return;
                if (e.target && typeof e.target.closest === 'function'
                    && e.target.closest('button, a, input, select, textarea, .vp-controls, .vp-big-play, .vp-speed-menu, .vp-quality-menu, .vp-sub-menu, .vp-help-panel')) {
                    return;
                }
                e.preventDefault();
            });

            document.addEventListener('mousemove', (e) => {
                if (!this.isDragging) return;
                this._onDragMove(e);
            });

            document.addEventListener('mouseup', (e) => {
                // 判断是否为"点击"（非拖拽）：移动距离 < 5px
                if (this.isOpen && this._mouseDownTarget) {
                    const dx = Math.abs(e.clientX - (this._mouseDownX || 0));
                    const dy = Math.abs(e.clientY - (this._mouseDownY || 0));
                    const isClick = dx < 5 && dy < 5;
                    const downButton = this._mouseDownButton;

                    // 单击鼠标中键 → 立刻以 100% 原始像素显示（图片、视频通用）；中键长按拖拽则保持平移
                    if (downButton === 1 && isClick) {
                        this._mouseDownTarget = null;
                        this._mouseDownButton = null;
                        this._onDragEnd();
                        this.zoomToActualSize();
                        return;
                    }

                    // 单击鼠标右键 → 重置旋转为 0°（图片、视频通用）
                    if (downButton === 2 && isClick) {
                        this._mouseDownTarget = null;
                        this._mouseDownButton = null;
                        this._onDragEnd();
                        this.resetRotation();
                        return;
                    }

                    // 左键点击媒体区空白处（含加载中/加载失败的铺满覆盖层）→ 关闭查看器
                    if ((downButton === 0 || downButton === undefined) && isClick && this._isBlankMediaTarget(this._mouseDownTarget)) {
                        this._mouseDownTarget = null;
                        this._mouseDownButton = null;
                        this._onDragEnd();
                        this.close();
                        return;
                    }
                }
                this._mouseDownTarget = null;
                this._mouseDownButton = null;
                this._onDragEnd();
            });
        }
    },

    /**
     * 判断 mousedown 目标是否算「媒体区空白处」：
     * - 直接命中 .viewer-media 本身；
     * - 命中加载中/加载失败的提示覆盖层 .viewer-video-loading（绝对定位铺满整个媒体区，
     *   用户在这里点「空白处」时命中的就是它，若不认它则点空白无法退出查看器）；
     * 但图片、视频、按钮、链接、输入控件一律不算空白。
     */
    _isBlankMediaTarget(target) {
        if (!target) return false;
        if (target === this.mediaArea) return true;
        if (typeof target.closest !== 'function') return false;
        if (target.closest('button, a, input, select, textarea, img, video')) return false;
        if (target.closest('.vp-controls, .vp-big-play, .vp-speed-menu')) return false;
        return Boolean(target.closest('.viewer-video-loading') || target.closest('.vp-stage'));
    },

    _getTabSessionId() {
        if (this._tabSessionId) return this._tabSessionId;
        try {
            if (typeof sessionStorage !== 'undefined') {
                const existing = sessionStorage.getItem('aismart-viewer-sid');
                if (existing) {
                    this._tabSessionId = existing;
                    return existing;
                }
            }
        } catch (_) {}
        const rand = (Date.now().toString(36) + Math.random().toString(36).slice(2, 10)).slice(0, 16);
        this._tabSessionId = rand;
        try {
            if (typeof sessionStorage !== 'undefined') {
                sessionStorage.setItem('aismart-viewer-sid', rand);
            }
        } catch (_) {}
        return rand;
    },

    _buildVideoUrl(relPath) {
        const encoded = encodeURIComponent(relPath).replace(/%2F/g, '/').replace(/%5C/g, '/');
        return `/api/video/${encoded}?sid=${encodeURIComponent(this._getTabSessionId())}`;
    },

    _buildViewportUrl(relPath) {
        const encoded = encodeURIComponent(relPath).replace(/%2F/g, '/').replace(/%5C/g, '/');
        const edge = Math.max(1024, Math.min(4096, Number(this._viewportMaxEdge) || 2560));
        return `/api/file-viewport/${encoded}?max_edge=${edge}`;
    },

    _shouldUseViewportProxy(file) {
        if (!this._viewportProxyEnabled || !file || !file.relative_path || file.file_type === 'video') return false;
        const ext = String(file.extension || ('.' + String(file.relative_path).split('.').pop())).toLowerCase();
        if (ext === '.gif' || ext === '.svg' || ext === '.svgz') return false;
        const size = Number(file.size) || 0;
        const pixels = (Number(file.width) || 0) * (Number(file.height) || 0);
        return size >= this._viewportTriggerBytes || pixels >= this._viewportTriggerPixels;
    },

    _releaseViewportState() {
        this._viewportUpgradeFn = null;
        this._viewportUpgrading = false;
        if (this._viewportObjectUrl) {
            try { URL.revokeObjectURL(this._viewportObjectUrl); } catch (_) {}
            this._viewportObjectUrl = null;
        }
        if (this._viewportBadgeEl && this._viewportBadgeEl.parentNode) {
            this._viewportBadgeEl.remove();
        }
        this._viewportBadgeEl = null;
    },

    _showPageToast(text) {
        if (!this.mediaArea || typeof document === 'undefined') return;
        let toast = this.mediaArea.querySelector ? this.mediaArea.querySelector('.viewer-page-toast') : null;
        if (!toast) {
            toast = document.createElement('div');
            toast.className = 'viewer-page-toast';
            this.mediaArea.appendChild(toast);
        }
        toast.textContent = text;
        toast.classList.add('show');
        if (this._pageToastTimer) clearTimeout(this._pageToastTimer);
        this._pageToastTimer = setTimeout(() => {
            if (toast && toast.classList) toast.classList.remove('show');
        }, 1200);
    },

    async _navigateAdjacentPage(delta) {
        if (this._pageTransitioning) return false;
        if (typeof App === 'undefined' || typeof App.loadPageForViewer !== 'function') return false;
        const curPage = Number(App.state && App.state.currentPage) || 1;
        const targetPage = curPage + (delta > 0 ? 1 : -1);
        if (targetPage < 1) return false;
        this._pageTransitioning = true;
        try {
            const nextList = await App.loadPageForViewer(targetPage);
            if (!this.isOpen || !Array.isArray(nextList) || !nextList.length) return false;
            this.currentFileList = nextList;
            this.currentIndex = delta > 0 ? 0 : nextList.length - 1;
            this.currentFile = nextList[this.currentIndex];
            this.resetTransform();
            this._renderContent(this.currentFile);
            this._preloadSurrounding();
            this._rescheduleSlideshow();
            this._showPageToast(`第 ${targetPage} 页`);
            return true;
        } finally {
            this._pageTransitioning = false;
        }
    },

    _upgradeViewportToOriginal() {
        if (!this._viewportUpgradeFn || this._viewportUpgrading) return;
        const fn = this._viewportUpgradeFn;
        this._viewportUpgrading = true;
        fn();
    },

    _isAbortError(err) {
        return Boolean(err && (err.name === 'AbortError' || err.code === 20));
    },

    _clearSwitchDebounceTimers() {
        if (this._imageDebounceTimer) {
            clearTimeout(this._imageDebounceTimer);
            this._imageDebounceTimer = null;
        }
        if (this._videoDebounceTimer) {
            clearTimeout(this._videoDebounceTimer);
            this._videoDebounceTimer = null;
        }
        this._videoFlushMountFn = null;
    },

    _abortController(ac) {
        if (ac && typeof ac.abort === 'function') {
            try { ac.abort(); } catch (_) {}
        }
    },

    _abortCurrentFetch() {
        this._abortController(this._currentFetchAbort);
        this._currentFetchAbort = null;
    },

    _abortPreloadFetch(keepRelPath = null) {
        if (keepRelPath && this._inflightPreload && this._inflightPreload.relPath === keepRelPath) {
            return;
        }
        this._abortController(this._preloadFetchAbort);
        this._preloadFetchAbort = null;
        if (this._inflightPreload) {
            this._abortController(this._inflightPreload.controller);
            this._inflightPreload = null;
        }
    },

    _abortHoverPrefetch(keepRelPath = null) {
        if (keepRelPath && this._hoverPrefetch && this._hoverPrefetch.relPath === keepRelPath) {
            return;
        }
        if (this._hoverPrefetch) {
            this._abortController(this._hoverPrefetch.controller);
            this._hoverPrefetch = null;
        }
    },

    _takeInflightPrefetch(relPath) {
        if (!relPath) return null;
        if (this._hoverPrefetch && this._hoverPrefetch.relPath === relPath) {
            const hit = this._hoverPrefetch;
            this._hoverPrefetch = null;
            this._abortPreloadFetch(relPath);
            return hit;
        }
        if (this._inflightPreload && this._inflightPreload.relPath === relPath) {
            const hit = this._inflightPreload;
            this._inflightPreload = null;
            this._preloadFetchAbort = null;
            this._abortHoverPrefetch(relPath);
            return hit;
        }
        this._abortPreloadFetch();
        this._abortHoverPrefetch();
        return null;
    },

    _recordTransferSample(bytes, elapsedMs, ioLoadHeader) {
        const now = Date.now();
        if (ioLoadHeader) {
            const normalized = String(ioLoadHeader).trim().toLowerCase();
            if (normalized === 'idle' || normalized === 'busy' || normalized === 'heavy') {
                this._serverIoLoad = normalized;
                this._serverIoLoadAt = now;
            }
        }
        // 仅统计 >=256KB 的有效载荷，避免小文件或测试桩扭曲实测吞吐
        if (bytes >= 256 * 1024 && elapsedMs > 0) {
            const mbps = (bytes / (1024 * 1024)) / (elapsedMs / 1000);
            if (Number.isFinite(mbps) && mbps > 0) {
                this._throughputMbps = this._throughputMbps == null
                    ? mbps
                    : (this._throughputMbps * 0.65 + mbps * 0.35);
            }
        }
    },

    _resolvePreloadProfile() {
        const now = Date.now();
        const serverLoad = (this._serverIoLoadAt && (now - this._serverIoLoadAt) < 30000)
            ? this._serverIoLoad
            : 'idle';
        const conn = (typeof navigator !== 'undefined' && navigator.connection) || null;
        const saveData = Boolean(conn && (conn.saveData || conn.effectiveType === 'slow-2g' || conn.effectiveType === '2g'));
        const memGb = (typeof navigator !== 'undefined' && Number(navigator.deviceMemory)) || 0;
        const lowMem = memGb > 0 && memGb <= 8;
        const mbps = this._throughputMbps;
        const baseMaxFile = Number(this._preloadMaxFileBytes) || (24 * 1024 * 1024);
        const baseTotal = Number(this._preloadTotalBytes) || (64 * 1024 * 1024);

        if (saveData || (serverLoad === 'heavy' && mbps != null && mbps < 2)) {
            return {
                tier: 'paused',
                forward: 0,
                backward: 0,
                symmetric: 0,
                maxFileBytes: 0,
                totalBytes: 0,
            };
        }
        if (serverLoad === 'heavy' || (mbps != null && mbps < 10)) {
            return {
                tier: 'conservative',
                forward: 1,
                backward: 0,
                symmetric: 1,
                maxFileBytes: Math.min(baseMaxFile, 10 * 1024 * 1024),
                totalBytes: Math.min(baseTotal, 20 * 1024 * 1024),
            };
        }
        if (serverLoad === 'busy' || (mbps != null && mbps < 30) || lowMem) {
            return {
                tier: 'balanced',
                forward: 2,
                backward: 1,
                symmetric: 2,
                maxFileBytes: Math.min(baseMaxFile, 16 * 1024 * 1024),
                totalBytes: Math.min(baseTotal, 40 * 1024 * 1024),
            };
        }
        return {
            tier: 'fast',
            forward: 4,
            backward: 1,
            symmetric: 3,
            maxFileBytes: baseMaxFile,
            totalBytes: baseTotal,
        };
    },

    _isNativeBrowserVideo(file) {
        if (!file || file.file_type !== 'video') return false;
        const rawExt = file.extension || (file.relative_path ? '.' + String(file.relative_path).split('.').pop() : '');
        return this._nativeVideoExtensions.has(String(rawExt).toLowerCase());
    },

    _maybePrewarmNativeVideo(file) {
        if (!this._isNativeBrowserVideo(file) || !file.relative_path) return;
        const profile = this._resolvePreloadProfile();
        if (profile.tier === 'paused' || profile.tier === 'conservative') return;
        const now = Date.now();
        const last = this._videoPrewarmSent.get(file.relative_path) || 0;
        if (now - last < 45000) return;
        this._videoPrewarmSent.set(file.relative_path, now);
        if (this._videoPrewarmSent.size > 64) {
            const oldestKey = this._videoPrewarmSent.keys().next().value;
            this._videoPrewarmSent.delete(oldestKey);
        }
        if (typeof fetch !== 'function') return;
        fetch('/api/media/prewarm', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-Requested-With': 'XMLHttpRequest',
            },
            body: JSON.stringify({ relative_path: file.relative_path }),
        }).catch(() => {});
    },

    /**
     * 画廊卡片意图抢跑（Hover >=150ms 或 pointerdown 按下瞬间）：
     * 严格单飞（最多 1 张在途），新意图立即 abort 旧意图；不触碰视频与超大图；
     * 若用户在下载中途点开该图，Viewer 将无缝接管该 Promise，零重复读盘。
     */
    _exceedsDecodedCacheLimit(file) {
        if (!file) return false;
        const w = Number(file.width) || 0;
        const h = Number(file.height) || 0;
        return w > 0 && h > 0 && (w * h * 4) > this._imageCacheMaxSizePerFile;
    },

    prefetchOnIntent(file) {
        if (this.isOpen || !file || !file.relative_path || file.file_type === 'video') return;
        if (this._getCachedImage(file)) return;
        if (this._exceedsDecodedCacheLimit(file)) return;
        const profile = this._resolvePreloadProfile();
        if (profile.tier === 'paused' || profile.tier === 'conservative') return;
        const maxBytes = Math.min(this._hoverMaxFileBytes, profile.maxFileBytes || this._hoverMaxFileBytes);
        const size = Number(file.size) || 0;
        if (size > maxBytes) return;
        const relPath = file.relative_path;
        if (this._hoverPrefetch && this._hoverPrefetch.relPath === relPath) return;

        this._abortHoverPrefetch();
        const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
        const entry = { relPath, controller: ac, promise: null };
        const run = (async () => {
            let objectUrl = null;
            try {
                const fetched = await this._fetchOriginalBlob(relPath, null, ac ? { signal: ac.signal } : undefined);
                objectUrl = fetched.url;
                if (ac && ac.signal && ac.signal.aborted) return null;
                const img = new Image();
                img.decoding = 'async';
                img.src = objectUrl;
                if (typeof img.decode === 'function') await img.decode();
                if (ac && ac.signal && ac.signal.aborted) return null;
                this._cacheImage(file, img);
                return img;
            } catch (_) {
                return null;
            } finally {
                if (objectUrl) URL.revokeObjectURL(objectUrl);
                if (this._hoverPrefetch === entry) {
                    this._hoverPrefetch = null;
                }
            }
        })();
        entry.promise = run;
        this._hoverPrefetch = entry;
    },

    /**
     * 用 fetch 取原图字节并转成 blob URL（大图专用，支持 AbortSignal 与端到端吞吐采样）。
     * 实测同一张 27.8MB / 151MP 的图：查看器里 <img> 直连的网络耗时 1.6~3.9s（≈9MB/s），
     * 而同一页面里 fetch() 只要 153ms（182MB/s）。因此大图改走 fetch→blob→objectURL，
     * 顺带能按 Content-Length 给出真实进度。
     */
    async _fetchOriginalBlob(relPath, onProgress, options = {}) {
        const signal = options && options.signal ? options.signal : undefined;
        const t0 = (typeof performance !== 'undefined' && typeof performance.now === 'function')
            ? performance.now()
            : Date.now();
        const response = await fetch(
            this._buildFileUrl(relPath),
            signal ? { signal } : undefined,
        );
        if (!response.ok) {
            const err = new Error(`HTTP ${response.status}`);
            err.status = response.status;
            throw err;
        }
        const total = Number(response.headers.get('Content-Length')) || 0;
        const contentType = response.headers.get('Content-Type') || 'application/octet-stream';
        const ioLoadHeader = response.headers.get('X-IO-Load');
        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;
        try {
            while (true) {
                if (signal && signal.aborted) {
                    try { await reader.cancel(); } catch (_) {}
                    const abortErr = new Error('Aborted');
                    abortErr.name = 'AbortError';
                    throw abortErr;
                }
                const {done, value} = await reader.read();
                if (done) break;
                chunks.push(value);
                received += value.length;
                if (onProgress) onProgress(total ? received / total : 0);
            }
        } catch (err) {
            if (signal && signal.aborted) {
                try { await reader.cancel(); } catch (_) {}
            }
            throw err;
        }
        const t1 = (typeof performance !== 'undefined' && typeof performance.now === 'function')
            ? performance.now()
            : Date.now();
        this._recordTransferSample(received, Math.max(1, t1 - t0), ioLoadHeader);
        return {url: URL.createObjectURL(new Blob(chunks, {type: contentType})), bytes: received};
    },

    /** 释放上一个 blob URL，避免内存泄漏 */
    _releaseOriginalObjectUrl() {
        if (this._originalObjectUrl) {
            URL.revokeObjectURL(this._originalObjectUrl);
            this._originalObjectUrl = null;
        }
    },

    /**
     * 预览用缩略图地址：
     * 1. 优先复用画廊批量加载器内存缓存 Gallery._thumbUrlCache（blob: ObjectURL，0 网络开销，几毫秒解码上屏）；
     * 2. 其次复用已渲染在画廊里的同路径缩略图 src（如前 24 张直连缩略图，100% 命中浏览器缓存）；
     * 3. 最后才回退 file.thumb_url 或 /api/thumbnail/<rel>。
     */
    _previewUrlFor(file) {
        if (!file) return null;
        const rel = file.relative_path || '';
        if (rel && typeof Gallery !== 'undefined' && typeof Gallery._thumbCacheGet === 'function') {
            const cachedBlobUrl = Gallery._thumbCacheGet(rel);
            if (cachedBlobUrl) return cachedBlobUrl;
        }
        if (file.thumb_url) return file.thumb_url;
        if (!rel) return null;
        return '/api/thumbnail/' + encodeURIComponent(rel).replace(/%2F/g, '/').replace(/%5C/g, '/');
    },

    /**
     * 离屏准备缩略图预览元素并等它解码完成。
     * 「先解码、后上屏」是消除闪烁的关键：解码期间屏幕上保持旧内容（或查看器还没露面），
     * 浏览器第一次绘制时就已经有画面，不存在「弹窗出现了但还是黑底」的暗帧。
     * 兜底超时（150ms）：若缩略图不在内存/缓存而需走网络且服务端正忙，绝不无限卡住弹窗显示。
     */
    _previewDecodeTimeoutMs: 150,

    async _preparePreviewEl(file) {
        const naturalW = Number(file && file.width) || 0;
        const naturalH = Number(file && file.height) || 0;
        if (!naturalW || !naturalH) return null;
        const url = this._previewUrlFor(file);
        if (!url) return null;
        const el = document.createElement('img');
        el.className = 'viewer-preview';
        el.decoding = 'async';
        el.alt = '';
        el.draggable = false;
        this._fitToDimensions(naturalW, naturalH, el);
        el.src = url;
        try {
            if (typeof el.decode === 'function') {
                const timeoutMs = Number(this._previewDecodeTimeoutMs) || 0;
                if (timeoutMs > 0) {
                    const decodePromise = el.decode();
                    let timer = null;
                    const outcome = await Promise.race([
                        decodePromise.then(() => 'decoded'),
                        new Promise(resolve => {
                            timer = setTimeout(() => resolve('timeout'), timeoutMs);
                        }),
                    ]);
                    if (timer) clearTimeout(timer);
                    if (outcome !== 'decoded') {
                        decodePromise.catch(() => {});
                        return null;
                    }
                } else {
                    await el.decode();
                }
            }
        } catch (error) {
            return null;   // 缩略图取不到就退回「直接加载原图」流程
        }
        return el;
    },

    /**
     * 打开查看器
     */
    async open(file, fileList, index, options = {}) {
        this.currentFile = file;
        this.currentFileList = fileList || [];
        this.currentIndex = index >= 0 ? index : -1;
        this.pendingSeekSec = Number.isFinite(options.seekSec) ? Number(options.seekSec) : null;
        // 首次打开查看器：未知翻页方向（对称预取）、非连切态（0ms 立即加载）
        this._navDirection = 0;
        this._navWasFastImage = false;
        this._navWasFastVideo = false;
        this._lastNavAt = Date.now();
        this._clearSwitchDebounceTimers();

        // 必须先显示弹窗再渲染内容：缓存命中路径的 _fitToWindow 是同步执行的，
        // 若在 display:none 时测量容器会得到 0×0 → scale=0 → 图片被缩成不可见（重开黑图 bug）
        this.modal.style.display = 'block';
        // 首次露面之前先把首帧内容（缩略图）解码好：布局仍然可测量（display:block），
        // 但不绘制 —— 这样用户看到的第一帧就已经有画面，没有黑底闪烁。
        this.modal.style.visibility = 'hidden';
        this.isOpen = true;
        document.body.style.overflow = 'hidden';

        try {
            this.resetTransform();
            await this._renderContent(file);
        } finally {
            this.modal.style.visibility = '';
        }
        this._preloadSurrounding();

        // 恢复侧边栏宽度和 toggle 位置
        if (this._sidebar && !this.sidebarCollapsed) {
            this._sidebar.style.width = this.sidebarWidth + 'px';
        }
    },

    /**
     * 关闭查看器
     */
    close() {
        if (!this.isOpen) return;
        this.stopSlideshow();
        this._clearDescriptionPoll();
        this._releaseOriginalObjectUrl();
        this._clearSwitchDebounceTimers();
        this._releaseViewportState();
        this._abortCurrentFetch();
        this._abortPreloadFetch();
        this._abortHoverPrefetch();
        this._renderSeq = (this._renderSeq || 0) + 1;
        this._preloadToken = (this._preloadToken || 0) + 1;
        this._preloadQueue = [];
        this._preloadStartFn = null;
        this._currentOriginalLoading = false;
        this._videoMounting = false;
        this._navDirection = 0;
        this._navWasFastImage = false;
        this._navWasFastVideo = false;
        if (this.isFullscreen()) {
            this.exitFullscreen();
        }
        this.modal.style.display = 'none';
        this.isOpen = false;
        this._clearAmbilight();
        document.body.style.overflow = '';
        this.pendingSeekSec = null;

        // 停止视频播放并释放流连接
        if (typeof VideoPlayer !== 'undefined') {
            VideoPlayer.unmount();
        }
        const video = this.mediaArea && this.mediaArea.querySelector('video');
        if (video) {
            video.pause();
            if (typeof video.removeAttribute === 'function') video.removeAttribute('src');
            video.src = '';
            if (typeof video.load === 'function') video.load();
        }

        // 只刷新轻量收藏计数；标签目录/统计由共享 store 管理，
        // 关闭查看器不应再次触发冷 /api/tags 聚合请求。
        if (typeof Sidebar !== 'undefined') {
            Sidebar.refreshCounts();
        }
    },

    _recordNavigationStep(direction) {
        const now = Date.now();
        const delta = this._lastNavAt ? (now - this._lastNavAt) : Infinity;
        this._lastNavAt = now;
        this._navDirection = direction;
        this._navWasFastImage = delta < this._imageFastSwitchIntervalMs;
        this._navWasFastVideo = delta < this._videoFastSwitchIntervalMs;
    },

    /**
     * 上一个文件（到页首时自动无缝跨入上一页最后一张）
     */
    prev() {
        if (!this.currentFileList.length) return;
        if (this.currentIndex <= 0) {
            this._recordNavigationStep(-1);
            void this._navigateAdjacentPage(-1);
            return;
        }
        this._recordNavigationStep(-1);
        this.currentIndex--;
        this.currentFile = this.currentFileList[this.currentIndex];
        this.resetTransform();
        this._renderContent(this.currentFile);
        this._preloadSurrounding();
        this._rescheduleSlideshow();
    },

    /**
     * 下一个文件（到页尾时自动无缝跨入下一页第一张）
     */
    next() {
        if (this.currentIndex >= this.currentFileList.length - 1) {
            this._recordNavigationStep(1);
            const hasMorePages = typeof App !== 'undefined' && typeof App.loadPageForViewer === 'function' && (
                (Number(App.state && App.state.totalPages) > (Number(App.state && App.state.currentPage) || 1))
                || Boolean(typeof Pagination !== 'undefined' && Pagination._lastState && Pagination._lastState.pending && Pagination._lastState.hasMore)
            );
            if (hasMorePages) {
                void this._navigateAdjacentPage(1);
                return;
            }
            this.stopSlideshow();
            return;
        }
        this._recordNavigationStep(1);
        this.currentIndex++;
        this.currentFile = this.currentFileList[this.currentIndex];
        this.resetTransform();
        this._renderContent(this.currentFile);
        this._preloadSurrounding();
        this._rescheduleSlideshow();
    },

    nextVideo() {
        for (let i = this.currentIndex + 1; i < this.currentFileList.length; i++) {
            const candidate = this.currentFileList[i];
            if (candidate && candidate.file_type === 'video') {
                this._recordNavigationStep(1);
                this.currentIndex = i;
                this.currentFile = candidate;
                this.resetTransform();
                this._renderContent(this.currentFile);
                this._preloadSurrounding();
                return true;
            }
        }
        return false;
    },

    /**
     * 构造原图 URL
     */
    _buildFileUrl(relativePath) {
        return `/api/file/${encodeURIComponent(relativePath).replace(/%2F/g, '/').replace(/%5C/g, '/')}`;
    },

    /**
     * 获取已缓存图片（仅返回已加载完成的）
     */
    _getCachedImage(file) {
        if (!file || !file.relative_path) return null;
        const entry = this._imageCache.get(file.relative_path);
        if (entry && entry.img && entry.img.complete && entry.img.naturalWidth > 0) {
            return entry.img;
        }
        return null;
    },

    /**
     * 缓存已打开图片（带 LRU 清理；按解码后像素估算内存，超大图不占内存，依赖浏览器 HTTP 缓存）
     */
    _cacheImage(file, img) {
        if (!file || !file.relative_path || !img) return;
        // 用解码后像素估算内存：宽*高*4（RGBA），比文件大小更接近真实内存占用
        const decodedBytes = (img.naturalWidth && img.naturalHeight)
            ? img.naturalWidth * img.naturalHeight * 4
            : (Number(file.size) || 0);
        // 超大解码图不进内存缓存，避免撑爆浏览器；HTTP must-revalidate 缓存负责复用
        if (decodedBytes > this._imageCacheMaxSizePerFile) return;
        const old = this._imageCache.get(file.relative_path);
        if (old) this._imageCacheBytes -= old.bytes || 0;
        this._imageCache.set(file.relative_path, { img, bytes: decodedBytes });
        this._imageCacheBytes += decodedBytes;

        // LRU 清理：超条数或超总字节时移除最旧（保留刚插入的）
        while (this._imageCache.size > this._imageCacheMaxEntries ||
               (this._imageCacheBytes > this._imageCacheMaxBytes && this._imageCache.size > 1)) {
            const oldestKey = this._imageCache.keys().next().value;
            if (oldestKey === file.relative_path) break;
            const oldEntry = this._imageCache.get(oldestKey);
            this._imageCacheBytes -= oldEntry ? (oldEntry.bytes || 0) : 0;
            this._imageCache.delete(oldestKey);
        }
    },

    _kickPendingPreload() {
        const fn = this._preloadStartFn;
        this._preloadStartFn = null;
        if (typeof fn === 'function') {
            fn();
        }
    },

    /**
     * 方向感知 + 全链路负载自适应原图预加载。
     * 四条纪律（针对机械硬盘，2026-09-14 实测依据见 _preloadMaxFileBytes 注释）：
     * ① 等当前原图 load/error 之后再开始，先保证正在看的那张独占带宽；
     * ② 串行，一次只读一张，切图立刻 AbortController 中断旧预取；
     * ③ 严格过滤视频（绝不把视频当原图下载），按方向押注前进侧，并依 X-IO-Load / 实测吞吐自动降档；
     * ④ 跳过超大文件与超出总量预算的项；对紧邻的原生 MP4/WebM 仅发轻量的服务端 OS Page Cache 首尾预热。
     */
    _preloadSurrounding() {
        const token = (this._preloadToken = (this._preloadToken || 0) + 1);
        this._preloadQueue = [];
        this._preloadStartFn = null;
        const currentRel = this.currentFile && this.currentFile.relative_path ? this.currentFile.relative_path : null;
        this._abortPreloadFetch(currentRel);
        if (!this.currentFileList || !this.currentFileList.length || this.currentIndex < 0) return;

        // 视频正在顺序读盘，绝不预取原图抢磁头；仅在非快切且空闲时对紧邻的下一原生视频触发 OS Page Cache 轻预热
        if (this.currentFile && this.currentFile.file_type === 'video') {
            if (this._videoDebounceTimer || this._videoMounting) return;
            const dir = this._navDirection === -1 ? -1 : 1;
            const adjacent = this.currentFileList[this.currentIndex + dir];
            if (adjacent && this._isNativeBrowserVideo(adjacent)) {
                const videoEl = this.mediaEl;
                const triggerPrewarm = () => {
                    if (token === this._preloadToken) this._maybePrewarmNativeVideo(adjacent);
                };
                if (videoEl && videoEl.tagName === 'VIDEO' && Number(videoEl.readyState) < 2 && typeof videoEl.addEventListener === 'function') {
                    videoEl.addEventListener('canplay', triggerPrewarm, { once: true });
                } else if (videoEl && videoEl.tagName === 'VIDEO') {
                    triggerPrewarm();
                }
            }
            return;
        }

        const profile = this._resolvePreloadProfile();
        if (profile.tier === 'paused') return;

        const ordered = [];
        const len = this.currentFileList.length;
        if (this._navDirection === 1 || this._navDirection === -1) {
            const dir = this._navDirection;
            for (let step = 1; step <= profile.forward; step++) {
                const idx = this.currentIndex + dir * step;
                if (idx >= 0 && idx < len) ordered.push(this.currentFileList[idx]);
            }
            for (let step = 1; step <= profile.backward; step++) {
                const idx = this.currentIndex - dir * step;
                if (idx >= 0 && idx < len) ordered.push(this.currentFileList[idx]);
            }
        } else {
            // 首开未翻页（方向未知）：按距离由近到远对称预取（fast 档为 currentIndex - 3 ~ currentIndex + 3）
            const radius = profile.symmetric;
            const start = Math.max(0, this.currentIndex - (radius === 3 ? 3 : radius));
            const end = Math.min(len - 1, this.currentIndex + (radius === 3 ? 3 : radius));
            for (let distance = 1; distance <= radius; distance++) {
                const after = this.currentIndex + distance;
                const before = this.currentIndex - distance;
                if (after <= end) ordered.push(this.currentFileList[after]);
                if (before >= start) ordered.push(this.currentFileList[before]);
            }
        }

        // 检查紧邻的第一个视频（若是原生 MP4/WebM，等当前图就绪后发轻预热，不下载本体）
        let adjacentNativeVideo = null;
        let budget = profile.totalBytes;
        for (const file of ordered) {
            if (!file || !file.relative_path) continue;
            if (file.file_type === 'video') {
                if (!adjacentNativeVideo && this._isNativeBrowserVideo(file)) {
                    adjacentNativeVideo = file;
                }
                continue;
            }
            if (this._getCachedImage(file)) continue;
            if (this._exceedsDecodedCacheLimit(file)) continue;
            const size = Number(file.size) || 0;
            if (size > profile.maxFileBytes) continue;
            if (size > budget) continue;
            budget -= size;
            this._preloadQueue.push(file);
        }
        if (!this._preloadQueue.length && !adjacentNativeVideo) return;

        const startDrain = () => {
            if (token !== this._preloadToken) return;
            this._preloadStartFn = null;
            if (adjacentNativeVideo) {
                this._maybePrewarmNativeVideo(adjacentNativeVideo);
            }
            if (this._preloadQueue.length) {
                this._drainPreloadQueue(token);
            }
        };

        if (this._currentOriginalLoading) {
            // 当前原图仍在下载或防抖等待：严格挂起，绝不与当前原图抢机械盘磁头
            this._preloadStartFn = startDrain;
            return;
        }

        const current = this.mediaEl;
        if (current && current.tagName === 'IMG' && !current.complete) {
            current.addEventListener('load', startDrain, { once: true });
            current.addEventListener('error', startDrain, { once: true });
            return;
        }
        startDrain();
    },

    /**
     * 预取一张原图：用 fetch（带 AbortSignal）取字节 → 解码 → 进内存缓存，
     * 最后立刻释放 Blob URL（解码后的位图已由 Image 持有）。
     */
    async _prefetchFile(file, token) {
        let objectUrl = null;
        const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
        this._preloadFetchAbort = ac;
        const entry = { relPath: file.relative_path, controller: ac, promise: null };
        const work = (async () => {
            try {
                const fetched = await this._fetchOriginalBlob(
                    file.relative_path,
                    null,
                    ac ? { signal: ac.signal } : undefined,
                );
                objectUrl = fetched.url;
                if (ac && ac.signal && ac.signal.aborted) return null;
                const img = new Image();
                img.decoding = 'async';
                img.src = objectUrl;
                if (typeof img.decode === 'function') await img.decode();
                if (ac && ac.signal && ac.signal.aborted) return null;
                this._cacheImage(file, img);
                return img;
            } catch (error) {
                // 预取被中断或失败无所谓：用户真翻到这张时还会正常加载一次
                return null;
            } finally {
                if (objectUrl) URL.revokeObjectURL(objectUrl);
                if (this._preloadFetchAbort === ac) {
                    this._preloadFetchAbort = null;
                }
                if (this._inflightPreload === entry) {
                    this._inflightPreload = null;
                }
            }
        })();
        entry.promise = work;
        this._inflightPreload = entry;
        await work;
    },

    /**
     * 串行预取队列：一次只读一张原图（避免与正在看的那张抢 HDD 带宽）。
     */
    async _drainPreloadQueue(token) {
        if (token !== this._preloadToken) return;
        let file = (this._preloadQueue || []).shift();
        while (file && (file.file_type === 'video' || this._getCachedImage(file))) {
            file = this._preloadQueue.shift();
        }
        if (!file) return;
        await this._prefetchFile(file, token);
        if (token !== this._preloadToken) return;
        this._drainPreloadQueue(token);
    },

    /**
     * 渲染内容（图片/GIF/视频）
     */
    async _renderContent(file) {
        if (!this.mediaArea || !file) return;
        const renderSeq = ++this._renderSeq;
        this._clearSwitchDebounceTimers();
        this._releaseViewportState();
        this._abortCurrentFetch();

        // 切走时立刻让出机械盘磁头：若后台预取/悬停抢跑正好在拉同一张图则复用，否则立刻 abort
        const inflightMatch = file.file_type === 'video'
            ? (this._abortPreloadFetch(), this._abortHoverPrefetch(), null)
            : this._takeInflightPrefetch(file.relative_path);

        // 先把新内容要用的缩略图准备好并解码完成，再清空屏幕上的旧内容：
        // 解码期间旧图一直可见（切上下张时不会黑一下），首次打开时查看器还没露面。
        const isVideoFile = file.file_type === 'video';
        const alreadyCached = isVideoFile ? null : this._getCachedImage(file);
        this._currentOriginalLoading = !isVideoFile && !alreadyCached;
        this._videoMounting = isVideoFile;
        let preparedPreview = null;
        if (!alreadyCached) {
            preparedPreview = await this._preparePreviewEl(file);
        }
        if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) {
            return;
        }
        this._updateAmbilight(file);

        // 先彻底卸下并断流旧视频，防止 detached <video> 继续霸占连接与转码进程
        if (typeof VideoPlayer !== 'undefined') {
            VideoPlayer.unmount();
        }
        const staleVideo = this.mediaArea.querySelector ? this.mediaArea.querySelector('video') : null;
        if (staleVideo) {
            try {
                staleVideo.pause();
                if (typeof staleVideo.removeAttribute === 'function') staleVideo.removeAttribute('src');
                staleVideo.src = '';
                if (typeof staleVideo.load === 'function') staleVideo.load();
            } catch (_) {}
        }

        // 清空内容但保留导航按钮
        Array.from(this.mediaArea.children).forEach(child => {
            if (!child.classList.contains('viewer-nav')) {
                child.remove();
            }
        });
        this.mediaArea.classList.remove('viewer-loading');

        // 渲染信息栏
        this._renderInfoBar(file);

        // 创建缩放率标签
        this._createZoomLabel();

        const fileType = file.file_type;
        const relPath = file.relative_path;

        if (fileType === 'video') {
            const seekSec = this.pendingSeekSec;
            this.pendingSeekSec = null;
            // 创建加载指示器；若有缩略图封面则降级为底部小胶囊，告别黑屏转圈
            const loadingWrap = document.createElement('div');
            loadingWrap.className = 'viewer-video-loading';
            loadingWrap.innerHTML = '<div class="spinner"></div><span data-i18n="viewer.video_loading"></span>';
            GalleryI18n.apply(loadingWrap);
            this.mediaArea.appendChild(loadingWrap);

            const posterEl = preparedPreview;
            if (posterEl) {
                posterEl.classList.add('viewer-video-poster');
                this.mediaArea.appendChild(posterEl);
                this.mediaEl = posterEl;
                loadingWrap.classList.add('viewer-loading-mini');
            }
            const removePoster = () => {
                if (posterEl && posterEl.parentNode) posterEl.remove();
            };

            const mountVideoNow = () => {
                if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                this._videoFlushMountFn = null;
                this._videoMounting = false;

                const video = document.createElement('video');
                video.controls = true;
                video.autoplay = true;
                video.preload = 'auto';
                video.playsInline = true;
                video.src = this._buildVideoUrl(relPath);

                // 1:1 原像素打开，仅当超过可视区时按比例缩小适应窗口（与图片完全统一）
                let initialFitted = false;
                const fitVideoOnce = (w, h) => {
                    if (initialFitted || !w || !h || !this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    initialFitted = true;
                    this._fitToDimensions(w, h, video);
                    this._updateInfoBarResolution(w, h);
                };
                const knownW = Number(file.width) || 0;
                const knownH = Number(file.height) || 0;
                if (knownW > 0 && knownH > 0) {
                    this._fitToDimensions(knownW, knownH, video);
                }

                video.addEventListener('loadedmetadata', () => {
                    if (video.videoWidth && video.videoHeight) {
                        fitVideoOnce(video.videoWidth, video.videoHeight);
                    }
                }, { once: true });

                const onVideoFrameReady = () => {
                    if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    removePoster();
                    loadingWrap.style.display = 'none';
                    loadingWrap.classList.remove('viewer-loading-mini');
                    if (video.videoWidth && video.videoHeight) {
                        fitVideoOnce(video.videoWidth, video.videoHeight);
                    }
                    this._preloadSurrounding();
                };
                // 视频就绪后隐藏加载指示器并移除封面占位
                video.addEventListener('loadeddata', onVideoFrameReady, { once: true });
                video.addEventListener('canplay', onVideoFrameReady, { once: true });

                if (seekSec != null) {
                    video.addEventListener('loadedmetadata', () => {
                        const duration = Number.isFinite(video.duration) ? video.duration : null;
                        const target = duration != null
                            ? Math.min(Math.max(seekSec, 0), Math.max(duration - 0.1, 0))
                            : Math.max(seekSec, 0);
                        try {
                            video.currentTime = target;
                        } catch (error) {
                            console.warn('视频 seek 失败:', error);
                        }
                    }, { once: true });
                }

                // 视频加载错误处理
                video.addEventListener('error', () => {
                    if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    loadingWrap.style.display = '';
                    loadingWrap.classList.remove('viewer-loading-mini');
                    loadingWrap.innerHTML = `
                        <div style="text-align:center; color:#f88;">
                            <div style="font-size:2em; margin-bottom:8px;">⚠</div>
                            <div data-i18n="viewer.video_failed"></div>
                            <div style="font-size:0.8em; color:#888; margin-top:4px;">${this._escapeHtml(file.filename)}</div>
                            <button onclick="Viewer._retryVideo()" style="
                                margin-top:12px; padding:6px 16px;
                                background:#335; color:#adf; border:1px solid #557;
                                border-radius:4px; cursor:pointer;
                            " data-i18n="common.retry"></button>
                        </div>
                    `;
                    GalleryI18n.apply(loadingWrap);
                });

                if (typeof VideoPlayer !== 'undefined') {
                    VideoPlayer.mount(this.mediaArea, video, file, {
                        seekSec,
                        sessionId: this._getTabSessionId(),
                        onPrev: () => this.prev(),
                        onNext: () => this.next(),
                        onNextVideo: () => this.nextVideo(),
                        onRotate: () => this.rotateClockwise(),
                    });
                } else {
                    this.mediaArea.appendChild(video);
                }
                this.mediaEl = video;
            };

            // 高速连切视频时先展示 0ms 缩略图封面并防抖 220ms，手停下再真正拉流/转码/探测元数据；
            // 正常单次打开或慢切保持 0ms 立即挂载播放，零额外延迟。
            if (this._navWasFastVideo && this._videoFastSwitchDebounceMs > 0) {
                this._videoFlushMountFn = mountVideoNow;
                this._videoDebounceTimer = setTimeout(() => {
                    this._videoDebounceTimer = null;
                    mountVideoNow();
                }, this._videoFastSwitchDebounceMs);
            } else {
                mountVideoNow();
            }
        } else {
            // 创建加载指示器
            const loadingWrap = document.createElement('div');
            loadingWrap.className = 'viewer-video-loading';
            loadingWrap.innerHTML = '<div class="spinner"></div><span data-i18n="viewer.image_loading"></span>';
            GalleryI18n.apply(loadingWrap);
            this.mediaArea.appendChild(loadingWrap);
            this.mediaArea.classList.add('viewer-loading');

            const cached = this._getCachedImage(file);
            if (cached) {
                loadingWrap.style.display = 'none';
                this.mediaArea.classList.remove('viewer-loading');
                this.mediaArea.appendChild(cached);
                this.mediaEl = cached;
                this._fitToWindow(cached);
                this._updateZoomLabel(cached);
                if (cached.naturalWidth && cached.naturalHeight) {
                    this._updateInfoBarResolution(cached.naturalWidth, cached.naturalHeight);
                }
            } else {
                const knownW = Number(file.width) || 0;
                const knownH = Number(file.height) || 0;
                const previewUrl = preparedPreview ? 'prepared' : null;

                // 原图元素：**离屏加载，解码完成后再上屏**。
                // 关键教训：绝不在可见元素上换 src —— 换 src 会让浏览器立刻清空当前画面，
                // 直到新图下载+解码完才重绘（16MP 图实测黑屏约 380ms，就是用户看到的「闪」）。
                const img = document.createElement('img');
                img.decoding = 'async';
                img.alt = file.filename;
                img.draggable = false;
                if (knownW > 0 && knownH > 0) {
                    this._fitToDimensions(knownW, knownH, img);
                }

                // 预览元素：已在 _renderContent 开头离屏解码完成，直接上屏即有画面
                const previewEl = preparedPreview;
                if (previewEl) {
                    this.mediaArea.appendChild(previewEl);
                    this.mediaEl = previewEl;
                    loadingWrap.classList.add('viewer-loading-mini');
                    const chipLabel = loadingWrap.querySelector('[data-i18n]');
                    if (chipLabel) {
                        chipLabel.dataset.i18n = 'viewer.original_loading';
                        chipLabel.textContent = GalleryI18n.t('viewer.original_loading', '原图载入中…');
                    }
                    this._updateZoomLabel(previewEl);
                }

                let swapped = false;
                let viewportEl = null;
                // 原图解码完成才叠上去：同一布局盒、同一变换 → 只从模糊变清晰，中间不会空；
                // 若是从 2K 视口高清层放大无缝升级而来，保持用户当前的缩放/平移/旋转状态零跳动。
                const showOriginal = () => {
                    if (swapped || !this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    swapped = true;
                    const preserveView = Boolean(viewportEl);
                    const savedTransform = preserveView
                        ? { scale: this.scale, tx: this.translateX, ty: this.translateY, rot: this.rotation }
                        : null;
                    // 同一个任务内先摘预览再挂原图：浏览器只会在任务结束后绘制一次，
                    // 因此不会出现「两个元素并排」或「中间空白」的任何中间帧。
                    if (previewEl && previewEl.parentNode) previewEl.remove();
                    if (viewportEl && viewportEl.parentNode) viewportEl.remove();
                    viewportEl = null;
                    this._releaseViewportState();
                    this.mediaArea.appendChild(img);
                    this.mediaEl = img;
                    if (typeof Faces !== 'undefined') {
                        Faces._viewerMediaEl = img;
                    }
                    this._fitToDimensions(
                        knownW || img.naturalWidth, knownH || img.naturalHeight, img,
                    );
                    if (savedTransform) {
                        this.scale = savedTransform.scale;
                        this.translateX = savedTransform.tx;
                        this.translateY = savedTransform.ty;
                        this.rotation = savedTransform.rot;
                        this._applyTransform();
                    }
                    if (typeof Faces !== 'undefined') {
                        Faces.redrawFaceOverlays();
                    }
                    this._cacheImage(file, img);
                    this._updateZoomLabel(img);
                    if (img.naturalWidth && img.naturalHeight) {
                        this._updateInfoBarResolution(img.naturalWidth, img.naturalHeight);
                    }
                    loadingWrap.style.display = 'none';
                    loadingWrap.classList.remove('viewer-loading-mini');
                    this.mediaArea.classList.remove('viewer-loading');
                    // 原图已解码上屏，Blob 源数据可以立刻释放（省下整张文件的内存）
                    this._releaseOriginalObjectUrl();
                    this._currentOriginalLoading = false;
                    this._kickPendingPreload();
                };
                const revealOriginal = () => {
                    const decoded = typeof img.decode === 'function'
                        ? img.decode() : Promise.resolve();
                    decoded.then(showOriginal).catch(showOriginal);
                };
                // 后台加载原图（支持接管同路径在途抢跑 + AbortController 断流 + 快翻防抖）
                const kickDirectOrFetchOriginal = () => {
                    if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    const directUrl = this._buildFileUrl(relPath);
                    if ((Number(file.size) || 0) > this._fetchLoadThresholdBytes && typeof fetch === 'function') {
                        const label = loadingWrap.querySelector('[data-i18n]');
                        this._releaseOriginalObjectUrl();
                        this._abortCurrentFetch();
                        const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
                        this._currentFetchAbort = ac;
                        this._fetchOriginalBlob(relPath, ratio => {
                            if (label && ratio > 0) {
                                label.textContent = `${GalleryI18n.t(label.dataset.i18n || 'viewer.image_loading', '图片加载中…')} ${Math.min(99, Math.round(ratio * 100))}%`;
                            }
                        }, ac ? { signal: ac.signal } : undefined).then(({url}) => {
                            if (this._currentFetchAbort === ac) this._currentFetchAbort = null;
                            if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) {
                                URL.revokeObjectURL(url);
                                return;
                            }
                            this._originalObjectUrl = url;
                            img.src = url;
                        }).catch((err) => {
                            if (this._currentFetchAbort === ac) this._currentFetchAbort = null;
                            if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                            if (this._isAbortError(err) || (ac && ac.signal && ac.signal.aborted)) return;
                            if (err && err.status === 401) {
                                this._preloadToken += 1;
                                this._preloadQueue = [];
                                if (typeof AuthGuard !== 'undefined' && AuthGuard.handleUnauthorized) {
                                    AuthGuard.handleUnauthorized();
                                }
                                return;
                            }
                            // 取字节失败就退回直连，保证不会因为这条优化打不开图
                            img.src = directUrl;
                        });
                    } else {
                        img.src = directUrl;
                    }
                };

                const showPreloadedImg = (readyImg) => {
                    if (swapped || !this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    swapped = true;
                    if (previewEl && previewEl.parentNode) previewEl.remove();
                    this.mediaArea.appendChild(readyImg);
                    this.mediaEl = readyImg;
                    if (typeof Faces !== 'undefined') {
                        Faces._viewerMediaEl = readyImg;
                    }
                    this._fitToDimensions(
                        knownW || readyImg.naturalWidth, knownH || readyImg.naturalHeight, readyImg,
                    );
                    if (typeof Faces !== 'undefined') {
                        Faces.redrawFaceOverlays();
                    }
                    this._updateZoomLabel(readyImg);
                    if (readyImg.naturalWidth && readyImg.naturalHeight) {
                        this._updateInfoBarResolution(readyImg.naturalWidth, readyImg.naturalHeight);
                    }
                    loadingWrap.style.display = 'none';
                    loadingWrap.classList.remove('viewer-loading-mini');
                    this.mediaArea.classList.remove('viewer-loading');
                    this._currentOriginalLoading = false;
                    this._kickPendingPreload();
                };

                const startViewportProxy = async () => {
                    if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    const ac = typeof AbortController !== 'undefined' ? new AbortController() : null;
                    this._currentFetchAbort = ac;
                    try {
                        const resp = await fetch(
                            this._buildViewportUrl(relPath),
                            ac ? { signal: ac.signal } : undefined,
                        );
                        if (this._currentFetchAbort === ac) this._currentFetchAbort = null;
                        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                        const blob = await resp.blob();
                        if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                        const vpUrl = URL.createObjectURL(blob);
                        this._viewportObjectUrl = vpUrl;
                        const vpImg = document.createElement('img');
                        vpImg.className = 'viewer-viewport-proxy';
                        vpImg.decoding = 'async';
                        vpImg.alt = file.filename;
                        vpImg.draggable = false;
                        if (knownW > 0 && knownH > 0) {
                            this._fitToDimensions(knownW, knownH, vpImg);
                        }
                        vpImg.src = vpUrl;
                        if (typeof vpImg.decode === 'function') {
                            try { await vpImg.decode(); } catch (_) {}
                        }
                        if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) {
                            URL.revokeObjectURL(vpUrl);
                            if (this._viewportObjectUrl === vpUrl) this._viewportObjectUrl = null;
                            return;
                        }
                        if (previewEl && previewEl.parentNode) previewEl.remove();
                        viewportEl = vpImg;
                        this.mediaArea.appendChild(vpImg);
                        this.mediaEl = vpImg;
                        if (typeof Faces !== 'undefined') {
                            Faces._viewerMediaEl = vpImg;
                        }
                        const orientMismatch = knownW > 0 && knownH > 0
                            && vpImg.naturalWidth > 0 && vpImg.naturalHeight > 0
                            && (knownW > knownH) !== (vpImg.naturalWidth > vpImg.naturalHeight);
                        this._fitToDimensions(
                            orientMismatch ? vpImg.naturalWidth : (knownW || vpImg.naturalWidth),
                            orientMismatch ? vpImg.naturalHeight : (knownH || vpImg.naturalHeight),
                            vpImg,
                        );
                        if (typeof Faces !== 'undefined') {
                            Faces.redrawFaceOverlays();
                        }
                        this._updateZoomLabel(vpImg);
                        loadingWrap.style.display = 'none';
                        loadingWrap.classList.remove('viewer-loading-mini');
                        this.mediaArea.classList.remove('viewer-loading');
                        this._currentOriginalLoading = false;
                        this._kickPendingPreload();

                        // 轻提示角标：单击或滚轮放大 >100% 即无感切换无损原图
                        const badge = document.createElement('button');
                        badge.type = 'button';
                        badge.className = 'viewer-viewport-badge';
                        badge.textContent = '2K 高清预览 · 点击或放大查看原图';
                        badge.addEventListener('click', (e) => {
                            e.stopPropagation();
                            this._upgradeViewportToOriginal();
                        });
                        this.mediaArea.appendChild(badge);
                        this._viewportBadgeEl = badge;
                        this._viewportUpgradeFn = () => {
                            if (badge && badge.parentNode) {
                                badge.textContent = '正在加载无损原图…';
                                badge.disabled = true;
                            }
                            loadingWrap.style.display = '';
                            loadingWrap.classList.add('viewer-loading-mini');
                            kickDirectOrFetchOriginal();
                        };
                    } catch (err) {
                        if (this._currentFetchAbort === ac) this._currentFetchAbort = null;
                        if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                        if (this._isAbortError(err) || (ac && ac.signal && ac.signal.aborted)) return;
                        // 视口代理不可用时静默回退无损原图，绝不影响看图
                        kickDirectOrFetchOriginal();
                    }
                };

                const startOriginal = () => {
                    // 若后台预取或画廊悬停抢跑正好在拉这张图，直接接管它，零重复读盘
                    if (inflightMatch && inflightMatch.promise) {
                        this._currentFetchAbort = inflightMatch.controller || null;
                        inflightMatch.promise.then((readyImg) => {
                            if (this._currentFetchAbort === inflightMatch.controller) {
                                this._currentFetchAbort = null;
                            }
                            if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                            const hit = readyImg || this._getCachedImage(file);
                            if (hit && hit.complete && hit.naturalWidth > 0) {
                                showPreloadedImg(hit);
                                return;
                            }
                            kickDirectOrFetchOriginal();
                        }).catch(() => {
                            kickDirectOrFetchOriginal();
                        });
                        return;
                    }

                    const launchLoad = () => {
                        if (this._shouldUseViewportProxy(file) && typeof fetch === 'function') {
                            void startViewportProxy();
                        } else {
                            kickDirectOrFetchOriginal();
                        }
                    };

                    // 连续高速按方向键翻图时，先秒出缩略图并防抖 120ms，手停下再拉原图/视口图；
                    // 正常慢翻/首次打开保持 0ms 立即拉取。
                    if (this._navWasFastImage && previewUrl && this._imageFastSwitchDebounceMs > 0) {
                        this._imageDebounceTimer = setTimeout(() => {
                            this._imageDebounceTimer = null;
                            launchLoad();
                        }, this._imageFastSwitchDebounceMs);
                        return;
                    }
                    launchLoad();
                };

                img.onload = revealOriginal;
                img.onerror = () => {
                    if (!this.isOpen || renderSeq !== this._renderSeq || this.currentFile !== file) return;
                    this._currentOriginalLoading = false;
                    this._kickPendingPreload();
                    img.style.display = 'none';
                    // 若 2K 视口高清图已成功上屏，原图升级失败（常见于 >500MP 超出浏览器解码上限的巨图）时
                    // 保留可用的 2K 高清画面，仅把角标更新为清晰说明，绝不用全屏报错遮罩毁掉已加载的画面！
                    if (viewportEl && viewportEl.parentNode) {
                        this._viewportUpgrading = false;
                        loadingWrap.style.display = 'none';
                        loadingWrap.classList.remove('viewer-loading-mini');
                        this.mediaArea.classList.remove('viewer-loading');
                        if (this._viewportBadgeEl) {
                            const dbW = Number(file.width) || 0;
                            const dbH = Number(file.height) || 0;
                            const mp = (dbW && dbH) ? (dbW * dbH) / 1000000 : 0;
                            this._viewportBadgeEl.disabled = false;
                            this._viewportBadgeEl.textContent = mp >= this._browserDecodeLimitMegapixels
                                ? '原图超出浏览器解码上限 · 保持 2K 预览（右上角可下载原图）'
                                : '原图载入失败 · 当前保持 2K 预览（点击重试）';
                        }
                        return;
                    }
                    // 原图打不开时保留缩略图预览（用户至少还能看到这张图），
                    // 下面把加载提示换成明确的原因说明。
                    loadingWrap.classList.remove('viewer-loading-mini');
                    this.mediaArea.classList.remove('viewer-loading');
                    // 用户指令 #8：受支持格式的大图不能只给一句模糊的「加载失败」。
                    // 实测 49152x30720（15.1 亿像素）Chromium 直接解码失败（naturalWidth=0），
                    // 这类图必须明确告知超出浏览器解码上限，并给出下载入口。
                    const dbWidth = Number(file.width) || 0;
                    const dbHeight = Number(file.height) || 0;
                    const megapixels = (dbWidth && dbHeight) ? (dbWidth * dbHeight) / 1000000 : 0;
                    const tooLarge = megapixels >= this._browserDecodeLimitMegapixels;
                    const sizeText = this._formatSize(file.size || 0);
                    const detail = tooLarge
                        ? `<div style="font-size:0.85em; color:#e9b; margin-top:8px; max-width:560px;">${this._escapeHtml(GalleryI18n.format(
                            'viewer.image_too_large',
                            {width: dbWidth, height: dbHeight, megapixels: Math.round(megapixels), size: sizeText},
                            `该图 ${dbWidth}×${dbHeight}（约 ${Math.round(megapixels)} 百万像素，文件 ${sizeText}）超出浏览器解码上限，无法在页面内显示`,
                        ))}</div>
                        <div style="font-size:0.8em; color:#888; margin-top:4px;">${this._escapeHtml(GalleryI18n.t('viewer.image_too_large_hint', '可下载原图后用系统看图工具打开；文件本身完好，未被修改'))}</div>`
                        : `<div style="font-size:0.8em; color:#888; margin-top:4px;">${dbWidth && dbHeight ? dbWidth + '×' + dbHeight + ' · ' : ''}${this._escapeHtml(sizeText)}</div>`;
                    const canDownloadOriginal = typeof GuestAccess === 'undefined' || GuestAccess.canCapability('allow_download');
                    const downloadLinkHtml = canDownloadOriginal
                        ? `<a href="/api/download/${encodeURIComponent(file.id)}" style="
                                    padding:6px 16px; background:#335; color:#adf; border:1px solid #557;
                                    border-radius:4px; cursor:pointer; text-decoration:none;
                                " data-i18n="viewer.download_original">下载原图</a>`
                        : '';
                    loadingWrap.innerHTML = `
                        <div style="text-align:center; color:#f88;">
                            <div style="font-size:2em; margin-bottom:8px;">⚠</div>
                            <div data-i18n="viewer.image_failed"></div>
                            <div style="font-size:0.8em; color:#888; margin-top:4px;">${this._escapeHtml(file.filename)}</div>
                            ${detail}
                            <div style="margin-top:12px; display:flex; gap:8px; justify-content:center;">
                                ${downloadLinkHtml}
                                <button onclick="Viewer._renderContent(Viewer.currentFile)" style="
                                    padding:6px 16px;
                                    background:#335; color:#adf; border:1px solid #557;
                                    border-radius:4px; cursor:pointer;
                                " data-i18n="common.retry"></button>
                            </div>
                        </div>
                    `;
                    GalleryI18n.apply(loadingWrap);
                };
                if (!previewUrl) {
                    // 没有预览时先放上占位元素（铺满的加载提示会盖住等待期）
                    this.mediaArea.appendChild(img);
                    this.mediaEl = img;
                }
                startOriginal();
            }
        }

        // 渲染右侧描述栏 + 标签栏
        this._renderSidebarPanels(file);
    },

    /**
     * 渲染右侧描述栏 + 标签栏
     */
    _renderSidebarPanels(file) {
        const sidebar = document.getElementById('viewer-sidebar');
        if (!sidebar || !file) return;

        sidebar.innerHTML = '';

        const safeRelPath = this._escapeHtml(file.relative_path || '');
        const fileMetaSection = document.createElement('div');
        fileMetaSection.className = 'viewer-file-meta-panel';
        fileMetaSection.innerHTML = `
            <h4 data-i18n="viewer.file_info"></h4>
            <div class="viewer-file-meta-item">
                <div class="viewer-file-meta-label" data-i18n="viewer.full_path"></div>
                <div class="viewer-file-path-value" title="${safeRelPath}">${safeRelPath}</div>
            </div>
        `;
        sidebar.appendChild(fileMetaSection);
        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const allowDesc = typeof GuestAccess === 'undefined' || GuestAccess.canCapability('allow_description');
        const allowTags = typeof GuestAccess === 'undefined' || GuestAccess.canArea('tags');
        const allowPersons = typeof GuestAccess === 'undefined' || GuestAccess.canArea('persons');

        // 描述栏
        let descSection = null;
        if (allowDesc) {
            descSection = document.createElement('div');
            descSection.className = 'viewer-desc-panel';
            descSection.id = 'viewer-desc-panel';
            const actionsHtml = isGuest ? '' : `
                <div class="desc-actions">
                    <button id="viewer-desc-generate" class="viewer-btn-sm" onclick="Viewer.regenerateDescription()" disabled
                        data-has-description="false"
                        data-i18n="viewer.generate_llm_description"
                        data-i18n-title="viewer.generate_llm_description">生成 LLM 描述</button>
                    <button id="viewer-desc-delete" class="viewer-btn-sm" onclick="Viewer.deleteDescription()" disabled
                        data-i18n="viewer.delete_description"
                        data-i18n-title="viewer.delete_description"></button>
                </div>`;
            descSection.innerHTML = `
                <h4 data-i18n="viewer.description"></h4>
                <div id="viewer-desc-content" class="desc-content" data-i18n="common.loading"></div>
                ${actionsHtml}
            `;
            sidebar.appendChild(descSection);
        }

        // 可拖拽分割条（两栏都在时才显示）
        let divider = null;
        if (allowDesc && allowTags) {
            divider = document.createElement('div');
            divider.className = 'viewer-panel-divider';
            divider.dataset.i18nTitle = 'viewer.resize_height';
            sidebar.appendChild(divider);
        }

        // 标签栏
        let tagSection = null;
        if (allowTags) {
            tagSection = document.createElement('div');
            tagSection.className = 'viewer-tags-panel';
            tagSection.id = 'viewer-tags-container';
            sidebar.appendChild(tagSection);
        }
        GalleryI18n.apply(sidebar);

        // 异步加载描述
        if (allowDesc) {
            this._loadDescription(file.id);
        }

        // 初始化标签组件
        if (allowTags && tagSection && typeof Tags !== 'undefined') {
            Tags.initForFile(file.id, tagSection);
        }

        // 绑定面板分割条拖拽
        if (divider && descSection && tagSection) {
            this._bindPanelDivider(divider, descSection, tagSection);
        }

        // 加载人脸框（如果 Faces 模块已加载且允许人物区域；即使原图尚未挂载完也要先拉取人脸数据，等 showOriginal 挂载后立即重绘）
        if (allowPersons && typeof Faces !== 'undefined' && file.file_type === 'image') {
            Faces.loadFacesForViewer(file.id, this.mediaEl, this.mediaArea);
        }
    },

    /**
     * 绑定描述/标签面板垂直分割条拖拽
     */
    _bindPanelDivider(divider, topPanel, bottomPanel) {
        let startY = 0;
        let startTopH = 0;
        let startBottomH = 0;

        const onMouseMove = (e) => {
            const dy = e.clientY - startY;
            const newTopH = Math.max(60, startTopH + dy);
            const newBottomH = Math.max(60, startBottomH - dy);
            topPanel.style.flex = 'none';
            topPanel.style.height = newTopH + 'px';
            bottomPanel.style.flex = 'none';
            bottomPanel.style.height = newBottomH + 'px';
        };

        const onMouseUp = () => {
            document.removeEventListener('mousemove', onMouseMove);
            document.removeEventListener('mouseup', onMouseUp);
            divider.classList.remove('active');
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
        };

        divider.addEventListener('mousedown', (e) => {
            e.preventDefault();
            e.stopPropagation();
            startY = e.clientY;
            startTopH = topPanel.offsetHeight;
            startBottomH = bottomPanel.offsetHeight;
            divider.classList.add('active');
            document.body.style.cursor = 'row-resize';
            document.body.style.userSelect = 'none';
            document.addEventListener('mousemove', onMouseMove);
            document.addEventListener('mouseup', onMouseUp);
        });
    },

    /**
     * 加载文件描述
     */
    _setDescriptionActionState(hasDescription, busy = false) {
        const generate = document.getElementById('viewer-desc-generate');
        const remove = document.getElementById('viewer-desc-delete');
        if (generate) {
            const labelKey = busy
                ? 'viewer.generating_llm_description'
                : hasDescription
                    ? 'viewer.regenerate_llm_description'
                    : 'viewer.generate_llm_description';
            const labelFallback = busy
                ? '正在生成 LLM 描述...'
                : hasDescription
                    ? '重新生成 LLM 描述'
                    : '生成 LLM 描述';
            generate.dataset.hasDescription = String(!!hasDescription);
            generate.dataset.i18n = labelKey;
            generate.dataset.i18nTitle = labelKey;
            generate.textContent = GalleryI18n.t(labelKey, labelFallback);
            generate.title = generate.textContent;
            generate.disabled = busy;
        }
        if (remove) remove.disabled = busy || !hasDescription;
    },

    async _loadDescription(fileId) {
        const el = document.getElementById('viewer-desc-content');
        if (!el) return;
        try {
            const response = await fetch(`/api/description/${fileId}`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (!this.isOpen || fileId !== this.currentFile?.id) return;
            if (data.description_content) {
                this._clearDescriptionPoll();
                delete el.dataset.i18n;
                el.textContent = data.description_content;
                this._setDescriptionActionState(true);
            } else if (data.generating) {
                // 该文件正在后台生成（此前可能已退出查看器）：恢复"正在生成"并轮询
                this._startGeneratingPoll(fileId);
            } else {
                this._clearDescriptionPoll();
                el.dataset.i18n = 'viewer.no_description';
                GalleryI18n.apply(el);
                this._setDescriptionActionState(false);
            }
        } catch (e) {
            if (!this.isOpen || fileId !== this.currentFile?.id) return;
            el.dataset.i18n = 'common.load_failed';
            GalleryI18n.apply(el);
            this._setDescriptionActionState(false);
        }
    },

    _clearDescriptionPoll() {
        if (this._descPollTimer) {
            clearInterval(this._descPollTimer);
            this._descPollTimer = null;
        }
        this._descPollFileId = null;
    },

    _startGeneratingPoll(fileId) {
        this._clearDescriptionPoll();
        this._descPollFileId = fileId;
        const el = document.getElementById('viewer-desc-content');
        if (el) {
            el.dataset.i18n = 'viewer.generating';
            GalleryI18n.apply(el);
        }
        this._setDescriptionActionState(false, true);
        this._descPollTimer = setInterval(async () => {
            if (this._descPollFileId !== fileId) { this._clearDescriptionPoll(); return; }
            const panel = document.getElementById('viewer-desc-content');
            if (!panel) { this._clearDescriptionPoll(); return; }
            try {
                const response = await fetch(`/api/description/${fileId}`);
                const data = await response.json();
                if (this._descPollFileId !== fileId) return;
                if (data.description_content) {
                    this._clearDescriptionPoll();
                    delete panel.dataset.i18n;
                    panel.textContent = data.description_content;
                    this._setDescriptionActionState(true);
                } else if (!data.generating) {
                    this._clearDescriptionPoll();
                    panel.dataset.i18n = 'viewer.no_description';
                    GalleryI18n.apply(panel);
                    this._setDescriptionActionState(false);
                }
                // 仍在生成 → 保持"正在生成"并继续轮询
            } catch (e) { /* 网络抖动，下一轮继续 */ }
        }, 4000);
    },

    /**
     * 删除当前文件描述
     */
    async deleteDescription() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        if (!this.currentFile) return;
        const fileId = this.currentFile.id;
        try {
            const response = await apiFetch(`/api/description/${fileId}`, { method: 'DELETE' });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            if (!this.isOpen || fileId !== this.currentFile?.id) return;
            const el = document.getElementById('viewer-desc-content');
            if (el) {
                el.dataset.i18n = 'viewer.no_description';
                GalleryI18n.apply(el);
            }
            this._setDescriptionActionState(false);
        } catch (e) {
            console.error('删除描述失败:', e);
        }
    },

    /**
     * 重新生成描述（LLM）
     */
    async regenerateDescription() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        if (!this.currentFile) return;
        const fileId = this.currentFile.id;
        const el = document.getElementById('viewer-desc-content');
        const generate = document.getElementById('viewer-desc-generate');
        const hadDescription = generate?.dataset.hasDescription === 'true';
        this._setDescriptionActionState(hadDescription, true);
        if (el) {
            el.dataset.i18n = 'viewer.generating';
            GalleryI18n.apply(el);
        }
        try {
            const response = await apiFetch(`/api/description/${fileId}/regenerate`, { method: 'POST' });
            const data = await response.json().catch(() => ({}));
            if (!this.isOpen || fileId !== this.currentFile?.id) return;
            if (!response.ok) throw new Error(data.detail || data.message || `HTTP ${response.status}`);
            if (data.description_content) {
                if (el) {
                    delete el.dataset.i18n;
                    el.textContent = data.description_content;
                }
                this._setDescriptionActionState(true);
            } else {
                if (el) {
                    if (data.message && GalleryI18n.getLocale() === 'zh') {
                        delete el.dataset.i18n;
                        el.textContent = data.message;
                    } else {
                        el.dataset.i18n = 'viewer.llm_not_configured';
                        GalleryI18n.apply(el);
                    }
                }
                this._setDescriptionActionState(hadDescription);
            }
        } catch (e) {
            if (!this.isOpen || fileId !== this.currentFile?.id) return;
            if (String(e?.message || '').includes('正在生成')) {
                // 另一个标签页已在生成：切到轮询恢复模式
                this._startGeneratingPoll(fileId);
                return;
            }
            if (el) {
                el.dataset.i18n = 'viewer.generation_failed';
                GalleryI18n.apply(el);
            }
            this._setDescriptionActionState(hadDescription);
        }
    },

    /**
     * 渲染信息栏
     */
    _renderInfoBar(file) {
        if (!this.infoBar) return;

        const size = this._formatSize(file.size || 0);
        const res = (file.width && file.height) ? `${file.width}x${file.height}` : '';
        const safePath = this._escapeHtml(file.relative_path || '');
        const safeName = this._escapeHtml(file.filename || '');
        const safeSize = this._escapeHtml(size);
        const safeRes = this._escapeHtml(res);
        const safeType = this._escapeHtml(file.file_type || '');

        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const allowDownload = typeof GuestAccess === 'undefined' || GuestAccess.canCapability('allow_download');
        const allowLocate = typeof GuestAccess === 'undefined' || GuestAccess.canArea('folders');

        this.infoBar.innerHTML = `
            <span class="info-path" title="${safePath}">${safePath}</span>
            <span class="info-sep">|</span>
            <span class="info-name">${safeName}</span>
            <span class="info-sep">|</span>
            <span class="info-detail">${safeSize}</span>
            ${safeRes ? `<span class="info-sep">|</span><span class="info-detail info-resolution">${safeRes}</span>` : ''}
            <span class="info-sep">|</span>
            <span class="info-detail">${safeType}</span>
            <button class="viewer-btn" onclick="Viewer.rotateCounterClockwise()"
                data-i18n-title="viewer.rotate_counterclockwise">&#8634;</button>
            <button class="viewer-btn" onclick="Viewer.rotateClockwise()"
                data-i18n-title="viewer.rotate_clockwise">&#8635;</button>
            <button class="viewer-btn ${this.slideshowEnabled ? 'viewer-btn-active' : ''}"
                onclick="Viewer.toggleSlideshow()" data-i18n-title="viewer.slideshow">${this.slideshowEnabled ? '&#10074;&#10074;' : '&#9654;'}</button>
            <div class="viewer-slideshow-controls">
                <input
                    class="viewer-slideshow-input"
                    type="number"
                    min="0.5"
                    max="600"
                    step="0.5"
                    value="${this.getSlideshowIntervalSeconds()}"
                    onchange="Viewer.setSlideshowIntervalSeconds(this.value)"
                    data-i18n-title="viewer.slideshow_interval"
                >
                <span class="viewer-slideshow-unit" data-i18n="viewer.seconds_unit"></span>
            </div>
            ${allowDownload ? `<button class="viewer-btn" onclick="Viewer.downloadFile()" data-i18n-title="selection.download">&#11015;</button>` : ''}
            ${isGuest ? '' : `<button class="viewer-btn ${file.is_favorite ? 'fav-active' : ''}" id="viewer-fav-btn"
                onclick="Viewer.toggleFavorite()" data-i18n-title="selection.favorite">&#9829;</button>`}
            ${allowLocate ? `<button class="viewer-btn" onclick="Viewer.locateInGallery()" data-i18n-title="viewer.locate">&#128205;</button>` : ''}
            <button class="viewer-btn viewer-info-toggle ${this.sidebarCollapsed ? '' : 'active'}"
                onclick="Viewer.toggleSidebar()" data-i18n-title="viewer.toggle_info">&#9432; <span data-i18n="viewer.info"></span></button>
        `;
        GalleryI18n.apply(this.infoBar);
        this._decorateInfoBarControls();
    },

    _decorateInfoBarControls() {
        if (!this.infoBar) return;

        const intervalSelect = this.infoBar.querySelector('.viewer-slideshow-select');
        if (intervalSelect && !intervalSelect.closest('.viewer-slideshow-controls')) {
            const controls = document.createElement('div');
            controls.className = 'viewer-slideshow-controls';
            intervalSelect.parentNode.insertBefore(controls, intervalSelect);
            controls.appendChild(intervalSelect);

            const intervalInput = document.createElement('input');
            intervalInput.className = 'viewer-slideshow-input';
            intervalInput.type = 'number';
            intervalInput.min = '0.5';
            intervalInput.max = '600';
            intervalInput.step = '0.5';
            intervalInput.value = this.getSlideshowIntervalSeconds();
            intervalInput.dataset.i18nTitle = 'viewer.slideshow_interval';
            GalleryI18n.apply(intervalInput);
            intervalInput.addEventListener('change', (event) => {
                this.setSlideshowIntervalSeconds(event.target.value);
            });
            controls.appendChild(intervalInput);

            const unit = document.createElement('span');
            unit.className = 'viewer-slideshow-unit';
            unit.textContent = 's';
            controls.appendChild(unit);
        }

        const anchorBtn = this.infoBar.querySelector('button[onclick="Viewer.downloadFile()"]')
            || this.infoBar.querySelector('.viewer-info-toggle');
        if (anchorBtn && !this.infoBar.querySelector('.viewer-fullscreen-btn')) {
            const fullscreenBtn = document.createElement('button');
            fullscreenBtn.className = `viewer-btn viewer-fullscreen-btn ${this.isFullscreen() ? 'viewer-btn-active' : ''}`;
            fullscreenBtn.innerHTML = '&#9974;';
            fullscreenBtn.dataset.i18nTitle = 'viewer.fullscreen';
            GalleryI18n.apply(fullscreenBtn);
            fullscreenBtn.addEventListener('click', () => this.toggleFullscreen());
            anchorBtn.parentNode.insertBefore(fullscreenBtn, anchorBtn);
        }
    },

    /**
     * 动态更新信息栏中的分辨率显示（图片/视频加载后调用）
     */
    _updateInfoBarResolution(w, h) {
        if (!this.infoBar || !w || !h) return;

        const resText = `${w}x${h}`;
        const existingRes = this.infoBar.querySelector('.info-resolution');
        if (existingRes) {
            // 已有分辨率元素，更新内容
            existingRes.textContent = resText;
        } else {
            // 没有分辨率元素（DB 中 width/height 为 0），在 file_type 前插入
            const typeSpans = this.infoBar.querySelectorAll('.info-detail');
            // typeSpans: [size, file_type] — 在 file_type 的前一个 info-sep 之前插入
            const fileTypeSpan = typeSpans[typeSpans.length - 1];
            if (fileTypeSpan && fileTypeSpan.previousElementSibling) {
                const anchor = fileTypeSpan.previousElementSibling; // info-sep before file_type
                const sep = document.createElement('span');
                sep.className = 'info-sep';
                sep.textContent = '|';
                const resSpan = document.createElement('span');
                resSpan.className = 'info-detail info-resolution';
                resSpan.textContent = resText;
                // Insert: ... | size | [resText] | [sep] file_type
                anchor.parentNode.insertBefore(resSpan, anchor);
                anchor.parentNode.insertBefore(sep, fileTypeSpan);
            }
        }
    },

    /**
     * 创建缩放率显示标签
     */
    _createZoomLabel() {
        // 移除旧的
        const existing = document.querySelector('.viewer-zoom-label');
        if (existing) existing.remove();

        const label = document.createElement('div');
        label.className = 'viewer-zoom-label';
        label.textContent = '100%';
        label.title = '点击切换 1:1 原像素 / 适应窗口';
        if (typeof label.addEventListener === 'function') {
            label.addEventListener('click', (e) => {
                e.stopPropagation();
                this.toggleActualSize();
            });
        }
        this.modal.querySelector('.modal-content').appendChild(label);
        this.zoomLabel = label;
    },

    /**
     * 在「1:1 真实原像素 (100%)」与「适应窗口」之间一键切换
     */
    toggleActualSize() {
        if (!this.mediaEl) return;
        const base = this._rasterBase || 1;
        const currentRealPct = this.scale * base;
        if (Math.abs(currentRealPct - 1) > 0.02) {
            this.scale = 1 / base;
            this.translateX = 0;
            this.translateY = 0;
        } else {
            this.scale = 1;
            this.translateX = 0;
            this.translateY = 0;
        }
        this._applyTransform();
    },

    /**
     * 自适应窗口大小
     */
    _fitToWindow(el) {
        if (!el || !this.mediaArea) return;
        const naturalW = el.naturalWidth || el.videoWidth || el.offsetWidth;
        const naturalH = el.naturalHeight || el.videoHeight || el.offsetHeight;
        this._fitToDimensions(naturalW, naturalH, el);
    },

    /**
     * 按给定像素尺寸做「适应窗口」。
     *
     * 关键设计：**布局盒永远等于「适应窗口」的最终尺寸**（绝不依赖元素自身的固有尺寸）。
     * 这样 ①缩略图预览 → 原图只换像素、几何完全不变（不会闪两次、不跳位）；
     * ②超大图的布局/栅格化成本天然被限制在视口大小内（I-0576 的根因）；
     * ③缩放全部交给 transform，缩放率显示的是真实像素比。
     */
    _fitToDimensions(naturalW, naturalH, el = this.mediaEl) {
        if (!this.mediaArea || !naturalW || !naturalH) return;

        const containerRect = this.mediaArea.getBoundingClientRect();
        // 容器不可见时测量为 0，绝不能算出 scale=0（会把图片缩没）；保留当前变换等待重新 fit
        if (!containerRect.width || !containerRect.height) return;

        const dpr = (typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio) && window.devicePixelRatio > 0)
            ? window.devicePixelRatio
            : 1;
        // 真正物理像素点对点 1:1：先除以显示器 DPI 缩放比（devicePixelRatio），仅在超出可视区时按比例缩小
        const cssNaturalW = naturalW / dpr;
        const cssNaturalH = naturalH / dpr;
        const ratio = Math.min(
            containerRect.width / cssNaturalW, containerRect.height / cssNaturalH, 1,
        );
        if (el) {
            el.style.width = `${Math.max(1, Math.round(cssNaturalW * ratio))}px`;
            el.style.height = `${Math.max(1, Math.round(cssNaturalH * ratio))}px`;
        }
        this._rasterBase = ratio;
        this.scale = 1;
        // 缩放极限按真实物理像素比换算（最小 10%、最大 5000%）
        this.minScale = 0.1 / ratio;
        this.maxScale = 50 / ratio;

        this.translateX = 0;
        this.translateY = 0;
        this.rotation = 0;

        this._applyTransform();
    },

    /**
     * 重置 Transform
     */
    resetTransform() {
        this.scale = 1;
        this.rotation = 0;
        this.translateX = 0;
        this.translateY = 0;
        if (!this.mediaEl) {
            this._rasterBase = 1;
        } else {
            this._applyTransform();
        }
    },

    /**
     * 应用 Transform（缩放 + 旋转 + 平移）
     */
    _applyTransform() {
        if (!this.mediaEl) return;
        this.mediaEl.style.transform =
            `translate(${this.translateX}px, ${this.translateY}px) ` +
            `scale(${this.scale}) ` +
            `rotate(${this.rotation}deg)`;
        this.mediaEl.style.transformOrigin = 'center center';

        this._updateZoomLabel(this.mediaEl);

        // 人脸框跟随 transform 更新
        if (typeof Faces !== 'undefined') {
            Faces.redrawFaceOverlays();
        }

        // 巨图 2K 视口层：用户放大超过视口拟合（>108%）时无感自动升级为无损原图
        if (this._viewportUpgradeFn && !this._viewportUpgrading && this.scale > 1.08) {
            this._upgradeViewportToOriginal();
        }
    },

    /**
     * 鼠标滚轮缩放（以鼠标光标中心）
     */
    _onWheel(event) {
        if (!this.mediaEl) return;

        const delta = event.deltaY > 0 ? -this.zoomStep : this.zoomStep;
        const oldScale = this.scale;
        let newScale = this.scale * (1 + delta);
        newScale = Math.max(this.minScale, Math.min(this.maxScale, newScale));

        if (newScale === oldScale) return;

        // 计算鼠标在媒体区域中的位置
        const rect = this.mediaArea.getBoundingClientRect();
        const mouseX = event.clientX - rect.left - rect.width / 2;
        const mouseY = event.clientY - rect.top - rect.height / 2;

        // 调整 translate 使鼠标指向位置不变
        const ratio = 1 - newScale / oldScale;
        this.translateX += (mouseX - this.translateX) * ratio;
        this.translateY += (mouseY - this.translateY) * ratio;

        this.scale = newScale;
        this._applyTransform();
    },

    /**
     * 放大
     */
    zoomIn() {
        const newScale = Math.min(this.scale * 1.2, this.maxScale);
        this.scale = newScale;
        this._applyTransform();
    },

    /**
     * 缩小
     */
    zoomOut() {
        const newScale = Math.max(this.scale / 1.2, this.minScale);
        this.scale = newScale;
        this._applyTransform();
    },

    /**
     * 立刻以 100% 原始物理像素显示当前图片/视频
     */
    zoomToActualSize() {
        if (!this.mediaEl) return;
        const base = this._rasterBase || 1;
        this.scale = 1 / base;
        this.translateX = 0;
        this.translateY = 0;
        this._applyTransform();
    },

    /**
     * 重置旋转角度为 0°（保留当前缩放与平移）
     */
    resetRotation() {
        if (!this.mediaEl) return;
        this.rotation = 0;
        this._applyTransform();
    },

    /**
     * 顺时针旋转 90°
     */
    rotateClockwise() {
        this.rotation += 90;
        this._applyTransform();
    },

    /**
     * 逆时针旋转 90°
     */
    rotateCounterClockwise() {
        this.rotation -= 90;
        this._applyTransform();
    },

    /**
     * 拖拽开始（支持左键与中键长按平移，图片与视频通用）
     */
    _onDragStart(event) {
        if (event.button !== 0 && event.button !== 1) return;
        if (event.target && typeof event.target.closest === 'function'
            && event.target.closest('button, a, input, select, textarea, .vp-controls, .vp-big-play, .vp-speed-menu, .vp-quality-menu, .vp-sub-menu, .vp-help-panel')) {
            return;
        }
        event.preventDefault();

        this.isDragging = true;
        this.dragStartX = event.clientX;
        this.dragStartY = event.clientY;
        this.dragStartTransX = this.translateX;
        this.dragStartTransY = this.translateY;

        if (this.mediaArea) {
            this.mediaArea.style.cursor = 'grabbing';
        }
    },

    /**
     * 拖拽移动
     */
    _onDragMove(event) {
        if (!this.isDragging) return;

        const dx = event.clientX - this.dragStartX;
        const dy = event.clientY - this.dragStartY;

        this.translateX = this.dragStartTransX + dx;
        this.translateY = this.dragStartTransY + dy;

        this._applyTransform();
    },

    /**
     * 拖拽结束
     */
    _onDragEnd() {
        if (!this.isDragging) return;
        this.isDragging = false;

        if (this.mediaArea) {
            this.mediaArea.style.cursor = 'grab';
        }
    },

    /**
     * 更新缩放率显示
     */
    _updateZoomLabel(el) {
        if (!this.zoomLabel || !el) return;

        // 真实像素比 = transform 的 scale × 栅格化基准（超 2048px 的图 base < 1）
        const base = this._rasterBase || 1;
        this.zoomLabel.textContent = `${Math.round(this.scale * base * 100)}%`;
    },


    toggleSlideshow() {
        if (this.slideshowEnabled) {
            this.stopSlideshow();
        } else {
            this.startSlideshow();
        }
    },

    startSlideshow() {
        if (!this.currentFileList.length || this.currentFileList.length <= 1) return;
        this.slideshowEnabled = true;
        if (this.currentFile) this._renderInfoBar(this.currentFile);
        this._rescheduleSlideshow();
    },

    stopSlideshow() {
        this.slideshowEnabled = false;
        if (this.slideshowTimer) {
            clearTimeout(this.slideshowTimer);
            this.slideshowTimer = null;
        }
        if (this.isOpen && this.currentFile) {
            this._renderInfoBar(this.currentFile);
        }
    },

    setSlideshowInterval(value) {
        const ms = parseInt(value, 10);
        if (!ms || ms < 500) return;
        this.slideshowIntervalMs = ms;
        if (this.isOpen && this.currentFile) {
            this._renderInfoBar(this.currentFile);
        }
        this._rescheduleSlideshow();
    },

    getSlideshowIntervalSeconds() {
        return (this.slideshowIntervalMs / 1000).toFixed(1).replace(/\.0$/, '');
    },

    setSlideshowIntervalSeconds(value) {
        const seconds = parseFloat(value);
        if (!Number.isFinite(seconds)) return;
        const clampedSeconds = Math.min(Math.max(seconds, 0.5), 600);
        this.slideshowIntervalMs = Math.round(clampedSeconds * 1000);
        if (this.isOpen && this.currentFile) {
            this._renderInfoBar(this.currentFile);
        }
        this._rescheduleSlideshow();
    },

    _rescheduleSlideshow() {
        if (this.slideshowTimer) {
            clearTimeout(this.slideshowTimer);
            this.slideshowTimer = null;
        }
        if (!this.slideshowEnabled) return;
        this.slideshowTimer = setTimeout(() => {
            this.slideshowTimer = null;
            if (!this.isOpen || !this.slideshowEnabled) return;
            this.next();
        }, this.slideshowIntervalMs);
    },

    /**
     * 下载当前文件
     */
    downloadFile() {
        if (!this.currentFile) return;
        if (typeof GuestAccess !== 'undefined' && !GuestAccess.canCapability('allow_download')) return;
        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const relPath = this.currentFile.relative_path;
        const url = isGuest
            ? `/api/download/${encodeURIComponent(this.currentFile.id)}`
            : `/api/file/${encodeURIComponent(relPath).replace(/%2F/g, '/').replace(/%5C/g, '/')}`;

        const a = document.createElement('a');
        a.href = url;
        a.download = this.currentFile.filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    },

    /**
     * 在新窗口中定位当前文件（定位到文件真实所在的文件夹视图，不是缩略图排序位置）
     */
    async locateInGallery() {
        if (typeof GuestAccess !== 'undefined' && !GuestAccess.canArea('folders')) return;
        if (!this.currentFile) return;

        const fileId = this.currentFile.id;

        // 文件真实所在目录（relative_path 的目录部分；根目录文件 = 全部文件视图）
        let realFolder = this._getFolder(this.currentFile.relative_path || '');
        if (realFolder === '/' || realFolder === '\\') realFolder = '';
        // 统一归一化 `/` 和 `\` 为 DB/树节点一致的反斜杠形式
        realFolder = realFolder.replace(/[\\/]+/g, '\\').replace(/^\\+|\\+$/g, '');

        const perPage = App.state.perPage || (window.__CONFIG__ && window.__CONFIG__.DEFAULT_PAGE_SIZE) || 200;
        // 只带 folder+排序+每页数：真实文件夹的完整视图（不继承时间线/类型过滤，
        // 避免过滤条件把目标文件挡在视图外导致定位偏移）
        const params = new URLSearchParams({
            sort_by: App.state.sortBy || 'filename',
            sort_order: App.state.sortOrder || 'asc',
            per_page: perPage,
        });
        if (realFolder) {
            params.set('folder', realFolder);
        }

        try {
            const response = await fetch(`/api/gallery/locate/${fileId}?${params}`);
            if (!response.ok) {
                console.error('定位失败:', response.statusText);
                return;
            }
            const data = await response.json();

            // 构建新窗口的 URL：真实文件夹视图 + 页码 + 高亮（folder 参数同时驱动左侧树展开）
            const newUrl = new URL(window.location.origin + '/');
            newUrl.searchParams.set('page', data.page);
            newUrl.searchParams.set('highlight', fileId);
            newUrl.searchParams.set('sort_by', App.state.sortBy || 'filename');
            newUrl.searchParams.set('sort_order', App.state.sortOrder || 'asc');
            newUrl.searchParams.set('per_page', perPage);
            newUrl.searchParams.set('layout', App.state.layout || 'waterfall');
            if (realFolder) {
                newUrl.searchParams.set('folder', realFolder);
            }

            // 在新窗口中打开
            window.open(newUrl.toString(), '_blank');
        } catch (e) {
            console.error('定位请求失败:', e);
        }
    },

    /**
     * 切换收藏状态
     */
    async toggleFavorite() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        if (!this.currentFile) return;
        const targetFile = this.currentFile;

        try {
            const response = await apiFetch(`/api/favorites/${targetFile.id}`, {
                method: 'POST',
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();

            targetFile.is_favorite = Boolean(data.is_favorite);

            // 更新按钮状态
            if (this.currentFile && this.currentFile.id === targetFile.id) {
                const btn = document.getElementById('viewer-fav-btn');
                if (btn) {
                    btn.classList.toggle('fav-active', targetFile.is_favorite);
                }
            }
            // 同步画廊卡片收藏状态
            if (typeof document.querySelector === 'function') {
                const card = document.querySelector(`.thumb-item[data-file-id="${targetFile.id}"]`);
                if (card) card.classList.toggle('is-favorite', targetFile.is_favorite);
            }
        } catch (e) {
            console.error('收藏操作失败:', e);
        }
    },

    /**
     * 工具函数：格式化文件大小
     */
    _formatSize(bytes) {
        if (bytes === 0) return '0 B';
        const units = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(1024));
        return (bytes / Math.pow(1024, i)).toFixed(1) + ' ' + units[i];
    },

    /**
     * 工具函数：获取文件夹路径
     */
    _getFolder(relativePath) {
        if (!relativePath) return '';
        const parts = String(relativePath)
            .replace(/\\/g, '/')
            .replace(/^\/+|\/+$/g, '')
            .split('/')
            .filter(Boolean);
        parts.pop();
        return parts.join('/') || '/';
    },

    // ========== 侧边栏拖拽调宽 + 收起/展开 ==========

    /**
     * 绑定侧边栏相关事件
     */
    _bindSidebarEvents() {
        // 拖拽分割条
        if (this._resizeHandle) {
            this._resizeHandle.addEventListener('mousedown', (e) => {
                if (!this.isOpen || this.sidebarCollapsed) return;
                e.preventDefault();
                e.stopPropagation();
                this._isResizingSidebar = true;
                this._resizeStartX = e.clientX;
                this._resizeStartWidth = this._sidebar ? this._sidebar.offsetWidth : 280;
                this._resizeHandle.classList.add('active');
                document.body.style.cursor = 'col-resize';
                document.body.style.userSelect = 'none';
            });
        }

        document.addEventListener('mousemove', (e) => {
            if (!this._isResizingSidebar) return;
            const dx = this._resizeStartX - e.clientX;
            let newWidth = this._resizeStartWidth + dx;
            newWidth = Math.max(160, Math.min(600, newWidth));
            if (this._sidebar) {
                this._sidebar.style.width = newWidth + 'px';
                this._sidebar.style.transition = 'none';
            }
            this.sidebarWidth = newWidth;
        });

        document.addEventListener('mouseup', () => {
            if (!this._isResizingSidebar) return;
            this._isResizingSidebar = false;
            if (this._resizeHandle) this._resizeHandle.classList.remove('active');
            if (this._sidebar) this._sidebar.style.transition = '';
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
        });

        // 收起/展开按钮
        if (this._sidebarToggle) {
            this._sidebarToggle.addEventListener('click', (e) => {
                e.stopPropagation();
                this.toggleSidebar();
            });
        }
    },

    /**
     * 重试视频加载
     */
    _retryVideo() {
        if (this.currentFile) {
            this._renderContent(this.currentFile);
        }
    },

    /**
     * 更新查看器底层 Ambilight 流光溢彩（复用已缓存缩略图，零额外网络请求）
     */
    _updateAmbilight(file) {
        const el = document.getElementById('viewer-ambilight');
        if (!el) return;
        const url = this._previewUrlFor(file);
        if (!url) {
            el.classList.remove('active');
            el.style.backgroundImage = '';
            return;
        }
        const safeUrl = String(url).replace(/["\\]/g, '\\$&');
        el.style.backgroundImage = `url("${safeUrl}")`;
        el.classList.add('active');
    },

    _clearAmbilight() {
        const el = document.getElementById('viewer-ambilight');
        if (!el) return;
        el.classList.remove('active');
        el.style.backgroundImage = '';
    },

    /**
     * 切换侧边栏收起/展开
     */
    toggleSidebar() {
        this.sidebarCollapsed = !this.sidebarCollapsed;

        if (this._sidebar) {
            this._sidebar.classList.toggle('collapsed', this.sidebarCollapsed);
        }
        if (this._resizeHandle) {
            this._resizeHandle.classList.toggle('hidden', this.sidebarCollapsed);
        }
        // 更新顶栏 ℹ 信息按钮状态
        const infoBtn = this.infoBar && this.infoBar.querySelector('.viewer-info-toggle');
        if (infoBtn) {
            infoBtn.classList.toggle('active', !this.sidebarCollapsed);
        }
    },

};

// 页面加载后初始化
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Viewer.init()));
