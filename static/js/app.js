/**
 * AISmart Gallery - 主应用逻辑
 * 负责初始化和全局状态管理
 */

/**
 * 可选登录鉴权守卫：
 * - 单飞去重处理所有 /api/* 的 401 响应，避免并发请求重复跳转
 * - 广播 gallery:auth-expired 并立即停止后台轮询器
 * - 在 AUTH_ENABLED 时显示登出按钮并清理前端内存/Blob 缓存
 */
const AuthGuard = {
    _redirecting: false,
    _fetchWrapped: false,

    _isProtectedApiUrl(url) {
        if (typeof url !== 'string' || !url) return false;
        let path = url;
        if (/^https?:\/\//i.test(url)) {
            if (typeof window === 'undefined' || !window.location) return false;
            try {
                const parsed = new URL(url, window.location.origin);
                if (parsed.origin !== window.location.origin) return false;
                path = parsed.pathname;
            } catch (_e) {
                return false;
            }
        }
        if (path === '/api/auth/login' || path === '/api/auth/logout' || path === '/api/auth/status') {
            return false;
        }
        return path.startsWith('/api/');
    },

    _stopBackgroundPollers() {
        try {
            if (typeof UpdateManager !== 'undefined') {
                UpdateManager._stopRequested = true;
                if (UpdateManager._stopTimer) UpdateManager._stopTimer();
                if (UpdateManager._instances) {
                    Object.values(UpdateManager._instances).forEach(inst => {
                        if (!inst) return;
                        inst._stopRequested = true;
                        if (inst._stopTimer) inst._stopTimer();
                    });
                }
            }
        } catch (_e) {}
        try { if (typeof BatchDesc !== 'undefined' && BatchDesc._stopPolling) BatchDesc._stopPolling(); } catch (_e) {}
        try { if (typeof BatchTag !== 'undefined' && BatchTag._stopPolling) BatchTag._stopPolling(); } catch (_e) {}
        try { if (typeof Faces !== 'undefined' && Faces._stopScanPolling) Faces._stopScanPolling(); } catch (_e) {}
        try { if (typeof Viewer !== 'undefined' && Viewer._clearDescriptionPoll) Viewer._clearDescriptionPoll(); } catch (_e) {}
        try {
            if (typeof Sidebar !== 'undefined' && Sidebar._tagStatsPollTimer) {
                clearTimeout(Sidebar._tagStatsPollTimer);
                Sidebar._tagStatsPollTimer = null;
            }
        } catch (_e) {}
    },

    _clearClientCaches() {
        try {
            if (typeof Gallery !== 'undefined' && Gallery._thumbUrlCache && typeof Gallery._thumbUrlCache.forEach === 'function') {
                Gallery._thumbUrlCache.forEach(url => {
                    try { URL.revokeObjectURL(url); } catch (_e) {}
                });
                if (typeof Gallery._thumbUrlCache.clear === 'function') Gallery._thumbUrlCache.clear();
            }
        } catch (_e) {}
        try {
            if (typeof Viewer !== 'undefined') {
                if (Viewer._imageCache && typeof Viewer._imageCache.clear === 'function') Viewer._imageCache.clear();
                if (Viewer._releaseOriginalObjectUrl) Viewer._releaseOriginalObjectUrl();
            }
        } catch (_e) {}
        try {
            if (typeof App !== 'undefined' && App._pageCache && typeof App._pageCache.clear === 'function') {
                App._pageCache.clear();
            }
        } catch (_e) {}
        try {
            const tagStore = typeof globalThis !== 'undefined' ? globalThis.__AISmartTagCatalogStore : null;
            if (tagStore && typeof tagStore.clear === 'function') {
                tagStore.clear();
            }
        } catch (_e) {}
    },

    handleUnauthorized() {
        if (this._redirecting) return;
        this._redirecting = true;
        this._stopBackgroundPollers();
        if (typeof window !== 'undefined' && typeof CustomEvent === 'function' && window.dispatchEvent) {
            try {
                window.dispatchEvent(new CustomEvent('gallery:auth-expired'));
            } catch (_e) {}
        }
        if (typeof window !== 'undefined' && window.location && typeof window.location.assign === 'function') {
            const currentPath = (window.location.pathname || '/') + (window.location.search || '');
            const nextParam = currentPath && currentPath !== '/login'
                ? `?next=${encodeURIComponent(currentPath)}`
                : '';
            window.location.assign(`/login${nextParam}`);
        }
    },

    _installFetchInterceptor() {
        if (this._fetchWrapped || typeof window === 'undefined' || typeof window.fetch !== 'function') return;
        const nativeFetch = window.fetch.bind(window);
        this._fetchWrapped = true;
        window.fetch = (input, init) => {
            const url = typeof input === 'string' ? input : (input && input.url) || '';
            const guarded = this._isProtectedApiUrl(url);
            return nativeFetch(input, init).then(resp => {
                if (guarded && resp && resp.status === 401) {
                    this.handleUnauthorized();
                }
                return resp;
            });
        };
    },

    async logout() {
        this._stopBackgroundPollers();
        this._clearClientCaches();
        try {
            await apiFetch('/api/auth/logout', { method: 'POST' });
        } catch (_e) {
            // 即使网络中断也回到登录页
        }
        if (typeof window !== 'undefined' && window.location && typeof window.location.assign === 'function') {
            window.location.assign('/login');
        }
    },

    init() {
        this._installFetchInterceptor();
        const enabled = Boolean(typeof window !== 'undefined' && window.__CONFIG__ && window.__CONFIG__.AUTH_ENABLED);
        const btn = typeof document !== 'undefined' ? document.getElementById('btn-logout') : null;
        if (!btn) return;
        btn.hidden = !enabled;
        if (enabled && !btn.dataset.authBound) {
            btn.dataset.authBound = '1';
            btn.addEventListener('click', () => {
                void this.logout();
            });
        }
    },
};

/**
 * 访客只读权限与可见区域前端辅助对象（所有边界仍由后端强拦截兜底）
 */
const GuestAccess = {
    isGuest() {
        return Boolean(typeof window !== 'undefined' && window.__CONFIG__ && window.__CONFIG__.AUTH_ROLE === 'guest');
    },
    policy() {
        return (typeof window !== 'undefined' && window.__CONFIG__ && window.__CONFIG__.GUEST_POLICY) || null;
    },
    canArea(area) {
        if (!this.isGuest()) return true;
        const p = this.policy();
        return Boolean(p && p.areas && p.areas[area]);
    },
    canSearchMode(mode) {
        if (!this.isGuest()) return true;
        if (!this.canArea('search')) return false;
        const p = this.policy();
        const key = mode === 'video-image' ? 'video_image' : mode;
        return Boolean(p && p.search_modes && p.search_modes[key]);
    },
    hasAnySearchMode() {
        if (!this.isGuest()) return true;
        if (!this.canArea('search')) return false;
        return ['filename', 'description', 'color', 'image', 'video_image'].some(m => this.canSearchMode(m));
    },
    canCapability(cap) {
        if (!this.isGuest()) return true;
        const p = this.policy();
        return Boolean(p && p.capabilities && p.capabilities[cap]);
    },
    hasAnyBrowseArea() {
        if (!this.isGuest()) return true;
        return ['folders', 'favorites', 'tags', 'persons', 'search'].some(a => this.canArea(a));
    },
    applyDomRestrictions() {
        if (typeof document === 'undefined') return;
        const guest = this.isGuest();
        if (document.body) {
            document.body.dataset.authRole = guest ? 'guest' : 'admin';
        }
        if (!guest) return;

        const hideEl = (el) => {
            if (!el) return;
            el.hidden = true;
            el.style.display = 'none';
        };
        if (!this.canArea('favorites')) hideEl(document.getElementById('sidebar-favorites'));
        if (!this.canArea('tags')) hideEl(document.getElementById('sidebar-tags'));
        if (!this.canArea('persons')) hideEl(document.getElementById('sidebar-persons'));
        if (!this.canArea('folders')) hideEl(document.getElementById('sidebar-tree'));

        const anySidebar = this.canArea('favorites') || this.canArea('tags') || this.canArea('persons') || this.canArea('folders');
        if (!anySidebar) {
            hideEl(document.getElementById('sidebar'));
            hideEl(document.getElementById('sidebar-resize-handle'));
            hideEl(document.getElementById('mobile-sidebar-toggle'));
        }
        if (!this.canArea('search') || !this.hasAnySearchMode()) {
            hideEl(document.querySelector('.search-area'));
        }
        if (!this.canArea('timeline')) {
            hideEl(document.getElementById('timeline-panel'));
            hideEl(document.getElementById('timeline-resize-handle'));
            hideEl(document.getElementById('mobile-timeline-toggle'));
        }
        hideEl(document.querySelector('.ops-dropdown'));
    },
};
if (typeof window !== 'undefined') {
    window.GuestAccess = GuestAccess;
}

/**
 * 全局安全 fetch 封装 — 自动添加 CSRF 保护头
 * 所有 API 请求都应通过此函数发起
 */
function apiFetch(url, options = {}) {
    options.headers = options.headers || {};
    // CSRF 保护：写操作必须带此头
    options.headers['X-Requested-With'] = 'XMLHttpRequest';
    // JSON 请求自动设置 Content-Type
    if (options.body && typeof options.body === 'string' && !options.headers['Content-Type']) {
        options.headers['Content-Type'] = 'application/json';
    }
    const req = fetch(url, options);
    if (AuthGuard._isProtectedApiUrl(url)) {
        return req.then(resp => {
            if (resp && resp.status === 401) {
                AuthGuard.handleUnauthorized();
            }
            return resp;
        });
    }
    return req;
}

// 工具栏自行滚动；弹出菜单放到页面顶层，避免被工具栏的边界裁掉。
function bindToolbarMenu(button, menu) {
    if (!button || !menu) return;
    document.body.appendChild(menu);
    menu.classList.add('toolbar-popover');
    button.addEventListener('click', () => requestAnimationFrame(() => {
        if (!menu.classList.contains('show')) return;
        if (window.innerWidth <= 768) {
            menu.style.left = '';
            menu.style.right = '';
            menu.style.top = '';
            return;
        }
        const anchor = button.getBoundingClientRect();
        const rect = menu.getBoundingClientRect();
        menu.style.left = `${Math.max(8, Math.min(anchor.left, window.innerWidth - rect.width - 8))}px`;
        menu.style.right = 'auto';
        menu.style.top = `${Math.max(8, Math.min(anchor.bottom + 4, window.innerHeight - rect.height - 8))}px`;
    }));
    button.closest('.toolbar')?.addEventListener('scroll', () => menu.classList.remove('show'));
    window.addEventListener('resize', () => menu.classList.remove('show'));
}

/**
 * 主题切换器 — 正交二维引擎：7 大设计流派 × 黑夜/白昼模式 + 顶部任务中心菜单
 */
const ThemeSwitcher = {
    STORAGE_KEY: 'aismart-theme',
    MODE_KEY: 'aismart-theme-mode',
    ACCENT_KEY: 'aismart-accent-color',
    ATMO_KEY: 'aismart-atmosphere',
    ATMO_MOTION_KEY: 'aismart-atmo-motion',
    GLASS_ALPHA_KEY: 'aismart-glass-transparency',
    GLASS_BLUR_KEY: 'aismart-glass-blur',
    SURFACE_PREFS_KEY: 'aismart-theme-surface-prefs',
    DEFAULT: 'liquid-glass',
    DEFAULT_MODE: 'dark',
    DEFAULT_GLASS_TRANSPARENCY: 55,
    DEFAULT_GLASS_BLUR: 65,
    GLASS_PRESETS: {
        opaque: { s1: 0, s2: 0 },
        tinted: { s1: 45, s2: 75 },
        clear: { s1: 92, s2: 12 },
    },
    THEME_SURFACE_SPEC: {
        'liquid-glass': {
            s1Key: 'theme.glass_transparency', s1Fallback: '透明度', d1: 55,
            s2Key: 'theme.glass_blur', s2Fallback: '磨砂模糊度', d2: 65,
        },
        'skeuo-modern': {
            s1Key: 'theme.surface_relief', s1Fallback: '浮雕深度', d1: 65,
            s2Key: 'theme.glass_transparency', s2Fallback: '透明度', d2: 0,
        },
        'darkroom-pro': {
            s1Key: 'theme.surface_metal_sheen', s1Fallback: '拉丝光泽', d1: 65,
            s2Key: 'theme.glass_transparency', s2Fallback: '透明度', d2: 0,
        },
        'paper-album': {
            s1Key: 'theme.surface_paper_grain', s1Fallback: '纸张肌理', d1: 65,
            s2Key: 'theme.glass_transparency', s2Fallback: '透明度', d2: 0,
        },
        'cyber-hud': {
            s1Key: 'theme.surface_hud_glow', s1Fallback: 'HUD 辉光', d1: 65,
            s2Key: 'theme.glass_transparency', s2Fallback: '透明度', d2: 12,
        },
        'swiss-flat': {
            s1Key: 'theme.glass_transparency', s1Fallback: '透明度', d1: 0,
            s2Key: 'theme.glass_blur', s2Fallback: '磨砂模糊度', d2: 0,
        },
        'retro-98': {
            s1Key: 'theme.glass_transparency', s1Fallback: '透明度', d1: 0,
            s2Key: 'theme.glass_blur', s2Fallback: '磨砂模糊度', d2: 0,
        },
    },
    GLASS_VARS: [
        '--ui-alpha',
        '--ui-alpha-pct',
        '--ui-ctrl-alpha-pct',
        '--ui-blur-filter',
        '--ui-frost-veil',
        '--glass-bg',
        '--glass-bg-elevated',
        '--liquid-glass-blur',
        '--liquid-glass-filter',
        '--liquid-glass-filter-sm',
        '--liquid-glass-sheen',
        '--liquid-glass-sheen-soft',
        '--skeuo-btn-shadow',
        '--skeuo-btn-hover-shadow',
        '--skeuo-btn-pressed',
        '--skeuo-well-shadow',
        '--skeuo-item-shadow',
        '--liquid-glass-shadow',
        '--liquid-glass-shadow-sm',
        '--metal-grain',
        '--paper-grain',
        '--hud-glow',
        '--hud-glow-sm',
        '--hud-line',
    ],
    VALID_ATMOSPHERES: new Set([
        'aurora',
        'magma',
        'cyber-neon',
        'sakura',
        'emerald',
        'sunset',
    ]),
    ACCENT_VARS: [
        '--accent',
        '--accent-hover',
        '--accent-active',
        '--accent-contrast',
        '--text-accent',
        '--glow-color',
        '--bg-active',
        '--gradient-accent',
        '--hud-red',
        '--hud-cyan',
    ],
    LEGACY_MAP: {
        aurora: 'liquid-glass',
        obsidian: 'liquid-glass',
        frost: 'liquid-glass',
        'tahoe-dark': 'liquid-glass',
        'tahoe-light': 'liquid-glass',
        rose: 'liquid-glass',
        neobrutal: 'liquid-glass',
        cyberpunk: 'darkroom-pro',
        noir: 'darkroom-pro',
        sandstone: 'swiss-flat',
        'sakura-mist': 'skeuo-modern',
        neumorphism: 'skeuo-modern',
        'emerald-forest': 'darkroom-pro',
        'amber-film': 'darkroom-pro',
        ultraviolet: 'liquid-glass',
    },
    LEGACY_MODE_MAP: {
        frost: 'light',
        'tahoe-light': 'light',
        sandstone: 'light',
        'sakura-mist': 'light',
    },
    VALID: new Set([
        'liquid-glass',
        'swiss-flat',
        'skeuo-modern',
        'retro-98',
        'darkroom-pro',
        'paper-album',
        'cyber-hud',
    ]),

    normalize(theme) {
        const mapped = this.LEGACY_MAP[theme] || theme;
        return this.VALID.has(mapped) ? mapped : this.DEFAULT;
    },

    normalizeMode(mode, rawTheme) {
        if (mode === 'light' || mode === 'dark') return mode;
        return this.LEGACY_MODE_MAP[rawTheme] || this.DEFAULT_MODE;
    },

    init() {
        const rawTheme = localStorage.getItem(this.STORAGE_KEY) || this.DEFAULT;
        const rawMode = localStorage.getItem(this.MODE_KEY);
        this.apply(rawTheme, this.normalizeMode(rawMode, rawTheme));
        const savedAtmo = localStorage.getItem(this.ATMO_KEY) || '';
        const savedMotion = localStorage.getItem(this.ATMO_MOTION_KEY) !== 'off';
        this.applyAtmoMotion(savedMotion, false);
        if (savedAtmo && this.VALID_ATMOSPHERES.has(savedAtmo)) {
            this.applyAtmosphere(savedAtmo, false);
        } else {
            this._syncAtmosphereChips('');
        }
        this.applyAccent(localStorage.getItem(this.ACCENT_KEY) || '', false);
        this._restoreSurfaceForTheme(document.documentElement.getAttribute('data-theme') || this.DEFAULT);
        this.bindEvents();
    },

    apply(theme, mode) {
        const next = this.normalize(theme);
        const currentMode = document.documentElement.getAttribute('data-mode') || this.DEFAULT_MODE;
        const nextMode = (mode === 'light' || mode === 'dark') ? mode : currentMode;
        document.documentElement.setAttribute('data-theme', next);
        document.documentElement.setAttribute('data-mode', nextMode);
        localStorage.setItem(this.STORAGE_KEY, next);
        localStorage.setItem(this.MODE_KEY, nextMode);
        document.querySelectorAll('.theme-option').forEach(el => {
            el.classList.toggle('active', el.dataset.theme === next);
        });
        this._syncModeButton(nextMode);
        const savedAccent = localStorage.getItem(this.ACCENT_KEY) || '';
        if (savedAccent) this.applyAccent(savedAccent, false);
        this._restoreSurfaceForTheme(next);
    },

    applyAccent(hex, save = true) {
        const root = document.documentElement;
        const clean = typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex.trim())
            ? hex.trim().toLowerCase()
            : '';
        if (!clean) {
            this.ACCENT_VARS.forEach(v => root.style.removeProperty(v));
            if (save) {
                try { localStorage.removeItem(this.ACCENT_KEY); } catch (_) { }
            }
        }
        if (clean) {
            const n = parseInt(clean.slice(1), 16);
            const lum = (0.299 * ((n >> 16) & 255) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255)) / 255;
            const isLight = root.getAttribute('data-mode') === 'light';
            root.style.setProperty('--accent', clean);
            root.style.setProperty('--accent-hover', `color-mix(in srgb, ${clean} 82%, #ffffff)`);
            root.style.setProperty('--accent-active', `color-mix(in srgb, ${clean} 82%, #000000)`);
            root.style.setProperty('--accent-contrast', lum > 0.62 ? '#111318' : '#ffffff');
            root.style.setProperty('--text-accent', isLight
                ? `color-mix(in srgb, ${clean} 82%, #000000)`
                : `color-mix(in srgb, ${clean} 84%, #ffffff)`);
            root.style.setProperty('--glow-color', `color-mix(in srgb, ${clean} 32%, transparent)`);
            root.style.setProperty('--bg-active', `color-mix(in srgb, ${clean} 18%, transparent)`);
            root.style.setProperty('--gradient-accent', `linear-gradient(135deg, ${clean}, color-mix(in srgb, ${clean} 70%, #ffffff))`);
            root.style.setProperty('--hud-red', clean);
            root.style.setProperty('--hud-cyan', isLight
                ? `color-mix(in srgb, ${clean} 82%, #000000)`
                : `color-mix(in srgb, ${clean} 78%, #ffffff)`);
            if (save) {
                try { localStorage.setItem(this.ACCENT_KEY, clean); } catch (_) { }
            }
        }
        this._syncAccentSwatches(clean);
    },

    applyAtmosphere(name, save = true) {
        const root = document.documentElement;
        const clean = this.VALID_ATMOSPHERES.has(name) ? name : '';
        if (clean) {
            root.setAttribute('data-atmosphere', clean);
            if (save) {
                try { localStorage.setItem(this.ATMO_KEY, clean); } catch (_) { }
            }
        } else {
            root.removeAttribute('data-atmosphere');
            if (save) {
                try { localStorage.removeItem(this.ATMO_KEY); } catch (_) { }
            }
        }
        this._syncAtmosphereChips(clean);
    },

    _syncAtmosphereChips(activeAtmo) {
        document.querySelectorAll('.theme-atmosphere-chip[data-atmosphere]').forEach(btn => {
            const isActive = (btn.dataset.atmosphere || '') === activeAtmo;
            btn.classList.toggle('active', isActive);
            btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
        });
    },

    applyAtmoMotion(enabled, save = true) {
        const isOn = Boolean(enabled);
        document.documentElement.setAttribute('data-atmo-motion', isOn ? 'on' : 'off');
        if (save) {
            try { localStorage.setItem(this.ATMO_MOTION_KEY, isOn ? 'on' : 'off'); } catch (_) { }
        }
        const btn = document.getElementById('btn-atmo-motion');
        if (btn) {
            btn.classList.toggle('active', isOn);
            btn.setAttribute('aria-pressed', isOn ? 'true' : 'false');
        }
    },

    randomizeAtmosphere() {
        const list = Array.from(this.VALID_ATMOSPHERES);
        const cur = document.documentElement.getAttribute('data-atmosphere') || '';
        const pool = list.filter(item => item !== cur);
        const pick = pool[Math.floor(Math.random() * pool.length)] || list[0];
        this.applyAtmosphere(pick, true);
    },

    _loadSurfacePrefs() {
        let map = {};
        try {
            const raw = localStorage.getItem(this.SURFACE_PREFS_KEY);
            if (raw) {
                const parsed = JSON.parse(raw);
                if (parsed && typeof parsed === 'object') map = parsed;
            }
        } catch (_) { }
        // 平滑迁移旧版全局液态玻璃滑块存档到 liquid-glass 独立槽位
        if (!map['liquid-glass']) {
            const oldT = localStorage.getItem(this.GLASS_ALPHA_KEY);
            const oldB = localStorage.getItem(this.GLASS_BLUR_KEY);
            if ((oldT !== null && oldT !== '') || (oldB !== null && oldB !== '')) {
                map['liquid-glass'] = {
                    s1: oldT !== null && oldT !== '' ? Number(oldT) : 55,
                    s2: oldB !== null && oldB !== '' ? Number(oldB) : 65,
                };
            }
        }
        return map;
    },

    _saveSurfacePref(theme, s1, s2) {
        const map = this._loadSurfacePrefs();
        map[theme] = { s1, s2 };
        try { localStorage.setItem(this.SURFACE_PREFS_KEY, JSON.stringify(map)); } catch (_) { }
    },

    _restoreSurfaceForTheme(theme) {
        const spec = this.THEME_SURFACE_SPEC[theme] || this.THEME_SURFACE_SPEC['liquid-glass'];
        const map = this._loadSurfacePrefs();
        const saved = map[theme];
        if (saved && Number.isFinite(saved.s1) && Number.isFinite(saved.s2)) {
            this.applySurfaceStyle(saved.s1, saved.s2, false);
        } else {
            this._clearSurfaceVars();
            this._syncGlassControls(spec.d1, spec.d2, theme);
        }
    },

    _clearSurfaceVars() {
        const root = document.documentElement;
        this.GLASS_VARS.forEach(v => root.style.removeProperty(v));
        root.removeAttribute('data-ui-transparent');
        root.removeAttribute('data-ui-glass-custom');
        root.removeAttribute('data-ui-frosted');
    },

    _applyTransparencyAndBlur(tPct, bPct, theme, isLight) {
        const root = document.documentElement;
        const alphaNum = Math.pow(1 - tPct / 100, 1.85);
        const alpha = alphaNum.toFixed(3);
        const alphaPct = `${Math.round(alphaNum * 100)}%`;
        const ctrlAlphaPct = `${Math.round(Math.max(0.06, Math.pow(1 - tPct / 100, 1.35)) * 100)}%`;
        const blurPx = Math.round(bPct * 1.2);
        const blurSmPx = blurPx === 0 ? 0 : Math.max(3, Math.round(blurPx * 0.72));
        const satPct = Math.round((theme === 'liquid-glass' ? 180 : 140) + bPct * 0.6);
        const frostAlpha = ((bPct / 100) * (isLight ? 0.24 : 0.09)).toFixed(3);
        root.setAttribute('data-ui-glass-custom', '1');
        root.style.setProperty('--ui-alpha', alpha);
        root.style.setProperty('--ui-alpha-pct', alphaPct);
        root.style.setProperty('--ui-ctrl-alpha-pct', ctrlAlphaPct);
        root.style.setProperty('--ui-blur-filter', blurPx > 0
            ? `blur(${blurPx}px) saturate(${satPct}%)`
            : 'none');
        if (bPct > 0) {
            root.setAttribute('data-ui-frosted', '1');
            root.style.setProperty(
                '--ui-frost-veil',
                `linear-gradient(160deg, rgba(255,255,255,${frostAlpha}) 0%, rgba(255,255,255,${(Number(frostAlpha) * 0.45).toFixed(3)}) 55%, rgba(255,255,255,${(Number(frostAlpha) * 0.7).toFixed(3)}) 100%)`
            );
        }
        if (tPct > 0) {
            root.setAttribute('data-ui-transparent', '1');
        }
        if (theme === 'liquid-glass') {
            const elevAlpha = Math.min(1, alphaNum * 1.12).toFixed(3);
            root.style.setProperty('--glass-bg', isLight ? `rgba(255, 255, 255, ${alpha})` : `rgba(16, 21, 34, ${alpha})`);
            root.style.setProperty('--glass-bg-elevated', isLight ? `rgba(255, 255, 255, ${elevAlpha})` : `rgba(20, 26, 42, ${elevAlpha})`);
            root.style.setProperty('--liquid-glass-blur', `${blurPx}px`);
            root.style.setProperty('--liquid-glass-filter', blurPx === 0
                ? 'none'
                : `blur(${blurPx}px) saturate(var(--liquid-glass-saturate)) contrast(var(--liquid-glass-contrast)) brightness(var(--liquid-glass-brightness))`);
            root.style.setProperty('--liquid-glass-filter-sm', blurSmPx === 0
                ? 'none'
                : `blur(${blurSmPx}px) saturate(var(--liquid-glass-saturate)) brightness(var(--liquid-glass-brightness))`);
            if (tPct === 0 || tPct >= 95) {
                root.style.setProperty('--liquid-glass-sheen', 'none');
                root.style.setProperty('--liquid-glass-sheen-soft', 'none');
            } else {
                const sheenScale = Math.max(0.05, alphaNum);
                const topA = ((isLight ? 0.62 : 0.22) * sheenScale).toFixed(3);
                const midA = ((isLight ? 0.14 : 0.05) * sheenScale).toFixed(3);
                const botA = ((isLight ? 0.28 : 0.10) * sheenScale).toFixed(3);
                root.style.setProperty('--liquid-glass-sheen', `linear-gradient(155deg, rgba(255,255,255,${topA}) 0%, rgba(255,255,255,${midA}) 34%, rgba(255,255,255,0) 62%, rgba(255,255,255,${botA}) 100%)`);
                root.style.setProperty('--liquid-glass-sheen-soft', `linear-gradient(170deg, rgba(255,255,255,${topA}) 0%, rgba(255,255,255,${midA}) 50%, rgba(255,255,255,${botA}) 100%)`);
            }
        }
    },

    applySurfaceStyle(s1Raw, s2Raw, save = true) {
        const root = document.documentElement;
        const theme = root.getAttribute('data-theme') || this.DEFAULT;
        const spec = this.THEME_SURFACE_SPEC[theme] || this.THEME_SURFACE_SPEC['liquid-glass'];
        const s1 = Math.max(0, Math.min(100, Math.round(Number.isFinite(s1Raw) ? s1Raw : spec.d1)));
        const s2 = Math.max(0, Math.min(100, Math.round(Number.isFinite(s2Raw) ? s2Raw : spec.d2)));
        if (save) this._saveSurfacePref(theme, s1, s2);
        this._syncGlassControls(s1, s2, theme);
        this._clearSurfaceVars();
        const isLight = root.getAttribute('data-mode') === 'light';

        if (theme === 'liquid-glass' || theme === 'swiss-flat' || theme === 'retro-98') {
            this._applyTransparencyAndBlur(s1, s2, theme, isLight);
        } else if (theme === 'skeuo-modern') {
            // s1 = 浮雕深度 (0~100%), s2 = 透明度 (0~100%)
            const k = s1 / 65; // 65% 为 1.0x 标准浮雕，100% 为 ~1.54x 深雕，0% 为纯平
            const hi = isLight ? '#ffffff' : '#3c4352';
            const lo = isLight ? '#b5bfd0' : '#14171d';
            const rimHi = isLight ? 'rgba(255, 255, 255, 0.8)' : 'rgba(255, 255, 255, 0.1)';
            if (s1 === 0) {
                root.style.setProperty('--liquid-glass-shadow', 'none');
                root.style.setProperty('--liquid-glass-shadow-sm', 'none');
                root.style.setProperty('--skeuo-btn-shadow', 'none');
                root.style.setProperty('--skeuo-btn-hover-shadow', 'none');
                root.style.setProperty('--skeuo-btn-pressed', 'none');
                root.style.setProperty('--skeuo-well-shadow', 'none');
                root.style.setProperty('--skeuo-item-shadow', 'none');
            } else {
                const pO = (10 * k).toFixed(1), pB = (22 * k).toFixed(1);
                const sO = (7 * k).toFixed(1), sB = (16 * k).toFixed(1);
                const bO = (4 * k).toFixed(1), bB = (9 * k).toFixed(1);
                const wO = (5 * k).toFixed(1), wB = (11 * k).toFixed(1);
                root.style.setProperty('--liquid-glass-shadow', `-${pO}px -${pO}px ${pB}px ${hi}, ${pO}px ${pO}px ${pB}px ${lo}, inset 1.5px 1.5px 2px ${rimHi}`);
                root.style.setProperty('--liquid-glass-shadow-sm', `-${sO}px -${sO}px ${sB}px ${hi}, ${sO}px ${sO}px ${sB}px ${lo}, inset 1px 1px 1.5px ${rimHi}`);
                root.style.setProperty('--skeuo-btn-shadow', `-${bO}px -${bO}px ${bB}px ${hi}, ${bO}px ${bO}px ${bB}px ${lo}, inset 1px 1px 1px ${rimHi}`);
                root.style.setProperty('--skeuo-btn-hover-shadow', `-${(5 * k).toFixed(1)}px -${(5 * k).toFixed(1)}px ${(12 * k).toFixed(1)}px ${hi}, ${(5 * k).toFixed(1)}px ${(5 * k).toFixed(1)}px ${(12 * k).toFixed(1)}px ${lo}`);
                root.style.setProperty('--skeuo-btn-pressed', `inset ${bO}px ${bO}px ${bB}px ${lo}, inset -${bO}px -${bO}px ${bB}px ${hi}`);
                root.style.setProperty('--skeuo-well-shadow', `inset ${wO}px ${wO}px ${wB}px ${lo}, inset -${wO}px -${wO}px ${wB}px ${hi}`);
                root.style.setProperty('--skeuo-item-shadow', `-${bO}px -${bO}px ${(8 * k).toFixed(1)}px ${hi}, ${bO}px ${bO}px ${(8 * k).toFixed(1)}px ${lo}`);
            }
            if (s2 > 0) this._applyTransparencyAndBlur(s2, 0, theme, isLight);
        } else if (theme === 'darkroom-pro') {
            // s1 = 拉丝光泽强度 (0~100%), s2 = 透明度 (0~100%)
            const ratio = s1 / 100;
            const hiA = (isLight ? 0.52 * ratio : 0.12 * ratio).toFixed(3);
            const loA = (isLight ? 0.14 * ratio : 0.2 * ratio).toFixed(3);
            root.style.setProperty(
                '--metal-grain',
                s1 === 0 ? 'none' : `repeating-linear-gradient(90deg, rgba(255, 255, 255, ${hiA}) 0 1px, rgba(0, 0, 0, ${loA}) 1px 2px, transparent 2px 4px)`
            );
            if (s2 > 0) this._applyTransparencyAndBlur(s2, 0, theme, isLight);
        } else if (theme === 'paper-album') {
            // s1 = 棉纸肌理强度 (0~100%), s2 = 透明度 (0~100%)
            const r = s1 / 100;
            if (s1 === 0) {
                root.style.setProperty('--paper-grain', 'none');
            } else if (isLight) {
                const a1 = (0.055 * r).toFixed(3);
                const a2 = (0.045 * r).toFixed(3);
                const a3 = (0.095 * r).toFixed(3);
                root.style.setProperty('--paper-grain', `repeating-linear-gradient(0deg, rgba(110, 86, 62, ${a1}) 0 1px, transparent 1px 4px), repeating-linear-gradient(90deg, rgba(110, 86, 62, ${a2}) 0 1px, transparent 1px 5px), radial-gradient(rgba(120, 92, 64, ${a3}) 0.7px, transparent 0.7px)`);
            } else {
                const a1 = (0.04 * r).toFixed(3);
                const a2 = (0.03 * r).toFixed(3);
                const a3 = (0.07 * r).toFixed(3);
                root.style.setProperty('--paper-grain', `repeating-linear-gradient(0deg, rgba(255, 236, 210, ${a1}) 0 1px, transparent 1px 4px), repeating-linear-gradient(90deg, rgba(255, 236, 210, ${a2}) 0 1px, transparent 1px 5px), radial-gradient(rgba(255, 236, 210, ${a3}) 0.7px, transparent 0.7px)`);
            }
            if (s2 > 0) this._applyTransparencyAndBlur(s2, 0, theme, isLight);
        } else if (theme === 'cyber-hud') {
            // s1 = 2077 HUD 辉光与线框强度 (0~100%), s2 = 透明度 (0~100%)
            const r = s1 / 100;
            const linePct = Math.round(20 + 54 * r);
            root.style.setProperty('--hud-line', `color-mix(in srgb, var(--hud-red) ${linePct}%, transparent)`);
            if (s1 === 0) {
                root.style.setProperty('--hud-glow', 'none');
                root.style.setProperty('--hud-glow-sm', 'none');
            } else {
                const gPx = Math.round(6 + 22 * r);
                const gPct = Math.round((isLight ? 16 : 38) * r);
                const inPct = Math.round((isLight ? 10 : 18) * r);
                root.style.setProperty('--hud-glow', `0 0 ${gPx}px color-mix(in srgb, var(--hud-red) ${gPct}%, transparent), inset 0 0 ${Math.round(gPx * 0.75)}px color-mix(in srgb, var(--hud-red) ${inPct}%, transparent)`);
                root.style.setProperty('--hud-glow-sm', `0 0 ${Math.round(gPx * 0.6)}px color-mix(in srgb, var(--hud-red) ${gPct}%, transparent)`);
            }
            if (s2 > 0) this._applyTransparencyAndBlur(s2, 0, theme, isLight);
        }
    },

    applySlider1(pct, save = true) {
        const s2El = document.getElementById('theme-blur-slider');
        const theme = document.documentElement.getAttribute('data-theme') || this.DEFAULT;
        const spec = this.THEME_SURFACE_SPEC[theme] || this.THEME_SURFACE_SPEC['liquid-glass'];
        const cur2 = s2El ? Number(s2El.value) : spec.d2;
        this.applySurfaceStyle(pct, cur2, save);
    },

    applySlider2(pct, save = true) {
        const s1El = document.getElementById('theme-glass-slider');
        const theme = document.documentElement.getAttribute('data-theme') || this.DEFAULT;
        const spec = this.THEME_SURFACE_SPEC[theme] || this.THEME_SURFACE_SPEC['liquid-glass'];
        const cur1 = s1El ? Number(s1El.value) : spec.d1;
        this.applySurfaceStyle(cur1, pct, save);
    },

    _syncGlassControls(s1Pct, s2Pct, themeName) {
        const theme = themeName || document.documentElement.getAttribute('data-theme') || this.DEFAULT;
        const spec = this.THEME_SURFACE_SPEC[theme] || this.THEME_SURFACE_SPEC['liquid-glass'];
        const translate = (key, fallback) => (typeof GalleryI18n !== 'undefined' && GalleryI18n.t ? GalleryI18n.t(key, null, fallback) : fallback);
        const l1 = document.getElementById('theme-slider-1-label');
        if (l1) {
            l1.setAttribute('data-i18n', spec.s1Key);
            l1.textContent = translate(spec.s1Key, spec.s1Fallback);
        }
        const l2 = document.getElementById('theme-slider-2-label');
        if (l2) {
            l2.setAttribute('data-i18n', spec.s2Key);
            l2.textContent = translate(spec.s2Key, spec.s2Fallback);
        }
        const tSlider = document.getElementById('theme-glass-slider');
        if (tSlider) {
            tSlider.value = String(s1Pct);
            tSlider.setAttribute('aria-label', translate(spec.s1Key, spec.s1Fallback));
        }
        const tLabel = document.getElementById('theme-glass-value');
        if (tLabel) tLabel.textContent = `${s1Pct}%`;
        const bSlider = document.getElementById('theme-blur-slider');
        if (bSlider) {
            bSlider.value = String(s2Pct);
            bSlider.setAttribute('aria-label', translate(spec.s2Key, spec.s2Fallback));
        }
        const bLabel = document.getElementById('theme-blur-value');
        if (bLabel) bLabel.textContent = `${s2Pct}%`;
        document.querySelectorAll('.theme-glass-preset[data-glass-preset]').forEach(btn => {
            const p = this.GLASS_PRESETS[btn.dataset.glassPreset];
            const isMatch = Boolean(theme === 'liquid-glass' && p && p.s1 === s1Pct && p.s2 === s2Pct);
            btn.classList.toggle('active', isMatch);
            btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
        });
    },

    _syncAccentSwatches(activeHex) {
        let matchedPreset = false;
        document.querySelectorAll('.theme-accent-dot[data-accent]').forEach(btn => {
            const val = (btn.dataset.accent || '').toLowerCase();
            const isActive = val === activeHex;
            if (isActive && val) matchedPreset = true;
            btn.classList.toggle('active', isActive);
        });
        const picker = document.getElementById('theme-accent-picker');
        if (picker) {
            if (activeHex) picker.value = activeHex;
            const wrap = picker.closest('.theme-accent-custom');
            if (wrap) wrap.classList.toggle('active', Boolean(activeHex && !matchedPreset));
        }
    },

    toggleMode() {
        const cur = document.documentElement.getAttribute('data-mode') === 'light' ? 'light' : 'dark';
        const nextMode = cur === 'dark' ? 'light' : 'dark';
        const curTheme = document.documentElement.getAttribute('data-theme') || this.DEFAULT;
        this.apply(curTheme, nextMode);
    },

    _syncModeButton(mode) {
        const btn = document.getElementById('btn-color-mode');
        if (!btn) return;
        const isDark = mode !== 'light';
        btn.textContent = isDark ? '🌙' : '☀️';
        btn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
    },

    bindEvents() {
        const modeBtn = document.getElementById('btn-color-mode');
        if (modeBtn) {
            modeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.toggleMode();
            });
        }

        const opsBtn = document.getElementById('btn-ops-center');
        const opsMenu = document.getElementById('ops-menu');
        if (opsBtn && opsMenu) {
            bindToolbarMenu(opsBtn, opsMenu);
            opsBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const themeMenu = document.getElementById('theme-menu');
                if (themeMenu) themeMenu.classList.remove('show');
                opsMenu.classList.toggle('show');
            });
            opsMenu.addEventListener('click', (e) => {
                if (e.target.closest('button')) {
                    opsMenu.classList.remove('show');
                }
            });
            document.addEventListener('click', () => opsMenu.classList.remove('show'));
        }

        const btn = document.getElementById('btn-theme');
        const menu = document.getElementById('theme-menu');
        if (!btn || !menu) return;
        bindToolbarMenu(btn, menu);

        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (opsMenu) opsMenu.classList.remove('show');
            menu.classList.toggle('show');
        });

        menu.querySelectorAll('.theme-option').forEach(opt => {
            opt.addEventListener('click', (e) => {
                e.stopPropagation();
                this.apply(opt.dataset.theme);
                menu.classList.remove('show');
            });
        });

        const motionBtn = document.getElementById('btn-atmo-motion');
        if (motionBtn) {
            motionBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const isOn = document.documentElement.getAttribute('data-atmo-motion') !== 'off';
                this.applyAtmoMotion(!isOn, true);
            });
        }

        const randomBtn = document.getElementById('btn-atmo-random');
        if (randomBtn) {
            randomBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.randomizeAtmosphere();
            });
        }

        menu.querySelectorAll('.theme-atmosphere-chip[data-atmosphere]').forEach(chip => {
            chip.addEventListener('click', (e) => {
                e.stopPropagation();
                const target = chip.dataset.atmosphere || '';
                const cur = document.documentElement.getAttribute('data-atmosphere') || '';
                this.applyAtmosphere(cur === target ? '' : target, true);
            });
        });

        menu.querySelectorAll('.theme-accent-dot[data-accent]').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                this.applyAccent(btn.dataset.accent || '', true);
            });
        });

        const accentPicker = document.getElementById('theme-accent-picker');
        if (accentPicker) {
            accentPicker.addEventListener('click', (e) => e.stopPropagation());
            accentPicker.addEventListener('input', (e) => {
                e.stopPropagation();
                this.applyAccent(e.target.value, true);
            });
        }

        const bindFineSlider = (rowEl, sliderEl, onChange) => {
            if (!sliderEl) return;
            sliderEl.addEventListener('click', (e) => e.stopPropagation());
            sliderEl.addEventListener('input', (e) => {
                e.stopPropagation();
                onChange(Number(sliderEl.value));
            });
            const hoverTarget = rowEl || sliderEl;
            hoverTarget.addEventListener('mouseenter', () => {
                try { sliderEl.focus({ preventScroll: true }); } catch (_) { sliderEl.focus(); }
            });
            hoverTarget.addEventListener('wheel', (e) => {
                e.preventDefault();
                e.stopPropagation();
                const delta = e.deltaY < 0 ? 1 : -1;
                onChange(Number(sliderEl.value) + delta);
            }, { passive: false });
            sliderEl.addEventListener('keydown', (e) => {
                if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
                    e.preventDefault();
                    e.stopPropagation();
                    onChange(Number(sliderEl.value) + 1);
                } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
                    e.preventDefault();
                    e.stopPropagation();
                    onChange(Number(sliderEl.value) - 1);
                }
            });
        };

        menu.querySelectorAll('.theme-glass-preset[data-glass-preset]').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const preset = this.GLASS_PRESETS[btn.dataset.glassPreset];
                if (preset) this.applySurfaceStyle(preset.s1, preset.s2, true);
            });
        });

        bindFineSlider(
            document.getElementById('theme-glass-row-alpha'),
            document.getElementById('theme-glass-slider'),
            (val) => this.applySlider1(val, true)
        );
        bindFineSlider(
            document.getElementById('theme-glass-row-blur'),
            document.getElementById('theme-blur-slider'),
            (val) => this.applySlider2(val, true)
        );

        const glassValue = document.getElementById('theme-glass-value');
        if (glassValue) {
            glassValue.addEventListener('click', (e) => {
                e.stopPropagation();
                const curTheme = document.documentElement.getAttribute('data-theme') || this.DEFAULT;
                const spec = this.THEME_SURFACE_SPEC[curTheme] || this.THEME_SURFACE_SPEC['liquid-glass'];
                this.applySlider1(spec.d1, true);
            });
        }
        const blurValue = document.getElementById('theme-blur-value');
        if (blurValue) {
            blurValue.addEventListener('click', (e) => {
                e.stopPropagation();
                const curTheme = document.documentElement.getAttribute('data-theme') || this.DEFAULT;
                const spec = this.THEME_SURFACE_SPEC[curTheme] || this.THEME_SURFACE_SPEC['liquid-glass'];
                this.applySlider2(spec.d2, true);
            });
        }

        document.addEventListener('click', () => menu.classList.remove('show'));
    }
};

const App = {
    // 全局状态
    state: {
        currentFolder: '',
        currentPage: 1,
        perPage: (window.__CONFIG__ && window.__CONFIG__.DEFAULT_PAGE_SIZE) || 200,
        sortBy: 'modified_time',
        sortOrder: 'desc',
        layout: 'justified',
        totalFiles: 0,
        totalPages: 0,
        selectedFiles: new Set(),
        selectionMode: false,
        timeline: [],
        selectedTimeline: [],
        // 搜索状态跟踪
        searchActive: false,
        searchType: '',     // 'filename', 'description', 'color', 'image', 'video-image'
        searchQuery: '',    // 关键词 or HEX 色值
        colorTolerance: 30, // 色调搜索容差 1-100
        // 筛选状态
        filterType: '',         // 'image', 'video', '' = 全部
        filterTypeSelectionActive: true, // 取消类型筛选后，媒体按钮全部不高亮
        filterExtensions: '',   // 逗号分隔的扩展名，如 '.jpg,.png'
    },
    _scrollToTopAfterRender: false,
    // 切换「每页张数」时记录的浏览锚点：重排后把同一张图放回原视口位置
    _pendingGalleryAnchor: null,
    _pageCache: new Map(),
    _pageCacheLimit: 12,
    _inflightPageRequests: new Map(),
    _galleryRequestSeq: 0,
    _thumbWarmSet: new Set(),
    _thumbWarmQueue: [],
    _thumbWarmLimit: 240,

    /**
     * 应用初始化
     */
    init() {
        AuthGuard.init();
        GuestAccess.applyDomRestrictions();
        ThemeSwitcher.init();
        if (!GuestAccess.isGuest()) {
            UpdateManager.init();
            BuildRebuildControls.init();
        }
        // 从 URL 参数恢复状态（用于新窗口定位）
        this._restoreFromURL();
        this.bindEvents();
        if (GuestAccess.isGuest() && !GuestAccess.canArea('folders')) {
            this._loadGuestLandingView();
        } else {
            this.loadGallery();
        }
        console.log('AISmart Gallery initialized');
    },

    _loadGuestLandingView() {
        const loading = document.getElementById('gallery-loading');
        const empty = document.getElementById('gallery-empty');
        const grid = document.getElementById('gallery-grid');
        if (loading) loading.style.display = 'none';

        if (GuestAccess.canArea('favorites')) {
            const triggerFav = () => {
                const favBtn = document.getElementById('btn-favorites');
                if (typeof Sidebar !== 'undefined' && !Sidebar._favoritesActive && favBtn) {
                    favBtn.click();
                }
            };
            if (typeof Sidebar !== 'undefined' && Sidebar._favoritesBound) {
                triggerFav();
            } else {
                // App.init() runs before Sidebar.init() on DOMContentLoaded; defer until Sidebar binds click listener
                setTimeout(triggerFav, 0);
            }
            return;
        }
        if (GuestAccess.canArea('tags')) {
            const openTags = () => {
                if (typeof Sidebar !== 'undefined' && Sidebar._setSectionExpanded) {
                    Sidebar._setSectionExpanded('tags-list', true);
                }
            };
            openTags();
            setTimeout(openTags, 0);
            if (grid) grid.innerHTML = '';
            if (empty) {
                empty.style.display = 'flex';
                const hint = empty.querySelector('.empty-state-hint');
                if (hint) hint.textContent = GalleryI18n.t('sidebar.tags');
            }
            return;
        }
        if (GuestAccess.canArea('persons')) {
            const openPersons = () => {
                if (typeof Sidebar !== 'undefined' && Sidebar._setSectionExpanded) {
                    Sidebar._setSectionExpanded('persons-list', true);
                }
            };
            openPersons();
            setTimeout(openPersons, 0);
            if (grid) grid.innerHTML = '';
            if (empty) {
                empty.style.display = 'flex';
                const hint = empty.querySelector('.empty-state-hint');
                if (hint) hint.textContent = GalleryI18n.t('sidebar.people');
            }
            return;
        }
        if (grid) grid.innerHTML = '';
        if (empty) {
            empty.style.display = 'flex';
            const p = empty.querySelector('p');
            const hint = empty.querySelector('.empty-state-hint');
            const msgKey = GuestAccess.canArea('search') && GuestAccess.hasAnySearchMode()
                ? 'auth.guest_search_prompt'
                : 'auth.guest_no_areas';
            if (p) p.textContent = GalleryI18n.t(msgKey);
            if (hint) hint.textContent = '';
        }
        if (typeof Pagination !== 'undefined' && Pagination.update) {
            Pagination.update(1, 0, 0);
        }
    },

    _makeGalleryRequestKey(params) {
        return params.toString();
    },

    _rememberGalleryPage(key, data) {
        this._pageCache.delete(key);
        this._pageCache.set(key, data);
        while (this._pageCache.size > this._pageCacheLimit) {
            const oldestKey = this._pageCache.keys().next().value;
            this._pageCache.delete(oldestKey);
        }
    },

    async _fetchGalleryPageData(params) {
        const requestKey = this._makeGalleryRequestKey(params);
        const cached = this._pageCache.get(requestKey);
        if (cached) {
            return { data: cached, requestKey, fromCache: true };
        }

        let promise = this._inflightPageRequests.get(requestKey);
        if (!promise) {
            promise = fetch(`/api/gallery?${params}`)
                .then(response => {
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    return response.json();
                })
                .then(data => {
                    this._rememberGalleryPage(requestKey, data);
                    return data;
                })
                .finally(() => {
                    this._inflightPageRequests.delete(requestKey);
                });
            this._inflightPageRequests.set(requestKey, promise);
        }

        const data = await promise;
        return { data, requestKey, fromCache: false };
    },

    _rememberWarmedThumb(src) {
        if (this._thumbWarmSet.has(src)) return;
        this._thumbWarmSet.add(src);
        this._thumbWarmQueue.push(src);
        while (this._thumbWarmQueue.length > this._thumbWarmLimit) {
            const oldest = this._thumbWarmQueue.shift();
            this._thumbWarmSet.delete(oldest);
        }
    },

    _warmPageThumbs(pageData, limit = 48) {
        if (!pageData || !pageData.files || !pageData.files.length) return;
        // 预热走批量加载器（打破浏览器 6 连接墙；去重由加载器缓存/队列承担，
        // 这里的 warm set 只防止同一页反复入队）
        const eagerPaths = new Set();
        if (typeof document !== 'undefined') {
            document.querySelectorAll(
                '#gallery-grid img[loading="eager"][data-rel-path]'
            ).forEach(img => {
                if (img.dataset.relPath) eagerPaths.add(img.dataset.relPath);
            });
        }
        const paths = [];
        pageData.files.slice(0, limit).forEach(file => {
            const key = file.relative_path;
            // 前 24 张已经由 createThumbItem 逐张直取；不要再把同一 key
            // 放进批量预热，避免首屏产生两次数据库读取。
            if (eagerPaths.has(key)) return;
            if (this._thumbWarmSet.has(key)) return;
            this._rememberWarmedThumb(key);
            paths.push(key);
        });
        if (paths.length && typeof Gallery !== 'undefined' && Gallery.warmThumbs) {
            Gallery.warmThumbs(paths);
        }
    },

    _loadTimelineAfterGallery(requestId) {
        if (typeof GuestAccess !== 'undefined' && !GuestAccess.canArea('timeline')) return;
        const timelineViewKey = JSON.stringify({
            folder: this.state.currentFolder,
            file_type: this.state.filterType || '',
            extensions: this.state.filterExtensions || '',
        });
        if (requestId !== this._galleryRequestSeq
            || typeof Timeline === 'undefined'
            || this.state.searchActive
            || this._customViewOverride
            || this._personPageOverride
            || (this._timelineFolder === this.state.currentFolder
                && this._timelineViewKey === timelineViewKey)) {
            return;
        }
        this._timelineFolder = this.state.currentFolder;
        this._timelineViewKey = timelineViewKey;
        void Timeline.load({
            folder: this.state.currentFolder,
            file_type: this.state.filterType,
            extensions: this.state.filterExtensions,
        });
    },

    async _prefetchGalleryPage(page) {
        if (this.state.searchActive || this._customViewOverride || this._personPageOverride) return;
        if (page < 1) return;
        if (this.state.totalPages && page > this.state.totalPages) return;

        const params = new URLSearchParams({
            folder: this.state.currentFolder,
            page,
            per_page: this.state.perPage,
            sort_by: this.state.sortBy,
            sort_order: this.state.sortOrder,
        });

        if (this.state.selectedTimeline.length > 0) {
            params.set('timeline', this.state.selectedTimeline.join(','));
        }
        if (this.state.filterType) {
            params.set('file_type', this.state.filterType);
        }
        if (this.state.filterExtensions) {
            params.set('extensions', this.state.filterExtensions);
        }

        const requestKey = this._makeGalleryRequestKey(params);
        if (this._pageCache.has(requestKey) || this._inflightPageRequests.has(requestKey)) return;

        try {
            const { data } = await this._fetchGalleryPageData(params);
            this._warmPageThumbs(data, 56);
        } catch (error) {
            console.debug('prefetch gallery page failed', error);
        }
    },

    /**
     * 从 URL 参数恢复状态（用于从查看器定位打开的新窗口）
     */
    _restoreFromURL() {
        const params = new URLSearchParams(window.location.search);

        if (params.has('page')) {
            this.state.currentPage = Math.max(1, parseInt(params.get('page')) || 1);
        }
        if (params.has('sort_by')) {
            const sb = params.get('sort_by');
            this.state.sortBy = sb;
            // 同步排序下拉框
            const sortSelect = document.getElementById('sort-select');
            if (sortSelect) {
                const order = params.get('sort_order') || 'asc';
                sortSelect.value = `${sb}-${order}`;
            }
        }
        if (params.has('sort_order')) {
            this.state.sortOrder = params.get('sort_order');
        }
        if (params.has('per_page')) {
            const pp = parseInt(params.get('per_page'));
            if ([50, 100, 200, 500, 1000].includes(pp)) {
                this.state.perPage = pp;
                const perPageSelect = document.getElementById('per-page-select');
                if (perPageSelect) perPageSelect.value = pp;
            }
        }
        if (params.has('folder')) {
            this.state.currentFolder = params.get('folder');
            // 左侧文件目录树同步逐级展开并选中该文件夹（任务5：定位实际文件夹）
            if (this.state.currentFolder && typeof Sidebar !== 'undefined' && Sidebar.expandToPath) {
                Sidebar.expandToPath(this.state.currentFolder).catch(() => {});
            }
        }
        if (params.has('file_type')) {
            this.state.filterType = params.get('file_type');
            this.state.filterTypeSelectionActive = Boolean(this.state.filterType);
        }
        if (params.has('extensions')) {
            this.state.filterExtensions = params.get('extensions');
            if (typeof Filter !== 'undefined' && Filter._appliedExts) {
                const exts = this.state.filterExtensions.split(',').map(s => s.trim()).filter(Boolean);
                Filter._appliedExts = new Set(exts);
                Filter._pendingExts = new Set(exts);
                if (Filter._updateTriggerText) Filter._updateTriggerText();
            }
        }
        if (params.has('timeline')) {
            this.state.selectedTimeline = params.get('timeline').split(',').filter(Boolean);
            if (typeof Timeline !== 'undefined') {
                Timeline.selectedMonths = new Set(this.state.selectedTimeline);
            }
        }
        if (params.has('layout')) {
            const layout = params.get('layout');
            if (['waterfall', 'square', 'justified'].includes(layout)) {
                this.state.layout = layout;
                const layoutSelect = document.getElementById('layout-select');
                if (layoutSelect) layoutSelect.value = layout;
            }
        }

        // 高亮目标文件 ID（将在 loadGallery 完成后处理）
        if (params.has('highlight')) {
            this._highlightFileId = parseInt(params.get('highlight'));
        }
    },

    /**
     * 绑定全局事件
     */
    bindEvents() {
        // 首页按钮
        const btnHome = document.getElementById('btn-home');
        if (btnHome) {
            btnHome.addEventListener('click', () => this.goHome());
        }

        // 布局切换
        const layoutSelect = document.getElementById('layout-select');
        if (layoutSelect) {
            // 同步初始值
            this.state.layout = layoutSelect.value || 'justified';
            layoutSelect.addEventListener('change', (e) => {
                this.state.layout = e.target.value;
                Gallery.switchLayout(this.state.layout);
            });
        }

        // 排序切换由 Sort.init() 处理

        // 每页数量切换
        const perPageSelect = document.getElementById('per-page-select');
        if (perPageSelect) {
            perPageSelect.addEventListener('change', (e) => {
                const nextPerPage = parseInt(e.target.value, 10);
                // 先记录当前浏览位置并按新分页换算页码，再重载：
                // 不许跳回第一页（用户 2026-09-14 报障修复）
                this._pendingGalleryAnchor = this._captureGalleryAnchor(nextPerPage);
                this.state.perPage = nextPerPage;
                this.state.currentPage = this._pendingGalleryAnchor
                    ? this._pendingGalleryAnchor.page
                    : 1;
                this._reloadCurrentView();
            });
        }

        // 搜索事件由 Search.init() 处理
        // 侧边栏事件由 Sidebar.init() 处理

        // 更新按钮事件由 UpdateManager.init() 处理

        // 键盘快捷键
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                if (typeof document.querySelector === 'function' && document.querySelector(
                    '.person-picker-backdrop, .face-action-menu, .person-context-menu, .tag-context-menu'
                )) {
                    return;
                }
                if (typeof Viewer !== 'undefined' && Viewer.isFullscreen && Viewer.isFullscreen()) {
                    return;
                }
                this.closeViewer();
            }
        });
    },

    /**
     * 加载图库数据
     */
    async loadGallery() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest() && !GuestAccess.canArea('folders')) {
            this._loadGuestLandingView();
            return;
        }
        const loading = document.getElementById('gallery-loading');
        const empty = document.getElementById('gallery-empty');
        const grid = document.getElementById('gallery-grid');
        const container = document.getElementById('gallery-container');

        const params = new URLSearchParams({
            folder: this.state.currentFolder,
            page: this.state.currentPage,
            per_page: this.state.perPage,
            sort_by: this.state.sortBy,
            sort_order: this.state.sortOrder,
        });

        // 时间线过滤
        if (this.state.selectedTimeline.length > 0) {
            params.set('timeline', this.state.selectedTimeline.join(','));
        }

        // 筛选过滤
        if (this.state.filterType) {
            params.set('file_type', this.state.filterType);
        }
        if (this.state.filterExtensions) {
            params.set('extensions', this.state.filterExtensions);
        }

        const requestId = ++this._galleryRequestSeq;
        const requestKey = this._makeGalleryRequestKey(params);
        const hasCachedPage = this._pageCache.has(requestKey);
        const hasWarmRequest = this._inflightPageRequests.has(requestKey);

        if (loading) loading.style.display = (hasCachedPage || hasWarmRequest) ? 'none' : 'flex';
        if (empty) empty.style.display = 'none';

        try {
            const { data } = await this._fetchGalleryPageData(params);
            if (requestId !== this._galleryRequestSeq) return;

            this.state.totalFiles = data.total;
            this.state.totalPages = data.total_pages;

            if (loading) loading.style.display = 'none';

            if (data.files.length === 0) {
                if (grid) grid.innerHTML = '';
                if (empty) empty.style.display = 'flex';
            } else {
                // 只有按时间排序时，「时间流」的日期分组才与分页顺序一致；
                // 按文件名/大小/分辨率排序时必须保持服务端顺序。
                const byDate = this.state.sortBy === 'modified_time'
                    || this.state.sortBy === 'created_time';
                Gallery.renderFiles(data.files, { groupByDate: byDate });
            }
            this._warmPageThumbs(data, 64);

            if (this._scrollToTopAfterRender && container) {
                container.scrollTop = 0;
            }
            this._scrollToTopAfterRender = false;

            Pagination.update(data.page, data.total_pages, data.total);

            // 先让首屏卡片和缩略图请求开始，再加载可能较重的时间线；
            // 该入口是普通画廊的唯一首次时间线触发点。
            this._loadTimelineAfterGallery(requestId);

            // 高亮定位的文件（从新窗口打开时）
            this._highlightLocatedFile();
            this._prefetchGalleryPage(data.page - 1);
            this._prefetchGalleryPage(data.page + 1);
        } catch (error) {
            if (requestId !== this._galleryRequestSeq) return;
            console.error('加载图库失败:', error);
            this._scrollToTopAfterRender = false;
            if (loading) loading.style.display = 'none';
            if (grid) {
                const message = document.createElement('p');
                message.style.cssText = 'color:var(--text-muted);padding:20px;';
                message.textContent = GalleryI18n.t('gallery.load_failed');
                grid.replaceChildren(message);
            }
        }
    },

    /**
     * 高亮定位的文件：滚动到目标缩略图并添加醒目动画
     */
    _highlightLocatedFile() {
        if (!this._highlightFileId) return;

        const fileId = this._highlightFileId;
        this._highlightFileId = null; // 只高亮一次

        // 延迟执行，等待 DOM 渲染完成
        setTimeout(() => {
            const target = document.querySelector(`.thumb-item[data-file-id="${fileId}"]`);
            if (!target) return;

            // 滚动到目标元素
            const container = document.getElementById('gallery-container');
            if (container) {
                const containerRect = container.getBoundingClientRect();
                const targetRect = target.getBoundingClientRect();
                const scrollOffset = targetRect.top - containerRect.top - containerRect.height / 3;
                container.scrollTo({
                    top: container.scrollTop + scrollOffset,
                    behavior: 'smooth',
                });
            }

            // 添加高亮动画
            target.classList.add('locate-highlight');
            setTimeout(() => target.classList.remove('locate-highlight'), 4000);
        }, 300);
    },

    /**
     * 切换文件夹（清除搜索状态）
     */
    navigateToFolder(folder) {
        this.state.currentFolder = folder;
        this.state.currentPage = 1;
        this.state.selectedTimeline = [];
        if (typeof Timeline !== 'undefined' && Timeline.clearSelection) {
            Timeline.clearSelection();
        }
        this.state.searchActive = false;
        this.state.searchType = '';
        this.state.searchQuery = '';
        // 清除自定义视图覆盖（收藏、标签、人物），避免残留挡住时间线联动
        this._customViewOverride = null;
        this._personPageOverride = null;
        this._timelineFolder = null;
        this._timelineViewKey = null;
        if (typeof Faces !== 'undefined') {
            Faces._activePersonId = null;
            if (Faces._clearActive) Faces._clearActive();
        }
        if (typeof Sidebar !== 'undefined') {
            Sidebar._activeTagId = null;
            Sidebar._activeTagKey = null;
            Sidebar._favoritesActive = false;
            Sidebar._tagFilterActive = false;
        }
        // 保留筛选状态，但重新加载扩展名列表
        const ct = document.getElementById('color-toolbar');
        if (ct) ct.style.display = 'none';
        if (typeof Search !== 'undefined' && Search._clearColorSearch) {
            Search._clearColorSearch(false);
        }
        this.loadGallery();
        if (typeof Filter !== 'undefined') Filter.loadExtensions();
    },

    /**
     * 执行搜索
     */
    doSearch() {
        if (typeof Search !== 'undefined') {
            Search.execute();
        }
    },

    /**
     * 智能重载：搜索模式下重新搜索，否则加载图库（返回 Promise 以支持查看器跨分页无缝连翻）
     */
    _reloadCurrentView() {
        // 优先级: 自定义视图拦截 > 搜索 > 普通画廊
        if (this._personPageOverride) {
            return Promise.resolve(this._personPageOverride(this.state.currentPage));
        } else if (this._customViewOverride) {
            return Promise.resolve(this._customViewOverride(this.state.currentPage));
        } else if (this.state.searchActive) {
            if (this.state.searchType === 'color' && typeof Search !== 'undefined') {
                return Promise.resolve(Search._doColorSearch(this.state.searchQuery));
            } else if (
                (this.state.searchType === 'image' || this.state.searchType === 'video-image')
                && typeof Search !== 'undefined'
                && Search.rerunCurrentVisualSearch
            ) {
                return Promise.resolve(Search.rerunCurrentVisualSearch());
            } else if (typeof Search !== 'undefined') {
                return Promise.resolve(Search.execute({ resetPage: false }));
            }
        } else {
            return Promise.resolve(this.loadGallery());
        }
        return Promise.resolve();
    },

    /**
     * 查看器跨分页无缝衔接：加载相邻页（普通视图直接命中 _pageCache），同步更新画廊与分页栏，
     * 并返回新页按界面实际展示顺序排列的文件列表。
     */
    async loadPageForViewer(targetPage) {
        const page = Math.max(1, Math.floor(Number(targetPage) || 1));
        const tagPending = typeof Sidebar !== 'undefined'
            && Sidebar._tagFilterActive
            && typeof Pagination !== 'undefined'
            && Pagination._lastState?.pending;
        if (tagPending) {
            if (page > this.state.currentPage + 1) return null;
            if (page === this.state.currentPage + 1 && !Pagination._lastState.hasMore) return null;
        } else {
            const totalPages = Number(this.state.totalPages) || 0;
            if (totalPages > 0 && page > totalPages) return null;
        }
        if (page === this.state.currentPage) return null;

        this.state.currentPage = page;
        this._scrollToTopAfterRender = true;
        await this._reloadCurrentView();
        if (typeof Gallery === 'undefined') return null;
        const list = Gallery._displayOrder || Gallery._lastRenderedFiles || [];
        return list.length ? list : null;
    },

    /**
     * 记录当前浏览位置（视口内第一张可见卡片）并换算成新分页下的页码。
     * 返回 null 表示当前没有可用的卡片（空画廊/未渲染），调用方按第 1 页处理。
     */
    _captureGalleryAnchor(nextPerPage) {
        const container = document.getElementById('gallery-container');
        const grid = document.getElementById('gallery-grid');
        if (!container || !grid) return null;
        if (typeof container.getBoundingClientRect !== 'function') return null;
        const cards = grid.querySelectorAll('[data-file-id]');
        if (!cards.length) return null;

        const containerTop = container.getBoundingClientRect().top;
        let anchorCard = null;
        for (let i = 0; i < cards.length; i += 1) {
            if (cards[i].getBoundingClientRect().bottom > containerTop + 1) {
                anchorCard = cards[i];
                break;
            }
        }
        if (!anchorCard) anchorCard = cards[cards.length - 1];

        const index = Array.prototype.indexOf.call(cards, anchorCard);
        const oldPerPage = this.state.perPage || cards.length;
        const globalIndex = Math.max(
            0,
            (this.state.currentPage - 1) * oldPerPage + Math.max(0, index),
        );
        const size = nextPerPage > 0 ? nextPerPage : oldPerPage;
        const page = Math.floor(globalIndex / size) + 1;
        const totalFiles = Number(this.state.totalFiles) || 0;
        const nextTotalPages = totalFiles > 0 ? Math.ceil(totalFiles / size) : 0;
        return {
            fileId: anchorCard.dataset.fileId,
            offsetY: anchorCard.getBoundingClientRect().top - containerTop,
            globalIndex,
            page: nextTotalPages > 0 ? Math.min(page, nextTotalPages) : page,
            at: Date.now(),
        };
    },

    /**
     * 分页重排完成后（Gallery.renderFiles 末尾）把锚点卡片放回原来的视口位置。
     * 最多重试 20 帧；超过 3 秒仍未渲染出来则放弃，避免影响后续操作。
     */
    _restoreGalleryAnchor(attempt = 0) {
        const anchor = this._pendingGalleryAnchor;
        if (!anchor) return;
        if (Date.now() - anchor.at > 3000) {
            this._pendingGalleryAnchor = null;
            return;
        }
        const container = document.getElementById('gallery-container');
        const grid = document.getElementById('gallery-grid');
        if (!container || !grid) {
            this._pendingGalleryAnchor = null;
            return;
        }

        const perPage = this.state.perPage || 1;
        const indexInPage = Math.max(0, anchor.globalIndex - (anchor.page - 1) * perPage);
        const card = grid.querySelector('[data-file-id="' + anchor.fileId + '"]');
        if (card) {
            const delta = (card.getBoundingClientRect().top
                - container.getBoundingClientRect().top) - anchor.offsetY;
            if (Math.abs(delta) > 1) container.scrollTop += delta;
            this._pendingGalleryAnchor = null;
            return;
        }

        const vs = typeof Gallery !== 'undefined' ? Gallery._vs : null;
        if (vs && vs.enabled) {
            const columns = Math.max(1, vs.columns || 1);
            const row = Math.floor(indexInPage / columns);
            container.scrollTop = Math.max(0, row * (vs.itemHeight || 0) - anchor.offsetY);
            this._pendingGalleryAnchor = null;
            return;
        }

        if (attempt < 20) {
            requestAnimationFrame(() => this._restoreGalleryAnchor(attempt + 1));
        } else {
            this._pendingGalleryAnchor = null;
        }
    },

    /** triggerUpdate 已迁移至 UpdateManager */
    triggerUpdate(action, label) { return UpdateManager.runSingle(action); },

    /**
     * 显示轻量 toast 通知
     */
    _showToast(message, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast-notification toast-${type}`;
        toast.textContent = message;
        document.body.appendChild(toast);
        // 触发动画
        requestAnimationFrame(() => toast.classList.add('show'));
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    },

    /**
     * 返回首页：重置所有筛选、搜索、文件夹、标签、收藏、时间线状态
     */
    goHome() {
        // 重置搜索状态
        this.state.searchActive = false;
        this.state.searchType = '';
        this.state.searchQuery = '';
        const searchInput = document.getElementById('search-input');
        if (searchInput) searchInput.value = '';
        const ct = document.getElementById('color-toolbar');
        if (ct) ct.style.display = 'none';
        if (typeof Search !== 'undefined' && Search._clearColorSearch) {
            Search._clearColorSearch(false);
        }

        // 重置文件夹
        this.state.currentFolder = '';

        // 重置分页
        this.state.currentPage = 1;

        // 重置时间线
        this.state.selectedTimeline = [];
        if (typeof Timeline !== 'undefined' && Timeline.clearSelection) {
            Timeline.clearSelection();
        }

        // 重置筛选状态
        this.state.filterType = '';
        this.state.filterExtensions = '';
        if (typeof Filter !== 'undefined' && Filter.reset) {
            Filter.reset();
        } else {
            // 手动重置筛选按钮
            document.querySelectorAll('.filter-type-btn[data-type]').forEach(btn => {
                btn.classList.toggle(
                    'active',
                    this.state.filterTypeSelectionActive !== false
                        && btn.dataset.type === '',
                );
            });
            const extBtn = document.getElementById('filter-ext-btn');
            if (extBtn) extBtn.textContent = GalleryI18n.t('filter.format.all');
        }

        // 清除自定义视图覆盖（收藏、标签、人物）
        this._customViewOverride = null;
        this._personPageOverride = null;
        this._timelineFolder = null;
        this._timelineViewKey = null;

        // 重置侧边栏与人物状态
        if (typeof Faces !== 'undefined') {
            Faces._activePersonId = null;
            if (Faces._clearActive) Faces._clearActive();
        }
        if (typeof Sidebar !== 'undefined') {
            Sidebar._activeTagId = null;
            Sidebar._activeTagKey = null;
            Sidebar._favoritesActive = false;
            Sidebar._allCustomViewFiles = [];
            Sidebar._clearActiveNodes();
            Sidebar._restoreFileTree();
        }

        // 重新加载画廊
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest() && !GuestAccess.canArea('folders')) {
            this._loadGuestLandingView();
        } else {
            this.loadGallery();
        }
        if (typeof Filter !== 'undefined' && Filter.loadExtensions) {
            Filter.loadExtensions();
        }
    },

    /**
     * 关闭查看器（委托给 Viewer 模块）
     */
    closeViewer() {
        if (typeof Viewer !== 'undefined') {
            Viewer.close();
        } else {
            const modal = document.getElementById('viewer-modal');
            if (modal) modal.style.display = 'none';
        }
    },
};

const FloatingPanelStack = {
    selector: '.batch-desc-panel',
    marginTop: 60,
    marginRight: 20,
    marginBottom: 20,
    gap: 12,
    _seq: 0,
    _observer: null,
    _layoutPending: false,
    _columns: [],
    _nextSide: 'left',
    _viewportSize: '',
    _reveal: null,
    _transparency: null,
    _transparencyKey: 'aismart-panel-transparency',

    _setTransparency(raw, save = false) {
        const parsed = Number(raw);
        const value = Number.isFinite(parsed) ? Math.max(0, Math.min(100, Math.round(parsed))) : 25;
        this._transparency = value;
        const opacity = (100 - value) / 100;
        const alphaCurve = Math.pow(opacity, 1.85);
        const glassAlpha = value === 0 ? 0.96 : Number(Math.max(0.05, alphaCurve * 0.72).toFixed(3));
        const glassBlur = Math.round(20 + (value / 100) * 18);
        const root = document.documentElement;
        root.style.setProperty('--panel-opacity', String(opacity));
        root.style.setProperty('--panel-glass-alpha', String(glassAlpha));
        root.style.setProperty('--panel-glass-blur', `${glassBlur}px`);
        document.querySelectorAll(this.selector).forEach(panel => {
            const slider = panel.querySelector('.panel-transparency');
            const output = panel.querySelector('.panel-transparency-value');
            if (slider) slider.value = String(value);
            if (output) output.textContent = `${value}%`;
        });
        if (save) {
            try { localStorage.setItem(this._transparencyKey, String(value)); } catch (_) { }
        }
    },

    _bindTransparency(panel) {
        if (this._transparency === null) {
            let saved = null;
            try { saved = localStorage.getItem(this._transparencyKey); } catch (_) { }
            this._setTransparency(saved === null ? 25 : saved);
        }
        const slider = panel.querySelector('.panel-transparency');
        if (!slider || slider.dataset.bound) return;
        slider.value = String(this._transparency);
        const output = panel.querySelector('.panel-transparency-value');
        if (output) output.textContent = `${this._transparency}%`;
        slider.dataset.bound = 'true';
        slider.addEventListener('input', () => this._setTransparency(slider.value, true));
    },

    _buttonForPanel(panel) {
        if (!panel) return null;
        if (panel.dataset.panelAction) {
            const action = panel.dataset.panelAction;
            return action
                ? document.querySelector(`.update-action-btn[data-action="${action}"]`)
                : null;
        }
        const buttonIds = {
            'batch-desc-panel': 'btn-batch-desc',
            'llm-settings-panel': 'btn-llm-settings',
            'batch-tag-panel': 'btn-batch-tag',
            'face-scan-panel': 'btn-face-scan',
        };
        const buttonId = buttonIds[panel.id];
        return buttonId ? document.getElementById(buttonId) : null;
    },

    _setButtonActive(button, active) {
        if (!button) return;
        button.classList.toggle('panel-active', active);
        button.setAttribute('aria-pressed', active ? 'true' : 'false');
    },

    setPanelAction(panel, action) {
        if (!panel) return;
        const previous = panel.dataset.panelAction;
        if (previous && previous !== action) {
            this._setButtonActive(
                document.querySelector(`.update-action-btn[data-action="${previous}"]`),
                false,
            );
        }
        panel.dataset.panelAction = action;
        if (panel.style.display !== 'none') {
            this._setButtonActive(this._buttonForPanel(panel), true);
        }
    },

    show(panel, display = 'flex') {
        if (!panel) return false;
        this._ensureLayer();
        if (panel.parentElement !== this._canvas) this._canvas.appendChild(panel);
        if (panel.style.display === 'none' || !panel.dataset.stackOrder) {
            const visible = this._visiblePanels();
            // Fill an empty side first; with both occupied, replace left/right in turn.
            const side = !visible.length ? 'left' : visible.length === 1
                ? (visible[0].dataset.panelSide === 'left' ? 'right' : 'left')
                : this._nextSide;
            const previous = visible.find(item => item.dataset.panelSide === side);
            if (previous) this.hide(previous); // Hide the UI only; never cancel its task.
            if (panel.dataset.lastPanelSide && panel.dataset.lastPanelSide !== side) {
                delete panel.dataset.dragLeft;
                delete panel.dataset.dragTop;
            }
            panel.dataset.panelSide = side;
            this._nextSide = side === 'left' ? 'right' : 'left';
            panel.dataset.stackOrder = String(++this._seq);
            this._columns = [];
            this._reveal = panel;
        }
        panel.style.display = display;
        this._setButtonActive(this._buttonForPanel(panel), true);
        this._bindTransparency(panel);
        this._bindDrag(panel);
        this._observe(panel);
        this.schedule();
        return true;
    },

    hide(panel) {
        if (!panel) return;
        const side = panel.dataset.panelSide;
        if (side) panel.dataset.lastPanelSide = side;
        panel.style.display = 'none';
        delete panel.dataset.stackOrder;
        delete panel.dataset.panelSide;
        panel.style.top = '';
        panel.style.bottom = '';
        panel.style.maxHeight = '';
        this._setButtonActive(this._buttonForPanel(panel), false);
        this._unobserve(panel);
        const visible = this._visiblePanels();
        this._columns = [];
        if (!visible.length) {
            this._nextSide = 'left';
        }
        this.schedule();
    },

    _visiblePanels() {
        return Array.from(document.querySelectorAll(this.selector))
            .filter(panel => panel.style.display !== 'none' && panel.dataset.stackOrder)
            .sort((a, b) => Number(a.dataset.stackOrder) - Number(b.dataset.stackOrder));
    },

    _ensureLayer() {
        if (this._layer) return;
        this._layer = document.createElement('div');
        this._layer.className = 'floating-panel-layer';
        this._layer.id = 'floating-panel-layer';
        this._canvas = document.createElement('div');
        this._canvas.className = 'floating-panel-canvas';
        this._canvas.id = 'floating-panel-canvas';
        this._layer.appendChild(this._canvas);
        this._scrollbar = document.createElement('div');
        this._scrollbar.className = 'floating-panel-scrollbar';
        this._scrollbar.id = 'floating-panel-scrollbar';
        this._scrollbar.tabIndex = 0;
        this._scrollbar.dataset.i18nAriaLabel = 'panels.horizontal_scroll';
        this._scrollbar.setAttribute('aria-label', GalleryI18n.t('panels.horizontal_scroll'));
        this._scrollFill = document.createElement('div');
        this._scrollbar.appendChild(this._scrollFill);
        this._scrollbar.style.display = 'none';
        this._scrollbar.addEventListener('scroll', () => this._syncScroll());
        this._scrollbar.addEventListener('wheel', event => this._onHorizontalWheel(event), { passive: false });
        this._layer.addEventListener('wheel', event => this._onHorizontalWheel(event), { passive: false });
        this._layer.addEventListener('focusin', event => {
            const panel = event.target.closest(this.selector);
            if (panel) this._revealPanel(panel);
        });
        // Keep the scrollbar inside the isolated panel viewport.  Appending it
        // to body makes a panel-only overflow look and behave like page scroll.
        this._layer.appendChild(this._scrollbar);
        document.body.appendChild(this._layer);
    },

    _syncScroll() {
        this._canvas.style.transform = `translateX(${-this._scrollbar.scrollLeft}px)`;
    },

    _onHorizontalWheel(event) {
        const delta = event.deltaX || (event.shiftKey ? event.deltaY : 0);
        if (!delta || event.ctrlKey || this._scrollbar.style.display === 'none') return;
        const unit = event.deltaMode === 1 ? 16 : (event.deltaMode === 2 ? this._bounds().width : 1);
        this._scrollbar.scrollLeft += delta * unit;
        this._syncScroll();
        event.preventDefault();
        event.stopPropagation();
    },

    _revealPanel(panel) {
        const left = Number.parseFloat(panel.style.left);
        const panelWidth = panel.getBoundingClientRect().width;
        const right = left + panelWidth;
        const width = this._bounds().width;
        if (!Number.isFinite(left)) return;
        if (panelWidth > width - this.marginRight * 2 || left < this._scrollbar.scrollLeft + this.marginRight) {
            this._scrollbar.scrollLeft = Math.max(0, left - this.marginRight);
        } else if (right > this._scrollbar.scrollLeft + width - this.marginRight) {
            this._scrollbar.scrollLeft = right + this.marginRight - width;
        }
        this._syncScroll();
    },

    _bounds() {
        const top = Math.max(this.marginTop, document.getElementById('top-bar')?.getBoundingClientRect().bottom || 0);
        const footer = document.getElementById('pagination-bar')?.getBoundingClientRect().height || 0;
        const bottom = Math.max(this.marginBottom, footer + this.marginBottom);
        return { width: window.innerWidth, height: Math.max(1, window.innerHeight - top - bottom), top, bottom, footer };
    },

    schedule() {
        if (this._layoutPending) return;
        this._layoutPending = true;
        requestAnimationFrame(() => {
            this._layoutPending = false;
            this.layout();
        });
    },

    _bindDrag(panel) {
        const header = panel.querySelector('.batch-desc-header');
        if (!header || header.dataset.dragBound) return;
        header.dataset.dragBound = 'true';
        let drag = null;
        header.addEventListener('pointerdown', event => {
            if (event.button !== 0 || event.isPrimary === false
                || event.target.closest('button, input, select, textarea, a, .panel-transparency-control')) return;
            const rect = panel.getBoundingClientRect();
            drag = { id: event.pointerId, x: event.clientX - rect.left, y: event.clientY - rect.top };
            header.setPointerCapture(event.pointerId);
            panel.classList.add('panel-dragging');
            event.preventDefault();
        });
        header.addEventListener('pointermove', event => {
            if (!drag || drag.id !== event.pointerId) return;
            panel.dataset.dragLeft = String(event.clientX + this._scrollbar.scrollLeft - drag.x);
            panel.dataset.dragTop = String(event.clientY - this._bounds().top - drag.y);
            this._placeDraggedPanel(panel);
        });
        const finish = event => {
            if (!drag || drag.id !== event.pointerId) return;
            drag = null;
            panel.classList.remove('panel-dragging');
        };
        header.addEventListener('pointerup', finish);
        header.addEventListener('pointercancel', finish);
        header.addEventListener('lostpointercapture', finish);
    },

    _placeDraggedPanel(panel) {
        const rect = panel.getBoundingClientRect();
        const bounds = this._bounds();
        const left = Math.max(0, Math.min(Number(panel.dataset.dragLeft), Math.max(bounds.width, this._canvasWidth || 0) - rect.width));
        const top = Math.max(0, Math.min(Number(panel.dataset.dragTop), bounds.height - rect.height));
        panel.style.left = `${left}px`;
        panel.style.right = 'auto';
        panel.style.top = `${top}px`;
        panel.style.bottom = 'auto';
        panel.dataset.dragLeft = String(left);
        panel.dataset.dragTop = String(top);
    },

    layout() {
        if (!this._layer) return;
        const panels = this._visiblePanels();
        const bounds = this._bounds();
        this._layer.style.top = `${bounds.top}px`;
        this._layer.style.bottom = `${bounds.bottom}px`;
        const size = `${bounds.width}/${bounds.height}`;
        if (this._viewportSize !== size) this._columns = [];
        this._viewportSize = size;
        const items = panels.map(panel => {
            panel.style.maxHeight = 'none';
            const rect = panel.getBoundingClientRect();
            panel.dataset.naturalHeight = String(rect.height);
            return { id: panel.id, side: panel.dataset.panelSide, width: rect.width, height: rect.height };
        });
        // The two slots have fixed sides, irrespective of which panel opened first.
        const bySide = [...items].sort((a, b) => a.side === b.side ? 0 : a.side === 'left' ? -1 : 1);
        const result = PanelColumns.arrange(bySide, { ...bounds, margin: this.marginRight, gap: this.gap }, this._columns);
        // 关闭一侧面板时，另一侧手动移位的面板也不能被画布收缩拉回。
        result.width = Math.max(result.width, ...panels.map((panel, index) =>
            panel.dataset.dragLeft === undefined ? 0 : Number(panel.dataset.dragLeft) + items[index].width + this.marginRight));
        this._columns = result.columns;
        this._canvasWidth = result.width;
        for (const panel of panels) {
            const position = result.positions.get(panel.id);
            panel.style.maxHeight = Number(panel.dataset.naturalHeight) > bounds.height ? `${bounds.height}px` : 'none';
            panel.style.right = 'auto';
            panel.style.bottom = 'auto';
            if (panel.dataset.dragLeft !== undefined) {
                this._placeDraggedPanel(panel);
            } else {
                panel.style.left = `${position.left}px`;
                panel.style.top = `${position.top}px`;
            }
        }
        this._canvas.style.width = `${result.width}px`;
        this._scrollFill.style.width = `${Math.max(1, result.width - this.marginRight * 2)}px`;
        this._scrollbar.style.display = result.width > bounds.width ? 'block' : 'none';
        if (this._reveal && this._reveal.style.display !== 'none') {
            this._revealPanel(this._reveal);
        }
        this._reveal = null;
        this._syncScroll();
    },

    _observe(panel) {
        if (typeof ResizeObserver === 'undefined') return;
        if (!this._observer) {
            this._observer = new ResizeObserver(() => this.schedule());
        }
        this._observer.observe(panel);
    },

    _unobserve(panel) {
        if (this._observer) this._observer.unobserve(panel);
    },
};

window.addEventListener('resize', () => FloatingPanelStack.schedule());

const TaskPanelFactory = {
    _template: null,

    create(action) {
        if (!this._template) this._template = document.getElementById('update-status-panel').cloneNode(true);
        const panel = this._template.cloneNode(true);
        panel.id = `update-status-panel--${action}`;
        panel.dataset.panelAction = action;
        const ids = new Map();
        panel.querySelectorAll('[id]').forEach(element => {
            const id = element.id;
            element.dataset.panelId = id;
            element.id = `${id}--${action}`;
            ids.set(id, element.id);
        });
        panel.querySelectorAll('label[for]').forEach(label => {
            if (ids.has(label.htmlFor)) label.htmlFor = ids.get(label.htmlFor);
        });
        document.body.appendChild(panel);
        return panel;
    },
};

/**
 * 更新任务管理器 — 顶栏按钮 → 打开面板 → 点击「开始」执行
 */
const CliTaskReceipt = {
    read(key, data) {
        if (data?.key !== key || typeof data.task_id !== 'string' || !data.task_id
            || !Number.isSafeInteger(data.execution_generation) || data.execution_generation < 1) return null;
        return {key, task_id: data.task_id, execution_generation: data.execution_generation};
    },
    matches(receipt, data) {
        return !!receipt && data?.key === receipt.key && data.task_id === receipt.task_id
            && data.execution_generation === receipt.execution_generation
            && !['not_found', 'stale_generation'].includes(data.status);
    },
    query(receipt) {
        return new URLSearchParams({task_id: receipt.task_id, execution_generation: receipt.execution_generation});
    },
    async cancel(url, receipt) {
        if (!receipt) throw new Error('Missing task identity; no cancellation was sent');
        const response = await apiFetch(`${url}?${this.query(receipt)}`, {method: 'POST'});
        const data = await response.json();
        if (!response.ok || !this.matches(receipt, data)) {
            throw new Error(data.message || data.detail || data.status || 'Cancellation was not accepted');
        }
        return data;
    },
    stopped(data) {
        return data?.status === 'cancelled' && data.running === false && data.done === true
            && data.cancel_confirmed === true && data.cancel_receipt?.stopped === true;
    },
};

const AutoUpdatePanel = {
    _initialized: false,
    _steps: new Set(['scan', 'integrity', 'thumbnail']),
    _pollTimer: null,
    STEP_ORDER: ['scan', 'integrity', 'thumbnail', 'colors', 'tags', 'scene', 'face', 'itoi', 'video_itoi', 'description'],

    init() {
        if (this._initialized) return;
        this._initialized = true;
        this._panel = document.getElementById('auto-update-panel');
        const entryBtn = document.getElementById('btn-auto-update-entry');
        const closeBtn = document.getElementById('auto-update-close');
        const modeEl = document.getElementById('auto-update-mode');
        const chipsEl = document.getElementById('auto-update-chips');
        const saveBtn = document.getElementById('auto-update-save-btn');
        const runBtn = document.getElementById('auto-update-run-btn');
        if (!this._panel) return;

        if (entryBtn) {
            entryBtn.addEventListener('click', () => {
                const opsMenu = document.getElementById('ops-menu');
                if (opsMenu) opsMenu.classList.remove('open');
                this.toggle();
            });
        }
        if (closeBtn) closeBtn.addEventListener('click', () => this.hide());
        if (modeEl) modeEl.addEventListener('change', () => this._toggleModeInputs());
        if (chipsEl) {
            chipsEl.addEventListener('click', event => {
                const target = event.target;
                const chip = target && typeof target.closest === 'function' ? target.closest('[data-auto-step]') : null;
                if (!chip || !chip.dataset || !chip.dataset.autoStep) return;
                const key = chip.dataset.autoStep;
                if (this._steps.has(key)) this._steps.delete(key); else this._steps.add(key);
                this._renderChips();
            });
        }
        if (saveBtn) saveBtn.addEventListener('click', () => this.save());
        if (runBtn) runBtn.addEventListener('click', () => this.runNow());
        if (typeof makeDraggable === 'function') {
            makeDraggable(this._panel, this._panel.querySelector('.batch-desc-header'));
        }
        window.addEventListener('gallery:locale-changed', () => this._renderChips());
        this._renderChips();
    },

    toggle() {
        if (!this._panel) return;
        if (this._panel.style.display !== 'none') {
            this.hide();
        } else {
            this.show();
        }
    },

    show() {
        if (!this._panel) return;
        if (typeof FloatingPanelStack !== 'undefined' && typeof FloatingPanelStack.show === 'function') {
            FloatingPanelStack.show(this._panel);
        } else {
            this._panel.style.display = '';
        }
        this._renderChips();
        this.load();
    },

    hide() {
        if (!this._panel) return;
        this._stopPolling();
        if (typeof FloatingPanelStack !== 'undefined' && typeof FloatingPanelStack.hide === 'function') {
            FloatingPanelStack.hide(this._panel);
        } else {
            this._panel.style.display = 'none';
        }
    },

    _toggleModeInputs() {
        const modeEl = document.getElementById('auto-update-mode');
        const intEl = document.getElementById('auto-update-interval');
        const dayEl = document.getElementById('auto-update-daily');
        const isDaily = modeEl && modeEl.value === 'daily';
        if (intEl) intEl.style.display = isDaily ? 'none' : '';
        if (dayEl) dayEl.style.display = isDaily ? '' : 'none';
    },

    _renderChips() {
        const chipsEl = document.getElementById('auto-update-chips');
        if (!chipsEl) return;
        chipsEl.innerHTML = this.STEP_ORDER.map(key => {
            const task = UpdateManager.TASKS[key];
            if (!task) return '';
            const on = this._steps.has(key);
            const label = GalleryI18n.t(task.labelKey);
            return `<button type="button" class="update-step-chip${on ? ' selected' : ''}"`
                + ` data-auto-step="${key}" aria-pressed="${on ? 'true' : 'false'}">`
                + `${task.icon} ${UpdateManager._escapeResult(label)}</button>`;
        }).join('');
    },

    _applyState(payload) {
        if (!payload || typeof payload !== 'object') return;
        const cfg = payload.config || {};
        const st = payload.status || {};
        const enEl = document.getElementById('auto-update-enabled');
        const skipEl = document.getElementById('auto-update-skip-empty');
        const modeEl = document.getElementById('auto-update-mode');
        const intEl = document.getElementById('auto-update-interval');
        const dayEl = document.getElementById('auto-update-daily');
        const badgeEl = document.getElementById('auto-update-badge');
        const statusEl = document.getElementById('auto-update-status');

        if (enEl) enEl.checked = !!cfg.enabled;
        if (skipEl) skipEl.checked = cfg.skip_if_no_changes !== false;
        if (modeEl && cfg.mode) modeEl.value = cfg.mode;
        if (intEl && cfg.interval_minutes) intEl.value = String(cfg.interval_minutes);
        if (dayEl && cfg.daily_time) dayEl.value = String(cfg.daily_time);
        if (Array.isArray(cfg.steps)) {
            this._steps = new Set(cfg.steps);
            this._renderChips();
        }
        this._toggleModeInputs();
        if (badgeEl) {
            badgeEl.textContent = cfg.enabled ? '已开启' : '已关闭';
            badgeEl.classList.toggle('active', !!cfg.enabled);
        }
        if (statusEl) {
            const parts = [];
            if (st.running) {
                parts.push(`运行中：${st.current_step || '...'}`);
            } else if (st.last_summary) {
                parts.push(`上次(${st.last_finished_at || st.last_run_at || ''})：${st.last_summary}`);
            }
            if (cfg.enabled && st.next_run_at) {
                parts.push(`下次计划：${st.next_run_at}`);
            } else if (!cfg.enabled) {
                parts.push('未启用（勾选上方开关并保存生效）');
            }
            statusEl.textContent = parts.join(' · ');
        }
        const wasRunning = !!this._wasRunning;
        this._wasRunning = !!st.running;
        if (st.running) {
            this._startPolling();
        } else {
            this._stopPolling();
            if (wasRunning && st.last_status === 'ok') {
                if (typeof App !== 'undefined' && typeof App._reloadCurrentView === 'function') {
                    try { App._reloadCurrentView(); } catch (e) { /* ignore */ }
                }
                if (typeof Filter !== 'undefined' && typeof Filter.loadStats === 'function') {
                    try { Filter.loadStats(); } catch (e) { /* ignore */ }
                }
                if (typeof Sidebar !== 'undefined' && typeof Sidebar.loadFileTree === 'function') {
                    try { Sidebar.loadFileTree(); } catch (e) { /* ignore */ }
                }
            }
        }
    },

    _startPolling() {
        if (this._pollTimer) return;
        this._pollTimer = setInterval(() => this.load(), 1500);
    },

    _stopPolling() {
        if (this._pollTimer) {
            clearInterval(this._pollTimer);
            this._pollTimer = null;
        }
    },

    async load() {
        try {
            const resp = await apiFetch('/api/update/auto-config');
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            this._applyState(data);
        } catch (err) {
            const statusEl = document.getElementById('auto-update-status');
            if (statusEl) statusEl.textContent = '配置加载失败';
        }
    },

    async save() {
        const enEl = document.getElementById('auto-update-enabled');
        const skipEl = document.getElementById('auto-update-skip-empty');
        const modeEl = document.getElementById('auto-update-mode');
        const intEl = document.getElementById('auto-update-interval');
        const dayEl = document.getElementById('auto-update-daily');
        const statusEl = document.getElementById('auto-update-status');
        const steps = this.STEP_ORDER.filter(k => this._steps.has(k));
        if (enEl && enEl.checked && steps.length === 0) {
            if (statusEl) statusEl.textContent = '请至少勾选一个自动更新步骤';
            return;
        }
        try {
            const resp = await apiFetch('/api/update/auto-config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    enabled: !!(enEl && enEl.checked),
                    mode: (modeEl && modeEl.value) || 'interval',
                    interval_minutes: parseInt((intEl && intEl.value) || '60', 10) || 60,
                    daily_time: (dayEl && dayEl.value) || '03:00',
                    steps,
                    skip_if_no_changes: !!(skipEl && skipEl.checked),
                }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
            this._applyState(data);
            if (statusEl) {
                statusEl.textContent = `✓ 已保存 · ${statusEl.textContent}`;
            }
            if (typeof showToast === 'function') showToast('自动更新配置已保存', 'success');
        } catch (err) {
            if (statusEl) statusEl.textContent = `保存失败：${err && err.message ? err.message : err}`;
        }
    },

    async runNow() {
        const statusEl = document.getElementById('auto-update-status');
        try {
            const resp = await apiFetch('/api/update/auto-run-now', { method: 'POST' });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
            this._applyState(data);
            if (data.trigger === 'started') this._startPolling();
            if (typeof showToast === 'function') {
                showToast(data.trigger === 'started' ? '已启动一轮自动更新' : (data.message || data.trigger || '已触发'), 'info');
            }
        } catch (err) {
            if (statusEl) statusEl.textContent = `启动失败：${err && err.message ? err.message : err}`;
        }
    },
};

const UpdateManager = {
    _initialized: false,
    TASKS: {
        scan: { labelKey: 'update.task.scan', icon: '🔍', api: '/api/cli/tasks/scan/start', restoreApi: '/api/cli/tasks/scan/status', statusApi: '/api/cli/tasks/scan/status' },
        thumbnail: { labelKey: 'update.task.thumbnail', icon: '🖼️', api: '/api/cli/tasks/thumbnail/start', restoreApi: '/api/cli/tasks/thumbnail/status', statusApi: '/api/cli/tasks/thumbnail/status', scopeDimension: 'thumbnail' },
        description: { labelKey: 'update.task.description', icon: '📝', api: '/api/cli/tasks/description/start', restoreApi: '/api/cli/tasks/description/status', statusApi: '/api/cli/tasks/description/status' },
        tags: { labelKey: 'update.task.tags', icon: '🏷️', api: '/api/cli/tasks/tags/start', restoreApi: '/api/cli/tasks/tags/status', statusApi: '/api/cli/tasks/tags/status', showsCounts: true },
        colors: { labelKey: 'update.task.colors', icon: '🎨', api: '/api/cli/tasks/colors/start', restoreApi: '/api/cli/tasks/colors/status', statusApi: '/api/cli/tasks/colors/status', scopeDimension: 'color' },
        itoi: { labelKey: 'update.task.image_search', icon: '🔍', api: '/api/cli/tasks/itoi/start', restoreApi: '/api/cli/tasks/itoi/status', statusApi: '/api/cli/tasks/itoi/status', scopeDimension: 'search' },
        video_itoi: {
            labelKey: 'update.task.video_search',
            icon: '🎬',
            api: '/api/cli/tasks/video_itoi/start',
            restoreApi: '/api/cli/tasks/video_itoi/status',
            statusApi: '/api/cli/tasks/video_itoi/status',
            cancelApi: '/api/cli/tasks/video_itoi/cancel',
        },
        integrity: { labelKey: 'update.task.integrity', icon: '🛡️', api: '/api/cli/tasks/integrity/start', restoreApi: '/api/cli/tasks/integrity/status', statusApi: '/api/cli/tasks/integrity/status' },
        scene: {
            labelKey: 'update.task.scene',
            icon: '🏞️',
            api: '/api/cli/tasks/converge/start',
            restoreApi: '/api/cli/tasks/converge/status',
            statusApi: '/api/cli/tasks/converge/status',
            cancelApi: '/api/cli/tasks/converge/cancel',
            scopeDimension: 'scene',
            receiptKey: 'converge',
        },
        face: {
            labelKey: 'update.task.face',
            icon: '🙂',
            api: '/api/cli/tasks/face/start',
            restoreApi: '/api/cli/tasks/face/status',
            statusApi: '/api/cli/tasks/face/status',
            cancelApi: '/api/cli/tasks/face/cancel',
            scopeDimension: 'face',
        },
        caption: {
            labelKey: 'update.task.caption',
            icon: '🤖',
            api: '/api/cli/tasks/caption/start',
            restoreApi: '/api/cli/tasks/caption/status',
            statusApi: '/api/cli/tasks/caption/status',
            cancelApi: '/api/cli/tasks/caption/cancel',
            showsCounts: true,
        },
    },
    // 顺序即依赖顺序；「全部更新」只跑用户勾选的步骤，默认仍是原来的七步。
    SEQ: ['scan', 'thumbnail', 'tags', 'scene', 'description', 'colors', 'itoi', 'video_itoi', 'integrity', 'face', 'caption'],
    DEFAULT_SELECTION: ['scan', 'thumbnail', 'tags', 'colors', 'itoi', 'video_itoi', 'integrity'],
    SELECTION_KEY: 'aismart-update-steps',
    FORCE_TASKS: {
        all: 'update.force.all',
        thumbnail: 'update.force.thumbnail',
        colors: 'update.force.colors',
        itoi: 'update.force.image_search',
        video_itoi: 'update.force.video_search',
    },

    _state: {},       // { action: { status, result } }
    _lastStates: {},  // 面板隐藏后仍保留每个任务的最近显示状态
    _restoreSeq: 0,
    _running: false,
    _startTime: 0,
    _timer: null,
    _pendingAction: null,  // 待执行的动作: 'all' 或单个 action key
    _pollTimer: null,
    _activeAction: null,
    _restoredRunning: false,
    _taskReceipts: null,
    _submission: null,
    _cancelPromise: null,
    _stopRequested: false,

    init() {
        if (this._initialized) return;
        this._initialized = true;
        this._instances = new Map();
        this._ensureVideoItoiButton();
        document.querySelectorAll('.update-action-btn:not(.build-action-btn)').forEach(btn => {
            btn.addEventListener('click', () => this.forAction(btn.dataset.action).toggle());
        });
        AutoUpdatePanel.init();
    },

    forAction(action) {
        this.init();
        if (!this._instances.has(action)) {
            const instance = Object.assign(Object.create(UpdateManager), {
                _panel: TaskPanelFactory.create(action), _panelAction: action,
                _state: {}, _lastStates: {}, _restoreSeq: 0, _running: false,
                _convRunning: false, _restoredRunning: false, _startTime: 0,
                _timer: null, _pollTimer: null,
                _pendingAction: null, _activeAction: null,
                _taskReceipts: {}, _submission: null, _cancelPromise: null,
                _stopRequested: false,
            });
            this._instances.set(action, instance);
            instance._bindPanel();
        }
        return this._instances.get(action);
    },

    _el(id) {
        return this._panel.querySelector(`[data-panel-id="${id}"]`);
    },

    toggle() {
        if (this._panel.style.display !== 'none') {
            FloatingPanelStack.hide(this._panel);
        } else if (this._running) {
            this._showPanel();
            this._render();
            if (this._restoredRunning) {
                this._restoreSeq += 1;
                void this._restorePendingStatus(this._panelAction, this._restoreSeq);
            }
        } else {
            this._preparePending(this._panelAction);
        }
    },

    _busy(except) {
        if (!this._instances) return false;
        return Array.from(this._instances.values()).some(instance => instance !== except
            && (instance._running || instance._convRunning));
    },

    _syncTaskButtons() {
        if (!this._instances) return;
        for (const instance of this._instances.values()) {
            const busy = this._busy() || instance._convRunning;
            const starved = instance._panelAction === 'all' && !instance._selectedActions().length;
            if (instance._btnStart) instance._btnStart.disabled = busy || starved;
            if (instance._btnFullRebuild) instance._btnFullRebuild.disabled = busy || !(instance._panelAction in instance.FORCE_TASKS);
            const start = instance._el('converge-start-btn');
            const parallelBtn = instance._el('converge-parallel-btn');
            const impactTbody = instance._el('impact-tbody');
            const scopes = impactTbody?.querySelectorAll('select.converge-scope') || [];
            if (start) start.disabled = busy || !Array.from(scopes).some(select => select.value && select.value !== 'skip');
            if (parallelBtn) {
                const readyEmpty = impactTbody?.dataset?.state === 'ready'
                    && !Array.from(scopes).some(select => select.dataset?.dim !== 'llm' && !select.disabled);
                parallelBtn.disabled = busy || readyEmpty;
            }
        }
    },

    // 「全部更新」的步骤是用户可勾选的：勾选结果存在 localStorage，默认七步。
    _loadSelection() {
        try {
            const raw = localStorage.getItem(this.SELECTION_KEY);
            if (raw === null) return null;
            const parsed = JSON.parse(raw);
            if (!Array.isArray(parsed)) return null;
            return parsed.filter(action => typeof action === 'string' && this.TASKS[action]);
        } catch (_) {
            return null;
        }
    },

    _saveSelection(actions) {
        try {
            localStorage.setItem(this.SELECTION_KEY, JSON.stringify(actions));
        } catch (_) { /* 存不下也不影响本次执行 */ }
    },

    _selectedActions() {
        const saved = this._loadSelection();
        const wanted = saved === null ? this.DEFAULT_SELECTION : saved;
        return this.SEQ.filter(action => wanted.includes(action));
    },

    _toggleStep(action) {
        if (this._running || UpdateManager._busy(this) || !this.TASKS[action]) return;
        const selected = new Set(this._selectedActions());
        if (selected.has(action)) selected.delete(action); else selected.add(action);
        this._saveSelection(this.SEQ.filter(item => selected.has(item)));
        this._renderSelection();
        UpdateManager._syncTaskButtons();
    },

    _renderSelection() {
        const box = this._stepSelectEl || this._el('update-step-select');
        this._stepSelectEl = box;
        if (!box) return;
        const visible = this._panelAction === 'all';
        box.style.display = visible ? '' : 'none';
        if (!visible) return;
        const selected = new Set(this._selectedActions());
        const busy = this._running || UpdateManager._busy(this);
        const chips = this.SEQ.map(action => {
            const task = this.TASKS[action];
            const on = selected.has(action);
            const hint = action === 'caption'
                ? GalleryI18n.t('update.caption_cost_hint')
                : GalleryI18n.t(task.labelKey);
            return `<button type="button" class="update-step-chip${on ? ' selected' : ''}"`
                + ` data-step="${action}" aria-pressed="${on ? 'true' : 'false'}"`
                + `${busy ? ' disabled' : ''} title="${this._escapeResult(hint)}">`
                + `${task.icon} ${this._escapeResult(GalleryI18n.t(task.labelKey))}</button>`;
        }).join('');
        box.innerHTML = `<div class="update-step-hint">${this._escapeResult(GalleryI18n.t('update.select_hint'))}</div>`
            + `<div class="update-step-chips">${chips}</div>`;
    },

    _bindPanel() {
        this._taskListEl = this._el('update-task-list');
        this._progressFill = this._el('update-progress-fill');
        this._progressPct = this._el('update-progress-pct');
        this._elapsedEl = this._el('update-elapsed');
        this._pendingLabel = this._el('update-pending-label');
        this._btnStart = this._el('update-btn-start');
        this._btnCancel = this._el('update-btn-cancel');
        this._btnFullRebuild = this._el('update-btn-full-rebuild');
        window.addEventListener('gallery:locale-changed', () => {
            this._renderSelection();
            this._render();
            this._updateElapsed();
        });

        // 「全部更新」步骤勾选（默认七步；人脸/LLM 描述等按需勾选）。
        this._stepSelectEl = this._el('update-step-select');
        if (this._stepSelectEl) {
            this._stepSelectEl.addEventListener('click', event => {
                const target = event.target;
                const chip = target && typeof target.closest === 'function' ? target.closest('[data-step]') : null;
                if (chip && chip.dataset && chip.dataset.step) this._toggleStep(chip.dataset.step);
            });
        }

        // 面板「开始」按钮
        if (this._btnStart) {
            this._btnStart.addEventListener('click', () => {
                if (this._running || UpdateManager._busy(this) || !this._pendingAction) return;
                const action = this._pendingAction;
                this._pendingAction = null;
                if (action === 'all') {
                    this._runAll();
                } else {
                    this.runSingle(action);
                }
            });
        }

        // 面板「取消」按钮
        if (this._btnCancel) {
            this._btnCancel.addEventListener('click', () => {
                if (this._running) {
                    // 运行中 → 中止
                    void this._cancelRunning();
                } else {
                    // 未运行 → 关闭面板
                    FloatingPanelStack.hide(this._panel);
                }
            });
        }
        if (this._btnFullRebuild) {
            this._btnFullRebuild.addEventListener('click', () => {
                if (this._running || UpdateManager._busy(this) || !this._pendingAction) return;
                const action = this._pendingAction;
                if (!this.FORCE_TASKS[action] || !this._confirmFullTaskRebuild(action)) return;
                this._pendingAction = null;
                if (action === 'all') {
                    this._runAll({ forceFull: true });
                } else {
                    this.runSingle(action, { forceFull: true });
                }
            });
        }

        // 关闭按钮（×）：只隐藏面板，不能把正在执行的任务当成取消。
        const closeBtn = this._el('update-status-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', () => FloatingPanelStack.hide(this._panel));
        }

        // 查询冲突（1b，spec §3.2）：改设置(只保存,不执行) → 点「查询影响」→ 按维度报告
        const impactQuery = this._el('impact-query-btn');
        if (impactQuery) impactQuery.addEventListener('click', () => this.queryImpact());
        // 一键并行极速收敛：自动将所有非 LLM 待处理维度设为 stale_missing 并启动三路并行调度
        const convParallel = this._el('converge-parallel-btn');
        if (convParallel) convParallel.addEventListener('click', () => this.quickStartParallelConverge());
        // 收敛（1d，spec §3.2）：每维度选范围 → 开始 → 选择性重做 → 冲突清零
        const convStart = this._el('converge-start-btn');
        if (convStart) convStart.addEventListener('click', () => this.startConverge());
        const convCancel = this._el('converge-cancel-btn');
        if (convCancel) convCancel.addEventListener('click', () => this.cancelConverge());
        // §3.2「改设置(只保存)」：缩略图 最短边/质量 改完即保存(不执行),改完点查询即看到冲突
        ['update-thumb-short-edge', 'update-thumb-quality'].forEach(id => {
            const el = this._el(id);
            if (el) el.addEventListener('change', () => this._saveThumbSettings());
        });
        this._initialized = true;
    },

    async _saveThumbSettings() {
        const seEl = this._el('update-thumb-short-edge');
        const qEl = this._el('update-thumb-quality');
        if (!seEl || !qEl || !seEl.value || !qEl.value) return;
        try {
            const resp = await apiFetch('/api/settings/thumbnail', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ short_edge: parseInt(seEl.value, 10), quality: parseInt(qEl.value, 10) }),
            });
            if (!resp.ok) {
                const err = await resp.json().catch(() => ({}));
                throw new Error(err.detail || err.message || `HTTP ${resp.status}`);
            }
        } catch (e) {
            if (typeof App !== 'undefined' && App._showToast) {
                App._showToast(GalleryI18n.format('common.request_failed', { message: e.message }), 'error');
            }
        }
    },

    IMPACT_LABEL_KEYS: {
        thumbnail: 'impact.dimension.thumbnail',
        tags_wd: 'impact.dimension.tags_wd',
        tags_ram: 'impact.dimension.tags_ram',
        color: 'impact.dimension.color',
        scene: 'impact.dimension.scene',
        search: 'impact.dimension.search',
        face: 'impact.dimension.face',
        llm: 'impact.dimension.llm',
    },
    IMPACT_HINT_KEYS: {
        thumbnail: 'impact.hint.thumbnail',
        tags_wd: 'impact.hint.tags_wd',
        tags_ram: 'impact.hint.tags_ram',
        color: 'impact.hint.color',
        scene: 'impact.hint.scene',
        search: 'impact.hint.search',
        face: 'impact.hint.face',
        llm: 'impact.hint.llm',
    },
    SOURCE_LABEL_KEYS: {
        original: 'impact.source.original',
        thumbnail: 'impact.source.thumbnail',
    },

    _sourceSelect(dim, value) {
        if (dim === 'thumbnail') return '<span style="color:var(--text-muted);">-</span>';
        const current = value || 'original';
        const opt = (v) => `<option value="${v}"${current === v ? ' selected' : ''}>${GalleryI18n.t(this.SOURCE_LABEL_KEYS[v])}</option>`;
        return `<select class="dimension-input-source" data-dim="${dim}" title="${GalleryI18n.t('impact.source_hint')}" `
            + `style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border-color);border-radius:4px;padding:2px 4px;font-size:0.9em;">`
            + opt('original') + opt('thumbnail') + `</select>`;
    },

    _wireDimensionInputChange() {
        this._panel.querySelectorAll('[data-panel-id="impact-tbody"] select.dimension-input-source').forEach(sel => {
            sel.addEventListener('change', async () => {
                if (this._convRunning) return;
                try {
                    const resp = await apiFetch('/api/settings/dimension-input', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ dimension: sel.dataset.dim, source: sel.value }),
                    });
                    if (!resp.ok) {
                        const err = await resp.json().catch(() => ({}));
                        throw new Error(err.detail || err.message || `HTTP ${resp.status}`);
                    }
                } catch (e) {
                    const msg = GalleryI18n.format('impact.save_source_failed', {
                        message: e.message,
                    });
                    this._convProgress(msg);
                    if (typeof App !== 'undefined' && App._showToast) {
                        App._showToast(msg, 'error');
                    }
                }
            });
        });
    },

    async queryImpact() {
        const tbody = this._el('impact-tbody');
        if (tbody) {
            tbody.dataset.state = 'loading';
            tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted);">${GalleryI18n.t('common.querying')}</td></tr>`;
        }
        try {
            const [settingsResp, resp] = await Promise.all([
                apiFetch('/api/settings'),
                apiFetch('/api/impact'),
            ]);
            const settings = settingsResp.ok !== false ? (await settingsResp.json()) || {} : {};
            const dimensionInputs = settings.dimension_inputs || {};
            const data = (await resp.json()) || {};
            if (resp.ok === false || data.status !== 'ok') {
                throw new Error(data.message || data.detail || GalleryI18n.t('common.query_failed'));
            }
            let html = '';
            let anyActionable = false;
            const scopeOpt = (val, txt, sel) =>
                `<option value="${val}"${sel ? ' selected' : ''}>${txt}</option>`;
            for (const [dim, v] of Object.entries(data.dimensions || {})) {
                const label = this.IMPACT_LABEL_KEYS[dim]
                    ? GalleryI18n.t(this.IMPACT_LABEL_KEYS[dim])
                    : dim;
                const staleCount = Number(v.stale) || 0;
                const missingCount = Number(v.missing) || 0;
                const actionable = (staleCount + missingCount) > 0;
                anyActionable = anyActionable || actionable;
                const def = 'skip';
                const sel = `<select class="converge-scope" data-dim="${dim}" data-stale="${staleCount}" data-missing="${missingCount}"${actionable ? '' : ' disabled'} title="${GalleryI18n.t('impact.scope_hint')}" `
                    + `style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border-color);border-radius:4px;padding:2px 4px;font-size:0.9em;">`
                    + scopeOpt('skip', GalleryI18n.t('impact.scope.skip'), def === 'skip')
                    + scopeOpt('stale', GalleryI18n.t('impact.scope.stale'), false)
                    + scopeOpt('stale_missing', GalleryI18n.t('impact.scope.stale_missing'), def === 'stale_missing')
                    + scopeOpt('all', GalleryI18n.t('impact.scope.all'), false)
                    + `</select>`;
                html += `<tr data-dim="${dim}" data-stale="${staleCount}" data-missing="${missingCount}" style="text-align:right;">`
                    + `<td style="text-align:left;cursor:help;" title="${this.IMPACT_HINT_KEYS[dim] ? GalleryI18n.t(this.IMPACT_HINT_KEYS[dim]) : ''}">${label}</td>`
                    + `<td>${this._sourceSelect(dim, dimensionInputs[dim])}</td>`
                    + `<td style="color:var(--success);font-weight:bold;">${v.current}</td>`
                    + `<td style="color:${staleCount ? 'var(--warning)' : 'var(--text-muted)'};font-weight:${staleCount ? 'bold' : 'normal'};">${staleCount}</td>`
                    + `<td style="color:${missingCount ? 'var(--danger)' : 'var(--text-muted)'};font-weight:${missingCount ? 'bold' : 'normal'};">${missingCount}</td>`
                    + `<td>${sel}</td>`
                    + `</tr>`;
            }
            if (tbody) {
                tbody.innerHTML = html || `<tr><td colspan="6" style="color:var(--text-muted);">${GalleryI18n.t('common.no_data')}</td></tr>`;
                tbody.dataset.state = 'ready';
            }
            this._wireDimensionInputChange();
            this._wireConvergeScopeChange();
            UpdateManager._syncTaskButtons();
            void anyActionable;
        } catch (e) {
            console.error('impact query failed', e);
            if (tbody) {
                tbody.dataset.state = 'error';
                tbody.innerHTML = `<tr><td colspan="6" style="color:var(--danger);">${this._escapeResult(GalleryI18n.format('common.query_failed_message', {
                    message: e.message,
                }))}</td></tr>`;
            }
            UpdateManager._syncTaskButtons();
        }
    },

    _convProgress(text) {
        const el = this._el('converge-progress');
        if (el) el.textContent = text || '';
    },

    _impactScopeSelects() {
        const tbody = this._el('impact-tbody');
        const fromTbody = tbody?.querySelectorAll('select.converge-scope');
        if (fromTbody && fromTbody.length) return fromTbody;
        return this._panel.querySelectorAll('[data-panel-id="impact-tbody"] select.converge-scope');
    },

    // 「开始收敛」按钮：仅当用户实际挑了至少一个非「跳过」维度才可点（默认全跳过=禁用）
    _wireConvergeScopeChange() {
        const startBtn = this._el('converge-start-btn');
        const selects = this._impactScopeSelects();
        const refresh = () => {
            const anyPicked = Array.from(selects).some(s => s.value && s.value !== 'skip');
            if (startBtn) startBtn.disabled = !anyPicked || this._convRunning || UpdateManager._busy();
        };
        selects.forEach(s => s.addEventListener('change', refresh));
        refresh();
    },

    // 一键将所有非 LLM 且 (stale + missing) > 0 的维度设为 stale_missing 并启动三路并行收敛
    async quickStartParallelConverge() {
        if (this._running || this._convRunning || UpdateManager._busy(this)) return;
        let tbody = this._el('impact-tbody');
        if (!tbody || tbody.dataset.state !== 'ready') {
            await this.queryImpact();
            tbody = this._el('impact-tbody');
            if (!tbody || tbody.dataset.state !== 'ready') return;
        }
        const selects = this._impactScopeSelects();
        let picked = 0;
        selects.forEach(s => {
            const dim = s.dataset?.dim;
            if (!dim || dim === 'llm' || s.disabled) {
                s.value = 'skip';
                return;
            }
            const hasCounts = s.dataset?.stale !== undefined || s.dataset?.missing !== undefined;
            const pending = hasCounts
                ? (Number(s.dataset.stale || 0) + Number(s.dataset.missing || 0))
                : 1;
            if (pending > 0) {
                s.value = 'stale_missing';
                picked += 1;
            } else {
                s.value = 'skip';
            }
        });
        UpdateManager._syncTaskButtons();
        if (picked === 0) {
            this._convProgress(GalleryI18n.t('common.up_to_date'));
            return;
        }
        await this.startConverge();
    },

    // 收集每维度选的范围 → 启动选择性收敛 → 轮询 → 完成后自动刷新影响表（冲突应清零）
    async startConverge() {
        if (this._running || this._convRunning || UpdateManager._busy(this)) return;
        const scopes = {};
        this._impactScopeSelects().forEach(s => {
            if (s.value && s.value !== 'skip') scopes[s.dataset.dim] = s.value;
        });
        if (Object.keys(scopes).length === 0) {
            this._convProgress(GalleryI18n.t('impact.select_scope_first'));
            return;
        }
        const startBtn = this._el('converge-start-btn');
        const cancelBtn = this._el('converge-cancel-btn');
        try {
            const resp = await apiFetch('/api/cli/tasks/converge/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ scopes }),
            });
            const data = await resp.json();
            if (data.status === 'already_running') {
                this._convProgress(GalleryI18n.t('converge.already_running'));
                return;
            }
            if (data.status !== 'started') {
                this._convProgress(GalleryI18n.format('common.start_failed', {
                    message: data.message || '',
                }));
                return;
            }
            this._convReceipt = CliTaskReceipt.read('converge', data);
            if (!this._convReceipt) throw new Error('Convergence returned no matching task identity');
            this._convRunning = true;
            UpdateManager._syncTaskButtons();
            if (startBtn) startBtn.disabled = true;
            if (cancelBtn) cancelBtn.style.display = '';
            // 运行期间锁定 最短边/质量/范围/查询/开始：防止设置在跑的 3 分钟里被改，
            // 否则收敛记的是旧质量、之后查询比的是新质量 → "跑完还是全冲突"（用户实机踩到的坑）
            ['update-thumb-short-edge', 'update-thumb-quality', 'impact-query-btn', 'converge-parallel-btn', 'update-btn-start']
                .forEach(id => { const el = this._el(id); if (el) el.disabled = true; });
            this._impactScopeSelects().forEach(s => { s.disabled = true; });
            this._panel.querySelectorAll('[data-panel-id="impact-tbody"] select.dimension-input-source').forEach(s => { s.disabled = true; });
            // 收敛也驱动上方的大进度条（与其它更新任务一致）
            if (this._progressFill) this._progressFill.style.width = '0%';
            if (this._progressPct) this._progressPct.textContent = '0%';
            this._convProgress(GalleryI18n.t('common.starting'));
            await this._pollConverge();
        } catch (e) {
            this._convRunning = false;
            UpdateManager._syncTaskButtons();
            this._convProgress(GalleryI18n.format('common.start_failed', {
                message: e.message,
            }));
        }
    },

    async _pollConverge() {
        const cancelBtn = this._el('converge-cancel-btn');
        while (this._convRunning) {
            let data;
            try {
                const res = await apiFetch(`/api/cli/tasks/converge/status?${CliTaskReceipt.query(this._convReceipt)}`);
                const raw = await res.json();
                if (!res.ok || !CliTaskReceipt.matches(this._convReceipt, raw)) {
                    throw new Error(GalleryI18n.t('update.task_identity_lost'));
                }
                data = this._normalizePolledStatus(raw);
            } catch (e) {
                this._convProgress(GalleryI18n.format('common.status_failed', {
                    message: e.message,
                }));
                break;
            }
            const pd = data.dimension_progress || data.per_dimension || {};
            const plan = Object.entries(pd).filter(([, v]) => {
                if (typeof v === 'number') return v > 0;
                return v && typeof v === 'object' && (v.total > 0 || v.done > 0);
            }).map(([k, v]) => {
                const labelKey = this.IMPACT_LABEL_KEYS[k];
                const label = labelKey ? GalleryI18n.t(labelKey) : k;
                const valText = typeof v === 'number' ? String(v) : `${v.done || 0}/${v.total || 0}`;
                return `${label}:${valText}`;
            }).join(' / ');
            const telemetrySuffix = data.running ? this._formatLiveTelemetrySuffix(data) : '';
            const prog = data.total
                ? `${data.done || 0}/${data.total}${telemetrySuffix}`
                : (telemetrySuffix ? telemetrySuffix.slice(3) : '');
            // 驱动上方大进度条 + 顶部状态文字（让收敛和其它任务表现一致）
            const pct = data.total ? Math.max(0, Math.min(100, Math.round(data.done / data.total * 100))) : 0;
            if (this._progressFill) this._progressFill.style.width = pct + '%';
            if (this._progressPct) this._progressPct.textContent = pct + '%';
            const elapsedEl = this._el('update-elapsed');
            if (elapsedEl) {
                const baseState = GalleryI18n.t(
                    data.cancel_confirmed ? 'common.cancelled' : data.cancel_requested && data.running
                        ? 'common.cancelling' : data.running ? 'converge.running'
                            : data.status === 'error' ? 'common.failed' : 'converge.completed',
                );
                elapsedEl.textContent = data.running && !data.cancel_requested && !data.cancel_confirmed
                    ? `${baseState}${telemetrySuffix}`
                    : baseState;
            }
            this._convProgress(GalleryI18n.format('converge.progress', {
                progress: prog,
                plan: plan ? GalleryI18n.format('converge.plan', { plan }) : '',
            }));
            if (!data.running) {
                if (data.cancel_confirmed) this._convProgress(GalleryI18n.t('common.cancelled'));
                else if (data.status === 'error') this._convProgress(data.message || GalleryI18n.t('common.failed'));
                break;
            }
            if (data.cancel_requested) this._convProgress(GalleryI18n.t(data.cancel_receipt?.timed_out
                ? 'update.cancel_wait_timeout' : 'common.cancelling'));
            await new Promise(r => setTimeout(r, 1000));
        }
        this._convRunning = false;
        if (cancelBtn) cancelBtn.style.display = 'none';
        // 解锁 最短边/质量/查询/开始（范围下拉会被下面的 queryImpact 重建）
        ['update-thumb-short-edge', 'update-thumb-quality', 'impact-query-btn', 'converge-parallel-btn', 'update-btn-start']
            .forEach(id => { const el = this._el(id); if (el) el.disabled = false; });
        UpdateManager._syncTaskButtons();
        // 关键：完成后重新查询影响 → 冲突/未生成应已清零（闭环验证）
        await this.queryImpact();
        if (typeof App !== 'undefined' && App._reloadCurrentView) {
            try { App._reloadCurrentView(); } catch (e) { /* 刷新画廊失败不阻塞 */ }
        }
    },

    async cancelConverge() {
        try {
            const data = await CliTaskReceipt.cancel('/api/cli/tasks/converge/cancel', this._convReceipt);
            if (data.running && data.cancel_requested) this._convProgress(GalleryI18n.t('common.cancelling'));
        } catch (e) {
            this._convProgress(GalleryI18n.format('common.request_failed', {message: e.message}));
        }
    },

    _ensureVideoItoiButton() {
        const existing = document.querySelector('.update-action-btn[data-action="video_itoi"]');
        if (existing) {
            existing.title = GalleryI18n.t('update.video_search_title');
            existing.innerHTML = GalleryI18n.t('update.video_search_button');
            return;
        }
        const group = document.querySelector('.update-btn-group');
        const anchor = document.querySelector('.update-action-btn[data-action="itoi"]');
        if (!group || !anchor) return;
        const btn = document.createElement('button');
        btn.className = 'update-action-btn';
        btn.dataset.action = 'video_itoi';
        btn.title = GalleryI18n.t('update.video_search_title');
        btn.innerHTML = GalleryI18n.t('update.video_search_button');
        anchor.insertAdjacentElement('afterend', btn);
    },

    /**
     * 准备待执行任务：打开面板，显示将要执行的内容，等待用户点击「开始」
     */
    _preparePending(action) {
        this._pendingAction = action;
        this._restoreSeq += 1;
        FloatingPanelStack.setPanelAction(this._panel, action);

        // 打开面板只是查看/选择任务，不能清空上一次的进度。
        // 真正点击“断点续传”时，runSingle/_runAll 才会创建新的运行状态。
        this._state = {};
        const actions = action === 'all' ? this._selectedActions() : [action];
        for (const item of actions) {
            this._state[item] = this._cloneTaskState(
                this._lastStates[item] || { status: 'pending' },
            );
        }
        this._renderSelection();

        // 显示任务描述
        if (action === 'all') {
            if (this._pendingLabel) {
                this._pendingLabel.textContent = GalleryI18n.format('update.all_selected', {
                    count: actions.length,
                    total: this.SEQ.length,
                });
            }
        } else {
            const task = this.TASKS[action];
            if (this._pendingLabel) {
                this._pendingLabel.textContent = `${task.icon} ${GalleryI18n.t(task.labelKey)}`;
            }
        }

        if (this._btnFullRebuild) {
            const canForce = action in this.FORCE_TASKS;
            this._btnFullRebuild.style.display = canForce ? '' : 'none';
            this._btnFullRebuild.disabled = !canForce;
            this._btnFullRebuild.title = canForce
                ? GalleryI18n.format('update.force_warning', {
                    detail: GalleryI18n.t(this.FORCE_TASKS[action]),
                })
                : GalleryI18n.t('update.force_unsupported');
        }

        // 缩略图任务：显示并加载 最短边/质量（其它任务隐藏）
        const thumbParams = this._el('update-thumb-params');
        if (thumbParams) {
            if (action === 'thumbnail') {
                thumbParams.style.display = '';
                apiFetch('/api/settings').then(r => r.json()).then(s => {
                    const se = this._el('update-thumb-short-edge');
                    const q = this._el('update-thumb-quality');
                    if (se) se.value = s.thumbnail_short_edge;
                    if (q) q.value = s.thumbnail_quality;
                }).catch(() => {});
            } else {
                thumbParams.style.display = 'none';
            }
        }
        const buildControls = this._el('build-controls');
        if (buildControls) buildControls.style.display = 'none';
        const impact = this._el('update-impact');
        if (impact) impact.style.display = '';

        this._render();
        if (this._elapsedEl) {
            this._elapsedEl.textContent = GalleryI18n.t('update.resume_hint');
        }

        // 按钮状态
        if (this._btnStart) {
            this._btnStart.disabled = false;
            this._btnStart.textContent = GalleryI18n.t('common.resume');
        }
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.close');
        }

        this._showPanel();
        void this._restorePendingStatus(action, this._restoreSeq);
    },

    /**
     * 中止正在运行的任务
     */
    _receiptKey(action) {
        return this.TASKS[action]?.receiptKey || action;
    },

    _rememberTaskReceipt(action, data) {
        const expectedKey = this._receiptKey(action);
        const receipt = CliTaskReceipt.read(expectedKey, data)
            || (expectedKey !== action ? CliTaskReceipt.read(action, data) : null);
        if (!receipt) return null;
        this._taskReceipts ||= {};
        const previous = this._taskReceipts[action];
        if (previous && !CliTaskReceipt.matches(previous, data)) return null;
        this._taskReceipts[action] = receipt;
        return receipt;
    },

    async _submitTask(action, payload) {
        if (this._stopRequested) return null;
        this._launchPhase = 'submitting';
        // Do not abort a start POST: the server may already have registered work.
        // A cancellation during submission waits for this exact receipt instead.
        const submission = (async () => {
            const response = await apiFetch(this.TASKS[action].api, {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.message || data.detail || `HTTP ${response.status}`);
            this._launchPhase = 'submitted';
            if (data.status !== 'error' && !this._rememberTaskReceipt(action, data)) {
                throw new Error('Task submission returned no matching identity; its status is unknown');
            }
            return data;
        })();
        this._submission = submission;
        try { return await submission; }
        finally { if (this._submission === submission) this._submission = null; }
    },

    async _cancelRunning() {
        if (!this._running) return false;
        if (this._cancelPromise) return this._cancelPromise;
        this._stopRequested = true; // also prevents all-update from submitting its next step
        if (this._btnCancel) {
            this._btnCancel.disabled = true;
            this._btnCancel.textContent = GalleryI18n.t('common.cancelling');
        }
        const operation = this._requestTaskCancellation();
        this._cancelPromise = operation;
        try { return await operation; }
        finally { if (this._cancelPromise === operation) this._cancelPromise = null; }
    },

    async _requestTaskCancellation() {
        try {
            if (this._submission) await this._submission;
            const actions = Object.keys(this._state).filter(action => this._state[action].status === 'running');
            if (this._launchPhase === 'preparing' || (!actions.length && !this._restoredRunning)) {
                // No outstanding executor; only prevent the unsubmitted steps.
                return true;
            }
            const targets = actions.map(action => {
                const receipt = this._taskReceipts?.[action];
                if (!receipt) throw new Error('Missing task identity; no cancellation was sent');
                return {action, receipt};
            });
            const outcomes = await Promise.allSettled(targets.map(async ({action, receipt}) => {
                const data = await CliTaskReceipt.cancel(this.TASKS[action].cancelApi ||
                    `/api/cli/tasks/${action}/cancel`, receipt);
                return {action, data};
            }));
            for (const outcome of outcomes) {
                if (outcome.status !== 'fulfilled') continue;
                const {action, data} = outcome.value;
                // A late acknowledgement cannot rewind a terminal poll.
                if (this._state[action].status === 'running' && data.running && data.cancel_requested) {
                    this._state[action].result = this._normalizePolledStatus(data);
                }
            }
            const failure = outcomes.find(x => x.status === 'rejected');
            if (failure) throw failure.reason;
            const accepted = outcomes.some(x => x.value?.data?.cancel_requested === true);
            if (!accepted && this._activeAction !== 'all' && this._panelAction !== 'all') {
                this._stopRequested = false; // executor already finished; show its real result
            }
            this._render();
            return accepted;
        } catch (error) {
            // A failed/missing ACK is not a stop. For a sequence still prevent
            // launching more work; keep tracking the already submitted action.
            if (this._panelAction !== 'all') this._stopRequested = false;
            const message = GalleryI18n.format('common.request_failed', {message: error.message});
            if (this._elapsedEl) this._elapsedEl.textContent = message;
            App._showToast(message, 'error');
            return false;
        } finally {
            if (this._btnCancel && this._running) {
                this._btnCancel.disabled = false;
                this._btnCancel.textContent = GalleryI18n.t('common.cancel');
            }
        }
    },

    async _finishCancelledRun({confirmed = false} = {}) {
        this._stopPolling();
        this._stopTimer();
        this._running = false;
        this._restoredRunning = false;
        this._pendingAction = this._panelAction;
        this._activeAction = null;
        this._launchPhase = null;
        for (const action of Object.keys(this._state)) {
            if (this._state[action].status === 'pending'
                || (this._state[action].status === 'running' && !this._taskReceipts?.[action])) {
                this._state[action] = {status: 'error', result: {messageKey: 'update.not_started'}};
                this._setBtnState(action, 'error');
            }
        }
        this._render();
        if (this._btnStart) this._btnStart.textContent = GalleryI18n.t('common.resume');
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.close');
        }
        if (this._btnFullRebuild) this._btnFullRebuild.disabled = true;
        if (this._panelAction === 'all') this._setBtnState('all', 'error');
        this._renderSelection();
        UpdateManager._syncTaskButtons();
        const message = GalleryI18n.t(confirmed ? 'common.cancelled' : 'update.sequence_stopped');
        if (this._elapsedEl) this._elapsedEl.textContent = message;
        App._showToast(message, 'warning');
    },

    _confirmFullTaskRebuild(action) {
        const detailKey = this.FORCE_TASKS[action] || 'update.force.current';
        const msg = GalleryI18n.format('update.force_confirm', {
            detail: GalleryI18n.t(detailKey),
        });
        return prompt(msg) === 'yes' && prompt(msg) === 'yes' && prompt(msg) === 'yes';
    },

    _taskPayload(action, options = {}) {
        if (options.forceFull && action in this.FORCE_TASKS) return { force: true };
        const dimension = this.TASKS[action]?.scopeDimension;
        // Task aliases (colors/itoi) are not convergence dimension names.
        // Video indexing uses its own resumable pipeline, not --scope-dim.
        return dimension ? { scopes: { [dimension]: 'stale_missing' } } : {};
    },

    /** 运行单个任务 */
    async runSingle(action, options = {}) {
        if (!this._panelAction) return this.forAction(action).runSingle(action, options);
        if (this._running || UpdateManager._busy(this)) return;
        this._restoreSeq += 1;
        this._restoredRunning = false;
        this._running = true;
        this._activeAction = action;
        this._taskReceipts = {};
        this._stopRequested = false;
        this._launchPhase = 'preparing';
        this._state = { [action]: { status: 'running' } };
        this._startTimer();
        this._showPanel();
        this._render();
        this._setBtnState(action, 'running');

        // 按钮状态
        if (this._btnStart) {
            this._btnStart.disabled = true;
            this._btnStart.textContent = GalleryI18n.t('common.executing');
        }
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.cancel');
        }
        if (this._btnFullRebuild) this._btnFullRebuild.disabled = true;

        try {
            // 缩略图任务：开始前先保存 最短边/质量，使本次重生成即按新值
            if (action === 'thumbnail') {
                const seEl = this._el('update-thumb-short-edge');
                const qEl = this._el('update-thumb-quality');
                if (seEl && qEl && seEl.value && qEl.value) {
                    await apiFetch('/api/settings/thumbnail', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ short_edge: parseInt(seEl.value, 10), quality: parseInt(qEl.value, 10) }),
                    });
                }
            }
            const payload = this._taskPayload(action, options);
            const data = await this._submitTask(action, payload);
            if (this._cancelPromise) await this._cancelPromise;
            if (!data) return this._finishCancelledRun();
            if (this.TASKS[action].statusApi && data.status !== 'error') {
                const finalData = await this._runWithStatusPolling(data, action);
                this._state[action] = {
                    status: finalData.status === 'error' ? 'error' : 'done',
                    result: finalData,
                };
            } else {
                this._state[action] = { status: data.status === 'error' ? 'error' : 'done', result: data };
            }
        } catch (e) {
            this._state[action] = { status: 'error', result: { message: e.message } };
        }

        if (this._cancelPromise) await this._cancelPromise;
        if (this._state[action].result?.cancel_confirmed) return this._finishCancelledRun({confirmed: true});
        this._setBtnState(action, this._state[action].status);
        this._render();
        this._stopTimer();
        this._running = false;
        this._activeAction = null;
        this._pendingAction = this._panelAction;

        const ok = this._state[action].status === 'done';
        App._showToast(
            GalleryI18n.format(ok ? 'update.task_success' : 'update.task_failed', {
                task: GalleryI18n.t(this.TASKS[action].labelKey),
            }),
            ok ? 'success' : 'error'
        );

        if (this._btnStart) {
            this._btnStart.disabled = false;
            this._btnStart.textContent = GalleryI18n.t('common.resume');
        }
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.close');
        }
        if (this._btnFullRebuild) {
            this._btnFullRebuild.disabled = !(this._pendingAction in this.FORCE_TASKS);
        }

        this._renderSelection();
        UpdateManager._syncTaskButtons();
        App._reloadCurrentView();
        this.queryImpact();  // 任务完成后自动刷新影响表（避免停留在重做前的旧数字）
        setTimeout(() => this._setBtnState(action, ''), 3000);
    },

    /** 全部更新：前端依次调用每个子接口，面板实时显示每步进度 */
    async _runAll(options = {}) {
        if (this._running || UpdateManager._busy(this)) return;
        const actions = this._selectedActions();
        if (!actions.length) {
            App._showToast(GalleryI18n.t('update.select_none'), 'warning');
            this._renderSelection();
            UpdateManager._syncTaskButtons();
            return;
        }
        this._restoreSeq += 1;
        this._restoredRunning = false;
        this._running = true;
        this._activeAction = 'all';
        this._taskReceipts = {};
        this._stopRequested = false;
        this._launchPhase = 'preparing';
        this._state = {};
        for (const a of actions) this._state[a] = { status: 'pending' };
        this._startTimer();
        this._showPanel();
        this._renderSelection();
        this._render();
        this._setBtnState('all', 'running');

        if (this._btnStart) {
            this._btnStart.disabled = true;
            this._btnStart.textContent = GalleryI18n.t('common.executing');
        }
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.cancel');
        }
        if (this._btnFullRebuild) this._btnFullRebuild.disabled = true;

        let errors = 0;
        for (const action of actions) {
            // 检查是否已被取消
            if (this._cancelPromise) await this._cancelPromise;
            if (!this._running || this._stopRequested) break;

            this._activeAction = action;
            this._launchPhase = 'preparing';
            this._state[action].status = 'running';
            this._setBtnState(action, 'running');
            this._render();

            try {
                if (action === 'thumbnail') await this._saveThumbSettings();  // 与 runSingle 一致：先保存设置再生成
                const payload = this._taskPayload(action, options);
                let data = await this._submitTask(action, payload);
                if (this._cancelPromise) await this._cancelPromise;
                if (!data) return this._finishCancelledRun();
                if (this.TASKS[action].statusApi && data.status !== 'error') {
                    data = await this._runWithStatusPolling(data, action);
                }
                const ok = data.status !== 'error';
                this._state[action] = { status: ok ? 'done' : 'error', result: data };
                if (!ok) errors++;
            } catch (e) {
                this._state[action] = { status: 'error', result: { message: e.message } };
                errors++;
            }

            this._setBtnState(action, this._state[action].status);
            this._render();
            // An exact backend cancellation (including one sent by another tab)
            // stops the sequence before it may dispatch the next step.
            if (this._state[action].result?.cancel_confirmed) break;
            // Do not build derived artifacts against a source snapshot that failed.
            if (action === 'scan' && this._state[action].status === 'error') break;
        }

        if (this._cancelPromise) await this._cancelPromise;
        if (Object.values(this._state).some(state => state.result?.cancel_confirmed)) {
            return this._finishCancelledRun({confirmed: true});
        }
        if (this._stopRequested && Object.values(this._state).some(state => state.status === 'pending')) {
            return this._finishCancelledRun();
        }
        this._stopTimer();
        this._setBtnState('all', errors > 0 ? 'error' : 'done');
        this._running = false;
        this._activeAction = null;
        this._pendingAction = this._panelAction;

        App._showToast(
            errors === 0
                ? GalleryI18n.t('update.all_success')
                : GalleryI18n.format('update.all_with_errors', { errors }),
            errors === 0 ? 'success' : 'warning'
        );

        if (this._btnStart) {
            this._btnStart.disabled = false;
            this._btnStart.textContent = GalleryI18n.t('common.resume');
        }
        if (this._btnCancel) {
            this._btnCancel.disabled = false;
            this._btnCancel.textContent = GalleryI18n.t('common.close');
        }
        if (this._btnFullRebuild) {
            this._btnFullRebuild.disabled = !(this._pendingAction in this.FORCE_TASKS);
        }

        this._renderSelection();
        UpdateManager._syncTaskButtons();
        App._reloadCurrentView();
        this.queryImpact();  // 任务完成后自动刷新影响表（避免停留在重做前的旧数字）
        setTimeout(() => {
            this.SEQ.forEach(a => this._setBtnState(a, ''));
            this._setBtnState('all', '');
        }, 3000);
    },

    // ── 内部工具 ──

    _setBtnState(action, state) {
        const btn = document.querySelector(`.update-action-btn[data-action="${action}"]`);
        if (!btn) return;
        btn.classList.remove('running', 'done', 'error');
        if (state) btn.classList.add(state);
    },

    _cloneTaskState(state) {
        if (!state) return { status: 'pending' };
        try {
            return JSON.parse(JSON.stringify(state));
        } catch (_) {
            return { status: state.status || 'pending' };
        }
    },

    _rememberTaskStates() {
        for (const [action, state] of Object.entries(this._state || {})) {
            this._lastStates[action] = this._cloneTaskState(state);
        }
    },

    _restoreStatusUrl(action) {
        const task = this.TASKS[action];
        return task && (task.restoreApi || task.statusApi);
    },

    async _fetchRestoreStatus(action, pinned = false) {
        const url = this._restoreStatusUrl(action);
        if (!url) return null;
        try {
            const receipt = pinned ? this._taskReceipts?.[action] : null;
            const response = await apiFetch(receipt ? `${url}?${CliTaskReceipt.query(receipt)}` : url);
            if (!response.ok) return null;
            return await response.json();
        } catch (_) {
            // 面板恢复失败时保留内存中的最近状态，不把它误清成 0%。
            return null;
        }
    },

    _stateFromBackend(action, data) {
        if (!data) return null; // transient network/HTTP problem: do not assert a stop
        const receipt = this._taskReceipts?.[action];
        if (receipt && !CliTaskReceipt.matches(receipt, data)) {
            return {status: 'error', result: {messageKey: 'update.task_identity_lost'}};
        }
        if (data.status === 'not_found' || !this._rememberTaskReceipt(action, data)) return null;
        const result = this._normalizePolledStatus(data);
        if (result.status === 'error') return {status: 'error', result};
        return {status: result.running ? 'running' : 'done', result};
    },

    async _restorePendingStatus(action, restoreSeq) {
        const actions = action === 'all' ? this._selectedActions() : [action];
        const snapshots = await Promise.all(actions.map(async item => ({
            action: item,
            data: await this._fetchRestoreStatus(item, this._restoredRunning),
        })));
        if (restoreSeq !== this._restoreSeq || (this._running && !this._restoredRunning)) return;

        let restoredRunning = false;
        for (const { action: item, data } of snapshots) {
            if (data && this._taskReceipts?.[item] && !this._restoredRunning) delete this._taskReceipts[item];
            const state = this._stateFromBackend(item, data);
            // 任务记录可能因服务重启而不存在；这时保留同一页面中的最近状态。
            if (state) this._state[item] = state;
            restoredRunning ||= this._restoredRunning && !data && this._state[item]?.status === 'running'
                || state?.status === 'running';
        }
        this._rememberTaskStates();
        this._render();

        // 页面重载后若后台仍在跑，重新打开面板时继续刷新显示。
        if (restoredRunning) {
            this._running = true;
            this._activeAction = action;
            this._restoredRunning = true;
            this._launchPhase = 'restored';
            this._pollRestoredStatuses(action, restoreSeq);
            if (this._btnStart) this._btnStart.disabled = true;
            if (this._btnCancel) {
                this._btnCancel.disabled = false;
                this._btnCancel.textContent = GalleryI18n.t('common.cancel');
            }
        } else if (this._restoredRunning) {
            this._running = false;
            this._activeAction = null;
            this._restoredRunning = false;
            if (this._btnStart) this._btnStart.textContent = GalleryI18n.t('common.resume');
            if (this._btnCancel) this._btnCancel.textContent = GalleryI18n.t('common.close');
        }
        // An adopted running task locks the step chips; release them when it ends.
        this._renderSelection();
        UpdateManager._syncTaskButtons();
    },

    async _pollRestoredStatuses(action, restoreSeq) {
        const actions = (action === 'all' ? this.SEQ : [action])
            .filter(item => this._state[item]?.status === 'running' && this._taskReceipts?.[item]);
        while (
            restoreSeq === this._restoreSeq
            && this._running
            && this._panel
        ) {
            await new Promise(resolve => setTimeout(resolve, 1000));
            if (restoreSeq !== this._restoreSeq || !this._running) return;
            const snapshots = await Promise.all(actions.map(async item => ({
                action: item,
                data: await this._fetchRestoreStatus(item, true),
            })));
            if (restoreSeq !== this._restoreSeq) return;
            let anyRunning = false;
            for (const { action: item, data } of snapshots) {
                const state = this._stateFromBackend(item, data);
                if (state) this._state[item] = state;
                anyRunning ||= this._state[item]?.status === 'running';
            }
            this._rememberTaskStates();
            this._render();
            if (!anyRunning) {
                if (Object.values(this._state).some(state => state.result?.cancel_confirmed)) {
                    return this._finishCancelledRun({confirmed: true});
                }
                this._running = false;
                this._activeAction = null;
                this._restoredRunning = false;
                this._renderSelection();
                UpdateManager._syncTaskButtons();
                if (this._btnStart) {
                    this._btnStart.disabled = false;
                    this._btnStart.textContent = GalleryI18n.t('common.resume');
                }
                if (this._btnCancel) {
                    this._btnCancel.disabled = false;
                    this._btnCancel.textContent = GalleryI18n.t('common.close');
                }
                return;
            }
        }
    },

    _showPanel() {
        const action = this._activeAction || this._pendingAction;
        if (action) FloatingPanelStack.setPanelAction(this._panel, action);
        if (!FloatingPanelStack.show(this._panel)) return false;
        UpdateManager._syncTaskButtons();
        return true;
    },

    _startTimer() {
        this._startTime = Date.now();
        if (this._timer) clearInterval(this._timer);
        this._timer = setInterval(() => this._updateElapsed(), 1000);
        this._updateElapsed();
    },

    _stopTimer() {
        if (this._timer) { clearInterval(this._timer); this._timer = null; }
        this._updateElapsed();
    },

    _stopPolling() {
        if (this._pollTimer) {
            clearTimeout(this._pollTimer);
            this._pollTimer = null;
        }
    },

    async _runWithStatusPolling(initialData, action) {
        const receipt = this._taskReceipts?.[action];
        if (!CliTaskReceipt.matches(receipt, initialData)) {
            throw new Error('Task submission returned no matching identity');
        }
        this._setBtnState(action, 'running');
        return this._pollTaskStatus(action, receipt);
    },

    _pollStatusUrl(action, receipt) {
        if (!receipt) throw new Error('Missing task identity; status is unknown');
        return `${this.TASKS[action].statusApi}?${CliTaskReceipt.query(receipt)}`;
    },

    _normalizePolledStatus(data) {
        if (!data || typeof data !== 'object') return data || {};
        const progress = data.progress && typeof data.progress === 'object' ? data.progress : {};
        const status = String(data.status || '').toLowerCase();
        const active = data.running === true || data.queued === true;
        const confirmed = CliTaskReceipt.stopped(data);
        const failed = !active && (status !== 'done' || data.return_code !== 0 || data.done !== true);
        const result = {...progress, ...data, done: progress.done ?? data.done,
            status: failed ? 'error' : status, running: active, cancel_confirmed: confirmed};
        if (failed) {
            if (confirmed) result.messageKey = 'common.cancelled';
            else {
                result.message = data.message || data.error || progress.error || progress.message || progress.status_text;
                if (!result.message) result.messageKey = 'common.failed';
            }
        }
        return result;
    },

    async _pollTaskStatus(action, receipt) {
        const url = this._pollStatusUrl(action, receipt);
        while (this._running) {
            const res = await apiFetch(url, {method: 'GET'});
            const raw = await res.json();
            if (!res.ok) throw new Error(raw.message || raw.detail || `HTTP ${res.status}`);
            if (!CliTaskReceipt.matches(receipt, raw)) {
                return {status: 'error', messageKey: 'update.task_identity_lost'};
            }
            const data = this._normalizePolledStatus(raw);
            const running = data.running === true;
            this._state[action] = {status: running ? 'running' : (data.status === 'error' ? 'error' : 'done'), result: data};
            this._render();
            if (!running) return data;
            await new Promise(resolve => {
                this._pollTimer = setTimeout(resolve, 1000);
            });
        }
        return {status: 'error', messageKey: 'update.task_identity_lost'};
    },

    _updateElapsed() {
        if (!this._elapsedEl || !this._startTime) return;
        const s = Math.max(0, Math.floor((Date.now() - this._startTime) / 1000));
        const m = Math.floor(s / 60);
        const ss = s % 60;
        const duration = m > 0
            ? GalleryI18n.format('common.minutes_seconds', { minutes: m, seconds: ss })
            : GalleryI18n.format('common.seconds', { seconds: ss });
        this._elapsedEl.textContent = GalleryI18n.format('update.elapsed', {
            state: GalleryI18n.t(this._running ? 'common.running' : 'common.completed'),
            duration,
        });
    },

    _render() {
        if (!this._taskListEl) return;
        this._rememberTaskStates();
        const actions = Object.keys(this._state);
        const total = actions.length;
        const finished = actions.filter(a => this._state[a].status === 'done' || this._state[a].status === 'error').length;
        let pct = total > 0 ? Math.round(finished / total * 100) : 0;
        if (total === 1 && this.TASKS[actions[0]]?.statusApi) {
            const result = this._state[actions[0]]?.result || {};
            if (typeof result.percent === 'number') {
                pct = Math.max(0, Math.min(100, Math.round(result.percent)));
            } else if (typeof result.done === 'number' && typeof result.total === 'number' && result.total > 0) {
                pct = Math.max(0, Math.min(100, Math.round(result.done / result.total * 100)));
            }
        }

        if (this._progressFill) this._progressFill.style.width = pct + '%';
        if (this._progressPct) this._progressPct.textContent = pct + '%';

        // 多任务按 SEQ 顺序显示，单任务直接显示
        const order = total > 1 ? this.SEQ.filter(a => this._state[a]) : actions;
        let html = '';
        for (const action of order) {
            const st = this._state[action];
            if (!st) continue;
            const task = this.TASKS[action];
            const icon = { pending: '⬜', running: '<span class="update-task-spinner"></span>', done: '✅', error: '❌' }[st.status];
            html += `<div class="update-task-item ${st.status}" data-task-action="${action}">`
                + `<span class="update-task-icon">${icon}</span>`
                + `<span class="update-task-name">${GalleryI18n.t(task.labelKey)}</span>`
                + `<span class="update-task-result">${this._escapeResult(this._fmtResult(action, st))}</span>`
                + `</div>`;
        }
        this._taskListEl.innerHTML = html;
        UpdateManager._syncTaskButtons();
        FloatingPanelStack.schedule();
    },

    _escapeResult(value) {
        return String(value ?? '').replace(/[&<>\x22\x27]/g, char => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '\x22': '&quot;', '\x27': '&#39;',
        }[char]));
    },

    _formatEtaCompact(etaSeconds) {
        if (typeof etaSeconds !== 'number' || !Number.isFinite(etaSeconds) || etaSeconds < 0) return '';
        const totalSec = Math.round(etaSeconds);
        if (totalSec < 60) return `${totalSec}s`;
        if (totalSec < 3600) {
            const m = Math.floor(totalSec / 60);
            const s = totalSec % 60;
            return `${m}m${s}s`;
        }
        const h = Math.floor(totalSec / 3600);
        const m = Math.floor((totalSec % 3600) / 60);
        return `${h}h${m}m`;
    },

    _formatActiveLanes(activeLanes) {
        if (!activeLanes || typeof activeLanes !== 'object' || Array.isArray(activeLanes)) return '';
        const laneLabels = { hdd: 'HDD', nvme_cpu: 'CPU', cpu: 'CPU', nvme_gpu: 'GPU', gpu: 'GPU' };
        const orderedKeys = ['hdd', 'nvme_cpu', 'cpu', 'nvme_gpu', 'gpu'];
        const extraKeys = Object.keys(activeLanes).filter(k => !orderedKeys.includes(k));
        const segments = [];
        for (const key of [...orderedKeys, ...extraKeys]) {
            if (!(key in activeLanes)) continue;
            const raw = activeLanes[key];
            let val = '';
            if (Array.isArray(raw)) {
                val = raw.filter(Boolean).join('+');
            } else if (raw && typeof raw === 'object') {
                val = String(raw.dimension || raw.stage || raw.label || '').trim();
            } else if (raw !== null && raw !== undefined && raw !== false) {
                val = String(raw).trim();
            }
            if (!val || val === 'idle' || val === 'none') continue;
            const prefix = laneLabels[key] || String(key).toUpperCase();
            segments.push(`${prefix}:${val}`);
        }
        return segments.length > 0 ? `[${segments.join(' | ')}]` : '';
    },

    _formatLiveTelemetrySuffix(r) {
        if (!r || typeof r !== 'object') return '';
        const parts = [];
        const rate = Number(r.items_per_sec);
        if (Number.isFinite(rate) && rate > 0) {
            parts.push(`${rate.toFixed(1)}/s`);
        }
        const eta = this._formatEtaCompact(r.eta_seconds);
        if (eta) {
            parts.push(`ETA ${eta}`);
        }
        const lanes = this._formatActiveLanes(r.active_lanes);
        if (lanes) {
            parts.push(lanes);
        }
        const inflight = Number(r.cluster_telemetry?.inflight_total);
        if (Number.isFinite(inflight) && inflight > 0) {
            parts.push(`\u26A1${Math.round(inflight)}`);
        }
        return parts.length > 0 ? ` \u00B7 ${parts.join(' \u00B7 ')}` : '';
    },

    _fmtResult(action, st) {
        if (st.status === 'pending') return GalleryI18n.t('common.pending');
        if (st.status === 'running') {
            if (st.result?.cancel_receipt?.timed_out) return GalleryI18n.t('update.cancel_wait_timeout');
            if (st.result?.cancel_requested) return GalleryI18n.t('common.cancelling');
            if (st.result?.fatal_error) {
                const fatal = st.result.fatal_error;
                return GalleryI18n.format('update.failure_retrying', {message: fatal.message || fatal.error_code});
            }
            if (action === 'video_itoi') {
                const r = st.result || {};
                const current = r.current_video ? r.current_video.split(/[/\\\\]/).pop() : '';
                const stage = r.stage || 'running';
                const encoded = `${r.encoded_done || 0}/${r.encoded_total || 0}`;
                const candidate = `${r.candidate_done || 0}/${r.candidate_total || 0}`;
                const suffix = this._formatLiveTelemetrySuffix(r);
                return GalleryI18n.format('update.video_progress', {
                    stage,
                    candidate,
                    encoded,
                    current: `${current ? ` · ${current}` : ''}${suffix}`,
                });
            }
            if (this.TASKS[action]?.scopeDimension || this.TASKS[action]?.showsCounts) {
                const r = st.result || {};
                const suffix = this._formatLiveTelemetrySuffix(r);
                if (typeof r.total === 'number' && r.total > 0) return `${r.done || 0}/${r.total}${suffix}`;
                if (suffix) return `${GalleryI18n.t('common.running_ellipsis')}${suffix}`;
            }
            const suffix = this._formatLiveTelemetrySuffix(st.result);
            return `${GalleryI18n.t('common.running_ellipsis')}${suffix}`;
        }
        if (st.status === 'error') {
            return st.result?.message
                || (st.result?.messageKey ? GalleryI18n.t(st.result.messageKey) : '')
                || GalleryI18n.t('common.failed');
        }
        const r = st.result || {};
        switch (action) {
            case 'scan':
                return GalleryI18n.format('update.result.scan', {
                    added: r.new || 0,
                    deleted: r.deleted || 0,
                });
            case 'thumbnail':
                if (typeof r.total === 'number' && r.total > 0) {
                    return GalleryI18n.format('update.result.success_images', {
                        success: r.success || 0,
                        total: r.total,
                    });
                }
                return r.pending > 0
                    ? GalleryI18n.format('update.result.queued_images', { count: r.pending })
                    : (r.message || GalleryI18n.t('common.completed'));
            case 'description':
                return GalleryI18n.format('update.result.updated', { count: r.updated || 0 });
            case 'tags':
                return r.total > 0
                    ? GalleryI18n.format('update.result.tags_work', {success: r.success || 0, total: r.total})
                    : GalleryI18n.t('common.up_to_date');
            case 'colors':
                return GalleryI18n.format('update.result.processed_images', {
                    count: r.processed ?? r.success ?? 0,
                });
            case 'itoi':
                if (r.search_source_exclusions) {
                    return GalleryI18n.format('update.result.search_source_exceptions', {
                        indexed: r.search_index_vectors || 0, excluded: r.search_source_exclusions,
                    });
                }
                return r.mode === 'skip'
                    ? GalleryI18n.t('common.up_to_date')
                    : GalleryI18n.format('update.result.added', { count: r.new ?? r.success ?? 0 });
            case 'video_itoi':
                if (r.status === 'cancelled' || r.mode === 'cancelled') {
                    return GalleryI18n.t('common.cancelled');
                }
                if (r.mode === 'skip' || (r.result && r.result.mode === 'skip')) {
                    return GalleryI18n.t('common.up_to_date');
                }
                if (r.result) {
                    return GalleryI18n.format('update.result.mode_added', {
                        mode: r.result.mode || 'done',
                        count: r.result.new || 0,
                    });
                }
                return GalleryI18n.format('update.result.mode_added', {
                    mode: r.mode || 'done',
                    count: r.new || 0,
                });
            case 'scene':
                return typeof r.total === 'number' && r.total > 0
                    ? GalleryI18n.format('update.result.scene_work', {success: r.success ?? r.done ?? 0, total: r.total})
                    : GalleryI18n.t('common.up_to_date');
            case 'face':
                return typeof r.total === 'number' && r.total > 0
                    ? GalleryI18n.format('update.result.face_work', {success: r.success || 0, total: r.total})
                    : GalleryI18n.t('common.up_to_date');
            case 'caption':
                return typeof r.total === 'number' && r.total > 0
                    ? GalleryI18n.format('update.result.caption_work', {success: r.success || 0, total: r.total})
                    : GalleryI18n.t('common.up_to_date');
            case 'integrity': return GalleryI18n.t('common.completed');
            default: return GalleryI18n.t('common.completed');
        }
    },
};

const BuildRebuildControls = {
    TASKS: {
        build: { labelKey: 'build.action.build', planApi: '/api/build/plan', startApi: '/api/build/start' },
        rebuild: { labelKey: 'build.action.rebuild', planApi: '/api/rebuild/plan', startApi: '/api/rebuild/start' },
    },
    _action: null,
    _running: false,
    _buildMode: false,

    init() {
        if (this._initialized) return;
        this._initialized = true;
        this._instances = new Map();
        document.querySelectorAll('.build-action-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const instance = this.forAction(btn.dataset.action);
                if (instance._panel.style.display !== 'none') FloatingPanelStack.hide(instance._panel);
                else instance.open(btn.dataset.action);
            });
        });
    },

    forAction(action) {
        this.init();
        if (!this._instances.has(action)) {
            const instance = Object.assign(Object.create(BuildRebuildControls), {
                _panel: TaskPanelFactory.create(action), _action: null, _running: false, _buildMode: false,
            });
            this._instances.set(action, instance);
            instance._bindPanel();
        }
        return this._instances.get(action);
    },

    _el: UpdateManager._el,

    _busy() {
        return Array.from(this._instances.values()).some(instance => instance._running);
    },

    _syncStartButtons() {
        for (const instance of this._instances.values()) {
            if (instance._startBtn) instance._startBtn.disabled = this._busy();
        }
    },

    _bindPanel() {
        this._label = this._el('update-pending-label');
        this._taskList = this._el('update-task-list');
        this._elapsed = this._el('update-elapsed');
        this._progressFill = this._el('update-progress-fill');
        this._progressPct = this._el('update-progress-pct');
        this._controls = this._el('build-controls');
        this._output = this._el('build-plan-output');
        this._startBtn = this._el('update-btn-start');
        this._cancelBtn = this._el('update-btn-cancel');
        const close = this._el('update-status-close');
        if (close) close.addEventListener('click', () => FloatingPanelStack.hide(this._panel));
        if (this._cancelBtn) this._cancelBtn.addEventListener('click', () => FloatingPanelStack.hide(this._panel));
        const preview = this._el('build-plan-preview-btn');
        if (preview) preview.addEventListener('click', () => this._previewBuildPlan());
        window.addEventListener('gallery:locale-changed', () => {
            if (this._buildMode && this._action) this._refreshLocale();
        });
        if (this._startBtn) {
            this._startBtn.addEventListener('click', () => {
                if (this._buildMode) this._runBuildTask();
            });
        }
    },

    open(action) {
        if (!this.TASKS[action]) return;
        if (!this._panel) return this.forAction(action).open(action);
        const switchingAction = this._action !== action;
        this._action = action;
        FloatingPanelStack.setPanelAction(this._panel, action);
        this._showBuildPanel();
        if (this._label) {
            this._label.textContent = GalleryI18n.t(
                action === 'rebuild' ? 'build.rebuild_database' : 'build.build_database',
            );
        }
        // 同一个建库/重建入口再次打开时保留上次计划和结果；切换入口才初始化新视图。
        if (switchingAction) {
            if (this._taskList) this._taskList.innerHTML = '';
            if (this._elapsed) this._elapsed.textContent = GalleryI18n.t('build.preview_first');
            if (this._progressFill) this._progressFill.style.width = '0%';
            if (this._progressPct) this._progressPct.textContent = '0%';
            if (this._output) this._output.textContent = '';
            if (this._startBtn) {
                this._startBtn.disabled = false;
                this._startBtn.textContent = GalleryI18n.t('common.start');
            }
            if (this._cancelBtn) {
                this._cancelBtn.disabled = false;
                this._cancelBtn.textContent = GalleryI18n.t('common.close');
            }
        }
        this._setRebuildVisible(action === 'rebuild');
        FloatingPanelStack.show(this._panel);
        BuildRebuildControls._syncStartButtons();
    },

    _showBuildPanel() {
        this._buildMode = true;
        if (this._controls) this._controls.style.display = '';
        const thumbParams = this._el('update-thumb-params');
        if (thumbParams) thumbParams.style.display = 'none';
        const impact = this._el('update-impact');
        if (impact) impact.style.display = 'none';
        const fullRebuild = this._el('update-btn-full-rebuild');
        if (fullRebuild) fullRebuild.style.display = 'none';
    },

    _refreshLocale() {
        if (!this._action) return;
        if (this._label) {
            this._label.textContent = GalleryI18n.t(
                this._action === 'rebuild'
                    ? 'build.rebuild_database'
                    : 'build.build_database',
            );
        }
        if (!this._running) {
            if (this._startBtn) this._startBtn.textContent = GalleryI18n.t('common.start');
            if (this._cancelBtn) this._cancelBtn.textContent = GalleryI18n.t('common.close');
        }
    },

    _setRebuildVisible(visible) {
        this._panel.querySelectorAll('.rebuild-only').forEach(el => {
            el.style.display = visible ? '' : 'none';
        });
        const confirms = this._el('rebuild-confirm-controls');
        if (confirms) confirms.style.display = visible ? '' : 'none';
    },

    _checkbox(id) {
        return !!this._el(id)?.checked;
    },

    _value(id) {
        return this._el(id)?.value || '';
    },

    _buildPayload(action) {
        const payload = {
            scan: this._checkbox('build-scan'),
            process: this._checkbox('build-process'),
            monitor: this._checkbox('build-monitor'),
            stage: this._value('build-stage'),
            schedule: this._value('build-schedule'),
        };
        if (action === 'rebuild') {
            payload.reset_db = this._checkbox('rebuild-reset-db');
            payload.backup_db = this._checkbox('rebuild-backup-db');
            payload.confirmations = [
                this._value('rebuild-confirm-1').trim(),
                this._value('rebuild-confirm-2').trim(),
                this._value('rebuild-confirm-3').trim(),
            ];
        }
        return payload;
    },

    _formatBuildResponse(data) {
        if (!data) return '';
        if (data.status === 'error') {
            return GalleryI18n.format('common.error_message', {
                message: data.message || GalleryI18n.t('common.failed'),
            });
        }
        const plan = data.plan || {};
        return JSON.stringify({
            status: data.status,
            command: plan.command,
            phases: plan.phases,
            dimensions: plan.dimensions,
            read_order: plan.read_order,
            source_read_mode: plan.source_read_mode,
            destructive: plan.destructive,
            required_yes_count: plan.required_yes_count,
            results: data.results,
            backup: data.backup,
        }, null, 2);
    },

    async _previewBuildPlan() {
        const action = this._action;
        if (!this.TASKS[action]) return;
        if (this._output) this._output.textContent = GalleryI18n.t('common.loading');
        try {
            const resp = await apiFetch(this.TASKS[action].planApi, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this._buildPayload(action)),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                throw new Error(data.message || data.detail || `HTTP ${resp.status}`);
            }
            if (this._output) this._output.textContent = this._formatBuildResponse(data);
        } catch (e) {
            if (this._output) {
                this._output.textContent = GalleryI18n.format('common.error_message', {
                    message: e.message,
                });
            }
            if (typeof App !== 'undefined' && App._showToast) {
                App._showToast(GalleryI18n.format('common.error_message', { message: e.message }), 'error');
            }
        }
    },

    async _runBuildTask() {
        const action = this._action;
        if (BuildRebuildControls._busy() || !this.TASKS[action]) return;
        this._running = true;
        BuildRebuildControls._syncStartButtons();
        if (this._startBtn) {
            this._startBtn.disabled = true;
            this._startBtn.textContent = GalleryI18n.t('common.executing');
        }
        if (this._elapsed) this._elapsed.textContent = GalleryI18n.t('common.running');
        if (this._output) {
            this._output.textContent = GalleryI18n.t('common.running_ellipsis');
        }
        try {
            const resp = await apiFetch(this.TASKS[action].startApi, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this._buildPayload(action)),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                throw new Error(data.message || data.detail || `HTTP ${resp.status}`);
            }
            const ok = data.status !== 'error';
            if (this._output) this._output.textContent = this._formatBuildResponse(data);
            if (this._elapsed) {
                this._elapsed.textContent = GalleryI18n.t(
                    ok ? 'common.submitted' : 'common.failed',
                );
            }
            App._showToast(
                GalleryI18n.format(ok ? 'build.submitted' : 'update.task_failed', {
                    task: GalleryI18n.t(this.TASKS[action].labelKey),
                }),
                ok ? 'success' : 'error',
            );
        } catch (e) {
            if (this._output) {
                this._output.textContent = GalleryI18n.format('common.error_message', {
                    message: e.message,
                });
            }
            if (this._elapsed) this._elapsed.textContent = GalleryI18n.t('common.failed');
            App._showToast(GalleryI18n.format('update.task_failed', {
                task: GalleryI18n.t(this.TASKS[action].labelKey),
            }), 'error');
        } finally {
            this._running = false;
            BuildRebuildControls._syncStartButtons();
            if (this._startBtn) {
                this._startBtn.disabled = false;
                this._startBtn.textContent = GalleryI18n.t('common.start');
            }
        }
    },
};

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => App.init()));