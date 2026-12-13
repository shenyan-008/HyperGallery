/**
 * AISmart Gallery - 统一 SSD 媒体缓存池配置与预热管理面板
 * 支持自定义路径、空间上限、磁盘保底红线、3 种淘汰策略（智能热度衰减 / LRU / LRU+TTL）、
 * 三类分级准入控制、实时命中率监控以及目录/收藏夹一键预热。
 */
const SSDCacheUI = {
    _panel: null,
    _pollTimer: null,
    _lastStats: null,

    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        this._panel = document.getElementById('ssd-cache-panel');
        const entryBtn = document.getElementById('btn-ssd-cache-entry');
        const closeBtn = document.getElementById('ssd-cache-close');
        const saveBtn = document.getElementById('ssd-cache-save-btn');
        const evictBtn = document.getElementById('ssd-cache-evict-btn');
        const clearBtn = document.getElementById('ssd-cache-clear-btn');
        const prewarmFavBtn = document.getElementById('ssd-cache-prewarm-fav-btn');
        const prewarmCancelBtn = document.getElementById('ssd-cache-prewarm-cancel-btn');
        const policyEl = document.getElementById('ssd-cache-policy');

        if (entryBtn) {
            entryBtn.addEventListener('click', () => {
                const opsMenu = document.getElementById('ops-menu');
                if (opsMenu) {
                    opsMenu.classList.remove('open');
                    opsMenu.classList.remove('show');
                }
                this.toggle();
            });
        }
        if (closeBtn) {
            closeBtn.addEventListener('click', () => this.close());
        }
        if (this._panel && typeof makeDraggable === 'function') {
            makeDraggable(this._panel, this._panel.querySelector('.batch-desc-header'));
        }
        if (policyEl) {
            policyEl.addEventListener('change', () => this._syncPolicyFields());
        }
        if (saveBtn) {
            saveBtn.addEventListener('click', () => void this.saveConfig());
        }
        if (evictBtn) {
            evictBtn.addEventListener('click', () => void this.triggerEvict());
        }
        if (clearBtn) {
            clearBtn.addEventListener('click', () => void this.clearCache(null));
        }
        if (prewarmFavBtn) {
            prewarmFavBtn.addEventListener('click', () => void this.startPrewarm('favorites', ''));
        }
        if (prewarmCancelBtn) {
            prewarmCancelBtn.addEventListener('click', () => void this.cancelPrewarm());
        }
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this._panel && this._panel.style.display !== 'none'
                && (typeof Viewer === 'undefined' || !Viewer.isOpen)) {
                this.close();
            }
        });

        // 启动时静默同步一次服务端视口配置到 Viewer，避免前端阈值与用户设置不一致
        void this.syncViewerConfig();
    },

    _formatBytes(bytes) {
        const n = Math.max(0, Number(bytes) || 0);
        if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(2)} GB`;
        if (n >= 1024 ** 2) return `${(n / (1024 ** 2)).toFixed(1)} MB`;
        if (n >= 1024) return `${(n / 1024).toFixed(0)} KB`;
        return `${n} B`;
    },

    _applyConfigToViewer(cfg) {
        if (!cfg || typeof Viewer === 'undefined') return;
        Viewer._viewportProxyEnabled = Boolean(cfg.enabled && cfg.cache_viewport_enabled);
        if (Number(cfg.viewport_max_edge) >= 1024) {
            Viewer._viewportMaxEdge = Number(cfg.viewport_max_edge);
        }
        if (Number(cfg.viewport_trigger_mb) > 0) {
            Viewer._viewportTriggerBytes = Number(cfg.viewport_trigger_mb) * 1024 * 1024;
        }
        if (Number(cfg.viewport_trigger_mp) > 0) {
            Viewer._viewportTriggerPixels = Number(cfg.viewport_trigger_mp) * 1000 * 1000;
        }
    },

    async syncViewerConfig() {
        try {
            const resp = await fetch('/api/media/ssd-cache/status');
            if (!resp.ok) return;
            const data = await resp.json();
            this._lastStats = data;
            if (data && data.config) this._applyConfigToViewer(data.config);
        } catch (_) {}
    },

    toggle() {
        if (!this._panel) return;
        if (this._panel.style.display !== 'none') {
            this.close();
        } else {
            this.open();
        }
    },

    open() {
        if (!this._panel) return;
        if (typeof FloatingPanelStack !== 'undefined' && typeof FloatingPanelStack.show === 'function') {
            FloatingPanelStack.show(this._panel);
        } else {
            this._panel.style.display = 'flex';
        }
        void this.refreshStatus();
        this._startPolling();
    },

    close() {
        if (this._panel) {
            if (typeof FloatingPanelStack !== 'undefined' && typeof FloatingPanelStack.hide === 'function') {
                FloatingPanelStack.hide(this._panel);
            } else {
                this._panel.style.display = 'none';
            }
        }
        this._stopPolling();
    },

    _startPolling() {
        this._stopPolling();
        this._pollTimer = setInterval(() => {
            if (!this._panel || this._panel.style.display === 'none') {
                this._stopPolling();
                return;
            }
            const prewarm = this._lastStats && this._lastStats.prewarm;
            if (prewarm && prewarm.running) {
                void this.refreshStatus(false);
            }
        }, 1200);
    },

    _stopPolling() {
        if (this._pollTimer) {
            clearInterval(this._pollTimer);
            this._pollTimer = null;
        }
    },

    _syncPolicyFields() {
        const policyEl = document.getElementById('ssd-cache-policy');
        const halfLifeWrap = document.getElementById('ssd-cache-halflife-wrap');
        const maxAgeWrap = document.getElementById('ssd-cache-maxage-wrap');
        const val = policyEl ? policyEl.value : 'smart_decay';
        if (halfLifeWrap) halfLifeWrap.style.display = val === 'smart_decay' ? '' : 'none';
        if (maxAgeWrap) maxAgeWrap.style.display = val === 'lru_ttl' ? '' : 'none';
    },

    _setMessage(text, isError = false) {
        const el = document.getElementById('ssd-cache-message');
        if (!el) return;
        el.textContent = text || '';
        el.style.color = isError ? '#f87171' : 'var(--text-secondary)';
    },

    async refreshStatus(populateForm = true) {
        try {
            const fetcher = typeof apiFetch === 'function' ? apiFetch : fetch;
            const resp = await fetcher('/api/media/ssd-cache/status');
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const stats = await resp.json();
            this._lastStats = stats;
            this._renderStats(stats, populateForm);
            if (stats && stats.config) this._applyConfigToViewer(stats.config);
        } catch (err) {
            this._setMessage(`读取缓存状态失败: ${err.message}`, true);
        }
    },

    _renderStats(stats, populateForm) {
        if (!stats) return;
        const cfg = stats.config || {};
        const badge = document.getElementById('ssd-cache-badge');
        if (badge) {
            badge.textContent = cfg.enabled ? `${stats.usage_pct || 0}%` : '已关闭';
        }
        const bar = document.getElementById('ssd-cache-usage-bar');
        if (bar) {
            bar.style.width = `${Math.min(100, Math.max(0, Number(stats.usage_pct) || 0))}%`;
        }
        const summary = document.getElementById('ssd-cache-summary-text');
        if (summary) {
            const hitRate = stats.metrics ? stats.metrics.hit_rate_pct : 0;
            summary.textContent =
                `已用 ${this._formatBytes(stats.used_bytes)} / ${this._formatBytes(stats.max_bytes)}` +
                ` · ${stats.total_entries || 0} 项 · 命中率 ${hitRate}%` +
                ` · 磁盘剩余 ${this._formatBytes(stats.disk_free_bytes)}`;
        }
        const buckets = stats.buckets || {};
        const setTxt = (id, txt) => {
            const node = document.getElementById(id);
            if (node) node.textContent = txt;
        };
        setTxt(
            'ssd-bucket-video',
            `${this._formatBytes(buckets.video && buckets.video.bytes)} (${(buckets.video && buckets.video.count) || 0})`,
        );
        setTxt(
            'ssd-bucket-viewport',
            `${this._formatBytes(buckets.viewport_image && buckets.viewport_image.bytes)} (${(buckets.viewport_image && buckets.viewport_image.count) || 0})`,
        );
        setTxt(
            'ssd-bucket-original',
            `${this._formatBytes(buckets.original_image && buckets.original_image.bytes)} (${(buckets.original_image && buckets.original_image.count) || 0})`,
        );

        const pre = stats.prewarm || {};
        const preBox = document.getElementById('ssd-cache-prewarm-box');
        const preText = document.getElementById('ssd-cache-prewarm-text');
        const preCancel = document.getElementById('ssd-cache-prewarm-cancel-btn');
        if (preBox && preText) {
            if (pre.running || pre.message) {
                preBox.style.display = '';
                const prog = pre.total > 0 ? ` (${pre.done}/${pre.total}，新写入 ${this._formatBytes(pre.bytes_written)})` : '';
                preText.textContent = `[${pre.target || '预热'}] ${pre.message || ''}${prog}`;
                if (preCancel) preCancel.style.display = pre.running ? '' : 'none';
            } else {
                preBox.style.display = 'none';
            }
        }

        if (!populateForm) return;
        const setVal = (id, v) => { const n = document.getElementById(id); if (n) n.value = v; };
        const setChk = (id, v) => { const n = document.getElementById(id); if (n) n.checked = Boolean(v); };
        setChk('ssd-cache-enabled', cfg.enabled);
        setVal('ssd-cache-dir', cfg.cache_dir || '');
        const dirInput = document.getElementById('ssd-cache-dir');
        if (dirInput && cfg.effective_cache_dir) {
            dirInput.placeholder = `留空默认：${cfg.effective_cache_dir}`;
        }
        setVal('ssd-cache-max-gb', cfg.max_gb ?? 50);
        setVal('ssd-cache-min-free-gb', cfg.min_free_gb ?? 10);
        setVal('ssd-cache-policy', cfg.eviction_policy || 'smart_decay');
        setVal('ssd-cache-halflife-days', cfg.half_life_days ?? 14);
        setVal('ssd-cache-maxage-days', cfg.max_age_days ?? 30);
        setChk('ssd-cache-video-enabled', cfg.cache_video_enabled);
        setVal('ssd-cache-video-max-mb', cfg.video_max_file_mb ?? 2048);
        setChk('ssd-cache-viewport-enabled', cfg.cache_viewport_enabled);
        setVal('ssd-cache-viewport-edge', cfg.viewport_max_edge ?? 2560);
        setChk('ssd-cache-original-enabled', cfg.cache_original_enabled);
        setVal('ssd-cache-original-max-mb', cfg.original_max_file_mb ?? 50);
        setChk('ssd-cache-original-first-visit', cfg.original_first_visit_cache);
        this._syncPolicyFields();
    },

    _collectFormConfig() {
        const getVal = (id) => { const n = document.getElementById(id); return n ? n.value : ''; };
        const getChk = (id) => { const n = document.getElementById(id); return Boolean(n && n.checked); };
        return {
            enabled: getChk('ssd-cache-enabled'),
            cache_dir: String(getVal('ssd-cache-dir') || '').trim(),
            max_gb: Number(getVal('ssd-cache-max-gb')) || 50,
            min_free_gb: Number(getVal('ssd-cache-min-free-gb')) || 10,
            eviction_policy: String(getVal('ssd-cache-policy') || 'smart_decay'),
            half_life_days: Number(getVal('ssd-cache-halflife-days')) || 14,
            max_age_days: Number(getVal('ssd-cache-maxage-days')) || 30,
            cache_video_enabled: getChk('ssd-cache-video-enabled'),
            video_max_file_mb: Number(getVal('ssd-cache-video-max-mb')) || 2048,
            cache_viewport_enabled: getChk('ssd-cache-viewport-enabled'),
            viewport_max_edge: Number(getVal('ssd-cache-viewport-edge')) || 2560,
            cache_original_enabled: getChk('ssd-cache-original-enabled'),
            original_max_file_mb: Number(getVal('ssd-cache-original-max-mb')) || 50,
            original_first_visit_cache: getChk('ssd-cache-original-first-visit'),
        };
    },

    async saveConfig() {
        this._setMessage('正在保存配置...');
        try {
            const resp = await apiFetch('/api/media/ssd-cache/config', {
                method: 'POST',
                body: JSON.stringify(this._collectFormConfig()),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
            this._lastStats = data.stats;
            this._renderStats(data.stats, true);
            this._applyConfigToViewer(data.config);
            this._setMessage('已保存并立即生效');
        } catch (err) {
            this._setMessage(`保存失败: ${err.message}`, true);
        }
    },

    async triggerEvict() {
        this._setMessage('正在按当前策略整理缓存...');
        try {
            const resp = await apiFetch('/api/media/ssd-cache/evict', { method: 'POST' });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
            this._lastStats = data.stats;
            this._renderStats(data.stats, false);
            this._setMessage(`整理完成：淘汰 ${data.removed || 0} 项，释放 ${this._formatBytes(data.freed_bytes)}`);
        } catch (err) {
            this._setMessage(`整理失败: ${err.message}`, true);
        }
    },

    async clearCache(kind) {
        if (typeof window !== 'undefined' && typeof window.confirm === 'function') {
            const ok = window.confirm('确定清空全部 SSD 媒体缓存吗？（不会影响你的原始照片与视频文件）');
            if (!ok) return;
        }
        this._setMessage('正在清理缓存...');
        try {
            const resp = await apiFetch('/api/media/ssd-cache/clear', {
                method: 'POST',
                body: JSON.stringify({ kind: kind || null }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
            this._lastStats = data.stats;
            this._renderStats(data.stats, false);
            this._setMessage(`已清理 ${data.removed || 0} 项，释放 ${this._formatBytes(data.freed_bytes)}`);
        } catch (err) {
            this._setMessage(`清理失败: ${err.message}`, true);
        }
    },

    async startPrewarm(scope, folder) {
        this.open();
        this._setMessage('正在启动后台顺序预热...');
        try {
            const resp = await apiFetch('/api/media/ssd-cache/prewarm', {
                method: 'POST',
                body: JSON.stringify({ scope, folder: folder || '' }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
            if (data.status === 'error') {
                this._setMessage(data.message || '预热启动失败', true);
                return;
            }
            this._setMessage(data.status === 'already_running' ? '已有预热任务正在运行' : '已启动后台顺序预热（不阻塞前台看图）');
            await this.refreshStatus(false);
            this._startPolling();
        } catch (err) {
            this._setMessage(`预热失败: ${err.message}`, true);
        }
    },

    async cancelPrewarm() {
        try {
            await apiFetch('/api/media/ssd-cache/prewarm/cancel', { method: 'POST' });
            this._setMessage('已请求停止预热');
            await this.refreshStatus(false);
        } catch (_) {}
    },
};

if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', () => SSDCacheUI.init());
}
