/**
 * 批量 WD Tagger 打标模块（轮询模式，与 batch_desc 一致）
 */
const BatchTag = {
    _polling: null,
    _lastStatus: null,
    _taskId: null,
    _executionGeneration: null,

    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const btnOpen = document.getElementById('btn-batch-tag');
        const btnClose = document.getElementById('batch-tag-close');
        const btnStart = document.getElementById('bt-btn-start');
        const btnCancel = document.getElementById('bt-btn-cancel');

        if (btnOpen)   btnOpen.addEventListener('click', () => this.toggle());
        if (btnClose)  btnClose.addEventListener('click', () => this.hide());
        if (btnStart)  btnStart.addEventListener('click', () => this.start());
        if (btnCancel) btnCancel.addEventListener('click', () => this.cancel());
        if (btnStart) btnStart.textContent = GalleryI18n.t('common.resume');
        window.addEventListener('gallery:locale-changed', () => {
            if (btnStart) btnStart.textContent = GalleryI18n.t('common.resume');
            if (this._lastStatus) this.updateUI(this._lastStatus);
        });
    },

    toggle() {
        const panel = document.getElementById('batch-tag-panel');
        if (!panel) return;
        if (panel.style.display === 'none') {
            if (!FloatingPanelStack.show(panel)) return;
            if (!this._polling && !this._lastStatus?.running) {
                this._taskId = null;
                this._executionGeneration = null;
            }
            // 关闭再打开、甚至刷新页面后，都从后台最新任务恢复进度。
            void this.pollStatus();
        } else {
            this.hide();
        }
    },

    hide() {
        const panel = document.getElementById('batch-tag-panel');
        FloatingPanelStack.hide(panel);
        this.stopPolling();
    },

    async start() {
        const btnStart = document.getElementById('bt-btn-start');
        const btnCancel = document.getElementById('bt-btn-cancel');
        if (btnStart) btnStart.disabled = true;
        if (btnCancel) btnCancel.disabled = false;

        try {
            const resp = await apiFetch('/api/cli/tasks/tags/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
            });
            let data = {};
            try { data = await resp.json(); } catch (_) { data = {}; }

            if (resp.ok && (data.status === 'started' || data.status === 'already_running')) {
                this._taskId = data.task_id;
                this._executionGeneration = data.execution_generation;
                if (btnCancel) btnCancel.disabled = !this._taskId || this._executionGeneration == null;
                this.startPolling();
                void this.pollStatus();
                this.setCurrent(GalleryI18n.t('common.starting'));
            } else {
                this.setCurrent(GalleryI18n.format('common.start_failed', {
                    message: data.detail || data.message || (!resp.ok ? `HTTP ${resp.status}` : ''),
                }));
                if (btnStart) btnStart.disabled = false;
                if (btnCancel) btnCancel.disabled = true;
            }
        } catch (e) {
            this.setCurrent(GalleryI18n.format('common.request_failed', {
                message: e.message,
            }));
            if (btnStart) btnStart.disabled = false;
            if (btnCancel) btnCancel.disabled = true;
        }
    },

    async cancel() {
        if (!this._taskId || this._executionGeneration == null) return;
        try {
            const query = new URLSearchParams({
                task_id: this._taskId,
                execution_generation: String(this._executionGeneration),
            });
            const response = await apiFetch(`/api/cli/tasks/tags/cancel?${query}`, { method: 'POST' });
            const data = await response.json();
            const receipt = {key: 'tags', task_id: this._taskId, execution_generation: this._executionGeneration};
            if (!response.ok || !CliTaskReceipt.matches(receipt, data)) throw new Error(data.detail || data.status);
            if (data.running && data.cancel_requested) this.setCurrent(GalleryI18n.t('common.cancelling'));
            await this.pollStatus();
        } catch (e) {
            console.error('取消失败:', e);
        }
    },

    startPolling() {
        this.stopPolling();
        this._polling = setInterval(() => this.pollStatus(), 2000);
    },

    stopPolling() {
        if (this._polling) {
            clearInterval(this._polling);
            this._polling = null;
        }
    },

    async pollStatus() {
        try {
            const query = this._taskId
                ? `?${new URLSearchParams({ task_id: this._taskId })}`
                : '';
            const resp = await fetch(`/api/cli/tasks/tags/status${query}`);
            const d = await resp.json();
            if (d.task_id && !this._taskId) {
                this._taskId = d.task_id;
                this._executionGeneration = d.execution_generation;
            }
            if (d.status === 'not_found') {
                this._taskId = null;
                this._executionGeneration = null;
            }
            this.updateUI(d);

            if (d.running && !this._polling) {
                this.startPolling();
            }
            if (!d.running && this._polling) {
                this.stopPolling();
                // 刷新侧边栏标签列表
                if (typeof Sidebar !== 'undefined' && Sidebar.loadTags) {
                    Sidebar.loadTags();
                }
            }
        } catch (e) {
            console.error('轮询状态失败:', e);
        }
    },

    _formatTelemetry(r) {
        if (typeof UpdateManager !== 'undefined' && typeof UpdateManager._formatLiveTelemetrySuffix === 'function') {
            return UpdateManager._formatLiveTelemetrySuffix(r);
        }
        if (!r || typeof r !== 'object') return '';
        const parts = [];
        const rate = Number(r.items_per_sec);
        if (Number.isFinite(rate) && rate > 0) parts.push(`${rate.toFixed(1)}/s`);
        if (typeof r.eta_seconds === 'number' && Number.isFinite(r.eta_seconds) && r.eta_seconds >= 0) {
            const totalSec = Math.round(r.eta_seconds);
            if (totalSec < 60) parts.push(`ETA ${totalSec}s`);
            else if (totalSec < 3600) parts.push(`ETA ${Math.floor(totalSec / 60)}m${totalSec % 60}s`);
            else parts.push(`ETA ${Math.floor(totalSec / 3600)}h${Math.floor((totalSec % 3600) / 60)}m`);
        }
        return parts.length > 0 ? ` \u00B7 ${parts.join(' \u00B7 ')}` : '';
    },

    updateUI(d) {
        this._lastStatus = d;
        const progress = (d && typeof d.progress === 'object' && d.progress) || {};
        const done = typeof progress.done === 'number'
            ? progress.done
            : (typeof d.done === 'number' ? d.done : 0);
        const total = typeof progress.total === 'number'
            ? progress.total
            : (typeof d.total === 'number' ? d.total : 0);
        const pct = total > 0 ? Math.round(done / total * 1000) / 10 : 0;
        const fill = document.getElementById('bt-fill');
        const pctText = document.getElementById('bt-percent');
        if (fill) fill.style.width = pct + '%';
        if (pctText) pctText.textContent = pct + '%';

        const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };

        const dimProgress = d.dimension_progress || progress.dimension_progress || {};
        const perDimension = d.per_dimension || progress.per_dimension || {};
        const dimDone = d.dimension_done || progress.dimension_done || {};
        const dimensionValue = (dim) => {
            const live = dimProgress[dim];
            if (live && typeof live === 'object') {
                return `${live.done || 0}/${live.total || 0}`;
            }
            const fallback = perDimension[dim];
            if (fallback && typeof fallback === 'object') {
                return `${fallback.done || 0}/${fallback.total || 0}`;
            }
            if (typeof live === 'number') {
                return String(live);
            }
            if (typeof fallback === 'number') {
                if (typeof dimDone[dim] === 'number') {
                    return `${dimDone[dim]}/${fallback}`;
                }
                return String(fallback);
            }
            return '0';
        };
        set('bt-wd-progress', dimensionValue('tags_wd'));
        set('bt-ram-progress', dimensionValue('tags_ram'));

        // 本次进度
        set('bt-done', done);
        set('bt-total', total);
        set('bt-tagged', progress.success ?? d.success ?? 0);
        set('bt-errors', progress.errors ?? d.errors ?? 0);

        // 状态文字与实时吞吐率 / ETA
        const statusText = progress.status_text ?? d.status_text;
        const currentDim = progress.current_dimension ?? d.current_dimension;
        const telemetry = d.running ? this._formatTelemetry({
            ...progress,
            ...d,
            items_per_sec: d.items_per_sec ?? progress.items_per_sec,
            eta_seconds: d.eta_seconds ?? progress.eta_seconds,
            active_lanes: d.active_lanes ?? progress.active_lanes,
            cluster_telemetry: d.cluster_telemetry ?? progress.cluster_telemetry,
        }) : '';
        if (statusText && !d.running) {
            this.setCurrent(statusText);
        } else if (d.running) {
            const base = statusText || currentDim || GalleryI18n.t('common.processing');
            this.setCurrent(`${base}${telemetry}`);
        }

        const btnStart = document.getElementById('bt-btn-start');
        const btnCancel = document.getElementById('bt-btn-cancel');
        if (btnStart) btnStart.disabled = d.running;
        if (btnCancel) btnCancel.disabled = !d.running || !this._taskId || this._executionGeneration == null;
    },

    setCurrent(text) {
        const el = document.getElementById('bt-current');
        if (el) el.textContent = text;
    },
};

document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => BatchTag.init()));
