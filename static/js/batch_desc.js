/**
 * 批量 AI 描述生成 — 前端控制面板
 */
const BatchDesc = {
    _polling: null,
    _lastStatus: null,
    _activeProviderId: null,
    _cancelTargets: [],

    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const btnOpen = document.getElementById('btn-batch-desc');
        const btnClose = document.getElementById('batch-desc-close');
        const btnStart = document.getElementById('bd-btn-start');
        const btnCancel = document.getElementById('bd-btn-cancel');
        const btnFullRebuild = document.getElementById('bd-btn-full-rebuild');

        if (btnOpen)   btnOpen.addEventListener('click', () => this.toggle());
        if (btnClose)  btnClose.addEventListener('click', () => this.hide());
        if (btnStart)  btnStart.addEventListener('click', () => this.start());
        if (btnCancel) btnCancel.addEventListener('click', () => this.cancel());
        if (btnFullRebuild) btnFullRebuild.addEventListener('click', () => this.startFullRebuild());
        if (btnStart) btnStart.textContent = GalleryI18n.t('common.resume');
        window.addEventListener('gallery:locale-changed', () => {
            if (btnStart) btnStart.textContent = GalleryI18n.t('common.resume');
            if (this._lastStatus) this.updateUI(this._lastStatus);
        });

        // 打开面板时先拉一次状态（断点续传场景：刷新页面后任务可能还在跑）
    },

    toggle() {
        const panel = document.getElementById('batch-desc-panel');
        if (!panel) return;
        if (panel.style.display === 'none') {
            this.show();
        } else {
            this.hide();
        }
    },

    show({ loadProvider = true } = {}) {
        const panel = document.getElementById('batch-desc-panel');
        if (!panel) return;
        if (!FloatingPanelStack.show(panel)) return;
        if (!this._polling) this._cancelTargets = [];
        if (loadProvider) this._loadActiveProvider();
        this.pollStatus();
    },

    async _loadActiveProvider() {
        const el = document.getElementById('bd-provider');
        try {
            const resp = await apiFetch('/api/llm/providers');
            const data = await resp.json();
            const provider = (data.providers || []).find((item) => item.id === data.active_provider_id);
            this._activeProviderId = provider ? provider.id : null;
            if (el) {
                el.textContent = provider
                    ? `${GalleryI18n.t('batch.description.provider')}: ${provider.name} / ${provider.model}`
                    : GalleryI18n.t('batch.description.provider_missing');
            }
        } catch (_) {
            this._activeProviderId = null;
            if (el) el.textContent = GalleryI18n.t('batch.description.provider_missing');
        }
    },

    hide() {
        const panel = document.getElementById('batch-desc-panel');
        FloatingPanelStack.hide(panel);
        this.stopPolling();
    },

    _confirmFullDescRebuild() {
        const msg = GalleryI18n.t('batch.description.rebuild_confirm');
        return prompt(msg) === 'yes' && prompt(msg) === 'yes' && prompt(msg) === 'yes';
    },

    async startFullRebuild() {
        if (!this._confirmFullDescRebuild()) return;
        await this.start({
            overwrite: true,
            startText: GalleryI18n.t('batch.description.rebuild_starting'),
        });
    },

    async startSelected(fileIds) {
        this.show({ loadProvider: false });
        await this._loadActiveProvider();
        return this.start({
            fileIds,
            startText: GalleryI18n.format('batch.description.selected_starting', {
                count: fileIds.length,
            }),
        });
    },

    async start(options = {}) {
        const overwrite = !!options.overwrite;
        const fileIds = Array.isArray(options.fileIds) ? options.fileIds : null;
        const btnStart = document.getElementById('bd-btn-start');
        const btnCancel = document.getElementById('bd-btn-cancel');
        const btnFullRebuild = document.getElementById('bd-btn-full-rebuild');

        if (btnStart)  btnStart.disabled = true;
        if (btnCancel) btnCancel.disabled = false;
        if (btnFullRebuild) btnFullRebuild.disabled = true;

        try {
            const resp = await apiFetch('/api/cli/tasks/caption/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    overwrite,
                    provider_id: this._activeProviderId,
                    file_ids: fileIds,
                }),
            });
            let data = {};
            try { data = await resp.json(); } catch (_) { data = {}; }

            if (resp.ok && (data.status === 'started' || data.status === 'merged' || data.status === 'queued' || data.status === 'already_running')) {
                const receipt = typeof CliTaskReceipt !== 'undefined'
                    ? CliTaskReceipt.read('caption', data)
                    : null;
                if (receipt) {
                    const existing = Array.isArray(this._cancelTargets) ? this._cancelTargets : [];
                    const dup = existing.some(t => t.task_id === receipt.task_id && t.execution_generation === receipt.execution_generation);
                    this._cancelTargets = dup ? existing : [receipt, ...existing];
                }
                if (btnCancel) btnCancel.disabled = !(this._cancelTargets && this._cancelTargets.length);
                this.startPolling();
                void this.pollStatus();
                if (data.status === 'started') {
                    this.updateCurrent(options.startText || GalleryI18n.t('common.starting'));
                } else if (data.status === 'merged') {
                    this.updateCurrent(GalleryI18n.format('batch.description.merged', {
                        count: data.added || 0,
                    }));
                } else if (data.status === 'queued') {
                    this.updateCurrent(GalleryI18n.format('batch.description.queued', {
                        position: data.position || 1,
                        count: fileIds ? fileIds.length : 0,
                    }));
                } else {
                    this.updateCurrent(GalleryI18n.t('batch.description.already_running_hint'));
                }
                return true;
            }
            this.updateCurrent(GalleryI18n.format('common.start_failed', {
                message: data.detail || data.message || (!resp.ok ? `HTTP ${resp.status}` : ''),
            }));
            if (btnStart) btnStart.disabled = false;
            if (btnCancel) btnCancel.disabled = !(this._cancelTargets && this._cancelTargets.length);
            if (btnFullRebuild) btnFullRebuild.disabled = false;
            return false;
        } catch (e) {
            this.updateCurrent(GalleryI18n.format('common.request_failed', {
                message: e.message,
            }));
            if (btnStart) btnStart.disabled = false;
            if (btnCancel) btnCancel.disabled = !(this._cancelTargets && this._cancelTargets.length);
            if (btnFullRebuild) btnFullRebuild.disabled = false;
            return false;
        }
    },

    async cancel() {
        try {
            const targets = this._cancelTargets || [];
            if (!targets.length) return;
            // Remove the exact observed queued entries before the active command can hand off.
            for (const receipt of targets) {
                await CliTaskReceipt.cancel('/api/cli/tasks/caption/cancel', receipt);
            }
            void this.pollStatus();
        } catch (e) {
            console.error('取消失败:', e);
        }
    },

    updateQueue(queue) {
        const el = document.getElementById('bd-queue');
        if (!el) return;
        const count = Array.isArray(queue) ? queue.length : 0;
        if (!count) {
            el.style.display = 'none';
            el.textContent = '';
            return;
        }
        el.style.display = '';
        el.textContent = GalleryI18n.format('batch.description.queue_pending', { count });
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
            const [resp, cliResp] = await Promise.all([
                fetch('/api/description/batch-generate/status'),
                fetch('/api/cli/tasks/caption/status').catch(() => null),
            ]);
            const d = await resp.json();
            let queuedTasks = [], current = null, cliData = null;
            if (cliResp && cliResp.ok) {
                cliData = await cliResp.json().catch(() => ({}));
                if (Array.isArray(cliData.queued_tasks)) queuedTasks = cliData.queued_tasks;
                if (cliData.running === true) current = CliTaskReceipt.read('caption', cliData);
            }
            this._cancelTargets = queuedTasks.map(data => CliTaskReceipt.read('caption', data)).filter(Boolean);
            if (current) this._cancelTargets.push(current);
            d.running ||= cliData?.running === true;
            d.cancel_requested = cliData?.running === true && cliData.cancel_requested === true;
            d.cancelled = CliTaskReceipt.stopped(cliData);
            this.updateQueue(queuedTasks);
            this.updateUI(d);

            if (d.running && !this._polling) {
                this.startPolling();
            }
            if (!d.running && !queuedTasks.length && this._polling) {
                this.stopPolling();
            }
        } catch (e) {
            console.error('轮询状态失败:', e);
        }
    },

    updateUI(d) {
        this._lastStatus = d;
        const pct = d.percent || 0;

        const fill = document.getElementById('batch-desc-fill');
        const pctText = document.getElementById('batch-desc-percent');
        if (fill) fill.style.width = pct + '%';
        if (pctText) pctText.textContent = pct + '%';

        const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        setTxt('bd-total', d.total || 0);
        setTxt('bd-done', d.done || 0);
        setTxt('bd-inflight', d.inflight || 0);
        setTxt('bd-conc', d.concurrency || 0);
        setTxt('bd-success', d.success || 0);
        setTxt('bd-failed', d.failed || 0);
        setTxt('bd-skipped', d.skipped || 0);
        const totalLabel = document.getElementById('bd-total-label');
        if (totalLabel) {
            totalLabel.textContent = d.scope === 'selected'
                ? GalleryI18n.t('batch.stats.selected_files')
                : GalleryI18n.t('batch.stats.total_files');
        }
        setTxt('bd-total-files', d.total_files || 0);
        setTxt('bd-already-done', d.already_done || 0);
        setTxt('bd-pending', Math.max(0, (d.total || 0) - (d.done || 0)));

        // Token 统计（格式化）
        const fmtTok = (n) => n > 1000000 ? (n/1000000).toFixed(1)+'M' : n > 1000 ? (n/1000).toFixed(1)+'K' : n.toString();
        setTxt('bd-tokens', fmtTok(d.total_tokens || 0));
        setTxt('bd-tokens-history', fmtTok(d.db_total_tokens || 0));

        // 状态文字（优先用后端的 status_text）
        if (d.cancelled || d.cancel_requested) {
            this.updateCurrent(GalleryI18n.t(d.cancelled ? 'common.cancelled' : 'common.cancelling'));
        } else if (d.status_text && !d.running) {
            this.updateCurrent(d.status_text);
        } else if (d.running) {
            this.updateCurrent(d.current_file
                ? GalleryI18n.format('common.processing_file', { file: d.current_file })
                : GalleryI18n.t('common.processing'));
        }

        const btnStart = document.getElementById('bd-btn-start');
        const btnCancel = document.getElementById('bd-btn-cancel');
        const btnFullRebuild = document.getElementById('bd-btn-full-rebuild');
        if (btnStart)  btnStart.disabled = d.running;
        if (btnCancel) btnCancel.disabled = !this._cancelTargets?.length;
        if (btnFullRebuild) btnFullRebuild.disabled = d.running;
    },

    updateCurrent(text) {
        const el = document.getElementById('batch-desc-current');
        if (el) el.textContent = text;
    },
};

document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => BatchDesc.init()));
