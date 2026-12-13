// PURPOSE: Render the Compute Nodes operational page, per-node CPU/GPU quotas, and per-workload routing without exposing secrets.
// WHEN: An operator opens or controls paired or LAN compute Workers (single PC or multi-node / 10-GPU clusters).
// MAINTAIN: Display operational state only, use explicit enable/disable/probe/remove/quota commands, and keep i18n clean.
// DO NOT: Render secrets, raw access keys, or marketing copy.
const ComputeNodes = {
    nodes: [],
    policy: null,
    hasLoaded: false,
    advancedOpen: false,
    expandedNodeConfigs: new Set(),
    WORKLOADS: [
        'thumbnail',
        'color',
        'video_transcode',
        'search',
        'video_search',
        'wd',
        'ram',
        'scene',
        'face',
        'face_cluster',
    ],
    setStatus(message, state = '') {
        const status = document.getElementById('compute-nodes-status');
        if (!status) return;
        status.textContent = message;
        status.dataset.state = state;
    },
    setOpen(open) {
        const page = document.getElementById('compute-nodes-page');
        const gallery = document.getElementById('main-container');
        const pagination = document.getElementById('pagination-bar');
        const toggle = document.getElementById('compute-nodes-toggle');
        if (!page || !gallery) return;
        page.hidden = !open;
        gallery.hidden = open;
        if (pagination) pagination.hidden = open;
        if (toggle) toggle.setAttribute('aria-pressed', String(open));
        if (open) {
            this.loadPolicy();
            this.refresh();
        }
    },
    cell(row, value, className = '') {
        const cell = document.createElement('td');
        cell.textContent = value === null || value === undefined || value === '' ? '-' : String(value);
        if (className) cell.className = className;
        row.appendChild(cell);
        return cell;
    },
    parseGpuIdsText(raw) {
        const text = String(raw || '').trim().toLowerCase().replace(/^(gpu|cuda):/, '');
        if (!text) return [];
        const out = [];
        const seen = new Set();
        for (const part of text.split(',')) {
            const tok = part.trim();
            if (!tok) continue;
            if (tok.includes('-')) {
                const [aStr, bStr, extra] = tok.split('-');
                if (extra !== undefined || !/^\d+$/.test((aStr || '').trim()) || !/^\d+$/.test((bStr || '').trim())) {
                    return null;
                }
                const lo = parseInt(aStr.trim(), 10);
                const hi = parseInt(bStr.trim(), 10);
                if (lo < 0 || hi > 63 || lo > hi) return null;
                for (let idx = lo; idx <= hi; idx += 1) {
                    if (!seen.has(idx)) {
                        seen.add(idx);
                        out.push(idx);
                    }
                }
            } else {
                if (!/^\d+$/.test(tok)) return null;
                const idx = parseInt(tok, 10);
                if (idx < 0 || idx > 63) return null;
                if (!seen.has(idx)) {
                    seen.add(idx);
                    out.push(idx);
                }
            }
        }
        return out;
    },
    formatWorkloadBadge(wcfg) {
        if (!wcfg || typeof wcfg !== 'object') return '';
        const parts = [];
        const dev = String(wcfg.device || 'auto').toLowerCase();
        if (dev === 'cpu') parts.push('CPU');
        else if (dev === 'gpu') parts.push('GPU');
        else if (dev.startsWith('gpu:')) parts.push(`GPU ${dev.slice(4)}`);
        if (wcfg.node_id) parts.push(`@${wcfg.node_id}`);
        if (Number(wcfg.concurrency) > 0) parts.push(`C${wcfg.concurrency}`);
        if (Number(wcfg.batch_size) > 0) parts.push(`B${wcfg.batch_size}`);
        return parts.join(' · ');
    },
    updateAdvancedToggleLabel() {
        const btn = document.getElementById('compute-workloads-advanced-toggle');
        if (!btn) return;
        btn.textContent = GalleryI18n.t(
            this.advancedOpen ? 'compute.policy.advanced_hide' : 'compute.policy.advanced_show',
        );
    },
    renderPolicy(policy) {
        this.policy = policy;
        const modeSelect = document.getElementById('compute-policy-mode');
        const allowLan = document.getElementById('compute-policy-allow-lan-http');
        const preferNvenc = document.getElementById('compute-policy-prefer-nvenc');
        const concInput = document.getElementById('compute-policy-concurrency');
        const batchInput = document.getElementById('compute-policy-batch-size');
        const vbatchInput = document.getElementById('compute-policy-video-batch-size');
        const cpuInput = document.getElementById('compute-policy-cpu-threads');
        const speedSelect = document.getElementById('compute-policy-avif-speed');
        const grid = document.getElementById('compute-policy-workloads');
        if (modeSelect && policy.mode) {
            modeSelect.value = policy.mode;
            modeSelect.disabled = Boolean(policy.mode_env_managed);
        }
        if (allowLan) allowLan.checked = Boolean(policy.allow_lan_http);
        if (preferNvenc) preferNvenc.checked = policy.prefer_nvenc !== false;
        if (concInput && policy.remote_concurrency != null) concInput.value = String(policy.remote_concurrency);
        if (batchInput && policy.remote_batch_size != null) batchInput.value = String(policy.remote_batch_size);
        if (vbatchInput && policy.remote_video_batch_size != null) vbatchInput.value = String(policy.remote_video_batch_size);
        if (cpuInput && policy.worker_cpu_threads != null) cpuInput.value = String(policy.worker_cpu_threads);
        if (speedSelect && policy.avif_speed != null) {
            const val = String(policy.avif_speed);
            if (!Array.from(speedSelect.options).some((opt) => opt.value === val)) {
                const customOpt = document.createElement('option');
                customOpt.value = val;
                customOpt.textContent = val;
                speedSelect.appendChild(customOpt);
            }
            speedSelect.value = val;
        }
        this.updateAdvancedToggleLabel();
        if (!grid) return;
        grid.replaceChildren();
        const workloads = policy.workloads || {};
        const workloadConfigs = policy.workload_configs || {};
        const modes = [
            ['inherit', GalleryI18n.t('compute.policy.mode_inherit')],
            ['local', GalleryI18n.t('compute.policy.mode_local')],
            ['remote_preferred', GalleryI18n.t('compute.policy.mode_remote_preferred')],
            ['remote_only', GalleryI18n.t('compute.policy.mode_remote_only')],
        ];
        const deviceChoices = [
            ['auto', GalleryI18n.t('compute.policy.device_auto')],
            ['cpu', GalleryI18n.t('compute.policy.device_cpu')],
            ['gpu', GalleryI18n.t('compute.policy.device_gpu')],
            ['custom', GalleryI18n.t('compute.policy.device_custom')],
        ];
        const knownNodeIds = this.nodes.map((n) => n.node_id);

        this.WORKLOADS.forEach((wl) => {
            const wcfg = workloadConfigs[wl] || {};
            const wrap = document.createElement('div');
            wrap.className = 'compute-workload-item';

            const titleWrap = document.createElement('div');
            titleWrap.className = 'compute-workload-title-wrap';
            const label = document.createElement('span');
            label.textContent = GalleryI18n.t(`compute.workload.${wl}`, wl);
            titleWrap.appendChild(label);
            const badgeText = this.formatWorkloadBadge(wcfg);
            if (badgeText) {
                const badge = document.createElement('span');
                badge.className = 'compute-workload-badge';
                badge.textContent = badgeText;
                titleWrap.appendChild(badge);
            }

            const sel = document.createElement('select');
            sel.dataset.workload = wl;
            modes.forEach(([val, text]) => {
                const opt = document.createElement('option');
                opt.value = val;
                opt.textContent = text;
                sel.appendChild(opt);
            });
            sel.value = workloads[wl] || 'inherit';

            // Keep mode <select> as direct child of .compute-workload-item for layout & test stability
            wrap.appendChild(titleWrap);
            wrap.appendChild(sel);

            // Collapsible per-workload advanced controls (device / GPU IDs / node pin / concurrency / batch)
            const adv = document.createElement('div');
            adv.className = 'compute-workload-adv';
            adv.hidden = !this.advancedOpen;

            const savedDev = String(wcfg.device || 'auto').toLowerCase();
            const isCustomGpu = savedDev.startsWith('gpu:');

            const devField = document.createElement('label');
            devField.className = 'compute-wl-sub';
            const devSpan = document.createElement('span');
            devSpan.textContent = GalleryI18n.t('compute.policy.device_label');
            const devSel = document.createElement('select');
            devSel.dataset.wlDevice = wl;
            deviceChoices.forEach(([val, text]) => {
                const opt = document.createElement('option');
                opt.value = val;
                opt.textContent = text;
                devSel.appendChild(opt);
            });
            devSel.value = isCustomGpu ? 'custom' : (['auto', 'cpu', 'gpu'].includes(savedDev) ? savedDev : 'auto');
            devField.appendChild(devSpan);
            devField.appendChild(devSel);

            const gpuInput = document.createElement('input');
            gpuInput.type = 'text';
            gpuInput.dataset.wlGpuIds = wl;
            gpuInput.placeholder = GalleryI18n.t('compute.policy.gpu_ids_placeholder');
            gpuInput.value = isCustomGpu ? savedDev.slice(4) : '';
            gpuInput.hidden = !isCustomGpu;
            devSel.addEventListener('change', () => {
                gpuInput.hidden = devSel.value !== 'custom';
            });
            devField.appendChild(gpuInput);

            const nodeField = document.createElement('label');
            nodeField.className = 'compute-wl-sub';
            const nodeSpan = document.createElement('span');
            nodeSpan.textContent = GalleryI18n.t('compute.policy.node_label');
            const nodeSel = document.createElement('select');
            nodeSel.dataset.wlNode = wl;
            const autoOpt = document.createElement('option');
            autoOpt.value = '';
            autoOpt.textContent = GalleryI18n.t('compute.policy.node_auto');
            nodeSel.appendChild(autoOpt);
            const nodeOptions = new Set(knownNodeIds);
            if (wcfg.node_id) nodeOptions.add(wcfg.node_id);
            nodeOptions.forEach((nid) => {
                const opt = document.createElement('option');
                opt.value = nid;
                opt.textContent = nid;
                nodeSel.appendChild(opt);
            });
            nodeSel.value = wcfg.node_id || '';
            nodeField.appendChild(nodeSpan);
            nodeField.appendChild(nodeSel);

            const concField = document.createElement('label');
            concField.className = 'compute-wl-sub';
            const concSpan = document.createElement('span');
            concSpan.textContent = GalleryI18n.t('compute.policy.wl_concurrency');
            const wlConc = document.createElement('input');
            wlConc.type = 'number';
            wlConc.min = '0';
            wlConc.max = '64';
            wlConc.dataset.wlConcurrency = wl;
            wlConc.value = String(Number(wcfg.concurrency) || 0);
            concField.appendChild(concSpan);
            concField.appendChild(wlConc);

            const batchField = document.createElement('label');
            batchField.className = 'compute-wl-sub';
            const batchSpan = document.createElement('span');
            batchSpan.textContent = GalleryI18n.t('compute.policy.wl_batch');
            const wlBatch = document.createElement('input');
            wlBatch.type = 'number';
            wlBatch.min = '0';
            wlBatch.max = '128';
            wlBatch.dataset.wlBatchSize = wl;
            wlBatch.value = String(Number(wcfg.batch_size) || 0);
            batchField.appendChild(batchSpan);
            batchField.appendChild(wlBatch);

            adv.appendChild(devField);
            adv.appendChild(nodeField);
            adv.appendChild(concField);
            adv.appendChild(batchField);
            wrap.appendChild(adv);
            grid.appendChild(wrap);
        });
    },
    async loadPolicy() {
        try {
            const response = await fetch('/api/compute/policy');
            if (!response.ok) return;
            const policy = await response.json();
            if (policy && typeof policy === 'object') {
                this.renderPolicy(policy);
            }
        } catch (_err) {
            // Keep default form values if policy endpoint is unavailable.
        }
    },
    async savePolicy(event) {
        if (event) event.preventDefault();
        const saveBtn = document.getElementById('compute-policy-save');
        const modeSelect = document.getElementById('compute-policy-mode');
        const allowLan = document.getElementById('compute-policy-allow-lan-http');
        const preferNvenc = document.getElementById('compute-policy-prefer-nvenc');
        const concInput = document.getElementById('compute-policy-concurrency');
        const batchInput = document.getElementById('compute-policy-batch-size');
        const vbatchInput = document.getElementById('compute-policy-video-batch-size');
        const cpuInput = document.getElementById('compute-policy-cpu-threads');
        const speedSelect = document.getElementById('compute-policy-avif-speed');
        const workloads = {};
        document.querySelectorAll('#compute-policy-workloads select[data-workload]').forEach((sel) => {
            workloads[sel.dataset.workload] = sel.value;
        });
        const clampInt = (el, fallback, lo, hi) => {
            const parsed = el ? parseInt(el.value, 10) : NaN;
            if (!Number.isFinite(parsed)) return fallback;
            return Math.max(lo, Math.min(hi, parsed));
        };

        const workloadConfigs = {};
        const devMap = new Map();
        const gpuIdsMap = new Map();
        const nodeMap = new Map();
        const wlConcMap = new Map();
        const wlBatchMap = new Map();
        document.querySelectorAll('#compute-policy-workloads [data-wl-device]').forEach((el) => {
            devMap.set(el.dataset.wlDevice, el.value);
        });
        document.querySelectorAll('#compute-policy-workloads [data-wl-gpu-ids]').forEach((el) => {
            gpuIdsMap.set(el.dataset.wlGpuIds, el.value);
        });
        document.querySelectorAll('#compute-policy-workloads [data-wl-node]').forEach((el) => {
            nodeMap.set(el.dataset.wlNode, el.value);
        });
        document.querySelectorAll('#compute-policy-workloads [data-wl-concurrency]').forEach((el) => {
            wlConcMap.set(el.dataset.wlConcurrency, el);
        });
        document.querySelectorAll('#compute-policy-workloads [data-wl-batch-size]').forEach((el) => {
            wlBatchMap.set(el.dataset.wlBatchSize, el);
        });

        for (const wl of this.WORKLOADS) {
            if (!devMap.has(wl) && !nodeMap.has(wl) && !wlConcMap.has(wl) && !wlBatchMap.has(wl)) {
                continue;
            }
            let device = devMap.get(wl) || 'auto';
            if (device === 'custom') {
                const parsedIds = this.parseGpuIdsText(gpuIdsMap.get(wl) || '');
                if (!parsedIds || !parsedIds.length) {
                    this.setStatus(GalleryI18n.t('compute.policy.invalid_gpu_ids'), 'error');
                    return;
                }
                device = `gpu:${parsedIds.join(',')}`;
            }
            workloadConfigs[wl] = {
                device,
                node_id: (nodeMap.get(wl) || '').trim(),
                concurrency: clampInt(wlConcMap.get(wl), 0, 0, 64),
                batch_size: clampInt(wlBatchMap.get(wl), 0, 0, 128),
            };
        }

        if (saveBtn) saveBtn.disabled = true;
        try {
            const payload = {
                mode: modeSelect ? modeSelect.value : 'local',
                allow_lan_http: Boolean(allowLan && allowLan.checked),
                prefer_nvenc: Boolean(!preferNvenc || preferNvenc.checked),
                remote_concurrency: clampInt(concInput, 4, 1, 64),
                remote_batch_size: clampInt(batchInput, 24, 1, 128),
                remote_video_batch_size: clampInt(vbatchInput, 2, 1, 32),
                worker_cpu_threads: clampInt(cpuInput, 0, 0, 128),
                avif_speed: clampInt(speedSelect, 8, 0, 10),
                workloads,
            };
            if (Object.keys(workloadConfigs).length) {
                payload.workload_configs = workloadConfigs;
            }
            const response = await fetch('/api/compute/policy', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'XMLHttpRequest',
                },
                body: JSON.stringify(payload),
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const saved = await response.json();
            this.renderPolicy(saved);
            this.setStatus(GalleryI18n.t('compute.policy.saved'), 'ready');
        } catch (_err) {
            this.setStatus(GalleryI18n.t('compute.policy.save_failed'), 'error');
        } finally {
            if (saveBtn) saveBtn.disabled = false;
        }
    },
    async saveNodeConfig(nodeId, configPayload, triggerBtn = null) {
        if (triggerBtn) triggerBtn.disabled = true;
        try {
            const response = await fetch('/api/compute/policy', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'XMLHttpRequest',
                },
                body: JSON.stringify({
                    node_configs: { [nodeId]: configPayload },
                }),
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
            this.renderPolicy(data);
            this.setStatus(GalleryI18n.format('compute.node_cfg.saved', { node: nodeId }), 'ready');
            await this.refresh({ preserveStatus: true });
        } catch (err) {
            this.setStatus(
                GalleryI18n.format('compute.node_cfg.save_failed', { node: nodeId, reason: err.message || 'error' }),
                'error',
            );
        } finally {
            if (triggerBtn) triggerBtn.disabled = false;
        }
    },
    async addLanNode(event) {
        if (event) event.preventDefault();
        const nodeInput = document.getElementById('compute-lan-node-id');
        const endpointInput = document.getElementById('compute-lan-endpoint');
        const keyInput = document.getElementById('compute-lan-access-key');
        const priorityInput = document.getElementById('compute-lan-priority');
        const allowLan = document.getElementById('compute-policy-allow-lan-http');
        const submitBtn = document.getElementById('compute-lan-submit');
        const nodeId = nodeInput ? nodeInput.value.trim() : '';
        const endpoint = endpointInput ? endpointInput.value.trim() : '';
        const accessKey = keyInput ? keyInput.value.trim() : '';
        const priority = priorityInput ? parseInt(priorityInput.value, 10) || 100 : 100;
        if (!nodeId || !endpoint || !accessKey) return;
        if (submitBtn) submitBtn.disabled = true;
        this.setStatus(GalleryI18n.format('compute.lan.adding', { node: nodeId }), 'loading');
        try {
            const response = await fetch('/api/compute/nodes/lan', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'XMLHttpRequest',
                },
                body: JSON.stringify({
                    node_id: nodeId,
                    endpoint,
                    access_key: accessKey,
                    priority,
                    allow_lan_http: Boolean(allowLan && allowLan.checked),
                }),
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(data.detail || `HTTP ${response.status}`);
            }
            if (keyInput) keyInput.value = '';
            this.setStatus(
                GalleryI18n.format('compute.lan.added', { node: data.node_id || nodeId, ms: data.latency_ms ?? 0 }),
                'ready',
            );
            await this.refresh({ preserveStatus: true });
        } catch (err) {
            this.setStatus(
                GalleryI18n.format('compute.lan.add_failed', { reason: err.message || 'error' }),
                'error',
            );
        } finally {
            if (submitBtn) submitBtn.disabled = false;
        }
    },
    getNodeConfig(node) {
        if (this.policy && this.policy.node_configs && this.policy.node_configs[node.node_id]) {
            return this.policy.node_configs[node.node_id];
        }
        return node.node_config || { cpu_threads: 0, gpu_ids: null, max_concurrency: 0 };
    },
    formatHardware(node) {
        const summary = node.summary || {};
        const ncfg = this.getNodeConfig(node);
        const parts = [];
        if (summary.cpu_count) {
            const cpuQuota = Number(ncfg.cpu_threads) > 0 ? ` (${ncfg.cpu_threads}T)` : '';
            parts.push(`${summary.cpu_count}C CPU${cpuQuota}`);
        }
        const gpus = Array.isArray(summary.gpus) ? summary.gpus : [];
        const labels = Array.isArray(summary.gpu_labels) ? summary.gpu_labels : [];
        if (Array.isArray(ncfg.gpu_ids) && ncfg.gpu_ids.length === 0) {
            parts.push(GalleryI18n.t('compute.node_cfg.cpu_only_tag', 'CPU Only'));
        } else if (gpus.length > 3) {
            const activeIds = Array.isArray(ncfg.gpu_ids) ? ncfg.gpu_ids : gpus.map((g) => g.id);
            const sample = gpus[0] ? gpus[0].name : 'GPU';
            parts.push(`${activeIds.length}/${gpus.length}× ${sample} [${activeIds.join(',')}]`);
        } else if (labels.length) {
            const suffix = Array.isArray(ncfg.gpu_ids) ? ` [${ncfg.gpu_ids.join(',')}]` : '';
            parts.push(labels.join(' + ') + suffix);
        } else {
            const caps = node.capabilities || {};
            const gpuIds = caps.gpu_ids || caps.usable_gpu_ids || [];
            if (Array.isArray(gpuIds) && gpuIds.length) parts.push(`GPU ${gpuIds.join(', ')}`);
        }
        return parts.join(' | ') || '-';
    },
    buildNodeConfigRow(node) {
        const summary = node.summary || {};
        const gpus = Array.isArray(summary.gpus) ? summary.gpus : [];
        const ncfg = this.getNodeConfig(node);
        const row = document.createElement('tr');
        row.className = 'compute-node-config-row';
        const td = document.createElement('td');
        td.colSpan = 9;
        const box = document.createElement('div');
        box.className = 'compute-node-config-box';

        const head = document.createElement('div');
        head.className = 'compute-node-config-head';
        const title = document.createElement('strong');
        title.textContent = GalleryI18n.format('compute.node_cfg.title', { node: node.node_id });
        head.appendChild(title);
        box.appendChild(head);

        const inputs = document.createElement('div');
        inputs.className = 'compute-node-config-inputs';

        const cpuLabel = document.createElement('label');
        cpuLabel.className = 'compute-tuning-field';
        const cpuSpan = document.createElement('span');
        cpuSpan.textContent = GalleryI18n.t('compute.node_cfg.cpu_threads');
        const cpuInput = document.createElement('input');
        cpuInput.type = 'number';
        cpuInput.min = '0';
        cpuInput.max = '128';
        cpuInput.value = String(Number(ncfg.cpu_threads) || 0);
        cpuLabel.appendChild(cpuSpan);
        cpuLabel.appendChild(cpuInput);

        const concLabel = document.createElement('label');
        concLabel.className = 'compute-tuning-field';
        const concSpan = document.createElement('span');
        concSpan.textContent = GalleryI18n.t('compute.node_cfg.max_concurrency');
        const concInput = document.createElement('input');
        concInput.type = 'number';
        concInput.min = '0';
        concInput.max = '64';
        concInput.value = String(Number(ncfg.max_concurrency) || 0);
        concLabel.appendChild(concSpan);
        concLabel.appendChild(concInput);

        const manualLabel = document.createElement('label');
        manualLabel.className = 'compute-tuning-field';
        const manualSpan = document.createElement('span');
        manualSpan.textContent = GalleryI18n.t('compute.node_cfg.manual_gpus');
        const manualInput = document.createElement('input');
        manualInput.type = 'text';
        manualInput.placeholder = GalleryI18n.t('compute.policy.gpu_ids_placeholder');
        manualInput.value = Array.isArray(ncfg.gpu_ids) ? ncfg.gpu_ids.join(',') : '';
        manualLabel.appendChild(manualSpan);
        manualLabel.appendChild(manualInput);

        inputs.appendChild(cpuLabel);
        inputs.appendChild(concLabel);
        inputs.appendChild(manualLabel);
        box.appendChild(inputs);

        const gpuLabel = document.createElement('div');
        gpuLabel.className = 'compute-workloads-head';
        gpuLabel.textContent = GalleryI18n.t('compute.node_cfg.gpus_label');
        box.appendChild(gpuLabel);

        const gpuCheckboxes = [];
        let cpuOnlySelected = Array.isArray(ncfg.gpu_ids) && ncfg.gpu_ids.length === 0;
        const syncManualFromChecks = () => {
            if (!gpuCheckboxes.length) return;
            const checkedIds = gpuCheckboxes.filter((cb) => cb.checked).map((cb) => parseInt(cb.value, 10));
            cpuOnlySelected = checkedIds.length === 0;
            manualInput.value = checkedIds.length === gpuCheckboxes.length ? '' : checkedIds.join(',');
        };

        if (gpus.length) {
            const gpuGrid = document.createElement('div');
            gpuGrid.className = 'compute-node-gpu-grid';
            const allowedSet = Array.isArray(ncfg.gpu_ids) ? new Set(ncfg.gpu_ids.map(Number)) : null;
            gpus.forEach((gpu) => {
                const chip = document.createElement('label');
                chip.className = 'compute-node-gpu-chip';
                const cb = document.createElement('input');
                cb.type = 'checkbox';
                cb.value = String(gpu.id);
                cb.dataset.gpuId = String(gpu.id);
                cb.checked = allowedSet === null ? true : allowedSet.has(Number(gpu.id));
                cb.addEventListener('change', syncManualFromChecks);
                const txt = document.createElement('span');
                const mem = gpu.total_memory_mb ? ` (${gpu.total_memory_mb} MB)` : '';
                txt.textContent = GalleryI18n.format('compute.node_cfg.gpu_chip', {
                    id: gpu.id,
                    name: gpu.name || 'CUDA',
                    mem,
                });
                chip.appendChild(cb);
                chip.appendChild(txt);
                gpuGrid.appendChild(chip);
                gpuCheckboxes.push(cb);
            });
            box.appendChild(gpuGrid);
        } else {
            const emptyHint = document.createElement('div');
            emptyHint.className = 'compute-workloads-head';
            emptyHint.textContent = GalleryI18n.t('compute.node_cfg.no_gpus_detected');
            box.appendChild(emptyHint);
        }

        manualInput.addEventListener('input', () => {
            const raw = manualInput.value.trim();
            if (!raw) {
                cpuOnlySelected = false;
                gpuCheckboxes.forEach((cb) => { cb.checked = true; });
                return;
            }
            const parsed = this.parseGpuIdsText(raw);
            if (parsed) {
                cpuOnlySelected = parsed.length === 0;
                const set = new Set(parsed);
                gpuCheckboxes.forEach((cb) => { cb.checked = set.has(parseInt(cb.value, 10)); });
            }
        });

        const actions = document.createElement('div');
        actions.className = 'compute-node-config-actions';

        if (gpus.length) {
            const allBtn = document.createElement('button');
            allBtn.type = 'button';
            allBtn.textContent = GalleryI18n.t('compute.node_cfg.select_all_gpus');
            allBtn.addEventListener('click', () => {
                cpuOnlySelected = false;
                gpuCheckboxes.forEach((cb) => { cb.checked = true; });
                manualInput.value = '';
            });
            const noneBtn = document.createElement('button');
            noneBtn.type = 'button';
            noneBtn.textContent = GalleryI18n.t('compute.node_cfg.cpu_only_mode');
            noneBtn.addEventListener('click', () => {
                cpuOnlySelected = true;
                gpuCheckboxes.forEach((cb) => { cb.checked = false; });
                manualInput.value = '';
            });
            actions.appendChild(allBtn);
            actions.appendChild(noneBtn);
        }

        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.textContent = GalleryI18n.t('compute.node_cfg.save');
        saveBtn.addEventListener('click', () => {
            const cpuThreads = Math.max(0, Math.min(128, parseInt(cpuInput.value, 10) || 0));
            const maxConc = Math.max(0, Math.min(64, parseInt(concInput.value, 10) || 0));
            let gpuIdsVal = null;
            const manualRaw = manualInput.value.trim();
            if (manualRaw) {
                const parsed = this.parseGpuIdsText(manualRaw);
                if (!parsed) {
                    this.setStatus(GalleryI18n.t('compute.policy.invalid_gpu_ids'), 'error');
                    return;
                }
                gpuIdsVal = parsed;
            } else if (gpuCheckboxes.length) {
                const checked = gpuCheckboxes.filter((cb) => cb.checked).map((cb) => parseInt(cb.value, 10));
                if (checked.length === 0 || cpuOnlySelected) {
                    gpuIdsVal = [];
                } else if (checked.length < gpuCheckboxes.length) {
                    gpuIdsVal = checked;
                } else {
                    gpuIdsVal = null;
                }
            }
            this.saveNodeConfig(
                node.node_id,
                { cpu_threads: cpuThreads, max_concurrency: maxConc, gpu_ids: gpuIdsVal },
                saveBtn,
            );
        });

        const resetBtn = document.createElement('button');
        resetBtn.type = 'button';
        resetBtn.textContent = GalleryI18n.t('compute.node_cfg.reset');
        resetBtn.addEventListener('click', () => {
            this.saveNodeConfig(node.node_id, null, resetBtn);
        });

        actions.appendChild(saveBtn);
        actions.appendChild(resetBtn);
        box.appendChild(actions);
        td.appendChild(box);
        row.appendChild(td);
        return row;
    },
    render(nodes, { preserveStatus = false } = {}) {
        const body = document.getElementById('compute-nodes-body');
        if (!body) return;
        this.nodes = nodes;
        this.hasLoaded = true;
        if (this.policy) {
            this.renderPolicy(this.policy);
        }
        body.replaceChildren();
        if (!nodes.length) {
            if (!preserveStatus) {
                this.setStatus(GalleryI18n.t('compute.empty', 'No compute nodes are paired'), 'empty');
            }
            return;
        }
        nodes.forEach((node) => {
            const summary = node.summary || {};
            const capabilities = node.capabilities || {};
            const scopes = Array.isArray(summary.workloads) && summary.workloads.length
                ? summary.workloads
                : (capabilities.workload_config_hashes
                    ? Object.keys(capabilities.workload_config_hashes).sort()
                    : []);
            const row = document.createElement('tr');
            this.cell(row, node.node_id, 'compute-node-name');
            const stateBase = GalleryI18n.t(node.enabled ? 'compute.state.enabled' : 'compute.state.disabled');
            const latencyText = (node.enabled && typeof node.last_probe_latency_ms === 'number' && Number.isFinite(node.last_probe_latency_ms))
                ? `${stateBase} · ${node.last_probe_latency_ms}ms`
                : stateBase;
            this.cell(
                row,
                latencyText,
                node.enabled ? 'compute-state-enabled' : 'compute-state-disabled',
            );
            this.cell(row, summary.worker_role || node.worker_role || '-', 'compute-node-role');
            this.cell(row, node.endpoint, 'compute-node-endpoint');
            this.cell(row, this.formatHardware(node));
            this.cell(row, node.load ?? 0);
            this.cell(row, scopes.join(', '));
            this.cell(row, node.last_error, node.last_error ? 'compute-node-error' : '');

            const action = this.cell(row, '');
            const actionWrap = document.createElement('div');
            actionWrap.className = 'compute-row-actions';

            const cfgBtn = document.createElement('button');
            cfgBtn.type = 'button';
            cfgBtn.dataset.node = node.node_id;
            cfgBtn.dataset.action = 'configure';
            cfgBtn.textContent = GalleryI18n.t('compute.action.configure');
            cfgBtn.addEventListener('click', () => {
                if (this.expandedNodeConfigs.has(node.node_id)) {
                    this.expandedNodeConfigs.delete(node.node_id);
                } else {
                    this.expandedNodeConfigs.add(node.node_id);
                }
                this.render(this.nodes, { preserveStatus: true });
            });

            const probeBtn = document.createElement('button');
            probeBtn.type = 'button';
            probeBtn.dataset.node = node.node_id;
            probeBtn.dataset.action = 'probe';
            probeBtn.textContent = GalleryI18n.t('compute.action.probe');
            probeBtn.addEventListener('click', () => this.probeNode(probeBtn));

            const toggleBtn = document.createElement('button');
            toggleBtn.type = 'button';
            toggleBtn.dataset.node = node.node_id;
            toggleBtn.dataset.action = node.enabled ? 'disable' : 'enable';
            toggleBtn.textContent = GalleryI18n.t(node.enabled ? 'compute.action.disable' : 'compute.action.enable');
            toggleBtn.addEventListener('click', () => this.changeState(toggleBtn));

            const removeBtn = document.createElement('button');
            removeBtn.type = 'button';
            removeBtn.className = 'compute-btn-danger';
            removeBtn.dataset.node = node.node_id;
            removeBtn.dataset.action = 'remove';
            removeBtn.textContent = GalleryI18n.t('compute.action.remove');
            removeBtn.addEventListener('click', () => this.removeNode(removeBtn));

            actionWrap.appendChild(cfgBtn);
            actionWrap.appendChild(probeBtn);
            actionWrap.appendChild(toggleBtn);
            actionWrap.appendChild(removeBtn);
            action.replaceChildren(actionWrap);
            body.appendChild(row);
            if (this.expandedNodeConfigs.has(node.node_id)) {
                body.appendChild(this.buildNodeConfigRow(node));
            }
        });
        if (!preserveStatus) {
            this.setStatus(GalleryI18n.format('compute.count', { count: nodes.length }), 'ready');
        }
    },
    async refresh({ preserveStatus = false } = {}) {
        if (!preserveStatus) {
            this.setStatus(GalleryI18n.t('compute.loading', 'Loading compute nodes'), 'loading');
        }
        try {
            const response = await fetch('/api/compute/nodes');
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const nodes = await response.json();
            if (!Array.isArray(nodes)) throw new Error('Invalid node response');
            this.render(nodes, { preserveStatus });
        } catch (_error) {
            this.setStatus(GalleryI18n.t('compute.load_failed', 'Unable to load compute nodes'), 'error');
        }
    },
    async probeNode(button) {
        const nodeId = button.dataset.node;
        button.disabled = true;
        this.setStatus(GalleryI18n.format('compute.probing', { node: nodeId }), 'loading');
        try {
            const response = await fetch(`/api/compute/nodes/${encodeURIComponent(nodeId)}/probe`, {
                method: 'POST',
                headers: { 'X-Requested-With': 'XMLHttpRequest' },
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
            if (data.online) {
                this.setStatus(
                    GalleryI18n.format('compute.probe_ok', { node: nodeId, ms: data.latency_ms ?? 0 }),
                    'ready',
                );
            } else {
                this.setStatus(
                    GalleryI18n.format('compute.probe_failed', { node: nodeId, reason: data.error || 'offline' }),
                    'error',
                );
            }
            await this.refresh({ preserveStatus: true });
        } catch (err) {
            this.setStatus(
                GalleryI18n.format('compute.probe_failed', { node: nodeId, reason: err.message || 'error' }),
                'error',
            );
        } finally {
            button.disabled = false;
        }
    },
    async changeState(button) {
        const action = button.dataset.action;
        const nodeId = button.dataset.node;
        button.disabled = true;
        this.setStatus(GalleryI18n.format(
            action === 'enable' ? 'compute.enabling' : 'compute.disabling',
            { node: nodeId },
        ), 'loading');
        try {
            const response = await fetch(`/api/compute/nodes/${encodeURIComponent(nodeId)}/${action}`, {
                method: 'POST',
                headers: { 'X-Requested-With': 'XMLHttpRequest' },
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            await this.refresh();
        } catch (_error) {
            button.disabled = false;
            this.setStatus(GalleryI18n.format(
                action === 'enable' ? 'compute.enable_failed' : 'compute.disable_failed',
                { node: nodeId },
            ), 'error');
        }
    },
    async removeNode(button) {
        const nodeId = button.dataset.node;
        if (typeof window !== 'undefined' && typeof window.confirm === 'function') {
            if (!window.confirm(GalleryI18n.format('compute.remove_confirm', { node: nodeId }))) {
                return;
            }
        }
        button.disabled = true;
        this.setStatus(GalleryI18n.format('compute.removing', { node: nodeId }), 'loading');
        try {
            const response = await fetch(`/api/compute/nodes/${encodeURIComponent(nodeId)}`, {
                method: 'DELETE',
                headers: { 'X-Requested-With': 'XMLHttpRequest' },
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            this.expandedNodeConfigs.delete(nodeId);
            this.setStatus(GalleryI18n.format('compute.removed', { node: nodeId }), 'ready');
            await this.refresh();
        } catch (_err) {
            button.disabled = false;
            this.setStatus(GalleryI18n.format('compute.remove_failed', { node: nodeId }), 'error');
        }
    },
    async createPairing(button) {
        button.disabled = true;
        this.setStatus(GalleryI18n.t('compute.pairing_creating'), 'loading');
        try {
            const response = await fetch('/api/compute/pairing', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'XMLHttpRequest',
                },
                body: '{}',
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const packageData = await response.json();
            const blob = new Blob([JSON.stringify(packageData, null, 2) + '\n'], {
                type: 'application/json',
            });
            const link = document.createElement('a');
            const objectUrl = URL.createObjectURL(blob);
            link.href = objectUrl;
            link.download = `gallery-${Date.now()}.gallerypair`;
            link.click();
            URL.revokeObjectURL(objectUrl);
            this.setStatus(GalleryI18n.t('compute.pairing_created'), 'ready');
        } catch (_error) {
            this.setStatus(GalleryI18n.t('compute.pairing_failed'), 'error');
        } finally {
            button.disabled = false;
        }
    },
    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const toggle = document.getElementById('compute-nodes-toggle');
        const refresh = document.getElementById('compute-nodes-refresh');
        const createPairing = document.getElementById('compute-pairing-create');
        const policyForm = document.getElementById('compute-policy-form');
        const lanForm = document.getElementById('compute-lan-form');
        const advToggle = document.getElementById('compute-workloads-advanced-toggle');
        const home = document.getElementById('btn-home');
        if (toggle) toggle.addEventListener('click', () => {
            const page = document.getElementById('compute-nodes-page');
            this.setOpen(Boolean(page && page.hidden));
        });
        if (refresh) refresh.addEventListener('click', () => this.refresh());
        if (createPairing) createPairing.addEventListener('click', () => this.createPairing(createPairing));
        if (policyForm) policyForm.addEventListener('submit', (e) => this.savePolicy(e));
        if (lanForm) lanForm.addEventListener('submit', (e) => this.addLanNode(e));
        if (advToggle) advToggle.addEventListener('click', () => {
            this.advancedOpen = !this.advancedOpen;
            if (this.policy) this.renderPolicy(this.policy);
            else this.updateAdvancedToggleLabel();
        });
        if (home) home.addEventListener('click', () => this.setOpen(false));
        window.addEventListener('gallery:locale-changed', () => {
            if (this.policy) this.renderPolicy(this.policy);
            if (this.hasLoaded) this.render(this.nodes);
        });
    },
};
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => ComputeNodes.init()));
