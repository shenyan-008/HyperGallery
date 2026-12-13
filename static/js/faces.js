/**
 * AISmart Gallery - 人脸识别模块
 * 侧边栏人物列表 + 批量扫描 + 查看器人脸框 + 手动编辑
 */

const Faces = {
    _activePersonId: null,
    _scanReceipt: null,
    _scanSubmission: null,
    _scanPolling: null,
    _reclusterReceipt: null,
    _reclusterPolling: null,
    _showHidden: false,
    _personsPage: 1,
    _personsPageSize: 100,
    _personRequestSeq: 0,
    _viewerFacesRequestSeq: 0,
    _viewerFileId: null,

    _notifyError(message) {
        const text = String(message || GalleryI18n.t('common.failed'));
        if (typeof App !== 'undefined' && typeof App._showToast === 'function') {
            App._showToast(text, 'error');
        } else if (typeof alert === 'function') {
            alert(text);
        }
    },

    async _extractErrorMessage(resp, fallback) {
        try {
            const payload = await resp.json();
            if (payload && (payload.detail || payload.message || payload.error)) {
                return String(payload.detail || payload.message || payload.error);
            }
        } catch (_) { /* ignore non-JSON error body */ }
        return fallback || `HTTP ${resp ? resp.status : ''}`.trim();
    },

    // ──────── 初始化 ────────

    init() {
        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const canPersons = typeof GuestAccess === 'undefined' || GuestAccess.canArea('persons');
        if (canPersons) this.loadPersons();
        if (!isGuest) {
            this._bindScanPanel();
            this._bindShowHiddenToggle();
        }
        window.addEventListener('gallery:locale-changed', () => {
            this._hideContextMenu();
            this._closePersonPicker();
            if (!isGuest) this._updateHiddenToggleTitle();
            if (canPersons) this.loadPersons(this._personsPage);
            if (!isGuest) {
                const startButton = document.getElementById('fs-btn-start');
                if (startButton && !startButton.disabled) {
                    startButton.textContent = GalleryI18n.t('common.resume');
                }
                const reclusterButton = document.getElementById('fs-btn-recluster');
                if (reclusterButton && !reclusterButton.disabled) {
                    reclusterButton.textContent = GalleryI18n.t('faces.recluster');
                }
            }
        });
    },

    // ──────── 侧边栏人物列表 ────────

    async loadPersons(page = 1, append = false, query = '') {
        const container = document.getElementById('persons-list');
        if (!container) return;

        try {
            const params = new URLSearchParams({
                show_hidden: this._showHidden ? '1' : '0', page: String(page),
                page_size: String(this._personsPageSize), q: query,
            });
            const resp = await fetch(`/api/faces/persons?${params}`);
            const payload = await resp.json();
            const persons = payload.items || [];

            if (!append) container.innerHTML = '';
            if (!persons || !persons.length) {
                const msg = this._showHidden
                    ? GalleryI18n.t('faces.no_hidden_people')
                    : GalleryI18n.t('faces.empty_scan_first');
                container.innerHTML = `<div class="person-item" style="color:var(--text-muted)">${msg}</div>`;
                return;
            }

            for (const person of persons) {
                const item = document.createElement('div');
                item.className = 'person-item';
                item.dataset.personId = person.id;
                if (person.is_hidden) item.style.opacity = '0.45';

                // 头像
                if (person.cover_face_id) {
                    const img = document.createElement('img');
                    img.className = 'person-avatar';
                    img.loading = 'lazy';
                    img.decoding = 'async';
                    img.src = `/api/faces/crop/${person.cover_face_id}`;
                    img.alt = person.name;
                    img.onerror = function () { this.style.display = 'none'; };
                    item.appendChild(img);
                } else {
                    const ph = document.createElement('div');
                    ph.className = 'person-avatar-placeholder';
                    ph.textContent = '👤';
                    item.appendChild(ph);
                }

                // 名字
                const nameEl = document.createElement('span');
                nameEl.className = 'person-name';
                nameEl.textContent = person.name;
                item.appendChild(nameEl);

                // 数量
                const countEl = document.createElement('span');
                countEl.className = 'person-count';
                countEl.textContent = `(${person.file_count ?? person.face_count ?? 0})`;
                item.appendChild(countEl);

                // 单击：显示该人物的照片（延迟触发，避免和双击冲突）
                let _clickTimer = null;
                item.addEventListener('click', (e) => {
                    e.stopPropagation();
                    if (_clickTimer) return; // 防抖
                    _clickTimer = setTimeout(() => {
                        _clickTimer = null;
                        if (this._activePersonId === person.id) {
                            this._returnToAll();
                            return;
                        }
                        this._activePersonId = person.id;
                        this._clearOtherViewsForPerson();
                        this._clearActive();
                        item.classList.add('active');
                        this._loadPersonFiles(person.id);
                    }, 250);
                });

                const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
                if (!isGuest) {
                    // 双击：重命名
                    item.addEventListener('dblclick', (e) => {
                        e.stopPropagation();
                        if (_clickTimer) { clearTimeout(_clickTimer); _clickTimer = null; }
                        this._renamePerson(person, item);
                    });

                    // 右键菜单
                    item.addEventListener('contextmenu', (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        this._showContextMenu(e, person, item);
                    });
                }

                container.appendChild(item);
            }
            this._personsPage = page;
            if (page < payload.pages) {
                const more = document.createElement('button');
                more.className = 'person-load-more';
                more.textContent = GalleryI18n.format('faces.load_more', {
                    shown: Math.min(page * payload.page_size, payload.total),
                    total: payload.total,
                });
                more.addEventListener('click', () => {
                    more.remove();
                    this.loadPersons(page + 1, true, query);
                });
                container.appendChild(more);
            }
        } catch (e) {
            console.error('加载人物列表失败:', e);
        }
    },

    async _loadPersonFiles(personId, page = 1) {
        const requestId = ++this._personRequestSeq;
        App._galleryRequestSeq += 1;
        App._personPageOverride = (nextPage) => this._loadPersonFiles(personId, nextPage);
        // 时间线联动：人物视图的时间分布（接口缓存，异步刷新）
        if (typeof Timeline !== 'undefined' && page === 1) Timeline.load({person_id: personId});
        try {
            const pageSize = App.state.perPage || 200;
            const resp = await fetch(`/api/faces/persons/${personId}?page=${page}&page_size=${pageSize}`);
            const data = await resp.json();
            if (requestId !== this._personRequestSeq || this._activePersonId !== personId) return;
            if (data.files) {
                App.state.currentPage = data.page;
                App.state.totalFiles = data.total;
                App.state.totalPages = data.pages;
                const loading = document.getElementById('gallery-loading');
                const empty = document.getElementById('gallery-empty');
                if (loading) loading.style.display = 'none';
                if (empty) empty.style.display = data.files.length ? 'none' : 'flex';
                // 人物页为分页视图：保持服务端顺序，避免按日期重排造成跨页不一致。
                Gallery.renderFiles(data.files, { groupByDate: false });
                Pagination.update(data.page, data.pages, data.total);
            }
        } catch (e) {
            if (requestId === this._personRequestSeq) {
                console.error('加载人物照片失败:', e);
            }
        }
    },

    _clearOtherViewsForPerson() {
        if (typeof App !== 'undefined') {
            App._customViewOverride = null;
            App.state.searchActive = false;
            App.state.searchType = '';
            App.state.searchQuery = '';
        }
        if (typeof Sidebar !== 'undefined') {
            Sidebar._activeTagId = null;
            Sidebar._activeTagKey = null;
            Sidebar._favoritesActive = false;
            if (Sidebar._tagFilterActive && typeof Sidebar._restoreFileTree === 'function') {
                Sidebar._restoreFileTree();
            } else {
                Sidebar._tagFilterActive = false;
            }
            if (typeof Sidebar._clearActiveNodes === 'function') {
                Sidebar._clearActiveNodes();
            }
        }
        if (typeof Timeline !== 'undefined' && typeof Timeline.clearSelection === 'function') {
            Timeline.clearSelection();
        }
        const colorToolbar = document.getElementById('color-toolbar');
        if (colorToolbar) colorToolbar.style.display = 'none';
    },

    _clearActive() {
        document.querySelectorAll('#persons-list .person-item.active').forEach(el => {
            el.classList.remove('active');
        });
    },

    _returnToAll() {
        this._personRequestSeq += 1;
        this._activePersonId = null;
        App._personPageOverride = null;
        this._clearActive();
        App.state.currentFolder = '';
        App.state.searchActive = false;
        App._timelineFolder = null;
        App._timelineViewKey = null;
        App.loadGallery();
    },

    // ──────── 右键菜单 ────────

    _showContextMenu(e, person, itemEl) {
        this._hideContextMenu();

        const menu = document.createElement('div');
        menu.className = 'person-context-menu';
        menu.id = 'person-context-menu';

        // 重命名
        const renameBtn = document.createElement('div');
        renameBtn.className = 'person-context-item';
        renameBtn.textContent = GalleryI18n.t('faces.rename');
        renameBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideContextMenu();
            this._renamePerson(person, itemEl);
        });

        // 合并到...
        const mergeBtn = document.createElement('div');
        mergeBtn.className = 'person-context-item';
        mergeBtn.textContent = GalleryI18n.t('faces.merge_into');
        mergeBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideContextMenu();
            this._showMergePicker(person);
        });

        // 隐藏/显示
        const hideBtn = document.createElement('div');
        hideBtn.className = 'person-context-item';
        hideBtn.textContent = GalleryI18n.t(
            person.is_hidden ? 'faces.unhide' : 'faces.hide',
        );
        hideBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideContextMenu();
            this._toggleHidden(person, itemEl);
        });

        // 删除
        const deleteBtn = document.createElement('div');
        deleteBtn.className = 'person-context-item danger';
        deleteBtn.textContent = GalleryI18n.t('faces.delete_person');
        deleteBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideContextMenu();
            this._deletePerson(person, itemEl);
        });

        menu.appendChild(renameBtn);
        menu.appendChild(mergeBtn);
        menu.appendChild(hideBtn);
        menu.appendChild(deleteBtn);
        document.body.appendChild(menu);

        // 定位
        let x = e.clientX, y = e.clientY;
        const rect = menu.getBoundingClientRect();
        if (x + rect.width > window.innerWidth) x = window.innerWidth - rect.width - 4;
        if (y + rect.height > window.innerHeight) y = window.innerHeight - rect.height - 4;
        menu.style.left = `${x}px`;
        menu.style.top = `${y}px`;

        setTimeout(() => {
            document.addEventListener('click', () => this._hideContextMenu(), { once: true });
        }, 0);
    },

    _hideContextMenu() {
        const m = document.getElementById('person-context-menu');
        if (m) m.remove();
    },

    async _renamePerson(person, itemEl) {
        const nameEl = itemEl.querySelector('.person-name');
        const oldName = person.name;
        const input = document.createElement('input');
        input.type = 'text';
        input.className = 'person-rename-input';
        input.value = oldName;

        nameEl.textContent = '';
        nameEl.appendChild(input);
        input.focus();
        input.select();

        const doRename = async () => {
            const newName = input.value.trim();
            if (!newName || newName === oldName) {
                nameEl.textContent = oldName;
                return;
            }
            try {
                const resp = await apiFetch(`/api/faces/persons/${person.id}`, {
                    method: 'PUT',
                    body: JSON.stringify({ name: newName }),
                });
                if (resp.ok) {
                    const data = await resp.json();
                    person.name = data.name;
                    nameEl.textContent = data.name;
                } else {
                    nameEl.textContent = oldName;
                    const errMsg = await this._extractErrorMessage(resp, GalleryI18n.t('common.failed'));
                    this._notifyError(errMsg);
                }
            } catch (e) {
                nameEl.textContent = oldName;
                this._notifyError(e.message || GalleryI18n.t('common.failed'));
            }
        };

        let committed = false;
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') { e.preventDefault(); committed = true; doRename(); }
            else if (e.key === 'Escape') { committed = true; nameEl.textContent = oldName; }
        });
        input.addEventListener('blur', () => {
            if (!committed) { committed = true; doRename(); }
        });
    },

    async _deletePerson(person, itemEl) {
        if (!confirm(GalleryI18n.format('faces.delete_person_confirm', {
            name: person.name,
        }))) return;
        try {
            const resp = await apiFetch(`/api/faces/persons/${person.id}`, { method: 'DELETE' });
            if (resp.ok) {
                itemEl.remove();
                if (this._activePersonId === person.id) {
                    this._returnToAll();
                }
            }
        } catch (e) {
            console.error('删除人物失败:', e);
        }
    },

    async _toggleHidden(person, itemEl) {
        try {
            const resp = await apiFetch(`/api/faces/persons/${person.id}/toggle-hidden`, {
                method: 'POST',
            });
            if (resp.ok) {
                const data = await resp.json();
                // 如果当前不显示隐藏列表，直接移除该项
                if (!this._showHidden && data.is_hidden) {
                    itemEl.remove();
                } else {
                    // 刷新列表
                    this.loadPersons();
                }
            }
        } catch (e) {
            console.error('切换隐藏状态失败:', e);
        }
    },

    _bindShowHiddenToggle() {
        // 在人物侧边栏标题旁添加"显示隐藏"切换按钮
        const header = document.querySelector('#sidebar-persons .sidebar-header');
        if (!header) return;

        const btn = document.createElement('span');
        btn.id = 'persons-toggle-hidden';
        btn.className = 'persons-toggle-hidden-btn';
        btn.title = GalleryI18n.t('faces.toggle_hidden');
        btn.textContent = '👁';
        btn.style.cssText = 'margin-left:auto; cursor:pointer; font-size:14px; opacity:0.5; transition:opacity 0.2s;';

        btn.addEventListener('click', (e) => {
            e.stopPropagation(); // 防止触发 sidebar-toggle
            this._showHidden = !this._showHidden;
            btn.style.opacity = this._showHidden ? '1' : '0.5';
            this._updateHiddenToggleTitle();
            this.loadPersons();
        });

        header.style.display = 'flex';
        header.style.alignItems = 'center';
        header.appendChild(btn);
    },

    _updateHiddenToggleTitle() {
        const button = document.getElementById('persons-toggle-hidden');
        if (button) {
            button.title = GalleryI18n.t(
                this._showHidden ? 'faces.hide_hidden_people' : 'faces.show_hidden_people',
            );
        }
    },

    // ──────── 合并人物 ────────

    async _showMergePicker(sourcePerson) {
        this._closePersonPicker();

        // 获取人物列表
        let persons;
        try {
            const resp = await fetch('/api/faces/persons?page_size=200');
            persons = (await resp.json()).items || [];
        } catch (e) {
            console.error('获取人物列表失败:', e);
            return;
        }

        // 排除自己
        persons = persons.filter(p => p.id !== sourcePerson.id);
        if (!persons.length) {
            alert(GalleryI18n.t('faces.no_merge_targets'));
            return;
        }

        this._buildPersonPickerPanel(
            GalleryI18n.format('faces.merge_picker_title', {
                name: sourcePerson.name,
            }),
            persons,
            async (targetPerson) => {
                if (!confirm(GalleryI18n.format('faces.merge_confirm', {
                    source: sourcePerson.name,
                    target: targetPerson.name,
                }))) return;
                try {
                    const resp = await apiFetch('/api/faces/merge', {
                        method: 'POST',
                        body: JSON.stringify({ keep_id: targetPerson.id, merge_id: sourcePerson.id }),
                    });
                    if (resp.ok) {
                        this._closePersonPicker();
                        this.loadPersons();
                    } else {
                        const errMsg = await this._extractErrorMessage(resp, GalleryI18n.t('faces.merge_failed'));
                        this._notifyError(errMsg);
                    }
                } catch (e) {
                    console.error('合并人物失败:', e);
                    this._notifyError(GalleryI18n.format('faces.merge_failed_message', {
                        message: e.message,
                    }));
                }
            },
            async (query) => {
                const resp = await fetch(`/api/faces/persons?page_size=200&exclude_id=${sourcePerson.id}&q=${encodeURIComponent(query)}`);
                return (await resp.json()).items || [];
            }
        );
    },

    // ──────── 批量扫描面板 ────────

    _bindScanPanel() {
        const btnOpen = document.getElementById('btn-face-scan');
        const panel = document.getElementById('face-scan-panel');
        const btnClose = document.getElementById('face-scan-close');
        const btnStart = document.getElementById('fs-btn-start');
        const btnCancel = document.getElementById('fs-btn-cancel');
        const btnFullRebuild = document.getElementById('fs-btn-full-rebuild');

        if (!btnOpen || !panel) return;

        btnOpen.addEventListener('click', async () => {
            // 切换面板显示（与 AI 描述/批量打标行为一致）
            if (panel.style.display === 'flex') {
                this._stopScanPolling();
                this._stopReclusterPolling();
                FloatingPanelStack.hide(panel);
                return;
            }
            if (!FloatingPanelStack.show(panel)) return;
            // 加载统计
            try {
                const resp = await fetch('/api/faces/stats');
                const stats = await resp.json();
                document.getElementById('fs-total-files').textContent = stats.total_images || 0;
                document.getElementById('fs-already-done').textContent = stats.scanned_images || 0;
                document.getElementById('fs-pending').textContent = stats.pending_images || 0;
            } catch (e) { }
            // 加载聚类参数
            try {
                const resp = await apiFetch('/api/faces/config');
                const cfg = await resp.json();
                this._setSlider('fs-cluster-thresh', cfg.cluster_thresh);
                this._setSlider('fs-match-thresh', cfg.match_thresh);
                this._setSlider('fs-min-samples', cfg.min_samples);
            } catch (e) { }
            this._restoreScanStatus();
        });

        // 滑块实时更新数值显示
        this._bindSlider('fs-cluster-thresh');
        this._bindSlider('fs-match-thresh');
        this._bindSlider('fs-min-samples');

        if (btnClose) btnClose.addEventListener('click', () => {
            this._stopScanPolling();
            this._stopReclusterPolling();
            FloatingPanelStack.hide(panel);
        });

        if (btnStart) btnStart.addEventListener('click', () => this._startScan());
        if (btnStart) btnStart.textContent = GalleryI18n.t('common.resume');
        if (btnCancel) btnCancel.addEventListener('click', () => this._cancelScan());
        if (btnFullRebuild) btnFullRebuild.addEventListener('click', () => this._startFullFaceRebuild());

        // 重新聚类按钮
        const btnRecluster = document.getElementById('fs-btn-recluster');
        if (btnRecluster) {
            btnRecluster.addEventListener('click', async () => {
                if (!confirm(GalleryI18n.t('faces.recluster_confirm'))) return;

                btnRecluster.disabled = true;
                btnRecluster.textContent = GalleryI18n.t('faces.reclustering');
                const currentEl = document.getElementById('fs-current');
                if (currentEl) {
                    currentEl.textContent = GalleryI18n.t('faces.saving_and_reclustering');
                }

                let pollingStarted = false;
                try {
                    // 先保存参数
                    const cfgResp = await apiFetch('/api/faces/config', {
                        method: 'PUT',
                        body: JSON.stringify({
                            cluster_thresh: parseFloat(document.getElementById('fs-cluster-thresh').value),
                            match_thresh: parseFloat(document.getElementById('fs-match-thresh').value),
                            min_samples: parseInt(document.getElementById('fs-min-samples').value),
                        }),
                    });
                    if (!cfgResp.ok) {
                        const errMsg = await this._extractErrorMessage(cfgResp, `HTTP ${cfgResp.status}`);
                        throw new Error(errMsg);
                    }

                    if (currentEl) {
                        currentEl.textContent = GalleryI18n.t('faces.saved_reclustering');
                    }

                    // 再重新聚类
                    const resp = await apiFetch('/api/cli/tasks/recluster/start', { method: 'POST' });
                    let data = {};
                    try { data = await resp.json(); } catch (_) { data = {}; }
                    if (!resp.ok || (data.status !== 'started' && data.status !== 'already_running')) {
                        const errMsg = data.detail || data.message || data.status || `HTTP ${resp.status}`;
                        if (currentEl) {
                            currentEl.textContent = GalleryI18n.format('faces.recluster_submit_failed', {
                                message: errMsg,
                            });
                        }
                        this._notifyError(errMsg);
                        return;
                    }
                    if (currentEl) {
                        currentEl.textContent = GalleryI18n.t('faces.recluster_submitted');
                    }
                    this._reclusterReceipt = typeof CliTaskReceipt !== 'undefined'
                        ? CliTaskReceipt.read('recluster', data)
                        : null;
                    pollingStarted = true;
                    this._startReclusterPolling();
                } catch (e) {
                    const msg = GalleryI18n.format('faces.cluster_failed', { message: e.message });
                    if (currentEl) currentEl.textContent = msg;
                    this._notifyError(msg);
                } finally {
                    if (!pollingStarted) {
                        btnRecluster.disabled = false;
                        btnRecluster.textContent = GalleryI18n.t('faces.recluster');
                    }
                }
            });
        }
    },

    // 滑块辅助方法
    _setSlider(id, value) {
        const slider = document.getElementById(id);
        const valEl = document.getElementById(id + '-val');
        if (slider) slider.value = value;
        if (valEl) valEl.textContent = value;
    },

    _bindSlider(id) {
        const slider = document.getElementById(id);
        const valEl = document.getElementById(id + '-val');
        if (slider && valEl) {
            slider.addEventListener('input', () => {
                valEl.textContent = slider.value;
            });
        }
    },

    _confirmFullFaceRebuild() {
        const msg = GalleryI18n.t('faces.full_rebuild_confirm');
        return prompt(msg) === 'yes' && prompt(msg) === 'yes' && prompt(msg) === 'yes';
    },

    async _startFullFaceRebuild() {
        if (!this._confirmFullFaceRebuild()) return;
        await this._startScan({
            startText: GalleryI18n.t('faces.full_rebuild_starting'),
            payload: { force: true, scopes: { face: 'all' } },
        });
    },

    async _startScan(options = {}) {
        if (this._scanSubmission || this._scanPolling) return;
        const btnStart = document.getElementById('fs-btn-start');
        const btnCancel = document.getElementById('fs-btn-cancel');
        const btnFullRebuild = document.getElementById('fs-btn-full-rebuild');
        const currentEl = document.getElementById('fs-current');
        if (btnStart) btnStart.disabled = true;
        if (btnCancel) btnCancel.disabled = false;
        if (btnFullRebuild) btnFullRebuild.disabled = true;
        if (currentEl) currentEl.textContent = options.startText || GalleryI18n.t('faces.scan_starting');
        const submit = (async () => {
            const resp = await apiFetch('/api/cli/tasks/face/start', {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(options.payload || { scopes: { face: 'stale_missing' } }),
            });
            const data = await resp.json();
            this._scanReceipt = CliTaskReceipt.read('face', data);
            if (!resp.ok || !this._scanReceipt || data.status === 'error') {
                throw new Error(data.message || GalleryI18n.t('update.task_identity_lost'));
            }
        })();
        this._scanSubmission = submit;
        try {
            await submit;
            await this._restoreScanStatus(true);
        } catch (e) {
            if (currentEl) currentEl.textContent = GalleryI18n.format('faces.scan_failed', {message: e.message});
            if (btnStart) btnStart.disabled = false;
            if (btnCancel) btnCancel.disabled = true;
            if (btnFullRebuild) btnFullRebuild.disabled = false;
        } finally {
            this._scanSubmission = null;
        }
    },

    _formatScanTelemetry(data, progress = {}) {
        const merged = {
            ...progress,
            ...data,
            items_per_sec: data.items_per_sec ?? progress.items_per_sec,
            eta_seconds: data.eta_seconds ?? progress.eta_seconds,
            active_lanes: data.active_lanes ?? progress.active_lanes,
            cluster_telemetry: data.cluster_telemetry ?? progress.cluster_telemetry,
        };
        if (typeof UpdateManager !== 'undefined' && typeof UpdateManager._formatLiveTelemetrySuffix === 'function') {
            return UpdateManager._formatLiveTelemetrySuffix(merged);
        }
        const parts = [];
        const rate = Number(merged.items_per_sec);
        if (Number.isFinite(rate) && rate > 0) parts.push(`${rate.toFixed(1)}/s`);
        if (typeof merged.eta_seconds === 'number' && Number.isFinite(merged.eta_seconds) && merged.eta_seconds >= 0) {
            const totalSec = Math.round(merged.eta_seconds);
            if (totalSec < 60) parts.push(`ETA ${totalSec}s`);
            else if (totalSec < 3600) parts.push(`ETA ${Math.floor(totalSec / 60)}m${totalSec % 60}s`);
            else parts.push(`ETA ${Math.floor(totalSec / 3600)}h${Math.floor((totalSec % 3600) / 60)}m`);
        }
        return parts.length > 0 ? ` \u00B7 ${parts.join(' \u00B7 ')}` : '';
    },

    _updateScanProgress(data) {
        const progress = data && typeof data.progress === 'object' && data.progress ? data.progress : {};
        const facesFound = data.faces_found ?? progress.faces_found ?? 0;
        const errorsCount = data.errors ?? progress.errors;
        const doneCount = typeof data.done === 'number'
            ? data.done
            : (typeof progress.done === 'number' ? progress.done : undefined);
        const totalCount = data.total ?? progress.total;
        const statusText = data.status_text ?? progress.status_text;
        const currentFile = data.current_file ?? progress.current_file;

        const errorsEl = document.getElementById('fs-errors');
        if (errorsEl && errorsCount !== undefined) {
            errorsEl.textContent = errorsCount || 0;
        }
        const facesEl = document.getElementById('fs-faces');
        if (facesEl && (data.faces_found !== undefined || progress.faces_found !== undefined)) {
            facesEl.textContent = facesFound;
        }
        if (data.cancel_confirmed || data.status === 'error' || data.cancel_requested && data.running) {
            const label = data.cancel_confirmed ? 'common.cancelled' : data.status === 'error'
                ? 'common.failed' : data.cancel_receipt?.timed_out ? 'update.cancel_wait_timeout' : 'common.cancelling';
            document.getElementById('fs-current').textContent = data.error || progress.error || GalleryI18n.t(label);
            return;
        }
        if (data.status === 'done') {
            if (facesEl) facesEl.textContent = facesFound;
            if (doneCount !== undefined) {
                const doneEl = document.getElementById('fs-done');
                if (doneEl) doneEl.textContent = doneCount;
            }
            if (totalCount !== undefined) {
                const totalEl = document.getElementById('fs-total');
                if (totalEl) totalEl.textContent = totalCount;
            }
            document.getElementById('fs-current').textContent =
                GalleryI18n.format('faces.scan_done_clustering', {
                    count: facesFound,
                });
            document.getElementById('fs-fill').style.width = '100%';
            document.getElementById('fs-percent').textContent = '100%';
            return;
        }

        if (data.status === 'clustered') {
            document.getElementById('fs-current').textContent =
                GalleryI18n.format('faces.all_done', {
                    count: data.new_persons ?? progress.new_persons ?? 0,
                });
            return;
        }

        // 进度更新
        if (doneCount !== undefined && totalCount) {
            const pct = Math.round((doneCount / totalCount) * 100);
            document.getElementById('fs-fill').style.width = pct + '%';
            document.getElementById('fs-percent').textContent = pct + '%';
            document.getElementById('fs-done').textContent = doneCount;
            document.getElementById('fs-total').textContent = totalCount;
            if (facesEl) facesEl.textContent = facesFound;
            if (errorsEl) errorsEl.textContent = errorsCount || 0;
        }
        const telemetry = this._formatScanTelemetry(data, progress);
        if (currentFile || statusText) {
            document.getElementById('fs-current').textContent = `${currentFile || statusText}${telemetry}`;
        } else if (telemetry) {
            const base = (doneCount !== undefined && totalCount)
                ? `${doneCount}/${totalCount}`
                : GalleryI18n.t('common.processing');
            document.getElementById('fs-current').textContent = `${base}${telemetry}`;
        }
    },

    _stopScanPolling() {
        if (this._scanPolling) {
            clearInterval(this._scanPolling);
            this._scanPolling = null;
        }
    },

    _stopReclusterPolling() {
        if (this._reclusterPolling) {
            clearInterval(this._reclusterPolling);
            this._reclusterPolling = null;
        }
    },

    _startReclusterPolling() {
        this._stopReclusterPolling();
        void this._pollReclusterStatus();
        this._reclusterPolling = setInterval(() => this._pollReclusterStatus(), 1000);
    },

    async _pollReclusterStatus() {
        const btnRecluster = document.getElementById('fs-btn-recluster');
        const currentEl = document.getElementById('fs-current');
        try {
            const receipt = this._reclusterReceipt;
            const url = '/api/cli/tasks/recluster/status';
            const resp = await fetch(
                receipt && typeof CliTaskReceipt !== 'undefined'
                    ? `${url}?${CliTaskReceipt.query(receipt)}`
                    : url
            );
            if (!resp.ok) return;
            const data = await resp.json();
            const running = data.running === true
                || ['running', 'started', 'queued', 'cancelling'].includes(
                    String(data.status || '').toLowerCase(),
                );
            if (running) return;
            this._stopReclusterPolling();
            this._reclusterReceipt = null;
            if (btnRecluster) {
                btnRecluster.disabled = false;
                btnRecluster.textContent = GalleryI18n.t('faces.recluster');
            }
            if (data.status === 'error' || data.error) {
                const msg = GalleryI18n.format('faces.cluster_failed', {
                    message: data.error || data.message || data.status || 'unknown',
                });
                if (currentEl) currentEl.textContent = msg;
                this._notifyError(msg);
            } else {
                const progress = data.progress && typeof data.progress === 'object' ? data.progress : {};
                if (currentEl) {
                    currentEl.textContent = GalleryI18n.format('faces.all_done', {
                        count: progress.new_persons ?? data.new_persons ?? 0,
                    });
                }
                this.loadPersons();
            }
        } catch (_) { /* keep polling until status resolves */ }
    },

    _normalizeScanStatus(data) {
        if (!data || typeof data !== 'object') return data;
        const progress = data.progress && typeof data.progress === 'object'
            ? data.progress : {};
        return {
            ...progress,
            ...data,
            done: typeof progress.done === 'number' ? progress.done : data.done,
            faces_found: data.faces_found ?? progress.faces_found ?? 0,
            cancel_confirmed: typeof CliTaskReceipt !== 'undefined'
                ? CliTaskReceipt.stopped(data)
                : Boolean(data.cancel_confirmed),
        };
    },

    _applyRestoredScanStatus(data) {
        const progress = this._normalizeScanStatus(data);
        if (!progress || progress.status === 'not_found') return false;
        this._updateScanProgress(progress);
        const running = progress.running === true
            || ['running', 'started', 'queued', 'cancelling'].includes(
                String(progress.status || '').toLowerCase(),
            );
        const start = document.getElementById('fs-btn-start');
        const cancel = document.getElementById('fs-btn-cancel');
        const full = document.getElementById('fs-btn-full-rebuild');
        if (start) start.disabled = running;
        if (cancel) cancel.disabled = !running;
        if (full) full.disabled = running;
        return running;
    },

    async _restoreScanStatus(pinned = false) {
        if (this._scanSubmission && !pinned) return;
        try {
            const receipt = pinned || this._scanPolling ? this._scanReceipt : null;
            const url = '/api/cli/tasks/face/status';
            const resp = await fetch(receipt ? `${url}?${CliTaskReceipt.query(receipt)}` : url);
            if (!resp.ok) return;
            const data = await resp.json();
            if (receipt && !CliTaskReceipt.matches(receipt, data)) {
                this._applyRestoredScanStatus({status: 'error', error: GalleryI18n.t('update.task_identity_lost')});
                this._stopScanPolling();
                return;
            }
            if (!receipt) this._scanReceipt = CliTaskReceipt.read('face', data);
            if (!this._scanReceipt) return;
            if (this._applyRestoredScanStatus(data)) {
                if (!this._scanPolling) this._scanPolling = setInterval(() => this._restoreScanStatus(true), 1000);
            } else {
                this._stopScanPolling();
                this.loadPersons();
            }
        } catch (_) { /* Keep polling an unresolved task. */ }
    },

    async _cancelScan() {
        try {
            if (this._scanSubmission) await this._scanSubmission;
            const data = await CliTaskReceipt.cancel('/api/cli/tasks/face/cancel', this._scanReceipt);
            if (CliTaskReceipt.stopped(data) || data.running) this._applyRestoredScanStatus(data);
        } catch (e) {
            document.getElementById('fs-current').textContent = GalleryI18n.format('common.request_failed', {message: e.message});
        }
    },


    // ──────── 查看器人脸框（由 Viewer 调用） ────────

    _viewerFaces: null,      // 当前查看器的人脸数据
    _viewerMediaEl: null,    // 当前媒体元素引用
    _viewerMediaArea: null,  // 当前媒体区域引用

    async loadFacesForViewer(fileId, mediaEl, mediaArea) {
        const requestSeq = ++this._viewerFacesRequestSeq;
        this._viewerFileId = fileId;
        this._viewerFaces = null;
        if (mediaEl && (!this._viewerMediaEl || !this._viewerMediaEl.isConnected)) {
            this._viewerMediaEl = mediaEl;
        }
        this._viewerMediaArea = mediaArea;
        try {
            const resp = await fetch(`/api/faces/file/${fileId}`);
            if (!resp.ok) return;
            const faces = await resp.json();
            if (requestSeq !== this._viewerFacesRequestSeq || this._viewerFileId !== fileId) return;
            if (typeof Viewer !== 'undefined' && (!Viewer.isOpen || Viewer.currentFile?.id !== fileId)) return;
            if (!faces || !faces.length) {
                this._viewerFaces = null;
                return;
            }

            this._viewerFaces = faces;
            const liveMedia = (typeof Viewer !== 'undefined' && Viewer.mediaEl && Viewer.mediaEl.isConnected)
                ? Viewer.mediaEl
                : ((this._viewerMediaEl && this._viewerMediaEl.isConnected) ? this._viewerMediaEl : mediaEl);
            if (liveMedia) {
                this._viewerMediaEl = liveMedia;
            }
            this._viewerMediaArea = mediaArea;

            const safeRedraw = () => {
                if (requestSeq !== this._viewerFacesRequestSeq || this._viewerFileId !== fileId) return;
                if (typeof Viewer !== 'undefined' && (!Viewer.isOpen || Viewer.currentFile?.id !== fileId)) return;
                if (typeof Viewer !== 'undefined' && Viewer.mediaEl && Viewer.mediaEl.isConnected) {
                    this._viewerMediaEl = Viewer.mediaEl;
                }
                this.redrawFaceOverlays();
            };

            const activeMedia = this._viewerMediaEl || mediaEl;
            // 等图片加载完成后再画框
            if (activeMedia && (activeMedia.complete || activeMedia.readyState >= 2)) {
                setTimeout(safeRedraw, 100);
            } else if (activeMedia) {
                activeMedia.addEventListener('load', () => setTimeout(safeRedraw, 100), { once: true });
            }
        } catch (e) {
            console.error('加载人脸框失败:', e);
        }
    },

    /**
     * 重绘人脸框（缩放/平移/旋转后调用）
     */
    redrawFaceOverlays() {
        const faces = this._viewerFaces;
        const mediaEl = this._viewerMediaEl;
        const mediaArea = this._viewerMediaArea;
        if (!faces || !mediaEl || !mediaArea) return;

        // 清除旧的
        mediaArea.querySelectorAll('.face-overlay').forEach(el => el.remove());

        const imgRect = mediaEl.getBoundingClientRect();
        const areaRect = mediaArea.getBoundingClientRect();
        if (imgRect.width <= 0 || imgRect.height <= 0) return;
        const naturalW = mediaEl.naturalWidth || mediaEl.videoWidth || 1;
        const naturalH = mediaEl.naturalHeight || mediaEl.videoHeight || 1;

        for (const face of faces) {
            const [x1, y1, x2, y2] = face.bbox;

            const leftPx = imgRect.left - areaRect.left + (x1 / naturalW) * imgRect.width;
            const topPx = imgRect.top - areaRect.top + (y1 / naturalH) * imgRect.height;
            const widthPx = ((x2 - x1) / naturalW) * imgRect.width;
            const heightPx = ((y2 - y1) / naturalH) * imgRect.height;

            const overlay = document.createElement('div');
            const nearBottom = areaRect.height > 0 && (topPx + heightPx + 24 > areaRect.height);
            overlay.className = 'face-overlay'
                + (face.person_id ? '' : ' unassigned')
                + (nearBottom ? ' label-inside' : '');
            overlay.style.left = leftPx + 'px';
            overlay.style.top = topPx + 'px';
            overlay.style.width = widthPx + 'px';
            overlay.style.height = heightPx + 'px';

            // 标签
            if (face.person_name) {
                const label = document.createElement('div');
                label.className = 'face-label';
                label.textContent = face.person_name;
                overlay.appendChild(label);
            }

            overlay.title = face.person_name || GalleryI18n.t('faces.unrecognized');

            // ★ 点击人脸框 → 弹出操作菜单（访客只读禁弹编辑菜单）
            if (typeof GuestAccess === 'undefined' || !GuestAccess.isGuest()) {
                overlay.addEventListener('click', (e) => {
                    e.stopPropagation();
                    e.preventDefault();
                    this._showFaceActionMenu(e, face, overlay);
                });
            }

            // 阻止人脸框上的拖拽穿透到 Viewer
            overlay.addEventListener('mousedown', (e) => {
                e.stopPropagation();
            });

            mediaArea.appendChild(overlay);
        }
    },

    // ──────── 人脸框操作菜单 ────────

    _showFaceActionMenu(e, face, overlayEl) {
        this._closeFaceActionMenu();

        const menu = document.createElement('div');
        menu.className = 'face-action-menu';
        menu.id = 'face-action-menu';

        // 当前状态提示
        const header = document.createElement('div');
        header.className = 'face-action-header';
        header.textContent = face.person_name
            ? GalleryI18n.format('faces.current_person', { name: face.person_name })
            : GalleryI18n.t('faces.unrecognized_face');
        menu.appendChild(header);

        // 分隔线
        const sep1 = document.createElement('div');
        sep1.className = 'face-action-sep';
        menu.appendChild(sep1);

        // 指派到已有人物
        const assignBtn = document.createElement('div');
        assignBtn.className = 'face-action-item';
        assignBtn.textContent = GalleryI18n.t('faces.assign_to');
        assignBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._closeFaceActionMenu();
            this._showAssignPicker(face);
        });
        menu.appendChild(assignBtn);

        // 新建人物并指派
        const newBtn = document.createElement('div');
        newBtn.className = 'face-action-item';
        newBtn.textContent = GalleryI18n.t('faces.create_and_assign');
        newBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._closeFaceActionMenu();
            this._createPersonAndAssign(face);
        });
        menu.appendChild(newBtn);

        // 分隔线
        const sep2 = document.createElement('div');
        sep2.className = 'face-action-sep';
        menu.appendChild(sep2);

        // 删除此人脸
        const delBtn = document.createElement('div');
        delBtn.className = 'face-action-item danger';
        delBtn.textContent = GalleryI18n.t('faces.delete_face');
        delBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._closeFaceActionMenu();
            this._deleteFace(face);
        });
        menu.appendChild(delBtn);

        document.body.appendChild(menu);

        // 定位到人脸框下方
        const overlayRect = overlayEl.getBoundingClientRect();
        let x = overlayRect.left + overlayRect.width / 2 - 90;
        let y = overlayRect.bottom + 8;
        const menuRect = menu.getBoundingClientRect();
        if (x + menuRect.width > window.innerWidth) x = window.innerWidth - menuRect.width - 8;
        if (x < 4) x = 4;
        if (y + menuRect.height > window.innerHeight) y = overlayRect.top - menuRect.height - 8;
        menu.style.left = `${x}px`;
        menu.style.top = `${y}px`;

        setTimeout(() => {
            document.addEventListener('click', () => this._closeFaceActionMenu(), { once: true });
        }, 0);
    },

    _closeFaceActionMenu() {
        const m = document.getElementById('face-action-menu');
        if (m) m.remove();
    },

    // ──────── 指派人脸到已有人物 ────────

    async _showAssignPicker(face) {
        this._closePersonPicker();

        let persons;
        try {
            const resp = await fetch('/api/faces/persons?page_size=200');
            persons = (await resp.json()).items || [];
        } catch (e) {
            console.error('获取人物列表失败:', e);
            return;
        }

        if (!persons.length) {
            alert(GalleryI18n.t('faces.no_people_assign'));
            return;
        }

        this._buildPersonPickerPanel(
            GalleryI18n.t('faces.assign_picker_title'),
            persons,
            async (targetPerson) => {
                try {
                    const resp = await apiFetch(`/api/faces/${face.id}/assign`, {
                        method: 'POST',
                        body: JSON.stringify({ person_id: targetPerson.id }),
                    });
                    if (resp.ok) {
                        this._closePersonPicker();
                        // 重新加载人脸框
                        if (Viewer.currentFile) {
                            await this.loadFacesForViewer(
                                Viewer.currentFile.id,
                                this._viewerMediaEl,
                                this._viewerMediaArea
                            );
                        }
                        this.loadPersons();
                    } else {
                        alert(GalleryI18n.t('faces.assign_failed'));
                    }
                } catch (e) {
                    console.error('指派人脸失败:', e);
                    alert(GalleryI18n.format('faces.assign_failed_message', {
                        message: e.message,
                    }));
                }
            },
            async (query) => {
                const resp = await fetch(`/api/faces/persons?page_size=200&q=${encodeURIComponent(query)}`);
                return (await resp.json()).items || [];
            }
        );
    },

    // ──────── 新建人物并指派 ────────

    async _createPersonAndAssign(face) {
        const name = prompt(GalleryI18n.t('faces.new_person_prompt'));
        if (!name || !name.trim()) return;

        try {
            // 1. 创建新人物
            const createResp = await apiFetch('/api/faces/persons', {
                method: 'POST',
                body: JSON.stringify({ name: name.trim() }),
            });
            if (!createResp.ok) {
                alert(GalleryI18n.t('faces.create_failed'));
                return;
            }
            const newPerson = await createResp.json();

            // 2. 将人脸指派到新人物
            const assignResp = await apiFetch(`/api/faces/${face.id}/assign`, {
                method: 'POST',
                body: JSON.stringify({ person_id: newPerson.id }),
            });
            if (assignResp.ok) {
                // 刷新人脸框
                if (Viewer.currentFile) {
                    await this.loadFacesForViewer(
                        Viewer.currentFile.id,
                        this._viewerMediaEl,
                        this._viewerMediaArea
                    );
                }
                this.loadPersons();
            } else {
                alert(GalleryI18n.t('faces.assign_failed'));
            }
        } catch (e) {
            console.error('新建人物并指派失败:', e);
            alert(GalleryI18n.format('faces.operation_failed', { message: e.message }));
        }
    },

    // ──────── 删除人脸 ────────

    async _deleteFace(face) {
        if (!confirm(GalleryI18n.t('faces.delete_face_confirm'))) return;

        try {
            const resp = await apiFetch(`/api/faces/${face.id}`, { method: 'DELETE' });
            if (resp.ok) {
                // 从缓存中移除
                if (this._viewerFaces) {
                    this._viewerFaces = this._viewerFaces.filter(f => f.id !== face.id);
                }
                this.redrawFaceOverlays();
                this.loadPersons();
            } else {
                alert(GalleryI18n.t('faces.delete_failed'));
            }
        } catch (e) {
            console.error('删除人脸失败:', e);
        }
    },

    // ──────── 通用人物选择器面板 ────────

    _buildPersonPickerPanel(title, persons, onSelect, remoteSearch = null) {
        this._closePersonPicker();

        const backdrop = document.createElement('div');
        backdrop.className = 'person-picker-backdrop';
        backdrop.id = 'person-picker-backdrop';
        backdrop.addEventListener('click', (e) => {
            if (e.target === backdrop) this._closePersonPicker();
        });

        const panel = document.createElement('div');
        panel.className = 'person-picker-panel';

        // 标题
        const titleEl = document.createElement('div');
        titleEl.className = 'person-picker-title';
        titleEl.textContent = title;
        panel.appendChild(titleEl);

        // 搜索框
        const searchInput = document.createElement('input');
        searchInput.type = 'text';
        searchInput.className = 'person-picker-search';
        searchInput.placeholder = GalleryI18n.t('faces.search_people');
        panel.appendChild(searchInput);

        // 列表容器
        const listEl = document.createElement('div');
        listEl.className = 'person-picker-list';
        panel.appendChild(listEl);

        const renderList = (filter) => {
            listEl.innerHTML = '';
            const filtered = filter
                ? persons.filter(p => p.name.toLowerCase().includes(filter.toLowerCase()))
                : persons;

            if (!filtered.length) {
                const empty = document.createElement('div');
                empty.className = 'person-picker-empty';
                empty.textContent = GalleryI18n.t('faces.no_matches');
                listEl.appendChild(empty);
                return;
            }

            for (const person of filtered) {
                const item = document.createElement('div');
                item.className = 'person-picker-item';

                // 头像
                if (person.cover_face_id) {
                    const img = document.createElement('img');
                    img.className = 'person-picker-avatar';
                    img.loading = 'lazy';
                    img.decoding = 'async';
                    img.src = `/api/faces/crop/${person.cover_face_id}`;
                    img.onerror = function () { this.style.display = 'none'; };
                    item.appendChild(img);
                } else {
                    const ph = document.createElement('div');
                    ph.className = 'person-picker-avatar-ph';
                    ph.textContent = '👤';
                    item.appendChild(ph);
                }

                // 名字 + 数量
                const info = document.createElement('div');
                info.className = 'person-picker-info';
                const nameSpan = document.createElement('span');
                nameSpan.className = 'person-picker-name';
                nameSpan.textContent = person.name;
                info.appendChild(nameSpan);
                const countSpan = document.createElement('span');
                countSpan.className = 'person-picker-count';
                countSpan.textContent = GalleryI18n.format('faces.image_count', {
                    count: person.file_count ?? person.face_count ?? 0,
                });
                info.appendChild(countSpan);
                item.appendChild(info);

                item.addEventListener('click', () => onSelect(person));
                listEl.appendChild(item);
            }
        };

        renderList('');

        let searchTimer = null;
        searchInput.addEventListener('input', () => {
            const query = searchInput.value.trim();
            if (!remoteSearch) {
                renderList(query);
                return;
            }
            clearTimeout(searchTimer);
            searchTimer = setTimeout(async () => {
                persons = await remoteSearch(query);
                renderList('');
            }, 250);
        });

        // 关闭按钮
        const closeBtn = document.createElement('div');
        closeBtn.className = 'person-picker-close';
        closeBtn.textContent = '✕';
        closeBtn.addEventListener('click', () => this._closePersonPicker());
        panel.appendChild(closeBtn);

        backdrop.appendChild(panel);
        document.body.appendChild(backdrop);

        // 自动聚焦搜索框
        setTimeout(() => searchInput.focus(), 100);
    },

    _closePersonPicker() {
        const el = document.getElementById('person-picker-backdrop');
        if (el) el.remove();
    },
};

// 页面加载后初始化
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Faces.init()));

// Escape 键关闭菜单
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        Faces._hideContextMenu();
        Faces._closeFaceActionMenu();
        Faces._closePersonPicker();
    }
});
