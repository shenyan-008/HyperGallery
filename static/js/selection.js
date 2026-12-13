/**
 * AISmart Gallery — 选择模式模块
 *
 * 功能：
 * - 点击圆圈 / Ctrl+点击：切换单个选中
 * - Shift+点击：范围连选（从上次选中到当前）
 * - 底部浮动工具栏：显示选中数量 + 批量操作按钮
 * - 跨页保持选中状态
 * - ESC 退出选择模式
 *
 * 注意：「排除」= 数据库标记 is_excluded，绝不删除源文件
 */

const Selection = {
    selectedIds: new Set(),
    lastSelectedId: null,
    isActive: false,
    _toolbar: null,
    _countEl: null,

    init() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        this._createToolbar();
        this._bindKeys();
        window.addEventListener('gallery:locale-changed', () => this._applyLocale());
    },

    /**
     * 创建底部浮动工具栏
     */
    _createToolbar() {
        if (this._toolbar) return;

        const tb = document.createElement('div');
        tb.className = 'selection-toolbar';
        tb.id = 'selection-toolbar';
        tb.style.display = 'none';
        tb.innerHTML = `
            <button class="sel-btn sel-close" data-action="close">✕</button>
            <span class="sel-count"></span>
            <div class="sel-divider"></div>
            <button class="sel-btn" data-action="favorite">♥</button>
            <button class="sel-btn" data-action="download">⬇</button>
            <button class="sel-btn" data-action="tag">🏷</button>
            <button class="sel-btn" data-action="faces">👤</button>
            <button class="sel-btn sel-describe" data-action="describe">
                <span aria-hidden="true">📝</span>
                <span class="sel-label"></span>
            </button>
            <button class="sel-btn" data-action="itoi">🔍</button>
            <div class="sel-divider"></div>
            <button class="sel-btn sel-danger" data-action="exclude">🚫</button>
        `;

        // 事件委托
        tb.addEventListener('click', (e) => {
            const btn = e.target.closest('.sel-btn');
            if (!btn) return;
            const action = btn.dataset.action;
            this._handleAction(action);
        });

        document.body.appendChild(tb);
        this._toolbar = tb;
        this._countEl = tb.querySelector('.sel-count');
        this._applyLocale();
    },

    _applyLocale() {
        if (!this._toolbar) return;
        const titleKeys = {
            close: 'selection.cancel',
            favorite: 'selection.favorite',
            download: 'selection.download',
            tag: 'selection.tag',
            faces: 'selection.faces',
            describe: 'selection.describe',
            itoi: 'selection.image_search',
            exclude: 'selection.exclude',
        };
        Object.entries(titleKeys).forEach(([action, key]) => {
            const button = this._toolbar.querySelector(`[data-action="${action}"]`);
            if (button) button.title = GalleryI18n.t(key);
        });
        const describeLabel = this._toolbar.querySelector('[data-action="describe"] .sel-label');
        if (describeLabel) {
            describeLabel.textContent = GalleryI18n.t('selection.generate_llm_description');
        }
        this._updateCount();
    },

    /**
     * 全局键盘绑定
     */
    _bindKeys() {
        document.addEventListener('keydown', (e) => {
            if (!this.isActive) return;

            // ESC 退出选择模式（查看器打开时让查看器优先处理 Escape）
            if (e.key === 'Escape') {
                if (typeof Viewer !== 'undefined' && Viewer.isOpen) return;
                e.stopPropagation();
                this.deactivate();
            }

            // Ctrl+A 全选当前页
            if ((e.ctrlKey || e.metaKey) && e.key === 'a' && this.isActive) {
                // 只在非输入控件 / 非可编辑区域生效
                if (e.target && (
                    e.target.tagName === 'INPUT'
                    || e.target.tagName === 'TEXTAREA'
                    || e.target.tagName === 'SELECT'
                    || e.target.isContentEditable
                )) return;
                e.preventDefault();
                this._selectAllVisible();
            }
        });
    },

    /**
     * 进入选择模式
     */
    activate() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        this.isActive = true;
        App.state.selectionMode = true;
        document.body.classList.add('selection-mode');
        this._showToolbar();
    },

    /**
     * 退出选择模式
     */
    deactivate() {
        this.isActive = false;
        App.state.selectionMode = false;
        this.selectedIds.clear();
        App.state.selectedFiles.clear();
        this.lastSelectedId = null;
        document.body.classList.remove('selection-mode');

        // 清除所有选中样式
        document.querySelectorAll('.thumb-item.selected').forEach(el => {
            el.classList.remove('selected');
        });

        this._hideToolbar();
    },

    /**
     * 切换文件选中状态
     */
    toggle(fileId, element, event) {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        if (event && event.shiftKey && this.lastSelectedId !== null) {
            this._rangeSelect(fileId);
        } else {
            if (this.selectedIds.has(fileId)) {
                this.selectedIds.delete(fileId);
                App.state.selectedFiles.delete(fileId);
                if (element) element.classList.remove('selected');
            } else {
                this.selectedIds.add(fileId);
                App.state.selectedFiles.add(fileId);
                if (element) element.classList.add('selected');
            }
        }

        this.lastSelectedId = fileId;
        this._updateCount();

        // 没有选中项时自动退出选择模式
        if (this.selectedIds.size === 0) {
            this.deactivate();
        }
    },

    /**
     * Shift 范围连选
     */
    _rangeSelect(targetId) {
        const items = document.querySelectorAll('.thumb-item');
        const ids = [];
        items.forEach(item => ids.push(parseInt(item.dataset.fileId)));

        const fromIdx = ids.indexOf(this.lastSelectedId);
        const toIdx = ids.indexOf(targetId);

        if (toIdx < 0) return;
        if (fromIdx < 0) {
            this.selectedIds.add(targetId);
            App.state.selectedFiles.add(targetId);
            items[toIdx].classList.add('selected');
            return;
        }

        const start = Math.min(fromIdx, toIdx);
        const end = Math.max(fromIdx, toIdx);

        for (let i = start; i <= end; i++) {
            this.selectedIds.add(ids[i]);
            App.state.selectedFiles.add(ids[i]);
            items[i].classList.add('selected');
        }
    },

    /**
     * 全选当前页可见项
     */
    _selectAllVisible() {
        const items = document.querySelectorAll('.thumb-item');
        items.forEach(item => {
            const fid = parseInt(item.dataset.fileId);
            this.selectedIds.add(fid);
            App.state.selectedFiles.add(fid);
            item.classList.add('selected');
        });
        this._updateCount();
    },

    /**
     * 恢复跨页选中状态（翻页后调用）
     */
    restoreSelection() {
        if (!this.isActive || this.selectedIds.size === 0) return;

        document.querySelectorAll('.thumb-item').forEach(item => {
            const fid = parseInt(item.dataset.fileId);
            if (this.selectedIds.has(fid)) {
                item.classList.add('selected');
            }
        });
    },

    /**
     * 更新选中计数
     */
    _updateCount() {
        const count = this.selectedIds.size;
        if (this._countEl) {
            this._countEl.textContent = GalleryI18n.format('selection.count', { count });
        }
    },

    _showToolbar() {
        if (this._toolbar) {
            this._toolbar.style.display = 'flex';
            // 重新触发入场动画
            this._toolbar.style.animation = 'none';
            this._toolbar.offsetHeight; // force reflow
            this._toolbar.style.animation = '';
        }
    },

    _hideToolbar() {
        if (this._toolbar) {
            this._toolbar.style.display = 'none';
        }
    },

    /**
     * 处理工具栏按钮动作
     */
    _handleAction(action) {
        const ids = Array.from(this.selectedIds);
        if (action === 'close') {
            this.deactivate();
            return;
        }

        if (ids.length === 0) return;

        switch (action) {
            case 'favorite':
                this._batchFavorite(ids);
                break;
            case 'download':
                this._batchDownload(ids);
                break;
            case 'tag':
                this._batchTag(ids);
                break;
            case 'faces':
                this._batchFaces(ids);
                break;
            case 'describe':
                this._batchDescribe(ids);
                break;
            case 'itoi':
                this._batchItoi(ids);
                break;
            case 'exclude':
                this._batchExclude(ids);
                break;
        }
    },

    // ──── 批量操作（后续实现后端 API 后逐步接入）────

    async _batchFavorite(ids) {
        try {
            const resp = await apiFetch('/api/batch/favorite', {
                method: 'POST',
                body: JSON.stringify({ file_ids: ids }),
            });
            if (!resp.ok) {
                const err = await resp.json().catch(() => ({}));
                alert(GalleryI18n.format('selection.favorite_failed', {
                    message: err.detail || GalleryI18n.t('common.unknown_error'),
                }));
                return;
            }
            const data = await resp.json();
            const idSet = new Set(ids);
            // 更新 DOM 与内存状态中的收藏标记
            ids.forEach(id => {
                const el = document.querySelector(`.thumb-item[data-file-id="${id}"]`);
                if (el) el.classList.add('is-favorite');
            });
            if (Array.isArray(App.state.files)) {
                App.state.files.forEach(f => { if (idSet.has(f.id)) f.is_favorite = true; });
            }
            if (typeof Gallery !== 'undefined' && Array.isArray(Gallery._lastRenderedFiles)) {
                Gallery._lastRenderedFiles.forEach(f => { if (idSet.has(f.id)) f.is_favorite = true; });
            }
            if (typeof Sidebar !== 'undefined' && Sidebar._loadFavoritesCount) {
                Sidebar._loadFavoritesCount();
            } else {
                const countEl = document.getElementById('fav-count');
                if (countEl && Number.isFinite(data.updated)) {
                    const prev = parseInt(countEl.textContent, 10) || 0;
                    countEl.textContent = String(prev + data.updated);
                }
            }
            this.deactivate();
            alert(GalleryI18n.format('selection.favorite_success', {
                count: data.updated,
            }));
        } catch (e) {
            alert(GalleryI18n.format('selection.favorite_failed', { message: e.message }));
        }
    },

    async _batchDownload(ids) {
        try {
            const response = await apiFetch('/api/download/batch', {
                method: 'POST',
                body: JSON.stringify({ file_ids: ids }),
            });
            if (response.ok) {
                const blob = await response.blob();
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'AISmart_batch_download.zip';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                setTimeout(() => URL.revokeObjectURL(url), 1000);
                this.deactivate();
            } else {
                alert(GalleryI18n.t('selection.download_failed'));
            }
        } catch (e) {
            alert(GalleryI18n.format('selection.batch_download_failed', {
                message: e.message,
            }));
        }
    },

    async _batchTag(ids) {
        alert(GalleryI18n.format('selection.use_batch_tags', { count: ids.length }));
    },

    async _batchFaces(ids) {
        alert(GalleryI18n.format('selection.use_batch_faces', { count: ids.length }));
    },

    async _batchDescribe(ids) {
        if (typeof BatchDesc === 'undefined') {
            alert(GalleryI18n.t('selection.description_unavailable'));
            return;
        }
        const button = this._toolbar?.querySelector('[data-action="describe"]');
        if (button) button.disabled = true;
        try {
            await BatchDesc.startSelected(ids);
        } finally {
            if (button) button.disabled = false;
        }
    },

    async _batchItoi(ids) {
        alert(GalleryI18n.format('selection.use_batch_image_search', {
            count: ids.length,
        }));
    },

    async _batchExclude(ids) {
        const confirmed = confirm(GalleryI18n.format('selection.exclude_confirm', {
            count: ids.length,
        }));
        if (!confirmed) return;

        try {
            const resp = await apiFetch('/api/batch/exclude', {
                method: 'POST',
                body: JSON.stringify({ file_ids: ids }),
            });
            if (!resp.ok) {
                const err = await resp.json().catch(() => ({}));
                alert(GalleryI18n.format('selection.exclude_failed', {
                    message: err.detail || GalleryI18n.t('common.unknown_error'),
                }));
                return;
            }
            const data = await resp.json();
            if (resp.ok) {
                this.deactivate();
                // 刷新画廊，排除的文件将消失
                App._reloadCurrentView();
                alert(GalleryI18n.format('selection.exclude_success', {
                    count: data.excluded,
                }));
            } else {
                alert(GalleryI18n.format('selection.exclude_failed', {
                    message: data.detail || GalleryI18n.t('common.unknown_error'),
                }));
            }
        } catch (e) {
            alert(GalleryI18n.format('selection.exclude_failed', { message: e.message }));
        }
    },

    /**
     * 获取选中数量
     */
    getCount() {
        return this.selectedIds.size;
    },
};

document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Selection.init()));
