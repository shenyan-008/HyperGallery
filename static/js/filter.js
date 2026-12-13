/**
 * AISmart Gallery - 筛选模块
 * 支持按类型（图片/视频）和格式（扩展名）筛选
 */
const Filter = {
    // 可用的扩展名数据（从API获取）
    _extData: null,
    // 下拉菜单中暂存的勾选（点"应用"后才生效）
    _pendingExts: new Set(),
    // 当前已应用的扩展名筛选
    _appliedExts: new Set(),

    init() {
        if (typeof App !== 'undefined' && App.state && App.state.filterExtensions) {
            const restored = App.state.filterExtensions.split(',').map(s => s.trim()).filter(Boolean);
            this._appliedExts = new Set(restored);
            this._pendingExts = new Set(restored);
            this._updateTriggerText();
        }
        this._bindTypeButtons();
        this._bindExtDropdown();
        this._syncTypeButtons();
        // 初始加载扩展名列表
        if (typeof GuestAccess === 'undefined' || GuestAccess.hasAnyBrowseArea()) {
            this.loadExtensions();
        }
        window.addEventListener('gallery:locale-changed', () => {
            this._renderExtMenu();
            this._updateTriggerText();
        });
    },

    // ──────── 类型筛选 ────────
    _bindTypeButtons() {
        // 语言切换按钮也复用 filter-type-btn 样式，但不是媒体筛选。
        document.querySelectorAll('.filter-type-btn[data-type]').forEach(btn => {
            btn.addEventListener('click', () => {
                const type = btn.dataset.type || '';
                const sameSelection = App.state.filterTypeSelectionActive !== false
                    && (App.state.filterType || '') === type;
                // 当前类型再次点击 = 取消类型筛选，媒体按钮全部不高亮。
                App.state.filterTypeSelectionActive = !sameSelection;
                App.state.filterType = sameSelection ? '' : type;
                this._syncTypeButtons();
                App.state.currentPage = 1;
                // 当切换类型时，清除格式筛选
                this._appliedExts.clear();
                this._pendingExts.clear();
                App.state.filterExtensions = '';
                this._updateTriggerText();
                App._reloadCurrentView();
                // 重新加载扩展名列表（按类型过滤）
                this.loadExtensions();
            });
        });
    },

    _syncTypeButtons() {
        document.querySelectorAll('.filter-type-btn[data-type]').forEach(btn => {
            const active = App.state.filterTypeSelectionActive !== false
                && (btn.dataset.type || '') === (App.state.filterType || '');
            btn.classList.toggle('active', active);
            btn.classList.toggle(
                'selection-cancelled',
                App.state.filterTypeSelectionActive === false,
            );
            btn.setAttribute('aria-pressed', String(active));
        });
    },

    // ──────── 格式筛选 ────────
    _bindExtDropdown() {
        const triggerBtn = document.getElementById('filter-ext-btn');
        const menu = document.getElementById('filter-ext-menu');
        bindToolbarMenu(triggerBtn, menu);

        // 切换下拉菜单
        if (triggerBtn) {
            triggerBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                const isShow = menu.classList.contains('show');
                if (isShow) {
                    menu.classList.remove('show');
                } else {
                    // 同步 pending 到 applied
                    this._pendingExts = new Set(this._appliedExts);
                    this._syncCheckboxes();
                    menu.classList.add('show');
                }
            });
        }

        // 点击外部关闭
        document.addEventListener('click', (e) => {
            if (menu && !menu.contains(e.target) && e.target !== triggerBtn) {
                menu.classList.remove('show');
            }
        });

        // 全选（仅勾选当前媒体类型下可见/有效的扩展名）
        const allBtn = document.getElementById('filter-ext-all');
        if (allBtn) {
            allBtn.addEventListener('click', () => {
                this._pendingExts.clear();
                if (this._extData) {
                    const currentType = App.state.filterType;
                    for (const [type, exts] of Object.entries(this._extData)) {
                        if (currentType && type !== currentType) continue;
                        for (const ext of Object.keys(exts)) {
                            this._pendingExts.add(ext);
                        }
                    }
                }
                this._syncCheckboxes();
                this._applyExtFilter();
            });
        }

        // 清空
        const noneBtn = document.getElementById('filter-ext-none');
        if (noneBtn) {
            noneBtn.addEventListener('click', () => {
                this._pendingExts.clear();
                this._syncCheckboxes();
                this._applyExtFilter();
            });
        }

    },

    /**
     * 从API加载可用扩展名
     */
    async loadExtensions() {
        try {
            const params = new URLSearchParams();
            if (App.state.currentFolder) {
                params.set('folder', App.state.currentFolder);
            }
            const resp = await fetch(`/api/gallery/extensions?${params}`);
            this._extData = await resp.json();
            this._renderExtMenu();
            this._updateTypeCounts();
        } catch (e) {
            console.error('加载扩展名列表失败:', e);
        }
    },

    /**
     * 渲染扩展名下拉菜单内容
     */
    _renderExtMenu() {
        const container = document.getElementById('filter-ext-list');
        if (!container || !this._extData) return;
        container.innerHTML = '';

        const typeLabel = {
            image: GalleryI18n.t('filter.format.image'),
            video: GalleryI18n.t('filter.format.video'),
            other: GalleryI18n.t('filter.format.other'),
        };
        const currentType = App.state.filterType;

        for (const [type, exts] of Object.entries(this._extData)) {
            const extKeys = Object.keys(exts);
            if (extKeys.length === 0) continue;
            // 如果已选类型，只显示对应类型的格式
            if (currentType && type !== currentType) continue;

            const section = document.createElement('div');
            section.className = 'filter-ext-section';

            const title = document.createElement('div');
            title.className = 'filter-ext-section-title';
            title.textContent = typeLabel[type] || type;
            section.appendChild(title);

            const items = document.createElement('div');
            items.className = 'filter-ext-items';

            for (const ext of extKeys) {
                const count = exts[ext];
                const item = document.createElement('div');
                item.className = 'filter-ext-item';
                item.dataset.ext = ext;
                if (this._pendingExts.has(ext)) item.classList.add('selected');

                const extSpan = document.createElement('span');
                extSpan.textContent = ext;
                const countSpan = document.createElement('span');
                countSpan.className = 'ext-count';
                countSpan.textContent = String(count);
                item.appendChild(extSpan);
                item.appendChild(countSpan);
                item.addEventListener('click', () => {
                    if (this._pendingExts.has(ext)) {
                        this._pendingExts.delete(ext);
                        item.classList.remove('selected');
                    } else {
                        this._pendingExts.add(ext);
                        item.classList.add('selected');
                    }
                    this._applyExtFilter();
                });

                items.appendChild(item);
            }

            section.appendChild(items);
            container.appendChild(section);
        }
    },

    /**
     * 同步复选框状态与 _pendingExts
     */
    _syncCheckboxes() {
        document.querySelectorAll('.filter-ext-item').forEach(item => {
            const ext = item.dataset.ext;
            if (this._pendingExts.has(ext)) {
                item.classList.add('selected');
            } else {
                item.classList.remove('selected');
            }
        });
    },

    /**
     * 应用格式筛选
     */
    _applyExtFilter() {
        this._appliedExts = new Set(this._pendingExts);
        App.state.filterExtensions = Array.from(this._appliedExts).join(',');
        App.state.currentPage = 1;
        this._updateTriggerText();
        App._reloadCurrentView();
    },

    /**
     * 更新触发按钮文本
     */
    _updateTriggerText() {
        const btn = document.getElementById('filter-ext-btn');
        if (!btn) return;
        if (this._appliedExts.size === 0) {
            btn.textContent = GalleryI18n.t('filter.format.all');
            btn.classList.remove('has-selection');
        } else {
            btn.textContent = GalleryI18n.format('filter.format.selected', {
                count: this._appliedExts.size,
            });
            btn.classList.add('has-selection');
        }
    },

    /**
     * 更新类型按钮上的计数
     */
    _updateTypeCounts() {
        if (!this._extData) return;
        const imageCount = Object.values(this._extData.image || {}).reduce((a, b) => a + b, 0);
        const videoCount = Object.values(this._extData.video || {}).reduce((a, b) => a + b, 0);

        const imgSpan = document.getElementById('filter-count-image');
        const vidSpan = document.getElementById('filter-count-video');
        if (imgSpan) imgSpan.textContent = imageCount ? `(${imageCount})` : '';
        if (vidSpan) vidSpan.textContent = videoCount ? `(${videoCount})` : '';
    },

    /**
     * 只重置筛选状态和 UI；页面重载由调用方统一处理。
     * 这样回首页时不会留下旧的扩展名 Set，重新打开格式菜单也不会
     * 把已经取消的格式再次显示为 selected。
     */
    reset() {
        App.state.filterType = '';
        App.state.filterTypeSelectionActive = true;
        App.state.filterExtensions = '';
        this._appliedExts.clear();
        this._pendingExts.clear();
        this._syncTypeButtons();
        this._updateTriggerText();
    },

    /**
     * 清除所有筛选
     */
    clearAll() {
        this.reset();

        App.state.currentPage = 1;
        App._reloadCurrentView();
        this.loadExtensions();
    },
};

// 页面加载后初始化
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Filter.init()));
