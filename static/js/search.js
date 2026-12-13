/**
 * AISmart Gallery - 搜索模块
 * 文件名搜索 / 描述搜索 / 以图搜图 / 搜索历史
 */

const Search = {
    historyVisible: false,
    _lastVisualSearchFile: null,
    colorSwatches: [
        '#FF4D4F', '#FF8C42', '#FFD43B', '#52C41A',
        '#13C2C2', '#1677FF', '#722ED1', '#EB2F96',
        '#FFFFFF', '#A0A0A0', '#4A4A4A', '#111111',
    ],

    init() {
        if (typeof GuestAccess !== 'undefined' && (!GuestAccess.canArea('search') || !GuestAccess.hasAnySearchMode())) {
            const area = document.querySelector('.search-area');
            if (area) area.style.display = 'none';
            return;
        }
        this._ensureVideoSearchOption();
        this._applyGuestSearchModes();
        this._bindEvents();
        if (typeof GuestAccess === 'undefined' || GuestAccess.canSearchMode('image') || GuestAccess.canSearchMode('video_image')) {
            this._bindImageSearchDrop();
        }
        if (typeof GuestAccess === 'undefined' || !GuestAccess.isGuest()) {
            this._loadHistory();
        }
        this._applyModeUI();
        window.addEventListener('gallery:locale-changed', () => {
            this._ensureVideoSearchOption();
            this._applyGuestSearchModes();
            this._applyModeUI();
            const palette = document.getElementById('color-palette');
            if (palette) this._applyColorPaletteLocale(palette);
            if (this._lastColorSearch) {
                this._showColorToolbar(
                    this._lastColorSearch.hex,
                    this._lastColorSearch.total,
                );
            }
        });
    },

    _applyGuestSearchModes() {
        if (typeof GuestAccess === 'undefined' || !GuestAccess.isGuest()) return;
        const select = document.getElementById('search-type');
        if (select) {
            Array.from(select.querySelectorAll('option')).forEach(opt => {
                if (!GuestAccess.canSearchMode(opt.value)) {
                    opt.remove();
                }
            });
            if (select.options.length > 0 && !GuestAccess.canSearchMode(select.value)) {
                select.value = select.options[0].value;
            }
        }
        const imgBtn = document.getElementById('btn-image-search');
        if (imgBtn) {
            const allowVisual = GuestAccess.canSearchMode('image') || GuestAccess.canSearchMode('video_image');
            imgBtn.style.display = allowVisual ? '' : 'none';
        }
    },

    _ensureVideoSearchOption() {
        const select = document.getElementById('search-type');
        if (!select) return;
        let option = select.querySelector('option[value="video-image"]');
        if (option) {
            option.textContent = GalleryI18n.t('search.mode.video_image');
            return;
        }
        option = document.createElement('option');
        option.value = 'video-image';
        option.textContent = GalleryI18n.t('search.mode.video_image');
        const imageOption = select.querySelector('option[value="image"]');
        if (imageOption && imageOption.nextSibling) {
            select.insertBefore(option, imageOption.nextSibling);
        } else {
            select.appendChild(option);
        }
    },

    _applyModeUI() {
        const typeSelect = document.getElementById('search-type');
        const input = document.getElementById('search-input');
        const imgBtn = document.getElementById('btn-image-search');
        const val = typeSelect ? typeSelect.value : 'filename';

        if (input) {
            if (val === 'image') {
                input.placeholder = GalleryI18n.t('search.placeholder.image');
            } else if (val === 'video-image') {
                input.placeholder = GalleryI18n.t('search.placeholder.video');
            } else if (val === 'color') {
                input.placeholder = GalleryI18n.t('search.placeholder.color');
            } else {
                input.placeholder = GalleryI18n.t('search.placeholder.text');
            }
        }

        if (imgBtn) {
            imgBtn.title = GalleryI18n.t(
                val === 'video-image' ? 'search.mode.video_image' : 'search.mode.image',
            );
        }
    },

    _bindEvents() {
        const input = document.getElementById('search-input');
        const btn = document.getElementById('btn-search');
        const typeSelect = document.getElementById('search-type');
        const imgBtn = document.getElementById('btn-image-search');

        if (btn) btn.addEventListener('click', () => this.execute());
        if (input) {
            input.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') this.execute();
            });
            input.addEventListener('input', () => {
                if (typeSelect && typeSelect.value === 'color') {
                    const hex = this._normalizeHexInput(input.value);
                    if (hex) {
                        const colorInput = document.getElementById('custom-color-input');
                        const hexLabel = document.getElementById('color-hex-label');
                        if (colorInput) colorInput.value = hex;
                        if (hexLabel) hexLabel.textContent = hex;
                    }
                }
            });
            input.addEventListener('focus', () => this._showHistory());
            input.addEventListener('blur', () => {
                setTimeout(() => this._hideHistory(), 200);
            });
        }
        if (typeSelect) {
            typeSelect.addEventListener('change', () => {
                this._applyModeUI();
                this._toggleColorPalette(typeSelect.value === 'color');
            });
        }
    },

    _escapeHtml(value) {
        return String(value ?? '').replace(/[&<>\x22\x27]/g, char => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '\x22': '&quot;', '\x27': '&#39;',
        }[char]));
    },

    _sanitizeCssColor(value) {
        const raw = String(value ?? '').trim();
        return /^#[0-9A-Fa-f]{3,8}$/.test(raw) ? raw : '#000000';
    },

    _normalizeHexInput(value) {
        const raw = String(value ?? '').trim();
        const m = raw.match(/^#?([0-9A-Fa-f]{6})$/);
        return m ? `#${m[1].toUpperCase()}` : '';
    },

    _clearOtherViewsForSearch({ hideColorToolbar = true } = {}) {
        App._personPageOverride = null;
        App._customViewOverride = null;
        if (typeof Faces !== 'undefined') {
            Faces._activePersonId = null;
            if (Faces._clearActive) Faces._clearActive();
        }
        if (typeof Sidebar !== 'undefined') {
            Sidebar._activeTagId = null;
            Sidebar._activeTagKey = null;
            Sidebar._favoritesActive = false;
            if (Sidebar._tagFilterActive && Sidebar._restoreFileTree) {
                Sidebar._restoreFileTree();
            } else {
                Sidebar._tagFilterActive = false;
            }
            if (Sidebar._clearActiveNodes) Sidebar._clearActiveNodes();
        }
        if (hideColorToolbar) {
            const bar = document.getElementById('color-toolbar');
            if (bar) {
                bar.style.display = 'none';
                bar.innerHTML = '';
            }
            this._lastColorSearch = null;
        }
    },

    async execute(options = {}) {
        const { resetPage = true } = options || {};
        const input = document.getElementById('search-input');
        const typeSelect = document.getElementById('search-type');
        if (resetPage && (!input || !typeSelect)) return;

        const query = resetPage
            ? (input ? input.value.trim() : '')
            : String(App.state.searchQuery || (input ? input.value.trim() : '')).trim();
        const type = resetPage
            ? (typeSelect ? typeSelect.value : 'filename')
            : (App.state.searchType || (typeSelect ? typeSelect.value : 'filename'));

        if (!query) return;
        if (type === 'image' || type === 'video-image') {
            // 以图搜图由拖拽/📷按钮触发，不需要输入框
            return;
        }
        if (type === 'color') {
            const hex = this._normalizeHexInput(query);
            if (hex) {
                if (resetPage) App.state.currentPage = 1;
                this._doColorSearch(hex);
            }
            return;
        }
        if (resetPage) {
            App.state.currentPage = 1;
        }
        this._clearOtherViewsForSearch({ hideColorToolbar: true });

        const params = new URLSearchParams({
            q: query,
            type: type,
            page: App.state.currentPage,
            per_page: App.state.perPage,
            sort_by: App.state.sortBy,
            sort_order: App.state.sortOrder,
        });

        try {
            const response = await fetch(`/api/search?${params}`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();

            App.state.currentPage = data.page;
            App.state.totalFiles = data.total;
            App.state.totalPages = data.total_pages;
            App.state.searchActive = true;
            App.state.searchType = type;
            App.state.searchQuery = query;

            if (data.files && data.files.length > 0) {
                // 搜索结果是按相关性/名称排序的分页视图：保持服务端顺序。
                Gallery.renderFiles(data.files, { groupByDate: false });
            } else {
                const grid = document.getElementById('gallery-grid');
                if (grid) grid.innerHTML = '';
                const empty = document.getElementById('gallery-empty');
                if (empty) empty.style.display = 'flex';
            }

            Pagination.update(data.page, data.total_pages, data.total);
            this._hideHistory();
        } catch (e) {
            console.error('搜索失败:', e);
        }
    },

    async _loadHistory() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        try {
            const response = await fetch('/api/search/history');
            const history = await response.json();
            this._renderHistory(history);
        } catch (e) {
            // 忽略
        }
    },

    _renderHistory(items) {
        let container = document.querySelector('.search-history');
        if (!container) {
            container = document.createElement('div');
            container.className = 'search-history';
            const wrap = document.querySelector('.search-input-wrap');
            if (wrap) {
                wrap.style.position = 'relative';
                wrap.appendChild(container);
            }
        }

        container.innerHTML = '';
        if (!items || !items.length) return;

        items.forEach(item => {
            const el = document.createElement('div');
            el.className = 'search-history-item';
            const typeSpan = document.createElement('span');
            typeSpan.className = 'history-type';
            typeSpan.textContent = item.search_type;
            const querySpan = document.createElement('span');
            querySpan.textContent = item.query;
            el.appendChild(typeSpan);
            el.appendChild(querySpan);
            el.addEventListener('click', () => {
                const input = document.getElementById('search-input');
                const typeSelect = document.getElementById('search-type');
                if (input) input.value = item.query;
                if (typeSelect) typeSelect.value = item.search_type;
                this._applyModeUI();
                this._hideHistory();
                if (item.search_type === 'color') {
                    this._toggleColorPalette(true);
                    App.state.currentPage = 1;
                    this._doColorSearch(item.query);
                } else if (item.search_type === 'image' || item.search_type === 'video-image') {
                    this._toggleColorPalette(false);
                    if (typeof App !== 'undefined' && App._showToast) {
                        App._showToast(
                            GalleryI18n.t(
                                item.search_type === 'video-image'
                                    ? 'search.placeholder.video'
                                    : 'search.placeholder.image'
                            ),
                            'info',
                        );
                    }
                } else {
                    this._toggleColorPalette(false);
                    this.execute();
                }
            });
            container.appendChild(el);
        });
    },

    _showHistory() {
        if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
        const container = document.querySelector('.search-history');
        if (container && container.children.length > 0) {
            container.classList.add('show');
        }
    },

    _hideHistory() {
        const container = document.querySelector('.search-history');
        if (container) container.classList.remove('show');
    },

    _bindImageSearchDrop() {
        const wrap = document.querySelector('.search-input-wrap');
        const imgBtn = document.getElementById('btn-image-search');
        if (!wrap) return;

        // 创建隐藏的 file input
        let fileInput = document.getElementById('image-search-file');
        if (!fileInput) {
            fileInput = document.createElement('input');
            fileInput.type = 'file';
            fileInput.id = 'image-search-file';
            fileInput.accept = 'image/*';
            fileInput.style.display = 'none';
            document.body.appendChild(fileInput);
        }

        // 📷 按钮：直接弹出文件选择
        if (imgBtn) {
            imgBtn.addEventListener('click', () => {
                const type = document.getElementById('search-type')?.value;
                const input = document.getElementById('search-input');
                if (type !== 'image' && type !== 'video-image') {
                    if (input) {
                        input.placeholder = GalleryI18n.t('search.select_visual_mode_explicit');
                    }
                    if (typeof App !== 'undefined' && App._showToast) {
                        App._showToast(GalleryI18n.t('search.select_visual_mode'), 'warning');
                    }
                    return;
                }
                fileInput.click();
            });
        }

        // 文件选择后触发搜索
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this._runVisualSearch(e.target.files[0]);
                e.target.value = '';  // 重置以允许重复选同一文件
            }
        });

        // 搜索框拖拽高亮
        wrap.addEventListener('dragover', (e) => {
            e.preventDefault();
            e.stopPropagation();
            wrap.classList.add('drag-over');
        });

        wrap.addEventListener('dragleave', (e) => {
            e.preventDefault();
            e.stopPropagation();
            wrap.classList.remove('drag-over');
        });

        wrap.addEventListener('drop', (e) => {
            e.preventDefault();
            e.stopPropagation();
            wrap.classList.remove('drag-over');

            const files = e.dataTransfer.files;
            if (files.length > 0 && files[0].type.startsWith('image/')) {
                this._runVisualSearch(files[0]);
            }
        });
    },

    _runVisualSearch(file) {
        const type = document.getElementById('search-type')?.value;
        const input = document.getElementById('search-input');
        if (type === 'image') {
            if (input) input.placeholder = GalleryI18n.t('search.searching_images');
            this._doImageSearch(file);
            return;
        }
        if (type === 'video-image') {
            if (input) input.placeholder = GalleryI18n.t('search.searching_videos');
            this._doVideoImageSearch(file);
            return;
        }

        if (input) {
            input.placeholder = GalleryI18n.t('search.select_visual_mode_explicit');
        }
        if (typeof App !== 'undefined' && App._showToast) {
            App._showToast(GalleryI18n.t('search.select_before_drop'), 'warning');
        }
    },

    async _doImageSearch(file) {
        const input = document.getElementById('search-input');
        this._lastVisualSearchFile = file;
        this._clearOtherViewsForSearch({ hideColorToolbar: true });

        const formData = new FormData();
        formData.append('image', file);

        try {
            const response = await apiFetch('/api/search/image', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();

            App.state.searchActive = true;
            App.state.searchType = 'image';
            App.state.searchQuery = file.name;

            if (data.files && data.files.length > 0) {
                // 按相似度降序排列（最相似的排最前）
                data.files.sort((a, b) => (b.similarity || 0) - (a.similarity || 0));
                Gallery.renderFiles(data.files, { groupByDate: false });
                Pagination.update(1, 1, data.files.length);
                if (input) {
                    input.placeholder = GalleryI18n.format('search.images_found', {
                        count: data.files.length,
                    });
                }
            } else {
                const grid = document.getElementById('gallery-grid');
                const message = GalleryI18n.getLocale() === 'zh' && data.message
                    ? data.message
                    : GalleryI18n.t('search.no_similar_images');
                if (grid) grid.innerHTML = `<p style="color:var(--text-muted);padding:20px;">${this._escapeHtml(message)}</p>`;
                if (input) {
                    input.placeholder = GalleryI18n.format('search.retry_with_image', {
                        message,
                    });
                }
            }
        } catch (e) {
            console.error('以图搜图失败:', e);
            if (input) input.placeholder = GalleryI18n.t('search.failed_retry');
        }
    },

    async _doVideoImageSearch(file) {
        const input = document.getElementById('search-input');
        this._lastVisualSearchFile = file;
        this._clearOtherViewsForSearch({ hideColorToolbar: true });

        const formData = new FormData();
        formData.append('image', file);

        try {
            const response = await apiFetch('/api/search/video-image', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();

            App.state.searchActive = true;
            App.state.searchType = 'video-image';
            App.state.searchQuery = file.name;

            if (data.files && data.files.length > 0) {
                data.files.sort((a, b) => (b.best_similarity || 0) - (a.best_similarity || 0));
                Gallery.renderFiles(data.files, {
                    groupByDate: false,
                    forceLayout: 'square',
                    cardMode: 'video-search',
                });
                Pagination.update(1, 1, data.files.length);
                if (input) {
                    input.placeholder = GalleryI18n.format('search.videos_found', {
                        count: data.files.length,
                    });
                }
            } else {
                const grid = document.getElementById('gallery-grid');
                const message = GalleryI18n.getLocale() === 'zh' && data.message
                    ? data.message
                    : GalleryI18n.t('search.no_similar_videos');
                if (grid) grid.innerHTML = `<p style="color:var(--text-muted);padding:20px;">${this._escapeHtml(message)}</p>`;
                if (input) {
                    input.placeholder = GalleryI18n.format('search.retry_with_image', {
                        message,
                    });
                }
            }
        } catch (e) {
            console.error('以图搜视频失败:', e);
            if (input) input.placeholder = GalleryI18n.t('search.failed_retry');
        }
    },

    rerunCurrentVisualSearch() {
        if (!this._lastVisualSearchFile) return;
        if (App.state.searchType === 'image') {
            this._doImageSearch(this._lastVisualSearchFile);
        } else if (App.state.searchType === 'video-image') {
            this._doVideoImageSearch(this._lastVisualSearchFile);
        }
    },

    // ========== 色调搜索 ==========

    _toggleColorPalette(show) {
        let palette = document.getElementById('color-palette');
        if (show) {
            if (!palette) {
                this._createColorPalette();
            } else {
                palette.classList.toggle('show');
            }
        } else {
            if (palette) palette.classList.remove('show');
        }
    },

    _createColorPalette() {
        const palette = document.createElement('div');
        palette.id = 'color-palette';
        palette.className = 'color-palette show';

        palette.innerHTML = `
            <button id="palette-close" class="palette-close">✕</button>
            <div class="color-custom">
                <label class="color-label"></label>
                <input type="color" id="custom-color-input" value="#FF5733" />
                <span id="color-hex-label" class="color-hex-label">#FF5733</span>
            </div>
            <div class="color-swatch-grid">
                ${this.colorSwatches.map(color => `
                    <button type="button" class="color-swatch" data-color="${color}"
                        style="--swatch:${color};background:${color}" title="${color}"></button>
                `).join('')}
            </div>
            <div class="color-tolerance">
                <label class="color-similarity-label"></label>
                <input type="number" id="tolerance-input" class="tol-number" min="1" max="100" value="${App.state.colorTolerance}" />
                <input type="range" id="tolerance-slider" min="1" max="100" value="${App.state.colorTolerance}" />
            </div>
            <button id="color-search-go" class="color-search-btn"></button>
        `;
        this._applyColorPaletteLocale(palette);

        const searchArea = document.querySelector('.search-area');
        if (searchArea) {
            searchArea.style.position = 'relative';
            searchArea.appendChild(palette);
        }

        // 关闭按钮
        document.getElementById('palette-close')?.addEventListener('click', () => {
            palette.classList.remove('show');
        });

        // 颜色选择器实时更新 HEX 标签
        const colorInput = document.getElementById('custom-color-input');
        const hexLabel = document.getElementById('color-hex-label');
        if (colorInput) {
            colorInput.addEventListener('input', (e) => {
                if (hexLabel) hexLabel.textContent = e.target.value.toUpperCase();
            });
        }

        palette.querySelectorAll('.color-swatch').forEach((swatch) => {
            swatch.addEventListener('click', () => {
                const color = swatch.dataset.color;
                if (!color) return;
                const sameColor = App.state.searchActive
                    && App.state.searchType === 'color'
                    && String(App.state.searchQuery || '').toUpperCase() === color.toUpperCase();
                if (sameColor) {
                    this._clearColorSearch();
                    return;
                }
                if (colorInput) colorInput.value = color;
                if (hexLabel) hexLabel.textContent = color;
                palette.querySelectorAll('.color-swatch').forEach(
                    item => item.classList.toggle('selected', item === swatch)
                );
                App.state.currentPage = 1;
                this._doColorSearch(color);
            });
        });

        // 容差：滑块 ↔ 数字输入框 双向同步
        const slider = document.getElementById('tolerance-slider');
        const numInput = document.getElementById('tolerance-input');
        if (slider && numInput) {
            slider.addEventListener('input', (e) => {
                const v = parseInt(e.target.value);
                App.state.colorTolerance = v;
                numInput.value = v;
            });
            slider.addEventListener('change', () => {
                if (App.state.searchActive && App.state.searchType === 'color') {
                    this._doColorSearch(App.state.searchQuery);
                }
            });
            numInput.addEventListener('input', (e) => {
                let v = parseInt(e.target.value) || 1;
                v = Math.max(1, Math.min(100, v));
                App.state.colorTolerance = v;
                slider.value = v;
            });
            numInput.addEventListener('change', () => {
                numInput.value = App.state.colorTolerance;
                if (App.state.searchActive && App.state.searchType === 'color') {
                    this._doColorSearch(App.state.searchQuery);
                }
            });
        }

        // 搜索按钮
        document.getElementById('color-search-go')?.addEventListener('click', () => {
            if (colorInput) {
                App.state.currentPage = 1;
                this._doColorSearch(colorInput.value);
            }
        });
    },

    _applyColorPaletteLocale(palette) {
        const close = palette.querySelector('#palette-close');
        if (close) close.title = GalleryI18n.t('common.collapse');
        const colorLabel = palette.querySelector('.color-label');
        if (colorLabel) colorLabel.textContent = GalleryI18n.t('search.color');
        const swatchGrid = palette.querySelector('.color-swatch-grid');
        if (swatchGrid) swatchGrid.setAttribute(
            'aria-label',
            GalleryI18n.t('search.common_colors'),
        );
        palette.querySelectorAll('.color-swatch').forEach((swatch) => {
            swatch.setAttribute('aria-label', GalleryI18n.format(
                'search.select_color',
                { color: swatch.dataset.color },
            ));
        });
        const similarity = palette.querySelector('.color-similarity-label');
        if (similarity) similarity.textContent = GalleryI18n.t('search.similarity');
        const search = palette.querySelector('#color-search-go');
        if (search) search.textContent = GalleryI18n.t('common.search');
    },

    _clearColorSearch(reload = true) {
        const bar = document.getElementById('color-toolbar');
        if (bar) {
            bar.style.display = 'none';
            bar.innerHTML = '';
        }
        document.querySelectorAll('.color-swatch.selected').forEach((swatch) => {
            swatch.classList.remove('selected');
        });
        this._lastColorSearch = null;
        App.state.searchActive = false;
        App.state.searchType = '';
        App.state.searchQuery = '';
        App.state.currentPage = 1;
        if (reload) App.loadGallery();
    },

    async _doColorSearch(hexColor) {
        this._clearOtherViewsForSearch({ hideColorToolbar: false });
        // 同步色板颜色选择器
        const colorInput = document.getElementById('custom-color-input');
        const hexLabel = document.getElementById('color-hex-label');
        if (colorInput) colorInput.value = hexColor;
        if (hexLabel) hexLabel.textContent = hexColor.toUpperCase();

        const params = new URLSearchParams({
            hex: hexColor,
            tolerance: App.state.colorTolerance,
            page: App.state.currentPage,
            per_page: App.state.perPage,
        });

        try {
            const response = await fetch(`/api/search/color?${params}`);
            if (!response.ok) {
                throw new Error(GalleryI18n.format('search.color_request_failed', {
                    status: response.status,
                }));
            }
            const data = await response.json();

            App.state.currentPage = data.page;
            App.state.totalFiles = data.total;
            App.state.totalPages = data.total_pages;
            App.state.searchActive = true;
            App.state.searchType = 'color';
            App.state.searchQuery = hexColor;

            if (data.files && data.files.length > 0) {
                Gallery.renderFiles(data.files);
            } else {
                const grid = document.getElementById('gallery-grid');
                if (grid) {
                    grid.innerHTML = `<p style="color:var(--text-muted);padding:20px;">${this._escapeHtml(GalleryI18n.format('search.no_color_images', {
                        color: hexColor,
                    }))}</p>`;
                }
            }

            Pagination.update(data.page, data.total_pages, data.total);
            this._showColorToolbar(hexColor, data.total);
        } catch (e) {
            console.error('色调搜索失败:', e);
        }
    },

    /**
     * 显示色调搜索工具栏（嵌入图库顶部）
     */
    _showColorToolbar(hexColor, total) {
        this._lastColorSearch = { hex: hexColor, total };
        let bar = document.getElementById('color-toolbar');
        if (!bar) {
            bar = document.createElement('div');
            bar.id = 'color-toolbar';
            bar.className = 'color-toolbar';
            const container = document.getElementById('gallery-container');
            if (container) container.insertBefore(bar, container.firstChild);
        }

        const safeCssColor = this._sanitizeCssColor(hexColor);
        const safeSummary = this._escapeHtml(GalleryI18n.format('search.color_summary', {
            color: hexColor,
            total,
        }));
        const safeSimilarity = this._escapeHtml(GalleryI18n.t('search.similarity'));
        const safeCloseTitle = this._escapeHtml(GalleryI18n.t('search.close_color'));
        const safeTol = Math.max(1, Math.min(100, parseInt(App.state.colorTolerance, 10) || 30));
        bar.innerHTML = `
            <span class="ct-color-dot" style="background:${safeCssColor}"></span>
            <span class="ct-label">${safeSummary}</span>
            <label class="ct-tolerance">${safeSimilarity}
                <input type="number" id="ct-tol-num" class="tol-number" min="1" max="100" value="${safeTol}" />
                <input type="range" id="ct-tol-slider" min="1" max="100" value="${safeTol}" />
            </label>
            <button id="ct-close" class="ct-close" title="${safeCloseTitle}">✕</button>
        `;
        bar.style.display = 'flex';

        // 滑块 ↔ 数字输入框 双向同步
        const slider = document.getElementById('ct-tol-slider');
        const numInput = document.getElementById('ct-tol-num');
        if (slider && numInput) {
            const syncAll = (v) => {
                App.state.colorTolerance = v;
                // 同步色板里的控件
                const ps = document.getElementById('tolerance-slider');
                const pn = document.getElementById('tolerance-input');
                if (ps) ps.value = v;
                if (pn) pn.value = v;
            };
            slider.addEventListener('input', (e) => {
                const v = parseInt(e.target.value);
                numInput.value = v;
                syncAll(v);
            });
            slider.addEventListener('change', () => {
                App.state.currentPage = 1;
                this._doColorSearch(hexColor);
            });
            numInput.addEventListener('input', (e) => {
                let v = parseInt(e.target.value) || 1;
                v = Math.max(1, Math.min(100, v));
                slider.value = v;
                syncAll(v);
            });
            numInput.addEventListener('change', () => {
                numInput.value = App.state.colorTolerance;
                App.state.currentPage = 1;
                this._doColorSearch(hexColor);
            });
        }

        // 关闭按钮
        document.getElementById('ct-close')?.addEventListener('click', () => {
            this._clearColorSearch();
        });
    },
};

document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Search.init()));
