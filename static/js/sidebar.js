/**
 * AISmart Gallery - 侧边栏模块
 * 文件目录树 + 标签文件夹 + 收藏文件夹
 */

/*
 * The catalog is shared by the sidebar, the viewer's Tagify editor, and any
 * other panel that needs the tag names.  Keep the request in a process-wide
 * object rather than on Sidebar so a second script/module cannot start a
 * second cold /api/tags query.  A caller may ignore a stale promise, but must
 * not abort the shared transport while another caller can still use it.
 */
const TagCatalogStore = (() => {
    const host = typeof globalThis !== 'undefined' ? globalThis : window;
    if (host.__AISmartTagCatalogStore) return host.__AISmartTagCatalogStore;

    const catalogEntries = new Map();
    const statsEntries = new Map();
    let catalogRequestSerial = 0;

    const normalizeFilters = (filters = {}) => ({
        wdMin: String(filters.wdMin ?? '0.75'),
        ramMin: String(filters.ramMin ?? '0.75'),
        sceneTopK: String(filters.sceneTopK ?? '5'),
    });

    const normalizeCatalog = (payload) => {
        // Legacy /api/tags returns the array directly.  The new catalog route
        // wraps it so names can be rendered before stats are ready.
        if (Array.isArray(payload)) {
            return {items: payload, catalog_revision: '', stats: null, legacy: true};
        }
        return {
            items: Array.isArray(payload?.items) ? payload.items : [],
            catalog_revision: payload?.catalog_revision ?? '',
            stats: payload?.stats || null,
            legacy: false,
        };
    };

    const fetchCatalog = (locale, filters, force) => {
        const key = String(locale || 'zh');
        const existing = catalogEntries.get(key);
        if (existing && !force) return existing.promise;

        const normalized = normalizeFilters(filters);
        const query = new URLSearchParams({
            lang: key,
            wd_min: normalized.wdMin,
            ram_min: normalized.ramMin,
            scene_top_k: normalized.sceneTopK,
        });
        const serial = ++catalogRequestSerial;
        // no-cache（可再验证）而不是 no-store：服务端已给 catalog 强 ETag，
        // 复用缓存后重复访问是 304（几百字节）而不是 4.1MB 全量重发。
        const promise = fetch(`/api/tags/catalog?${query.toString()}`, {cache: 'no-cache'})
            .then(async (response) => {
                if (response.status === 304) {
                    const cached = catalogEntries.get(key)?.payload;
                    if (cached) return cached;
                    // 浏览器有缓存但本页还没有数据（例如首次加载时命中上次会话的缓存）：
                    // 必须先拿到一份完整响应，否则这里会硬失败。
                    const reloaded = await fetch(
                        `/api/tags/catalog?${query.toString()}`, {cache: 'reload'}
                    );
                    if (!reloaded.ok) throw new Error(`HTTP ${reloaded.status}`);
                    return normalizeCatalog(await reloaded.json());
                }
                if (!response.ok) {
                    // Keep compatibility with a server that has not exposed
                    // /catalog yet; only this shared request may fall back.
                    if (response.status === 404) {
                        const legacyQuery = new URLSearchParams({
                            lang: key,
                            wd_min: normalized.wdMin,
                            ram_min: normalized.ramMin,
                            scene_top_k: normalized.sceneTopK,
                        });
                        const legacy = await fetch(
                            `/api/tags?${legacyQuery.toString()}`, {cache: 'no-store'}
                        );
                        if (!legacy.ok) throw new Error(`HTTP ${legacy.status}`);
                        return normalizeCatalog(await legacy.json());
                    }
                    throw new Error(`HTTP ${response.status}`);
                }
                return normalizeCatalog(await response.json());
            })
            .then((result) => {
                const current = catalogEntries.get(key);
                if (!current || current.serial !== serial) return result;
                current.rows = result.items;
                current.revision = result.catalog_revision;
                current.payload = result;
                return result;
            })
            .catch((error) => {
                const current = catalogEntries.get(key);
                if (current?.serial === serial) catalogEntries.delete(key);
                throw error;
            });
        catalogEntries.set(key, {
            promise, serial, rows: existing?.rows || [],
            revision: existing?.revision || '', payload: existing?.payload || null,
        });
        return promise;
    };

    const fetchStats = (filters, force) => {
        const normalized = normalizeFilters(filters);
        const key = `${normalized.wdMin}:${normalized.ramMin}:${normalized.sceneTopK}`;
        const existing = statsEntries.get(key);
        if (existing && !force) return existing.promise;
        const query = new URLSearchParams({
            wd_min: normalized.wdMin,
            ram_min: normalized.ramMin,
            scene_top_k: normalized.sceneTopK,
        });
        // 同上：stats 每次服务端要算 ~637ms，允许再验证才能用上 ETag/304
        const promise = fetch(`/api/tags/stats?${query.toString()}`, {cache: 'no-cache'})
            .then(async (response) => {
                if (response.status === 304) {
                    const cached = statsEntries.get(key)?.payload;
                    if (cached) return cached;
                    // 同 catalog：本页无数据时必须强制取一份完整响应
                    const reloaded = await fetch(
                        `/api/tags/stats?${query.toString()}`, {cache: 'reload'}
                    );
                    if (!reloaded.ok) throw new Error(`HTTP ${reloaded.status}`);
                    return reloaded.json();
                }
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                return response.json();
            })
            .then((result) => {
                const current = statsEntries.get(key);
                if (current?.promise === promise) current.payload = result;
                return result;
            })
            .catch((error) => {
                const current = statsEntries.get(key);
                if (current?.promise === promise) statsEntries.delete(key);
                throw error;
            });
        statsEntries.set(key, {promise, payload: existing?.payload || null});
        return promise;
    };

    const store = {
        getCatalog(locale, filters, options = {}) {
            return fetchCatalog(locale, filters, Boolean(options.force));
        },
        peekCatalog(locale) {
            const entry = catalogEntries.get(String(locale || 'zh'));
            return entry?.payload || null;
        },
        getStats(filters, options = {}) {
            return fetchStats(filters, Boolean(options.force));
        },
        peekStats(filters = {}) {
            const normalized = normalizeFilters(filters);
            const key = `${normalized.wdMin}:${normalized.ramMin}:${normalized.sceneTopK}`;
            return statsEntries.get(key)?.payload || null;
        },
        invalidateCatalog(locale) {
            if (locale) catalogEntries.delete(String(locale));
            else catalogEntries.clear();
        },
        invalidateStats() {
            statsEntries.clear();
        },
    };
    host.__AISmartTagCatalogStore = store;
    return store;
})();

const Sidebar = {
    currentFolder: '',
    _hiddenTags: new Set(),      // "source:tagId" —— 主动隐藏的标签
    _showAllSources: new Set(),  // 前端临时"全部显示"的源（眼睛状态不变）
    treeData: {},
    _tagFilterActive: false,
    _activeTagId: null,
    _favoritesActive: false,
    _tagGalleryRequestSeq: 0,
    _tagPagingViewKey: '',
    _tagTimelineViewKey: '',
    _tagCursorByPage: new Map([[1, null]]),
    _tagPageCache: new Map(),
    _tagPageCacheLimit: 12,
    _tagTotalAbortController: null,
    _tagDirectoryAbortController: null,
    _tagDirectoryRequestSeq: 0,
    _tagDirectoryViewKey: '',
    _tagStatsAbortController: null,
    _tagCatalogLoadSeq: 0,
    _tagStatsRequestSeq: 0,
    _tagStatsState: 'building',
    _tagStatsRevision: '',
    _tagCatalogRevision: '',
    _tagStatsPollTimer: null,
    _tagStatsPollStartDelayMs: 1000,
    _tagStatsPollMaxDelayMs: 10000,
    _tagStatsPollDelayMs: 1000,
    _tagDomItems: new Map(),
    _tagCountGroups: new Map(),
    _tagRowsById: new Map(),

    /**
     * 初始化侧边栏
     */
    init() {
        this._bindToggle();
        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const canFolders = typeof GuestAccess === 'undefined' || GuestAccess.canArea('folders');
        const canTags = typeof GuestAccess === 'undefined' || GuestAccess.canArea('tags');
        const canFavorites = typeof GuestAccess === 'undefined' || GuestAccess.canArea('favorites');
        if (canFavorites) this._bindFavorites();
        if (canTags) this._bindTagFilters();
        if (canFolders) this.loadFileTree();
        if (canTags) this.loadTags();
        if (canFavorites) this._loadFavoritesCount();
        void isGuest;
    },

    /**
     * 绑定折叠切换
     */
    _setToggleArrow(el, icon) {
        if (!el) return false;
        const nodes = el.childNodes || [];
        for (let i = 0; i < nodes.length; i += 1) {
            const node = nodes[i];
            if (node.nodeType === 3 && /[\u25B6\u25BC]/.test(node.nodeValue || '')) {
                node.nodeValue = node.nodeValue.replace(/[\u25B6\u25BC]/, icon);
                return true;
            }
            if (node.nodeType === 1) {
                if (this._setToggleArrow(node, icon)) return true;
                if ((!node.childNodes || !node.childNodes.length)
                    && /[\u25B6\u25BC]/.test(node.textContent || '')) {
                    node.textContent = node.textContent.replace(/[\u25B6\u25BC]/, icon);
                    return true;
                }
            }
        }
        return false;
    },

    _setSectionExpanded(targetId, expanded, toggleEl = null) {
        const body = document.getElementById(targetId);
        if (!body) return;

        body.classList.toggle('collapsed', !expanded);
        body.classList.toggle('expanded', expanded);
        if (expanded) {
            body.scrollTop = 0;
        }

        const toggle = toggleEl
            || (typeof document.querySelector === 'function'
                ? document.querySelector(`.sidebar-toggle[data-target="${targetId}"]`)
                : null);
        if (toggle) {
            this._setToggleArrow(toggle, expanded ? '\u25BC' : '\u25B6');
        }
    },

    _syncToggleArrows() {
        document.querySelectorAll('.sidebar-toggle[data-target]').forEach(el => {
            const targetId = el.getAttribute('data-target');
            const body = targetId ? document.getElementById(targetId) : null;
            if (!body) return;
            const isExpanded = body.classList.contains('expanded') && !body.classList.contains('collapsed');
            this._setToggleArrow(el, isExpanded ? '\u25BC' : '\u25B6');
        });
    },

    _bindToggle() {
        document.querySelectorAll('.sidebar-toggle').forEach(el => {
            el.addEventListener('click', () => {
                const targetId = el.getAttribute('data-target');
                const body = document.getElementById(targetId);
                if (!body) return;

                const isCollapsed = body.classList.contains('collapsed');
                this._setSectionExpanded(targetId, isCollapsed, el);
            });
        });
        if (!this._toggleLocaleSyncBound && typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
            this._toggleLocaleSyncBound = true;
            window.addEventListener('gallery:locale-changed', () => this._syncToggleArrows());
        }
    },

    /**
     * 绑定收藏点击
     */
    _bindFavorites() {
        const favBtn = document.getElementById('btn-favorites');
        if (favBtn) {
            this._favoritesBound = true;
            favBtn.addEventListener('contextmenu', (e) => {
                if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
                e.preventDefault();
                e.stopPropagation();
                this._showFolderContextMenu(e, '__favorites__', '收藏夹');
            });

        favBtn.addEventListener('click', () => {
                // Toggle: 再次点击收藏则退出
                if (this._favoritesActive) {
                    this._returnToAllFiles();
                    return;
                }
                this._tagFilesAbortController?.abort();
                this._tagDirectoryAbortController?.abort();
                this._tagDirectoryRequestSeq += 1;
                this._tagTotalAbortController?.abort();
                this._tagStatsAbortController?.abort();
                this._tagStatsRequestSeq += 1;
                if (this._tagStatsPollTimer) {
                    clearTimeout(this._tagStatsPollTimer);
                    this._tagStatsPollTimer = null;
                }
                this._tagGalleryRequestSeq += 1;
                if (typeof Timeline !== 'undefined' && Timeline.cancel) {
                    Timeline.cancel();
                }
                this._activeTagId = null;
                this._favoritesActive = true;
                this.currentFolder = '__favorites__';
                App._personPageOverride = null;
                if (typeof Faces !== 'undefined') {
                    Faces._activePersonId = null;
                    if (Faces._clearActive) Faces._clearActive();
                }
                this._clearActiveNodes();
                favBtn.classList.add('active');
                App.state.currentFolder = '';
                this._restoreFileTree();
                this._loadFavorites();
            });
        }
    },

    _allCustomViewFiles: [],  // 收藏/标签的全部文件（前端分页用）

    /**
     * 加载收藏文件
     */
    async _loadFavorites() {
        this._favoritesActive = true;
        this._tagFilterActive = false;
        const result = await this._renderCustomViewPage(1);
        const countEl = document.getElementById('fav-count');
        if (countEl) countEl.textContent = result.total || 0;
        // 时间线联动：收藏视图的时间分布
        if (typeof Timeline !== 'undefined') Timeline.load({favorite: 1});
    },

    /**
     * 分页渲染（收藏/标签通用；后端分页，按视图维度请求）
     */
    _tagViewParams(page, pageSize) {
        const params = new URLSearchParams({
            tag: this._activeTagKey,
            folder: App.state.currentFolder || '',
            page: String(page),
            per_page: String(pageSize),
            defer_total: '1',
            wd_min: this._tagFilters.wdMin,
            ram_min: this._tagFilters.ramMin,
            scene_top_k: this._tagFilters.sceneTopK,
        });
        if (App.state.selectedTimeline.length) {
            params.set('timeline', App.state.selectedTimeline.join(','));
        }
        if (App.state.filterType) params.set('file_type', App.state.filterType);
        if (App.state.filterExtensions) params.set('extensions', App.state.filterExtensions);
        return params;
    },

    _rememberTagPage(key, data) {
        this._tagPageCache.delete(key);
        this._tagPageCache.set(key, data);
        while (this._tagPageCache.size > this._tagPageCacheLimit) {
            this._tagPageCache.delete(this._tagPageCache.keys().next().value);
        }
    },

    _resetTagPaging(viewKey) {
        this._tagPagingViewKey = viewKey;
        this._tagCursorByPage = new Map([[1, null]]);
        this._tagPageCache.clear();
        this._tagTotalAbortController?.abort();
        this._tagTotalAbortController = null;
    },

    async _loadTagTotal(params, viewKey, requestId, hasMore) {
        this._tagTotalAbortController?.abort();
        const controller = new AbortController();
        this._tagTotalAbortController = controller;
        const totalParams = new URLSearchParams(params);
        totalParams.delete('page');
        totalParams.delete('cursor');
        totalParams.delete('defer_total');
        try {
            const response = await fetch(`/api/gallery/tag-total?${totalParams}`, {
                signal: controller.signal,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (!this._tagFilterActive
                || requestId !== this._tagGalleryRequestSeq
                || viewKey !== this._tagPagingViewKey) {
                return null;
            }
            App.state.totalFiles = data.total;
            App.state.totalPages = data.total_pages;
            Pagination.update(App.state.currentPage, data.total_pages, data.total);
            return data;
        } catch (error) {
            if (error.name === 'AbortError') return null;
            if (this._tagFilterActive
                && requestId === this._tagGalleryRequestSeq
                && viewKey === this._tagPagingViewKey) {
                Pagination.updatePending(App.state.currentPage, hasMore, true);
            }
            console.error('加载标签精确总数失败:', error);
            return null;
        } finally {
            if (this._tagTotalAbortController === controller) {
                this._tagTotalAbortController = null;
            }
        }
    },

    async _renderCustomViewPage(page) {
        const pageSize = App.state.perPage || (window.__CONFIG__ && window.__CONFIG__.DEFAULT_PAGE_SIZE) || 200;
        let files = [];
        let total = 0;
        if (this._tagFilterActive && this._activeTagKey) {
            const params = this._tagViewParams(page, pageSize);
            const viewParams = new URLSearchParams(params);
            viewParams.delete('page');
            viewParams.delete('defer_total');
            const viewKey = viewParams.toString();
            const directoryParams = new URLSearchParams(viewParams);
            directoryParams.delete('folder');
            const directoryViewKey = directoryParams.toString();
            const viewChanged = viewKey !== this._tagPagingViewKey;
            if (viewChanged) {
                this._resetTagPaging(viewKey);
                // The directory tree is independent of the selected folder;
                // refresh it only when the tag/filter snapshot changes.
                if (directoryViewKey !== this._tagDirectoryViewKey) {
                    this._tagDirectoryViewKey = directoryViewKey;
                    if (typeof GuestAccess === 'undefined' || GuestAccess.canArea('folders')) {
                        void this._loadTagDirectoryTree();
                    }
                }
            }

            const knownCursor = this._tagCursorByPage.get(page);
            if (page > 1 && knownCursor !== undefined && knownCursor !== null) {
                params.set('cursor', String(knownCursor));
            }
            const cacheKey = params.toString();
            const requestId = ++this._tagGalleryRequestSeq;
            this._tagFilesAbortController?.abort();
            const controller = new AbortController();
            this._tagFilesAbortController = controller;
            let data = this._tagPageCache.get(cacheKey);
            try {
                if (!data) {
                    const response = await fetch(`/api/gallery?${params}`, {
                        signal: controller.signal,
                    });
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    data = await response.json();
                    this._rememberTagPage(cacheKey, data);
                }
                if (!this._tagFilterActive
                    || requestId !== this._tagGalleryRequestSeq
                    || viewKey !== this._tagPagingViewKey) {
                    return {files: [], total: null, stale: true};
                }
                files = data.files || [];
                total = data.total;
                if (data.next_cursor !== null && data.next_cursor !== undefined) {
                    this._tagCursorByPage.set(page + 1, data.next_cursor);
                }

                App.state.currentPage = data.page || page;
                // 标签视图按 file_id 游标分页：必须保持服务端顺序，
                // 否则「时间流」按日期重排会让不同每页数量看起来不一致。
                Gallery.renderFiles(files, { groupByDate: false });
                let totalPromise = Promise.resolve(data);
                if (data.total_pending) {
                    App.state.totalFiles = null;
                    App.state.totalPages = 0;
                    Pagination.updatePending(App.state.currentPage, Boolean(data.has_more));
                    totalPromise = this._loadTagTotal(
                        params, viewKey, requestId, Boolean(data.has_more)
                    );
                } else {
                    App.state.totalFiles = data.total;
                    App.state.totalPages = data.total_pages;
                    Pagination.update(App.state.currentPage, data.total_pages, data.total);
                }

                const timelineParams = new URLSearchParams({
                    tag: this._activeTagKey,
                    wd_min: this._tagFilters.wdMin,
                    ram_min: this._tagFilters.ramMin,
                    scene_top_k: this._tagFilters.sceneTopK,
                });
                if (App.state.currentFolder) {
                    timelineParams.set('folder', App.state.currentFolder);
                }
                if (App.state.filterType) timelineParams.set('file_type', App.state.filterType);
                if (App.state.filterExtensions) timelineParams.set('extensions', App.state.filterExtensions);
                const timelineKey = timelineParams.toString();
                if (timelineKey !== this._tagTimelineViewKey
                    && this._tagFilterActive
                    && requestId === this._tagGalleryRequestSeq
                    && viewKey === this._tagPagingViewKey
                    && typeof Timeline !== 'undefined') {
                    // The exact total can take tens of seconds on very large
                    // tags; the timeline must not queue behind it.
                    this._tagTimelineViewKey = timelineKey;
                    void Timeline.load(Object.fromEntries(timelineParams));
                }

                App._customViewOverride = (targetPage) => this._renderCustomViewPage(targetPage);
                return {files, total, totalPromise, requestId, viewKey};
            } catch (error) {
                if (error.name !== 'AbortError') {
                    console.error('加载标签文件失败:', error);
                }
                return {files: [], total: null, stale: true, error};
            } finally {
                if (this._tagFilesAbortController === controller) {
                    this._tagFilesAbortController = null;
                }
            }
        } else if (this._favoritesActive) {
            // 收藏视图：favorites 接口后端分页
            try {
                const resp = await fetch(`/api/favorites?page=${page}&per_page=${pageSize}`);
                const data = await resp.json();
                files = data.files || [];
                total = data.total || files.length;
            } catch (e) {
                console.error('加载收藏失败:', e);
            }
        } else {
            files = this._allCustomViewFiles || [];
            total = files.length;
        }

        const totalPages = Math.max(1, Math.ceil(total / pageSize));
        const safePage = Math.min(Math.max(1, page), totalPages);

        App.state.currentPage = safePage;
        App.state.totalPages = totalPages;

        Gallery.renderFiles(files, { groupByDate: false });
        Pagination.update(safePage, totalPages, total);

        // 设置翻页拦截
        App._customViewOverride = (p) => {
            this._renderCustomViewPage(p);
        };
        return {files, total};
    },

    /**
     * 加载收藏计数（仅更新数字，不加载文件）
     */
    async _loadFavoritesCount() {
        try {
            const response = await fetch('/api/favorites?per_page=1');
            const data = await response.json();
            const countEl = document.getElementById('fav-count');
            if (countEl) countEl.textContent = data.total || 0;
        } catch (e) {
            // 静默失败
        }
    },

    /**
     * 刷新侧边栏计数。
     *
     * Closing the viewer used to issue a cold /api/tags request every time.
     * The catalog is now shared and rendered independently from statistics;
     * keep this routine cheap and only refresh the small favorites counter by
     * default.  Callers that actually changed tag data can opt into a stats
     * refresh without reloading names/categories.
     */
    refreshCounts({refreshTags = false, refreshCatalog = false} = {}) {
        this._loadFavoritesCount();
        if (refreshCatalog) {
            TagCatalogStore.invalidateCatalog(this._tagLocale);
            this.loadTags({forceCatalog: true});
            return;
        }
        if (refreshTags && this._tagRows.length) {
            this.refreshTagStats({force: true});
        }
    },

    /** Merge a user-tag mutation into the already rendered catalog without a
     * cold reload.  The server response contains the source-qualified tag;
     * this keeps the sidebar current while the persisted stats refreshes. */
    upsertTagRow(tag) {
        if (!tag || !tag.id) return;
        const existing = this._tagRowsById.get(String(tag.id));
        if (existing) Object.assign(existing, tag);
        else {
            this._tagRows.push(tag);
            this._tagRowsById.set(String(tag.id), tag);
        }
        this._renderTags(this._tagRows);
    },

    /**
     * 加载文件目录树
     */
    async loadFileTree(parentPath) {
        this._tagDirectoryAbortController?.abort();
        this._tagDirectoryRequestSeq += 1;
        this._tagDirectoryViewKey = '';
        this._tagFilterActive = false;
        const container = document.getElementById('file-tree');
        if (!container) return;

        const path = parentPath || '';

        try {
            const response = await fetch(`/api/file_tree?path=${encodeURIComponent(path)}`);
            const nodes = await response.json();

            if (!parentPath) {
                container.innerHTML = '';
            }

            const escapedPath = this._escapeCssValue(parentPath);
            const targetEl = parentPath
                ? container.querySelector(`[data-path="${escapedPath}"] .tree-children`)
                : container;

            if (!targetEl) {
                // 如果是首次加载根目录
                this._renderTreeNodes(nodes, container, 0);
            } else {
                this._renderTreeNodes(nodes, targetEl, 0);
            }
        } catch (e) {
            console.error('加载文件树失败:', e);
        }
    },

    /**
     * 渲染文件树节点
     */
    _escapeCssValue(value) {
        if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
            return CSS.escape(String(value ?? ''));
        }
        return String(value ?? '').replace(/([\\\x22\[\]])/g, '\\$1');
    },

    _renderTreeNodes(nodes, parentEl, depth, treeContext = null) {
        const isTagTree = Boolean(treeContext?.tagKey);
        nodes.forEach(node => {
            const nodeEl = document.createElement('div');
            nodeEl.className = 'tree-node-wrap';
            nodeEl.dataset.path = node.data.path;

            const header = document.createElement('div');
            header.className = 'tree-node';
            header.style.paddingLeft = `${8 + depth * 16}px`;

            const icon = document.createElement('span');
            icon.className = 'node-icon';
            icon.textContent = node.children ? '\u25B6' : '\u2022';
            if (node.children) {
                icon.style.cursor = 'pointer';
            }

            const label = document.createElement('span');
            label.className = 'node-label';
            label.textContent = node.data.name;
            label.style.cursor = 'pointer';

            const count = document.createElement('span');
            count.className = 'node-count';
            count.textContent = `(${node.data.file_count})`;

            header.appendChild(icon);
            header.appendChild(label);
            header.appendChild(count);
            nodeEl.appendChild(header);

            // 子节点容器
            if (node.children) {
                const childContainer = document.createElement('div');
                childContainer.className = 'tree-children';
                childContainer.style.display = 'none';
                nodeEl.appendChild(childContainer);
            }

            // 点击箭头图标：仅展开/折叠，不导航
            if (node.children) {
                icon.addEventListener('click', (e) => {
                    e.stopPropagation();
                    if (isTagTree) {
                        this._toggleTagTreeNode(nodeEl, node, depth, treeContext);
                    } else {
                        this._toggleTreeNode(nodeEl, node, depth);
                    }
                });
            }

            // 普通文件夹树右键菜单：支持一键预热目录到 SSD 媒体缓存
            if (!isTagTree && node.data && node.data.path) {
                header.addEventListener('contextmenu', (e) => {
                    if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) return;
                    e.preventDefault();
                    e.stopPropagation();
                    this._showFolderContextMenu(e, node.data.path, node.text || node.data.path);
                });
            }

            // 点击整行：普通树进入文件夹；标签树保留标签并叠加目录筛选
            // 名称点击永远=进入该文件夹（立即打开它的缩略图）；已展开的节点同时收起，
            // 未展开的同时展开。收起绝不吞掉进入动作（用户 2026-09-14 报障修复）。
            header.addEventListener('click', async (e) => {
                e.stopPropagation();

                const alreadyExpanded = this._isTreeNodeExpanded(nodeEl);
                const isSelectedFolder = header.classList.contains('active')
                    && this.currentFolder === node.data.path;

                // 文件夹名称也支持“再次点击取消”：收起节点、移除选中态，
                // 普通目录回到全部文件，标签目录保留标签但清除目录条件。
                if (isSelectedFolder) {
                    if (node.children) {
                        if (isTagTree) {
                            void this._toggleTagTreeNode(
                                nodeEl, node, depth, treeContext, false
                            );
                        } else if (alreadyExpanded) {
                            await this._toggleTreeNode(nodeEl, node, depth);
                        }
                    }
                    document.querySelectorAll('#file-tree .active').forEach(el => {
                        el.classList.remove('active');
                    });
                    header.classList.remove('active');
                    this.currentFolder = '';
                    App.state.currentFolder = '';
                    App.state.currentPage = 1;
                    if (isTagTree) {
                        void this._renderCustomViewPage(1);
                    } else {
                        this._activeTagId = null;
                        this._favoritesActive = false;
                        this._tagFilterActive = false;
                        App.navigateToFolder('');
                    }
                    return;
                }

                if (isTagTree) {
                    if (node.children) {
                        // 未展开→展开拉子目录；已展开→收起；两条路径都继续叠加目录筛选并打开
                        void this._toggleTagTreeNode(
                            nodeEl, node, depth, treeContext, !alreadyExpanded
                        );
                    }
                    document.querySelectorAll('#file-tree .active').forEach(el => {
                        el.classList.remove('active');
                    });
                    header.classList.add('active');
                    this.currentFolder = node.data.path;
                    App.state.currentFolder = node.data.path;
                    App.state.currentPage = 1;
                    this._favoritesActive = false;
                    void this._renderCustomViewPage(1);
                    return;
                }

                this._clearActiveNodes();
                header.classList.add('active');
                this.currentFolder = node.data.path;
                this._activeTagId = null;
                this._favoritesActive = false;
                this._tagFilterActive = false;
                // 已展开 → 收起；未展开 → 展开；两种情况都必须立即进入该文件夹
                if (node.children) {
                    if (alreadyExpanded) {
                        await this._toggleTreeNode(nodeEl, node, depth);
                    } else {
                        await this._expandTreeNode(nodeEl, node, depth);
                    }
                }
                App.navigateToFolder(node.data.path);
            });

            parentEl.appendChild(nodeEl);
        });
    },

    /**
     * 判断树节点当前是否已展开（子容器可见）。
     * 名称点击据此决定「展开并进入」还是「再次点击收起」。
     */
    _isTreeNodeExpanded(nodeEl) {
        const childEl = nodeEl.querySelector('.tree-children');
        return Boolean(childEl) && childEl.style.display !== 'none';
    },

    async _expandTreeNode(nodeEl, node, depth) {
        const childEl = nodeEl.querySelector('.tree-children');
        const icon = nodeEl.querySelector('.node-icon');
        if (!childEl || !icon) return;

        childEl.style.display = 'block';
        icon.textContent = '\u25BC';

        if (childEl.children.length > 0) return;

        const response = await fetch(`/api/file_tree?path=${encodeURIComponent(node.data.path)}`);
        const childNodes = await response.json();
        childEl.innerHTML = '';
        this._renderTreeNodes(childNodes, childEl, depth + 1);
    },

    async _toggleTreeNode(nodeEl, node, depth) {
        const childEl = nodeEl.querySelector('.tree-children');
        const icon = nodeEl.querySelector('.node-icon');
        if (!childEl || !icon) return;

        const isHidden = childEl.style.display === 'none';
        if (!isHidden) {
            childEl.style.display = 'none';
            icon.textContent = '\u25B6';
            return;
        }

        await this._expandTreeNode(nodeEl, node, depth);
    },

    /**
     * 将侧边栏内目标目录节点尽可能滚动到侧边栏可视区域的垂直正中。
     */
    _scrollSidebarNodeToCenter(header) {
        if (!header) return;
        const sidebar = document.getElementById('sidebar');
        const centerNow = () => {
            if (sidebar) {
                const sidebarRect = typeof sidebar.getBoundingClientRect === 'function'
                    ? sidebar.getBoundingClientRect()
                    : null;
                const headerRect = typeof header.getBoundingClientRect === 'function'
                    ? header.getBoundingClientRect()
                    : null;
                if (sidebarRect && headerRect && sidebarRect.height > 0 && headerRect.height > 0) {
                    const viewportHeight = sidebar.clientHeight || sidebarRect.height;
                    const targetTop = (sidebar.scrollTop || 0)
                        + (headerRect.top - sidebarRect.top)
                        - (viewportHeight - headerRect.height) / 2;
                    const maxScroll = Math.max(0, (sidebar.scrollHeight || 0) - viewportHeight);
                    sidebar.scrollTop = Math.max(0, Math.min(maxScroll, Math.round(targetTop)));
                    return;
                }
            }
            if (typeof header.scrollIntoView === 'function') {
                header.scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' });
            }
        };

        centerNow();
        if (typeof requestAnimationFrame === 'function') {
            requestAnimationFrame(() => centerNow());
        }
    },

    /**
     * 逐级展开文件树到指定文件夹并选中（任务5：定位实际文件夹）。
     * 会同时展开左侧边栏（若被收起）与「文件目录」分组，再逐级展开全部祖先目录，
     * 最后将目标文件夹尽可能滚动到左侧边栏垂直中间。
     * 路径分隔符归一化为反斜杠（树节点 path 与 DB 一致）。
     * 某级在树中不存在（树数据滞后）→ 静默停在已展开的最深处，不报错。
     */
    async expandToPath(targetPath) {
        if (!targetPath) return;
        const container = document.getElementById('file-tree');
        if (!container) return;

        const norm = String(targetPath).replace(/\//g, '\\').replace(/^\\+|\\+$/g, '');
        if (!norm || norm === '.') return;

        // 1. 若桌面端左侧边栏处于收起状态，自动展开以便用户直接看到目录位置
        const sidebar = document.getElementById('sidebar');
        if (sidebar && sidebar.classList.contains('desktop-collapsed')) {
            if (typeof DesktopPanels !== 'undefined' && typeof DesktopPanels.toggleSidebar === 'function') {
                DesktopPanels.toggleSidebar();
            } else {
                sidebar.classList.remove('desktop-collapsed');
            }
        }

        // 2. 自动展开「文件目录」分组，避免树内容仍被 .collapsed (max-height: 0) 截断
        this._setSectionExpanded('file-tree', true);

        // 3. 等根树渲染（init 的 loadFileTree 可能仍在途；最多 5s，避免重复加载导致根节点重复渲染）
        for (let i = 0; i < 100 && !container.children.length; i++) {
            await new Promise(r => setTimeout(r, 50));
        }
        if (!container.children.length) return;

        // 4. 逐级展开全部祖先目录，渲染完整层级结构
        const segments = norm.split('\\').filter(Boolean);
        let currentPath = '';
        let nodeEl = null;
        for (let i = 0; i < segments.length; i++) {
            currentPath = currentPath ? currentPath + '\\' + segments[i] : segments[i];
            // 手动遍历并归一化分隔符比较（兼容 Windows \ 与 Linux NAS / 树节点）
            const el = Array.from(container.querySelectorAll('.tree-node-wrap'))
                .find(w => String(w.dataset.path || '').replace(/\//g, '\\').replace(/^\\+|\\+$/g, '') === currentPath);
            if (!el) break; // 树数据滞后 → 停在已展开最深处
            nodeEl = el;
            const childEl = el.querySelector('.tree-children');
            if (childEl && (childEl.style.display === 'none' || childEl.children.length === 0)) {
                await this._expandTreeNode(el, { data: { path: el.dataset.path || currentPath }, children: true }, i);
            }
        }

        // 5. 高亮目标节点并尽可能滚动到左侧边栏中间
        if (nodeEl) {
            this._clearActiveNodes();
            const header = nodeEl.querySelector('.tree-node');
            if (header) {
                header.classList.add('active');
                this._scrollSidebarNodeToCenter(header);
            }
            this.currentFolder = nodeEl.dataset.path || currentPath;
        }
    },

    /**
     * 清除所有 active 状态
     */
    _clearActiveNodes() {
        document.querySelectorAll('#sidebar .active').forEach(el => {
            el.classList.remove('active');
        });
    },

    /**
     * 加载标签列表（按类别分组）
     */
    _tagRows: [],
    _tagLocale: 'zh',
    _tagLocaleBound: false,
    _tagRenderToken: 0,
    _tagFilterStorageKey: 'aismart-tag-filters',
    _tagFilters: {wdMin: '0.75', ramMin: '0.75', sceneTopK: '5'},
    _tagListAbortController: null,
    _tagFilesAbortController: null,
    _tagCategoryOrder: {
        wd: ['general', 'character', 'rating', 'uncategorized'],
        ram: [
            'people', 'animal', 'plant', 'food', 'clothing', 'accessory',
            'vehicle', 'building_place', 'indoor_object', 'outdoor_object',
            'activity', 'nature', 'attribute', 'text_symbol', 'general',
            'uncategorized',
        ],
        scene: [
            'indoor_home', 'indoor_public', 'commercial', 'education_culture',
            'transport', 'industrial', 'sports_entertainment', 'urban', 'rural',
            'natural', 'water_coast', 'religious_historic', 'military_security',
            'uncategorized',
        ],
        user: ['user'],
    },

    _normalizeTagFilter(key, value) {
        const raw = String(value ?? '').trim();
        if (key === 'sceneTopK') {
            if (!/^\d+$/.test(raw)) return null;
            const parsed = Number(raw);
            return Number.isInteger(parsed) && parsed >= 1 && parsed <= 25
                ? String(parsed)
                : null;
        }
        if (!/^\d(?:\.\d{1,3})?$/.test(raw)) return null;
        const parsed = Number(raw);
        return Number.isFinite(parsed) && parsed >= 0.5 && parsed <= 1
            ? raw
            : null;
    },

    _bindTagFilters() {
        let saved = {};
        try {
            saved = JSON.parse(localStorage.getItem(this._tagFilterStorageKey) || '{}');
        } catch (_error) {
            saved = {};
        }
        const controls = [
            ['tag-filter-wd-min', 'wdMin'],
            ['tag-filter-ram-min', 'ramMin'],
            ['tag-filter-scene-top-k', 'sceneTopK'],
        ];
        for (const [elementId, key] of controls) {
            const input = document.getElementById(elementId);
            if (!input) continue;
            const restored = this._normalizeTagFilter(key, saved[key]);
            if (restored !== null) this._tagFilters[key] = restored;
            input.value = this._tagFilters[key];
            input.addEventListener('change', () => {
                const normalized = this._normalizeTagFilter(key, input.value);
                if (normalized === null) {
                    input.value = this._tagFilters[key];
                    return;
                }
                if (normalized === this._tagFilters[key]) return;
                this._tagFilters[key] = normalized;
                input.value = normalized;
                try {
                    localStorage.setItem(
                        this._tagFilterStorageKey, JSON.stringify(this._tagFilters)
                    );
                } catch (_error) {
                    // Browser-local persistence is optional; the active policy still applies.
                }
                // A policy change affects counts and the selected gallery, not
                // the catalog names/categories.  Do not start another cold
                // catalog request here.
                this._tagStatsAbortController?.abort();
                this._tagStatsRequestSeq += 1;
                this.refreshTagStats({force: true});
                if (this._activeTagId) {
                    const active = this._tagRows.find(tag => tag.id === this._activeTagId);
                    this._loadTagFiles(this._activeTagId, active?.name || '');
                }
            });
        }
    },

    _tagFilterQuery(locale) {
        return new URLSearchParams({
            lang: locale,
            wd_min: this._tagFilters.wdMin,
            ram_min: this._tagFilters.ramMin,
            scene_top_k: this._tagFilters.sceneTopK,
        }).toString();
    },

    /** Return the shared catalog promise.  Tags.js uses this instead of a
     * second direct /api/tags request when the viewer opens. */
    getTagCatalog({locale, force = false} = {}) {
        const selectedLocale = locale || this._tagLocale || 'zh';
        // Keep the legacy query builder available for callers/tests that
        // still inspect the old URL shape; the shared store owns the actual
        // request and deduplicates it.
        const query = this._tagFilterQuery(this._tagLocale);
        void query; // legacy /api/tags?${query} and /files?${query} fallback is in the store
        return TagCatalogStore.getCatalog(selectedLocale, this._tagFilters, {force});
    },

    _tagStatsQuery() {
        return new URLSearchParams({
            wd_min: this._tagFilters.wdMin,
            ram_min: this._tagFilters.ramMin,
            scene_top_k: this._tagFilters.sceneTopK,
        }).toString();
    },

    _withAbort(promise, signal) {
        if (!signal) return promise;
        if (signal.aborted) {
            const error = new Error('The operation was aborted');
            error.name = 'AbortError';
            return Promise.reject(error);
        }
        return new Promise((resolve, reject) => {
            const onAbort = () => {
                const error = new Error('The operation was aborted');
                error.name = 'AbortError';
                reject(error);
            };
            signal.addEventListener('abort', onAbort, {once: true});
            promise.then(
                value => { signal.removeEventListener('abort', onAbort); resolve(value); },
                error => { signal.removeEventListener('abort', onAbort); reject(error); },
            );
        });
    },

    _normalizeTagCatalog(payload) {
        if (Array.isArray(payload)) {
            return {items: payload, catalog_revision: '', stats: null, legacy: true};
        }
        return {
            items: Array.isArray(payload?.items) ? payload.items : [],
            catalog_revision: payload?.catalog_revision ?? '',
            stats: payload?.stats || null,
            legacy: false,
        };
    },

    _tagCountValue(tag) {
        const value = tag?.file_count;
        if (value === null || value === undefined || value === '') return null;
        const parsed = Number(value);
        return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
    },

    _tagCountLabel(tags) {
        let total = 0;
        let unknown = false;
        for (const tag of tags || []) {
            const count = this._tagCountValue(tag);
            if (count === null) unknown = true;
            else total += count;
        }
        return unknown ? '(…)': `(${total})`;
    },

    _tagCountTotal(tags) {
        let total = 0;
        for (const tag of tags || []) {
            const count = this._tagCountValue(tag);
            if (count === null) return null;
            total += count;
        }
        return total;
    },

    _compareTagRows(a, b) {
        const ac = this._tagCountValue(a);
        const bc = this._tagCountValue(b);
        if (ac === null && bc !== null) return 1;
        if (ac !== null && bc === null) return -1;
        return (bc ?? 0) - (ac ?? 0)
            || this._tagDisplayName(a).localeCompare(this._tagDisplayName(b));
    },

    _compareTagCollections(a, b, labelA = '', labelB = '') {
        const ac = this._tagCountTotal(a);
        const bc = this._tagCountTotal(b);
        if (ac === null && bc !== null) return 1;
        if (ac !== null && bc === null) return -1;
        return (bc ?? 0) - (ac ?? 0)
            || String(labelA || '').localeCompare(String(labelB || ''));
    },

    _tagStatsOrderReady() {
        return this._tagStatsState === 'ready' || this._tagStatsState === 'stale';
    },

    _tagCountOrderReady(tags = this._tagRows) {
        return this._tagStatsOrderReady()
            || (tags || []).some(tag => this._tagCountValue(tag) !== null);
    },

    _tagLabelText(tag) {
        const count = this._tagCountValue(tag);
        return `${this._tagDisplayName(tag)} (${count === null ? '…' : count})`;
    },

    _registerTagCountGroup(key, tags, countEl) {
        if (!key || !countEl) return;
        this._tagCountGroups.set(key, {tags, countEl});
        countEl.dataset.tagCountKey = key;
    },

    _updateTagStatsInDom() {
        for (const [tagId, item] of this._tagDomItems) {
            const tag = this._tagRowsById.get(String(tagId));
            const label = item?.querySelector('.tag-folder-label');
            if (tag && label) label.textContent = this._tagLabelText(tag);
        }
        for (const {tags, countEl} of this._tagCountGroups.values()) {
            if (countEl?.isConnected !== false) countEl.textContent = this._tagCountLabel(tags);
        }
        const container = document.getElementById('tag-results');
        if (container) {
            container.dataset.tagStatsState = this._tagStatsState || 'building';
            const pending = ['missing', 'building', 'stale'].includes(this._tagStatsState);
            container.setAttribute('aria-busy', pending ? 'true' : 'false');
        }
    },

    _applyTagStats(payload, options = {}) {
        if (!payload || typeof payload !== 'object') return;
        const previousState = this._tagStatsState;
        const previousRevision = this._tagStatsRevision;
        const previousCountOrderReady = this._tagCountOrderReady();
        const state = String(payload.state || '').toLowerCase();
        if (state) this._tagStatsState = state;
        if (payload.stats_revision !== undefined && payload.stats_revision !== null) {
            this._tagStatsRevision = String(payload.stats_revision);
        }
        const statsItems = Array.isArray(payload.items) ? payload.items : [];
        const byId = new Map(statsItems.map(item => [String(item.id), item]));
        const complete = state === 'ready';
        for (const tag of this._tagRows) {
            const stat = byId.get(String(tag.id));
            if (stat) {
                tag.file_count = stat.file_count === null || stat.file_count === undefined
                    ? null : Number(stat.file_count);
                if (stat.avg_conf !== undefined) tag.avg_conf = stat.avg_conf;
            } else if (complete) {
                // A ready snapshot is complete by contract; omitted tags are
                // real zero-count tags.  Never apply this while pending.
                tag.file_count = 0;
                tag.avg_conf = 0;
            }
        }
        const currentCountOrderReady = this._tagCountOrderReady();
        const orderChanged = currentCountOrderReady && (
            previousCountOrderReady !== currentCountOrderReady
            || previousState !== state
            || previousRevision !== this._tagStatsRevision
        ) && (state === 'ready' || statsItems.length > 0);
        if (orderChanged && options.render !== false) {
            // Counts arrive after the metadata-first render.  Rebuild once so
            // every hierarchy level can apply the count-descending order.
            // _renderTags preserves expanded group keys from the existing DOM.
            this._renderTags(this._tagRows);
        } else {
            this._updateTagStatsInDom();
        }
        if (state === 'missing' || state === 'building'
            || state === 'stale' || state === 'failed') {
            this._scheduleTagStatsPoll();
        }
        else if (this._tagStatsPollTimer) {
            clearTimeout(this._tagStatsPollTimer);
            this._tagStatsPollTimer = null;
        }
    },

    _scheduleTagStatsPoll() {
        if (this._tagStatsPollTimer || !this._tagRows.length) return;
        const requestId = this._tagStatsRequestSeq;
        const delay = this._tagStatsPollDelayMs || this._tagStatsPollStartDelayMs;
        this._tagStatsPollTimer = setTimeout(() => {
            this._tagStatsPollTimer = null;
            if (requestId !== this._tagStatsRequestSeq || !this._tagRows.length) return;
            // 统计仍在构建时指数退避（1→2→4→8→10 秒封顶）。
            // 不退避的话：服务端每次读取实测 ~637ms，1Hz 轮询会吃掉约 64% 事件循环，
            // 顺带把同一进程里的大图/缩略图请求一起拖慢（用户实测到的「都卡」）。
            this._tagStatsPollDelayMs = Math.min(
                delay * 2, this._tagStatsPollMaxDelayMs,
            );
            this.refreshTagStats({force: true});
        }, delay);
    },

    async refreshTagStats({force = false} = {}) {
        if (!this._tagRows.length) return null;
        if (this._tagStatsPollTimer) {
            clearTimeout(this._tagStatsPollTimer);
            this._tagStatsPollTimer = null;
        }
        const requestId = ++this._tagStatsRequestSeq;
        this._tagStatsAbortController?.abort();
        const controller = new AbortController();
        this._tagStatsAbortController = controller;
        this._tagStatsState = 'building';
        this._updateTagStatsInDom();
        try {
            const payload = await this._withAbort(
                TagCatalogStore.getStats(this._tagFilters, {force}), controller.signal
            );
            if (requestId !== this._tagStatsRequestSeq) return null;
            this._applyTagStats(payload);
            return payload;
        } catch (error) {
            if (error.name !== 'AbortError' && requestId === this._tagStatsRequestSeq) {
                this._tagStatsState = 'failed';
                this._updateTagStatsInDom();
                console.error('加载标签统计失败:', error);
            }
            return null;
        } finally {
            if (this._tagStatsAbortController === controller) this._tagStatsAbortController = null;
        }
    },

    _applyTagCatalog(payload, requestId) {
        if (requestId !== this._tagCatalogLoadSeq) return false;
        const normalized = this._normalizeTagCatalog(payload);
        this._tagCatalogRevision = String(normalized.catalog_revision || '');
        this._tagRows = normalized.items;
        this._tagRowsById = new Map(this._tagRows.map(row => [String(row.id), row]));
        if (normalized.legacy) this._tagStatsState = 'ready';
        const embeddedStats = normalized.stats;
        // /catalog carries only a lightweight stats summary.  Never interpret
        // its missing items array as a complete all-zero snapshot.
        const hasEmbeddedItems = embeddedStats
            && Array.isArray(embeddedStats.items);
        if (hasEmbeddedItems) this._applyTagStats(embeddedStats, {render: false});
        this._renderTags(this._tagRows);
        if (hasEmbeddedItems) this._updateTagStatsInDom();
        return true;
    },

    async loadTags({refreshSelected = false, forceCatalog = false} = {}) {
        const container = document.getElementById('tag-results');
        if (!container) return;
        this._tagLocale = window.GalleryI18n?.getLocale() || 'zh';
        if (!this._tagLocaleBound) {
            window.addEventListener('gallery:locale-changed', (event) => {
                this._tagLocale = event.detail.locale;
                this.loadTags();
            });
            this._tagLocaleBound = true;
        }

        if (forceCatalog) {
            // A catalog mutation changes the row set.  Prevent an in-flight
            // stats response for the previous set from being applied after
            // the refreshed names arrive.
            this._tagStatsAbortController?.abort();
            this._tagStatsRequestSeq += 1;
        }
        const selected = this._tagRows.find(tag => tag.id === this._activeTagId);
        this._tagListAbortController?.abort();
        const controller = new AbortController();
        this._tagListAbortController = controller;
        const requestId = ++this._tagCatalogLoadSeq;

        // Reuse a resolved catalog immediately.  This makes opening a viewer
        // or refreshing a counter independent of the large stats operation.
        const cached = TagCatalogStore.peekCatalog(this._tagLocale);
        if (cached) this._applyTagCatalog(cached, requestId);

        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        if (isGuest) {
            this._hiddenTags = new Set();
        } else {
            const hiddenPromise = fetch('/api/tags/hidden', {signal: controller.signal})
                .then(response => response.json().catch(() => ({})));
            hiddenPromise.then(hiddenData => {
                if (requestId !== this._tagCatalogLoadSeq || controller.signal.aborted) return;
                this._hiddenTags = new Set();
                for (const [source, ids] of Object.entries(hiddenData || {})) {
                    for (const id of ids || []) this._hiddenTags.add(`${source}:${id}`);
                }
                if (this._tagRows.length) this._renderTags(this._tagRows);
            }).catch(error => {
                if (error.name !== 'AbortError') console.error('加载隐藏标签失败:', error);
            });
        }

        const catalogPromise = this.getTagCatalog({locale: this._tagLocale, force: forceCatalog});
        catalogPromise.then(async payload => {
            if (!this._applyTagCatalog(payload, requestId)) return;
            // Render is intentionally complete before this request starts.
            const normalized = this._normalizeTagCatalog(payload);
            if (!normalized.legacy) await this.refreshTagStats();
            if (refreshSelected && this._activeTagId && requestId === this._tagCatalogLoadSeq) {
                const active = this._tagRows.find(tag => tag.id === this._activeTagId);
                await this._loadTagFiles(
                    this._activeTagId, active?.name || selected?.name || ''
                );
            }
        }).catch(error => {
            if (error.name === 'AbortError' || requestId !== this._tagCatalogLoadSeq) return;
            console.error('加载标签目录失败:', error);
            if (!this._tagRows.length) {
                container.textContent = error.message === 'tag_catalog_mismatch'
                    ? GalleryI18n.t('tags.catalog_mismatch')
                    : GalleryI18n.t('tags.load_failed');
            }
        }).finally(() => {
            if (this._tagListAbortController === controller) this._tagListAbortController = null;
        });
        return catalogPromise;
    },

    _renderTags(tags) {
        const container = document.getElementById('tag-results');
        if (!container) return;
        const expandedGroupKeys = new Set(
            Array.from(container.querySelectorAll('.tag-category-body.expanded[data-group-key]'))
                .map(body => body.dataset.groupKey)
                .filter(Boolean)
        );
        const renderToken = ++this._tagRenderToken;
        this._tagDomItems = new Map();
        this._tagCountGroups = new Map();
        container.innerHTML = '';
        container.dataset.tagStatsState = this._tagStatsState || 'building';
        const pending = ['missing', 'building', 'stale'].includes(this._tagStatsState);
        container.setAttribute('aria-busy', pending ? 'true' : 'false');
        // 全部标签默认显示（含 file_count=0）；隐藏的（眼睛闭）不显示
        const visibleTags = tags.filter(tag =>
            (this._showAllSources.has(tag.source) || !this._isHidden(tag)));
        if (!visibleTags.length) {
            container.textContent = GalleryI18n.t('tags.empty');
            return;
        }

        const sourceOrder = ['wd', 'ram', 'scene', 'user'];
        const groups = new Map();
        for (const tag of visibleTags) {
            const source = sourceOrder.includes(tag.source) ? tag.source : 'user';
            const allowedCategories = this._tagCategoryOrder[source];
            if (!tag.category_key || !allowedCategories.includes(tag.category_key)) {
                // 容错：未知/缺失分类的标签归入 uncategorized（防止全量标签显示时崩溃）
                if (!allowedCategories.includes('uncategorized')) continue;
                tag.category_key = 'uncategorized';
            }
            const key = `${source}:${tag.category_key}`;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(tag);
        }

        for (const source of sourceOrder) {
            const categories = this._tagCategoryOrder[source];
            const sourceHasTags = categories.some(category => groups.has(`${source}:${category}`));
            if (!sourceHasTags) continue;

            const sourceHeader = document.createElement('div');
            sourceHeader.className = 'tag-category-header tag-source-header';
            const sourceName = document.createElement('span');
            sourceName.textContent = source === 'user'
                ? GalleryI18n.t('tags.source.user')
                : source.toUpperCase();
            if (typeof GuestAccess !== 'undefined' && GuestAccess.isGuest()) {
                sourceHeader.append(sourceName);
            } else {
                const hideAllBtn = document.createElement('button');
                hideAllBtn.className = 'tag-source-toggle';
                hideAllBtn.textContent = GalleryI18n.t('tags.hide_all');
                hideAllBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this._hideAllSource(source);
                });
                const showAllBtn = document.createElement('button');
                showAllBtn.className = 'tag-source-toggle';
                showAllBtn.textContent = GalleryI18n.t('tags.show_all');
                showAllBtn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    this._showAllSource(source);
                });
                sourceHeader.append(sourceName, hideAllBtn, showAllBtn);
            }
            container.appendChild(sourceHeader);

            const categoryEntries = categories
                .map((categoryKey, index) => ({
                    categoryKey, index, tags: groups.get(`${source}:${categoryKey}`),
                }))
                .filter(entry => entry.tags);
            if (this._tagCountOrderReady(visibleTags)) {
                categoryEntries.sort((a, b) => {
                    const aLabel = this._tagLocale === 'zh'
                        ? a.tags[0].category_zh : a.tags[0].category_en;
                    const bLabel = this._tagLocale === 'zh'
                        ? b.tags[0].category_zh : b.tags[0].category_en;
                    return this._compareTagCollections(a.tags, b.tags, aLabel, bLabel)
                        || a.index - b.index;
                });
            }
            for (const {categoryKey, tags: categoryTags} of categoryEntries) {
                const groupKey = `${source}:${categoryKey}`;
                if (this._tagCountOrderReady(categoryTags)) {
                    categoryTags.sort((a, b) => this._compareTagRows(a, b));
                }
                const categoryLabel = this._tagLocale === 'zh'
                    ? categoryTags[0].category_zh
                    : categoryTags[0].category_en;
                const totalLabel = this._tagCountLabel(categoryTags);

                const header = document.createElement('div');
                header.className = 'tag-category-header';
                const arrow = document.createElement('span');
                arrow.className = 'tag-cat-arrow';
                arrow.textContent = '▶';
                const label = document.createTextNode(` ${categoryLabel} `);
                const count = document.createElement('span');
                count.className = 'tag-cat-count';
                count.textContent = totalLabel;
                this._registerTagCountGroup(groupKey, categoryTags, count);
                header.append(arrow, label, count);

                const body = document.createElement('div');
                const wasExpanded = expandedGroupKeys.has(groupKey);
                body.className = `tag-category-body ${wasExpanded ? 'expanded' : 'collapsed'}`;
                body.dataset.groupKey = groupKey;
                if (wasExpanded) arrow.textContent = '\u25BC';
                header.addEventListener('click', (event) => {
                    event.stopPropagation();
                    const expand = body.classList.contains('collapsed');
                    body.classList.toggle('collapsed', !expand);
                    body.classList.toggle('expanded', expand);
                    arrow.textContent = expand ? '▼' : '▶';
                    if (expand && body.dataset.loaded !== 'true') {
                        body.dataset.loaded = 'true';
                        this._renderCategoryBody(body, source, categoryKey, categoryTags, renderToken, expandedGroupKeys);
                    }
                });
                container.append(header, body);
                if (wasExpanded) {
                    body.dataset.loaded = 'true';
                    this._renderCategoryBody(body, source, categoryKey, categoryTags, renderToken, expandedGroupKeys);
                }
            }
        }
    },

    _renderCategoryBody(body, source, categoryKey, tags, renderToken, expandedGroupKeys) {
        // WD general 且存在两级分类数据 → 主类(group) → 子类(subcategory) 两级折叠
        if (source === 'wd' && categoryKey === 'general') {
            const grouped = new Map();      // group_key -> tags
            const flat = [];
            for (const tag of tags) {
                if (tag.group_key) {
                    if (!grouped.has(tag.group_key)) grouped.set(tag.group_key, []);
                    grouped.get(tag.group_key).push(tag);
                } else {
                    flat.push(tag);
                }
            }
            if (this._tagCountOrderReady(tags)) {
                flat.sort((a, b) => this._compareTagRows(a, b));
            }
            if (grouped.size) {
                const groupOrder = ['adult', 'clothing', 'body', 'pose', 'character',
                    'style', 'scene', 'object', 'symbol', 'other'];
                const orderedGroups = this._tagCountOrderReady(tags)
                    ? [...grouped.keys()].sort((a, b) => {
                    const aTags = grouped.get(a);
                    const bTags = grouped.get(b);
                    const aLabel = this._tagLocale === 'zh'
                        ? aTags[0].group_zh : aTags[0].group_en;
                    const bLabel = this._tagLocale === 'zh'
                        ? bTags[0].group_zh : bTags[0].group_en;
                    return this._compareTagCollections(aTags, bTags, aLabel, bLabel);
                    })
                    : [
                        ...groupOrder.filter(g => grouped.has(g)),
                        ...[...grouped.keys()].filter(g => !groupOrder.includes(g)),
                    ];
                for (const groupKey of orderedGroups) {
                    const groupTags = grouped.get(groupKey);
                    const groupDataKey = `${source}:${categoryKey}:${groupKey}`;
                    const groupLabel = this._tagLocale === 'zh'
                        ? groupTags[0].group_zh
                        : groupTags[0].group_en;
                    const groupLabelText = this._tagCountLabel(groupTags);
                    const groupHeader = document.createElement('div');
                    groupHeader.className = 'tag-category-header tag-group-header';
                    const groupArrow = document.createElement('span');
                    groupArrow.className = 'tag-cat-arrow';
                    groupArrow.textContent = '▶';
                    const groupLabelEl = document.createTextNode(` ${groupLabel} `);
                    groupHeader.append(groupArrow, groupLabelEl);
                    if (groupKey === 'adult') {
                        const badge = document.createElement('span');
                        badge.className = 'tag-18plus-badge';
                        badge.textContent = '18+';
                        badge.title = GalleryI18n.t('tags.adult_notice');
                        groupHeader.append(badge);
                    }
                    const groupCount = document.createElement('span');
                    groupCount.className = 'tag-cat-count';
                    groupCount.textContent = groupLabelText;
                    this._registerTagCountGroup(groupDataKey, groupTags, groupCount);
                    groupHeader.append(groupCount);

                    const groupBody = document.createElement('div');
                    const groupExpanded = expandedGroupKeys.has(groupDataKey);
                    groupBody.className = `tag-category-body tag-group-body ${groupExpanded ? 'expanded' : 'collapsed'}`;
                    groupBody.dataset.groupKey = groupDataKey;
                    if (groupExpanded) groupArrow.textContent = '\u25BC';
                    groupHeader.addEventListener('click', (event) => {
                        event.stopPropagation();
                        const expand = groupBody.classList.contains('collapsed');
                        groupBody.classList.toggle('collapsed', !expand);
                        groupBody.classList.toggle('expanded', expand);
                        groupArrow.textContent = expand ? '▼' : '▶';
                        if (expand && groupBody.dataset.loaded !== 'true') {
                            groupBody.dataset.loaded = 'true';
                            this._renderGroupBody(groupBody, groupKey, groupTags, renderToken, expandedGroupKeys);
                        }
                    });
                    body.append(groupHeader, groupBody);
                    if (groupExpanded) {
                        groupBody.dataset.loaded = 'true';
                        this._renderGroupBody(groupBody, groupKey, groupTags, renderToken, expandedGroupKeys);
                    }
                }
                if (flat.length) this._renderTagChunk(body, flat, renderToken);
                return;
            }
        }
        this._renderTagChunk(body, tags, renderToken);
    },

    _renderGroupBody(groupBody, groupKey, groupTags, renderToken, expandedGroupKeys) {
        // 18+ 声明：成人内容组展开时顶部显示年龄提示
        if (groupKey === 'adult') {
            const notice = document.createElement('div');
            notice.className = 'tag-adult-notice';
            notice.textContent = GalleryI18n.t('tags.adult_notice');
            groupBody.appendChild(notice);
        }
        const subs = new Map();   // subcategory_key -> tags
        const flat = [];
        for (const tag of groupTags) {
            if (tag.subcategory_key) {
                if (!subs.has(tag.subcategory_key)) subs.set(tag.subcategory_key, []);
                subs.get(tag.subcategory_key).push(tag);
            } else {
                flat.push(tag);
            }
        }
        if (this._tagCountOrderReady(groupTags)) {
            flat.sort((a, b) => this._compareTagRows(a, b));
        }
        const orderedSubs = [...subs.entries()];
        if (this._tagCountOrderReady(groupTags)) orderedSubs.sort(([aKey, aTags], [bKey, bTags]) => {
            const aLabel = this._tagLocale === 'zh'
                ? aTags[0].subcategory_zh : aTags[0].subcategory_en;
            const bLabel = this._tagLocale === 'zh'
                ? bTags[0].subcategory_zh : bTags[0].subcategory_en;
            return this._compareTagCollections(aTags, bTags, aLabel, bLabel)
                || String(aKey).localeCompare(String(bKey));
        });
        for (const [subKey, subTags] of orderedSubs) {
            if (this._tagCountOrderReady(subTags)) {
                subTags.sort((a, b) => this._compareTagRows(a, b));
            }
            const subDataKey = `${groupBody.dataset.groupKey}:${subKey}`;
            const subLabel = this._tagLocale === 'zh'
                ? subTags[0].subcategory_zh
                : subTags[0].subcategory_en;
            const subLabelText = this._tagCountLabel(subTags);
            const subHeader = document.createElement('div');
            subHeader.className = 'tag-category-header tag-subcategory-header';
            const subArrow = document.createElement('span');
            subArrow.className = 'tag-cat-arrow';
            subArrow.textContent = '▶';
            const subLabelEl = document.createTextNode(` ${subLabel} `);
            subHeader.append(subArrow, subLabelEl);
            const subCount = document.createElement('span');
            subCount.className = 'tag-cat-count';
            subCount.textContent = subLabelText;
            this._registerTagCountGroup(subDataKey, subTags, subCount);
            subHeader.append(subCount);

            const subBody = document.createElement('div');
            const subExpanded = expandedGroupKeys.has(subDataKey);
            subBody.className = `tag-category-body tag-subcategory-body ${subExpanded ? 'expanded' : 'collapsed'}`;
            subBody.dataset.groupKey = subDataKey;
            if (subExpanded) subArrow.textContent = '\u25BC';
            subHeader.addEventListener('click', (event) => {
                event.stopPropagation();
                const expand = subBody.classList.contains('collapsed');
                subBody.classList.toggle('collapsed', !expand);
                subBody.classList.toggle('expanded', expand);
                subArrow.textContent = expand ? '▼' : '▶';
                if (expand && subBody.dataset.loaded !== 'true') {
                    subBody.dataset.loaded = 'true';
                    this._renderTagChunk(subBody, subTags, renderToken);
                }
            });
            groupBody.append(subHeader, subBody);
            if (subExpanded) {
                subBody.dataset.loaded = 'true';
                this._renderTagChunk(subBody, subTags, renderToken);
            }
        }
        if (flat.length) this._renderTagChunk(groupBody, flat, renderToken);
    },

    _renderTagChunk(container, tags, renderToken, offset = 0) {
        if (renderToken !== this._tagRenderToken) return;
        const end = Math.min(offset + 120, tags.length);
        const fragment = document.createDocumentFragment();
        for (let index = offset; index < end; index += 1) {
            fragment.appendChild(this._createTagItem(tags[index]));
        }
        container.appendChild(fragment);
        if (end < tags.length) {
            requestAnimationFrame(() => this._renderTagChunk(container, tags, renderToken, end));
        }
    },

    _tagDisplayName(tag) {
        return this._tagLocale === 'zh'
            ? (tag.display_name_zh || tag.name)
            : (tag.display_name_en || tag.name);
    },

    /**
     * 创建单个标签项 DOM
     */
    _createTagItem(tag) {
        const item = document.createElement('div');
        item.className = 'tag-folder';
        const hidden = this._isHidden(tag);

        const label = document.createElement('span');
        label.className = 'tag-folder-label';
        label.textContent = this._tagLabelText(tag);
        item.appendChild(label);
        item.dataset.tagId = tag.id;
        item.dataset.tagName = tag.name;
        this._tagDomItems.set(String(tag.id), item);
        if (this._activeTagId === tag.id) {
            item.classList.add('active');
        }

        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        if (!isGuest) {
            // 眼睛按钮：默认睁开；点击闭上 = UI 隐藏该标签（持久）
            const eye = document.createElement('span');
            eye.className = `tag-eye ${hidden ? 'closed' : 'open'}`;
            eye.title = GalleryI18n.t(hidden ? 'tags.show_tag' : 'tags.hide_tag');
            eye.innerHTML = hidden
                ? '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><line x1="3" y1="21" x2="21" y2="3"/></svg>'
                : '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/></svg>';
            eye.addEventListener('click', async (e) => {
                e.stopPropagation();
                const tagIdNum = parseInt(tag.id.split(':')[1], 10);
                const nextHidden = !this._isHidden(tag);
                const resp = await apiFetch('/api/tags/hide', {
                    method: 'POST',
                    body: JSON.stringify({source: tag.source, tag_id: tagIdNum, hidden: nextHidden}),
                });
                if (!resp.ok) return;
                this._markHidden(tag, nextHidden);
                this._renderTags(this._tagRows);
            });
            item.appendChild(eye);
        }

        item.addEventListener('click', (e) => {
            e.stopPropagation();
            if (e.target.classList.contains('tag-eye')) return;
            if (this._activeTagId === tag.id) {
                this._returnToAllFiles();
                return;
            }
            this._activeTagId = tag.id;
            this._favoritesActive = false;
            this.currentFolder = '';
            App.state.currentFolder = '';
            App._personPageOverride = null;
            if (typeof Faces !== 'undefined') {
                Faces._activePersonId = null;
                if (Faces._clearActive) Faces._clearActive();
            }
            this._clearActiveNodes();
            item.classList.add('active');
            this._loadTagFiles(tag.id, tag.name);
        });

        if (!isGuest) {
            item.addEventListener('contextmenu', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this._showTagContextMenu(e, tag, item);
            });
        }

        return item;
    },

    _tagHiddenKey(tag) {
        return `${tag.source}:${String(tag.id).split(':')[1]}`;
    },

    _isHidden(tag) {
        return this._hiddenTags.has(this._tagHiddenKey(tag));
    },

    _markHidden(tag, hidden) {
        const key = this._tagHiddenKey(tag);
        if (hidden) this._hiddenTags.add(key);
        else this._hiddenTags.delete(key);
    },

    async _hideAllSource(source) {
        const resp = await apiFetch('/api/tags/hide-all', {
            method: 'POST',
            body: JSON.stringify({source, hidden: true}),
        });
        if (!resp.ok) return;
        this._tagRows.forEach(tag => {
            if (tag.source === source) this._markHidden(tag, true);
        });
        this._showAllSources.delete(source);
        this._renderTags(this._tagRows);
    },

    _showAllSource(source) {
        // 前端临时显示该源全部标签（含闭眼），眼睛状态不变，可逐个点开
        this._showAllSources.add(source);
        this._renderTags(this._tagRows);
    },

    /**
     * 加载标签下的文件（统一 gallery 接口，后端分页）
     */
    async _loadTagFiles(tagId, tagName) {
        this._tagFilesAbortController?.abort();
        this._tagDirectoryAbortController?.abort();
        this._tagDirectoryRequestSeq += 1;
        try {
            if (typeof Timeline !== 'undefined' && Timeline.cancel) {
                Timeline.cancel();
            }
            this._activeTagKey = String(tagId);
            this._tagFilterActive = true;
            this._favoritesActive = false;
            const result = await this._renderCustomViewPage(1);
            if (result?.stale) return;
        } catch (e) {
            if (e.name === 'AbortError') return;
            console.error('加载标签文件失败:', e);
        }
    },

    /**
     * Build the request context for one tag-directory tree snapshot.
     */
    _tagDirectoryContext(controller, requestId) {
        return {
            tagKey: String(this._activeTagKey || ''),
            filters: {
                wdMin: this._tagFilters.wdMin,
                ramMin: this._tagFilters.ramMin,
                sceneTopK: this._tagFilters.sceneTopK,
            },
            timeline: [...(App.state.selectedTimeline || [])],
            fileType: App.state.filterType || '',
            extensions: App.state.filterExtensions || '',
            signal: controller.signal,
            requestId,
        };
    },

    _tagDirectoryCurrent(context) {
        return Boolean(
            context
            && this._tagFilterActive
            && this._activeTagKey === context.tagKey
            && this._tagDirectoryRequestSeq === context.requestId
            && !context.signal.aborted
        );
    },

    _tagDirectoryUrl(path, context) {
        const params = new URLSearchParams({
            tag: context.tagKey,
            path: path || '',
            wd_min: context.filters.wdMin,
            ram_min: context.filters.ramMin,
            scene_top_k: context.filters.sceneTopK,
        });
        if (context.timeline.length) params.set('timeline', context.timeline.join(','));
        if (context.fileType) params.set('file_type', context.fileType);
        if (context.extensions) params.set('extensions', context.extensions);
        return `/api/tag_file_tree?${params.toString()}`;
    },

    _expandFileTreeSection() {
        const container = document.getElementById('file-tree');
        if (!container) return;
        if (container.classList.contains('collapsed')) {
            container.classList.remove('collapsed');
            container.classList.add('expanded');
            const header = document.querySelector('[data-target="file-tree"]');
            if (header) {
                this._setToggleArrow(header, '\u25BC');
            }
        }
    },

    async _loadTagDirectoryTree() {
        const container = document.getElementById('file-tree');
        if (!container || !this._activeTagKey) return;

        this._tagDirectoryAbortController?.abort();
        const controller = new AbortController();
        this._tagDirectoryAbortController = controller;
        const requestId = ++this._tagDirectoryRequestSeq;
        const context = this._tagDirectoryContext(controller, requestId);
        this._expandFileTreeSection();
        container.innerHTML = '';
        const loading = document.createElement('div');
        loading.style.cssText = 'padding:8px 16px;color:var(--text-muted);font-size:13px';
        loading.textContent = GalleryI18n.t('common.loading');
        container.appendChild(loading);

        try {
            const response = await fetch(this._tagDirectoryUrl('', context), {
                signal: controller.signal,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const nodes = await response.json();
            if (!this._tagDirectoryCurrent(context)) return;
            container.innerHTML = '';
            if (!Array.isArray(nodes) || nodes.length === 0) {
                const empty = document.createElement('div');
                empty.style.cssText = 'padding:8px 16px;color:var(--text-muted);font-size:13px';
                empty.textContent = GalleryI18n.t('common.no_files');
                container.appendChild(empty);
                return;
            }
            this._renderTreeNodes(nodes, container, 0, context);
        } catch (error) {
            if (error.name === 'AbortError' || !this._tagDirectoryCurrent(context)) return;
            console.error('加载标签目录失败:', error);
            container.innerHTML = '';
            const failed = document.createElement('div');
            failed.style.cssText = 'padding:8px 16px;color:var(--text-muted);font-size:13px';
            failed.textContent = GalleryI18n.t('common.load_failed');
            container.appendChild(failed);
        }
    },

    async _toggleTagTreeNode(
        nodeEl, node, depth, context, forceExpand = false
    ) {
        const childEl = nodeEl.querySelector('.tree-children');
        const icon = nodeEl.querySelector('.node-icon');
        if (!childEl || !icon || !this._tagDirectoryCurrent(context)) return;

        if (!forceExpand && childEl.style.display !== 'none') {
            childEl.style.display = 'none';
            icon.textContent = '\u25B6';
            return;
        }
        childEl.style.display = 'block';
        icon.textContent = '\u25BC';
        if (nodeEl.dataset.tagTreeLoaded === '1'
            || nodeEl.dataset.tagTreeLoading === '1') return;

        nodeEl.dataset.tagTreeLoading = '1';
        childEl.innerHTML = '';
        const loading = document.createElement('div');
        loading.style.cssText = 'padding:4px 8px;color:var(--text-muted);font-size:12px';
        loading.textContent = GalleryI18n.t('common.loading');
        childEl.appendChild(loading);
        try {
            const response = await fetch(this._tagDirectoryUrl(node.data.path, context), {
                signal: context.signal,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const nodes = await response.json();
            if (!this._tagDirectoryCurrent(context)) return;
            childEl.innerHTML = '';
            if (!Array.isArray(nodes) || nodes.length === 0) {
                const empty = document.createElement('div');
                empty.style.cssText = 'padding:4px 8px;color:var(--text-muted);font-size:12px';
                empty.textContent = GalleryI18n.t('common.no_files');
                childEl.appendChild(empty);
            } else {
                this._renderTreeNodes(nodes, childEl, depth + 1, context);
            }
            nodeEl.dataset.tagTreeLoaded = '1';
        } catch (error) {
            if (error.name === 'AbortError' || !this._tagDirectoryCurrent(context)) return;
            console.error('展开标签目录失败:', error);
            childEl.innerHTML = '';
            const failed = document.createElement('div');
            failed.style.cssText = 'padding:4px 8px;color:var(--text-muted);font-size:12px';
            failed.textContent = GalleryI18n.t('common.load_failed');
            childEl.appendChild(failed);
        } finally {
            delete nodeEl.dataset.tagTreeLoading;
        }
    },

    /**
     * 恢复正常的文件目录树（从标签过滤模式退出时调用）
     */
    _restoreFileTree() {
        if (this._tagFilterActive) {
            this._tagFilterActive = false;
            this.loadFileTree();
        }
    },

    /**
     * 返回全部文件视图（退出收藏/标签过滤）
     */
    _returnToAllFiles() {
        this._tagFilesAbortController?.abort();
        this._tagDirectoryAbortController?.abort();
        this._tagDirectoryRequestSeq += 1;
        this._tagTotalAbortController?.abort();
        this._tagStatsAbortController?.abort();
        this._tagStatsRequestSeq += 1;
        if (this._tagStatsPollTimer) {
            clearTimeout(this._tagStatsPollTimer);
            this._tagStatsPollTimer = null;
        }
        this._tagGalleryRequestSeq += 1;
        this._activeTagId = null;
        this._activeTagKey = null;
        this._tagPagingViewKey = '';
        this._tagDirectoryViewKey = '';
        this._tagTimelineViewKey = '';
        this._tagPageCache.clear();
        this._favoritesActive = false;
        this._allCustomViewFiles = [];
        App._customViewOverride = null;
        this._clearActiveNodes();
        this._restoreFileTree();
        App.state.currentFolder = '';
        App.state.searchActive = false;
        App._timelineFolder = null;
        App._timelineViewKey = null;
        App.loadGallery();
    },

    _showFolderContextMenu(e, folderPath, displayLabel) {
        this._hideTagContextMenu();
        const menu = document.createElement('div');
        menu.className = 'tag-context-menu';
        menu.id = 'tag-context-menu';

        const prewarmBtn = document.createElement('div');
        prewarmBtn.className = 'tag-context-item';
        const isFav = folderPath === '__favorites__';
        prewarmBtn.textContent = isFav ? '⚡ 预热收藏夹到 SSD 缓存' : `⚡ 预热「${displayLabel}」到 SSD 缓存`;
        prewarmBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideTagContextMenu();
            if (typeof SSDCacheUI !== 'undefined' && typeof SSDCacheUI.startPrewarm === 'function') {
                void SSDCacheUI.startPrewarm(isFav ? 'favorites' : 'folder', isFav ? '' : folderPath);
            }
        });
        menu.appendChild(prewarmBtn);
        document.body.appendChild(menu);

        const menuRect = menu.getBoundingClientRect();
        let x = e.clientX;
        let y = e.clientY;
        if (x + menuRect.width > window.innerWidth) x = window.innerWidth - menuRect.width - 4;
        if (y + menuRect.height > window.innerHeight) y = window.innerHeight - menuRect.height - 4;
        menu.style.left = `${Math.max(4, x)}px`;
        menu.style.top = `${Math.max(4, y)}px`;

        setTimeout(() => {
            document.addEventListener('click', this._hideTagContextMenu.bind(this), { once: true });
        }, 0);
    },

    /**
     * 显示标签右键菜单
     */
    _showTagContextMenu(e, tag, itemEl) {
        // 移除已有的菜单
        this._hideTagContextMenu();

        const menu = document.createElement('div');
        menu.className = 'tag-context-menu';
        menu.id = 'tag-context-menu';

        // 重命名
        const renameBtn = document.createElement('div');
        renameBtn.className = 'tag-context-item';
        renameBtn.textContent = GalleryI18n.t('tags.rename');
        renameBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideTagContextMenu();
            this._renameTag(tag, itemEl);
        });

        // 删除
        const deleteBtn = document.createElement('div');
        deleteBtn.className = 'tag-context-item tag-context-danger';
        deleteBtn.textContent = GalleryI18n.t('tags.delete');
        deleteBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            this._hideTagContextMenu();
            this._deleteTag(tag, itemEl);
        });

        menu.appendChild(renameBtn);
        menu.appendChild(deleteBtn);
        document.body.appendChild(menu);

        // 定位菜单（确保不超出屏幕）
        const menuRect = menu.getBoundingClientRect();
        let x = e.clientX;
        let y = e.clientY;
        if (x + menuRect.width > window.innerWidth) x = window.innerWidth - menuRect.width - 4;
        if (y + menuRect.height > window.innerHeight) y = window.innerHeight - menuRect.height - 4;
        menu.style.left = `${x}px`;
        menu.style.top = `${y}px`;

        // 点击其他地方关闭
        setTimeout(() => {
            document.addEventListener('click', this._hideTagContextMenu.bind(this), { once: true });
        }, 0);
    },

    /**
     * 隐藏标签右键菜单
     */
    _hideTagContextMenu() {
        const existing = document.getElementById('tag-context-menu');
        if (existing) existing.remove();
    },

    /**
     * 删除标签
     */
    async _deleteTag(tag, itemEl) {
        const fileCount = this._tagCountValue(tag);
        const msg = fileCount !== null && fileCount > 0
            ? GalleryI18n.format('tags.delete_confirm_linked', {
                name: tag.name,
                count: fileCount,
            })
            : GalleryI18n.format('tags.delete_confirm', { name: tag.name });

        if (!confirm(msg)) return;

        try {
            const resp = await apiFetch(`/api/tags/${encodeURIComponent(tag.id)}`, { method: 'DELETE' });
            if (!resp.ok) {
                alert(GalleryI18n.format('tags.delete_failed', {
                    message: this._tagMutationError(resp.status),
                }));
                return;
            }
            this._tagRows = this._tagRows.filter(row => row.id !== tag.id);
            this._tagRowsById.delete(String(tag.id));
            this._tagDomItems.delete(String(tag.id));
            TagCatalogStore.invalidateCatalog(this._tagLocale);
            this._tagCountGroups.clear();
            // 从 DOM 中移除
            itemEl.remove();

            // 若删除的是当前活动标签，清除标签视图并返回全部画廊
            if (this._activeTagId === tag.id) {
                this._returnToAllFiles();
            }

            // 如果没有标签了，显示占位文字
            const container = document.getElementById('tag-results');
            if (container && container.querySelectorAll('.tag-folder').length === 0) {
                const empty = document.createElement('div');
                empty.className = 'tag-folder';
                empty.style.color = 'var(--text-muted)';
                empty.textContent = GalleryI18n.t('tags.empty');
                container.appendChild(empty);
            }
        } catch (e) {
            console.error('删除标签失败:', e);
            alert(GalleryI18n.t('tags.delete_failed_console'));
        }
    },

    /**
     * 重命名标签（内联编辑）
     */
    _renameTag(tag, itemEl) {
        const labelEl = itemEl.querySelector('.tag-folder-label') || itemEl;
        const oldName = tag.name;
        const input = document.createElement('input');
        input.type = 'text';
        input.className = 'tag-rename-input';
        input.value = oldName;
        input.addEventListener('click', (e) => e.stopPropagation());

        // 仅替换标签文本节点，保留 .tag-folder-label 与右侧 .tag-eye 按钮
        labelEl.textContent = '';
        labelEl.appendChild(input);
        input.focus();
        input.select();

        const doRename = async () => {
            const newName = input.value.trim();
            if (!newName || newName === oldName) {
                // 取消重命名，恢复原文本
                labelEl.textContent = this._tagLabelText(tag);
                return;
            }

            try {
                const resp = await apiFetch(`/api/tags/${encodeURIComponent(tag.id)}`, {
                    method: 'PUT',
                    body: JSON.stringify({ name: newName }),
                });

                if (!resp.ok) {
                    alert(GalleryI18n.format('tags.rename_failed', {
                        message: this._tagMutationError(resp.status),
                    }));
                    labelEl.textContent = this._tagLabelText(tag);
                    return;
                }

                const result = await resp.json();
                tag.name = result.name;
                tag.file_count = result.file_count;
                itemEl.dataset.tagName = result.name;
                labelEl.textContent = this._tagLabelText(tag);
                TagCatalogStore.invalidateCatalog(this._tagLocale);
            } catch (e) {
                console.error('重命名标签失败:', e);
                labelEl.textContent = this._tagLabelText(tag);
            }
        };

        let committed = false;
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                committed = true;
                doRename();
            } else if (e.key === 'Escape') {
                committed = true;
                labelEl.textContent = this._tagLabelText(tag);
            }
        });
        input.addEventListener('blur', () => {
            if (!committed) {
                committed = true;
                doRename();
            }
        });
    },

    _tagMutationError(status) {
        if (status === 400) return GalleryI18n.t('tags.error.invalid_name');
        if (status === 404) return GalleryI18n.t('tags.error.not_found');
        if (status === 409) return GalleryI18n.t('tags.error.name_in_use');
        return GalleryI18n.t('tags.error.request_failed');
    },
};

// 页面加载后初始化
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Sidebar.init()));

// 全局 Escape 键关闭右键菜单
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        Sidebar._hideTagContextMenu();
    }
});
