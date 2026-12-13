/**
 * AISmart Gallery - 图库展示模块（虚拟滚动优化版）
 * 仅渲染可视区域内的 DOM 元素，1000 张与 50 张保持相同渲染性能。
 */
const Gallery = {
    _vs: {
        enabled: false, items: [], itemHeight: 280, itemWidth: 220,
        columns: 4, scrollTop: 0, containerHeight: 0,
        rendered: new Map(), overscan: 3,
        _scrollHandler: null, _resizeObserver: null,
    },
    _lastRenderedFiles: [],
    _lazyObserver: null,
    VS_THRESHOLD: 100,

    // ── 批量缩略图加载器：打破浏览器同源 6 连接 × 每请求开销的吞吐墙 ──
    // 浏览器对同源 HTTP/1.1 只有 6 个并发连接，逐张请求实测聚合仅 ~59MB/s。
    // 每批 24 张（服务端批内并行读），6 连接 × 24 = 144 张在飞。
    _thumbUrlCache: new Map(),   // relPath -> objectURL（插入序 LRU，淘汰时 revoke）
    _thumbPending: new Map(),    // relPath -> [img]（等批响应回填）
    _thumbQueue: [],             // 待发批请求的 relPath
    _thumbInflight: 0,
    _thumbFlushTimer: null,
    _hoverIntentTimer: null,
    HOVER_INTENT_DELAY_MS: 150,
    THUMB_BATCH_SIZE: 24,
    THUMB_BATCH_MAX_INFLIGHT: 6,
    THUMB_CACHE_MAX: ((typeof navigator !== 'undefined' && Number(navigator.deviceMemory) > 0 && Number(navigator.deviceMemory) <= 8) ? 800 : 2000),

    _thumbCacheGet(relPath) {
        const url = this._thumbUrlCache.get(relPath);
        if (url !== undefined) {
            this._thumbUrlCache.delete(relPath);
            this._thumbUrlCache.set(relPath, url); // LRU touch
        }
        return url;
    },

    _thumbCachePut(relPath, url) {
        if (this._thumbUrlCache.has(relPath)) this._thumbUrlCache.delete(relPath);
        this._thumbUrlCache.set(relPath, url);
        while (this._thumbUrlCache.size > this.THUMB_CACHE_MAX) {
            const oldestKey = this._thumbUrlCache.keys().next().value;
            const oldUrl = this._thumbUrlCache.get(oldestKey);
            this._thumbUrlCache.delete(oldestKey);
            // 已显示的 img 不受 revoke 影响（解码帧保留），只影响后续加载（已出缓存不会复用）
            try { URL.revokeObjectURL(oldUrl); } catch (e) { /* noop */ }
        }
    },

    /** 请求一张缩略图：缓存命中直接设 src，否则入批量队列 */
    requestThumb(relPath, img) {
        if (!relPath) return;
        const cached = this._thumbCacheGet(relPath);
        if (cached !== undefined) {
            if (img) img.src = cached;
            return;
        }
        let waiters = this._thumbPending.get(relPath);
        if (!waiters) {
            waiters = [];
            this._thumbPending.set(relPath, waiters);
            this._thumbQueue.push(relPath);
        }
        if (img) waiters.push(img);
        this._scheduleThumbFlush();
    },

    /** 预热（无 img，只进缓存供后续翻页/滚动秒出） */
    warmThumbs(paths) {
        paths.forEach(p => {
            if (this._thumbCacheGet(p) !== undefined) return;
            if (!this._thumbPending.has(p)) {
                this._thumbPending.set(p, []);
                this._thumbQueue.push(p);
            }
        });
        this._scheduleThumbFlush();
    },

    _scheduleThumbFlush() {
        if (this._thumbFlushTimer) return;
        // 合并 IntersectionObserver 同帧爆发，避免 1 张也发一批
        this._thumbFlushTimer = setTimeout(() => {
            this._thumbFlushTimer = null;
            this._flushThumbBatches();
        }, 16);
    },

    _flushThumbBatches() {
        while (this._thumbQueue.length && this._thumbInflight < this.THUMB_BATCH_MAX_INFLIGHT) {
            const batch = this._thumbQueue.splice(0, this.THUMB_BATCH_SIZE);
            this._thumbInflight++;
            this._fetchThumbBatch(batch).finally(() => {
                this._thumbInflight--;
                this._flushThumbBatches(); // 队列还有则继续补位
            });
        }
    },

    async _fetchThumbBatch(paths) {
        const fallbackFor = (relPath) => {
            const waiters = this._thumbPending.get(relPath) || [];
            this._thumbPending.delete(relPath);
            waiters.forEach(img => {
                // 回退单张接口（服务端按需生成，浏览器 7 天缓存）
                if (img && img.isConnected && img.dataset.src) img.src = img.dataset.src;
            });
        };
        try {
            const resp = await fetch('/api/thumbnails/batch', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'XMLHttpRequest', // CSRF 中间件要求
                },
                body: JSON.stringify({ paths }),
            });
            if (resp.status === 401) {
                this._thumbQueue.length = 0;
                paths.forEach(p => this._thumbPending.delete(p));
                if (typeof AuthGuard !== 'undefined' && AuthGuard.handleUnauthorized) {
                    AuthGuard.handleUnauthorized();
                }
                return;
            }
            if (!resp.ok) throw new Error('batch http ' + resp.status);
            const fd = await resp.formData();
            const got = new Set();
            for (const [name, blob] of fd.entries()) {
                const m = /^i(\d+)$/.exec(name);
                if (!m || !(blob instanceof Blob)) continue;
                const relPath = paths[parseInt(m[1], 10)];
                if (relPath === undefined) continue;
                got.add(relPath);
                const url = URL.createObjectURL(blob);
                this._thumbCachePut(relPath, url);
                const waiters = this._thumbPending.get(relPath) || [];
                this._thumbPending.delete(relPath);
                waiters.forEach(img => { if (img && img.isConnected) img.src = url; });
            }
            // 缺失（缩略图未生成）→ 回退单张接口走按需生成
            paths.forEach(p => { if (!got.has(p)) fallbackFor(p); });
        } catch (e) {
            paths.forEach(p => fallbackFor(p));
        }
    },

    renderFiles(files, options = {}) {
        const grid = document.getElementById('gallery-grid');
        if (!grid) return;
        this._cleanup();
        grid.innerHTML = '';
        this._lastRenderedFiles = files;
        this._lastRenderOptions = options;
        this._displayOrder = null;  // 重置：仅 justified 按日期分组时记录实际显示顺序
        this._eagerCount = 0;  // 重置首屏计数器
        const layout = options.forceLayout || App.state.layout;

        // justified 时间流布局：按日期分组 + 行填充
        if (layout === 'justified') {
            this._vs.enabled = false;
            this._renderJustifiedLayout(files, grid, options);
            this._initLazyLoad();
            this._afterRenderRestoreAnchor();
            return;
        }

        // 瀑布流不支持虚拟滚动（需要自然流布局），直接渲染
        if (layout === 'waterfall' || files.length < this.VS_THRESHOLD || options.cardMode === 'video-search') {
            this._vs.enabled = false;
            files.forEach(f => grid.appendChild(this.createThumbItem(f)));
            this._applyStaticLayout(layout);
            this._initLazyLoad();
        } else {
            this._initVirtualScroll(files);
        }
        this._afterRenderRestoreAnchor();
    },

    /**
     * 切换每页张数后，把用户刚才看的那张图放回原来的视口位置。
     * 挂在 renderFiles 末尾，目录/标签/收藏/人物/搜索所有分页视图共用。
     */
    _afterRenderRestoreAnchor() {
        if (typeof App === 'undefined' || !App._restoreGalleryAnchor) return;
        App._restoreGalleryAnchor();
    },

    _applyStaticLayout(layout) {
        const grid = document.getElementById('gallery-grid');
        if (!grid) return;
        grid.className = '';
        grid.style.cssText = '';
        switch (layout) {
            case 'waterfall':
                grid.className = 'layout-waterfall';
                break;
            case 'square':
                grid.className = 'layout-square';
                break;
            default:
                grid.className = 'layout-square';
                break;
        }
    },

    _initVirtualScroll(files) {
        const vs = this._vs;
        vs.enabled = true;
        vs.items = files;
        vs.rendered.clear();
        const grid = document.getElementById('gallery-grid');
        const container = document.getElementById('gallery-container');
        if (!grid || !container) return;

        // 1. 先设置 grid 样式（必须在渲染之前）
        const layout = (this._lastRenderOptions && this._lastRenderOptions.forceLayout) || App.state.layout;
        grid.className = layout === 'square' ? 'layout-square' : '';
        grid.dataset.layout = layout;
        grid.style.position = 'relative';
        grid.style.display = 'block';
        grid.style.overflow = 'visible';

        // 2. 计算列数和尺寸
        this._recalcLayout();
        const totalRows = Math.ceil(files.length / vs.columns);
        grid.style.height = (totalRows * vs.itemHeight) + 'px';

        // 3. 绑定滚动
        if (vs._scrollHandler) container.removeEventListener('scroll', vs._scrollHandler);
        vs._scrollHandler = () => {
            vs.scrollTop = container.scrollTop;
            requestAnimationFrame(() => this._renderVisibleItems());
        };
        container.addEventListener('scroll', vs._scrollHandler, { passive: true });

        // 4. 监听容器尺寸变化
        if (!vs._resizeObserver) {
            vs._resizeObserver = new ResizeObserver(() => {
                this._recalcLayout();
                grid.style.height = (Math.ceil(vs.items.length / vs.columns) * vs.itemHeight) + 'px';
                this._renderVisibleItems();
            });
        }
        vs._resizeObserver.disconnect();
        vs._resizeObserver.observe(container);

        // 5. 首次渲染
        vs.scrollTop = container.scrollTop;
        vs.containerHeight = container.clientHeight;
        this._renderVisibleItems();
    },

    _galleryContentWidth() {
        const container = document.getElementById('gallery-container');
        if (!container) return 800;
        const style = getComputedStyle(container);
        const horizontalPadding = (parseFloat(style.paddingLeft) || 0)
            + (parseFloat(style.paddingRight) || 0);
        return Math.max(0, container.clientWidth - horizontalPadding);
    },

    _recalcLayout() {
        const vs = this._vs;
        const container = document.getElementById('gallery-container');
        if (!container) return;
        const w = this._galleryContentWidth();
        if (w <= 0) return;
        const gap = window.innerWidth <= 768 ? 6 : 12;
        const layout = App.state.layout;
        if (layout === 'justified') return; // justified uses its own layout
        // 移动端降低最小列宽，确保小屏幕至少 2 列
        const isMobile = window.innerWidth <= 768;
        const minW = layout === 'square'
            ? (isMobile ? 100 : 180)
            : layout === 'waterfall'
                ? (isMobile ? 140 : 220)
                : (isMobile ? 120 : 200);
        vs.columns = Math.max(1, Math.floor((w + gap) / (minW + gap)));
        vs.itemWidth = Math.floor((w - (vs.columns - 1) * gap) / vs.columns);
        const imgH = layout === 'square' ? vs.itemWidth : layout === 'grid' ? (isMobile ? 140 : 200) : (isMobile ? 180 : 250);
        vs.itemHeight = imgH + 36 + gap;
        vs.containerHeight = container.clientHeight;
    },

    _renderVisibleItems() {
        const vs = this._vs;
        if (!vs.enabled || !vs.items.length) return;
        const grid = document.getElementById('gallery-grid');
        if (!grid) return;
        const gap = window.innerWidth <= 768 ? 6 : 12;
        const startRow = Math.max(0, Math.floor(vs.scrollTop / vs.itemHeight) - vs.overscan);
        const endRow = Math.min(Math.ceil(vs.items.length / vs.columns),
            Math.ceil((vs.scrollTop + vs.containerHeight) / vs.itemHeight) + vs.overscan);
        const startIdx = startRow * vs.columns;
        const endIdx = Math.min(endRow * vs.columns, vs.items.length);
        const visibleIds = new Set();
        for (let i = startIdx; i < endIdx; i++) visibleIds.add(vs.items[i].id);

        // 移除不可见元素（先 unobserve 防止内存泄漏）
        for (const [fid, el] of vs.rendered) {
            if (!visibleIds.has(fid)) {
                if (this._lazyObserver) el.querySelectorAll('img').forEach(img => this._lazyObserver.unobserve(img));
                el.remove();
                vs.rendered.delete(fid);
            }
        }
        // 添加新可见元素
        for (let i = startIdx; i < endIdx; i++) {
            const file = vs.items[i];
            if (vs.rendered.has(file.id)) continue;
            const item = this.createThumbItem(file);
            const row = Math.floor(i / vs.columns), col = i % vs.columns;
            item.style.position = 'absolute';
            item.style.left = (col * (vs.itemWidth + gap)) + 'px';
            item.style.top = (row * vs.itemHeight) + 'px';
            item.style.width = vs.itemWidth + 'px';
            grid.appendChild(item);
            vs.rendered.set(file.id, item);
        }
        this._initLazyLoad();
    },

    createThumbItem(file) {
        const item = document.createElement('div');
        item.className = 'thumb-item';
        item.dataset.fileId = file.id;
        item.dataset.relativePath = file.relative_path;
        const hasDimensions = file.width > 0 && file.height > 0;
        if (!hasDimensions) item.classList.add('dimensions-missing');
        const isGuest = typeof GuestAccess !== 'undefined' && GuestAccess.isGuest();
        const canFav = typeof GuestAccess === 'undefined' || GuestAccess.canArea('favorites');
        if (file.is_favorite && canFav) item.classList.add('is-favorite');
        if (!isGuest && App.state.selectedFiles.has(file.id)) item.classList.add('selected');

        if (canFav) {
            const favBadge = document.createElement('span');
            favBadge.className = 'thumb-fav-badge';
            favBadge.textContent = '\u2665';
            item.appendChild(favBadge);
        }

        if (!isGuest) {
            // 选择圆圈（Synology Photos 风格）
            const selCircle = document.createElement('div');
            selCircle.className = 'thumb-select-circle';
            item.appendChild(selCircle);
        }

        if (file.file_type !== 'image') {
            const tb = document.createElement('span');
            tb.className = 'thumb-type-badge';
            tb.textContent = file.file_type;
            item.appendChild(tb);
        }
        const disguiseLevel = file.disguise_level || (file.is_disguised ? 'danger' : 'none');
        if (disguiseLevel === 'danger' || disguiseLevel === 'polyglot') {
            item.classList.add('is-disguised');
            const db = document.createElement('span');
            db.className = 'thumb-disguised-badge';
            const realLabel = String(file.disguise_real_ext || '').replace(/^\./, '').toUpperCase();
            const baseText = disguiseLevel === 'polyglot'
                ? GalleryI18n.t('gallery.polyglot')
                : GalleryI18n.t('gallery.disguised');
            db.textContent = realLabel ? `${baseText}·${realLabel}` : baseText;
            db.title = file.disguise_reason || GalleryI18n.t('gallery.disguised_title');
            item.appendChild(db);
        } else if (disguiseLevel === 'empty') {
            item.classList.add('is-file-empty');
            const eb = document.createElement('span');
            eb.className = 'thumb-empty-badge';
            eb.textContent = GalleryI18n.t('gallery.empty_file');
            eb.title = file.disguise_reason || GalleryI18n.t('gallery.empty_file_title');
            item.appendChild(eb);
        } else if (disguiseLevel === 'mismatch') {
            item.classList.add('is-ext-mismatch');
            const mb = document.createElement('span');
            mb.className = 'thumb-mismatch-badge';
            const realLabel = String(file.disguise_real_ext || '').replace(/^\./, '').toUpperCase();
            const declLabel = String(file.extension || '').replace(/^\./, '').toUpperCase();
            if (realLabel && declLabel) {
                const wrongSpan = document.createElement('span');
                wrongSpan.className = 'mismatch-wrong';
                const cross = document.createElement('span');
                cross.className = 'mismatch-cross';
                cross.textContent = '\u2715';
                const wrongExt = document.createElement('span');
                wrongExt.className = 'mismatch-wrong-ext';
                wrongExt.textContent = declLabel;
                wrongSpan.appendChild(cross);
                wrongSpan.appendChild(wrongExt);

                const arrow = document.createElement('span');
                arrow.className = 'mismatch-arrow';
                arrow.textContent = '\u2192';

                const realSpan = document.createElement('span');
                realSpan.className = 'mismatch-real';
                realSpan.textContent = realLabel;

                mb.appendChild(wrongSpan);
                mb.appendChild(arrow);
                mb.appendChild(realSpan);
            } else {
                mb.textContent = GalleryI18n.t('gallery.ext_mismatch');
            }
            mb.title = file.disguise_reason
                ? GalleryI18n.format('gallery.ext_mismatch_reason', { reason: file.disguise_reason })
                : GalleryI18n.t('gallery.ext_mismatch_title');
            item.appendChild(mb);
        }
        // 相似度角标（以图搜图结果）
        if (file.similarity != null) {
            const sb = document.createElement('span');
            sb.className = 'thumb-sim-badge';
            sb.textContent = file.similarity.toFixed(1) + '%';
            sb.title = GalleryI18n.format('gallery.similarity', {
                value: file.similarity.toFixed(1),
            });
            item.appendChild(sb);
        }
        // 缩略图 URL 策略：
        // 1. thumb_url 存在 → 静态直送（Starlette C 级 sendfile，跳过 Python）
        // 2. 否则 → API 按需生成
        const img = document.createElement('img');
        const apiUrl = `/api/thumbnail/${encodeURIComponent(file.relative_path).replace(/%2F/g, '/').replace(/%5C/g, '/')}?v=2`;
        const thumbSrc = file.thumb_url ? (file.thumb_url + '?v=2') : apiUrl;
        img.dataset.relPath = file.relative_path;  // 批量加载器按路径索引

        // 缺失宽高时保持固定位置，但完整显示图片，避免方框裁剪横图/竖图。
        // 元数据修复任务完成后，下一次渲染会使用真实比例。
        if (!hasDimensions) img.style.objectFit = 'contain';

        // 首屏图片（前 24 张）不用 lazy load，直接设 src 立即加载
        // （eager 保持直连单张接口：进浏览器 7 天 HTTP 缓存，会话内复用零网络）
        if (!this._eagerCount) this._eagerCount = 0;
        if (this._eagerCount < 24) {
            img.src = thumbSrc;
            img.loading = 'eager';
            this._eagerCount++;
        } else {
            img.dataset.src = thumbSrc;   // 批量加载的回退地址（缺失/失败时走按需生成）
            img.className = 'lazy';
            img.loading = 'lazy';      // 浏览器原生 lazy loading（比 JS Observer 更快）
        }
        img.decoding = 'async';         // 图片解码不阻塞主线程渲染
        img.alt = file.filename;
        img.style.backgroundColor = 'var(--bg-hover)';
        img.style.minHeight = '120px';
        img.onerror = function() {
            // 批量 objectURL 失效（如缓存淘汰后复用）→ 回退直连地址
            if (this.src && this.src.startsWith('blob:') && this.dataset.src) {
                this.src = this.dataset.src;
                return;
            }
            // 三级降级：avif静态 → webp静态 → API按需生成 → 占位符
            if (this.src && /\.avif(\?.*)?$/i.test(this.src) && this.src.includes('/thumbs/')) {
                // avif 不存在 → 试 webp（保留 ?v= 查询参数）
                this.src = this.src.replace(/\.avif(\?.*)?$/i, '.webp$1');
                return;
            }
            if (this.src && this.src.includes('/thumbs/')) {
                // webp 也不存在 → API 按需生成
                this.src = apiUrl;
                return;
            }
            // API 也失败 → 占位符
            const ph = document.createElement('div');
            ph.className = 'thumb-placeholder';
            ph.textContent = file.extension || '?';
            const parentItem = this.closest('.thumb-item');
            if (parentItem && parentItem.style.height) {
                ph.style.height = '100%';
            }
            this.replaceWith(ph);
        };
        item.appendChild(img);

        // 缩略图空缺占位：库刚扫描完、缩略图还没生成时，卡片不能是一片黑块让用户以为坏了。
        // 明确显示「缩略图空缺 + 扩展名」，缩略图加载成功后自动移除；点击事件不受影响。
        if (!file.has_thumbnail) {
            const miss = document.createElement('div');
            miss.className = 'thumb-missing';
            const missLabel = document.createElement('div');
            missLabel.className = 'thumb-missing-label';
            missLabel.textContent = GalleryI18n.t('gallery.thumb_missing');
            const missExt = document.createElement('div');
            missExt.className = 'thumb-missing-ext';
            missExt.textContent = (file.extension || '').replace(/^\./, '').toUpperCase();
            miss.appendChild(missLabel);
            miss.appendChild(missExt);
            item.appendChild(miss);
            img.addEventListener('load', function() { miss.remove(); }, { once: true });
        }

        const name = document.createElement('div');
        name.className = 'thumb-name';
        name.textContent = file.filename;
        name.title = file.filename;
        item.appendChild(name);

        if (file.match_segments && Array.isArray(file.match_segments)) {
            item.classList.add('video-search-card');
            this._appendVideoSearchSegments(item, file);
        }

        // 色调色块条
        this._appendColorSwatches(item, file);

        // 画廊单飞意图抢跑：仅对图片卡片生效，稳定悬停 >=150ms 或左键按下瞬间抢跑 1 张原图
        if (file.file_type !== 'video') {
            item.addEventListener('pointerenter', (e) => {
                if (e.pointerType === 'touch') return;
                if (App.state.selectionMode) return;
                if (typeof Viewer === 'undefined' || Viewer.isOpen || typeof Viewer.prefetchOnIntent !== 'function') return;
                if (this._hoverIntentTimer) clearTimeout(this._hoverIntentTimer);
                this._hoverIntentTimer = setTimeout(() => {
                    this._hoverIntentTimer = null;
                    if (!App.state.selectionMode && !Viewer.isOpen) {
                        Viewer.prefetchOnIntent(file);
                    }
                }, this.HOVER_INTENT_DELAY_MS);
            });
            item.addEventListener('pointerleave', () => {
                if (this._hoverIntentTimer) {
                    clearTimeout(this._hoverIntentTimer);
                    this._hoverIntentTimer = null;
                }
            });
            item.addEventListener('pointerdown', (e) => {
                if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey) return;
                if (App.state.selectionMode) return;
                if (e.target && typeof e.target.closest === 'function'
                    && e.target.closest('.thumb-colors, .thumb-select-circle, .thumb-video-search-segment')) {
                    return;
                }
                if (this._hoverIntentTimer) {
                    clearTimeout(this._hoverIntentTimer);
                    this._hoverIntentTimer = null;
                }
                if (typeof Viewer !== 'undefined' && !Viewer.isOpen && typeof Viewer.prefetchOnIntent === 'function') {
                    Viewer.prefetchOnIntent(file);
                }
            });
        }

        item.addEventListener('click', (e) => {
            if (e.target.closest('.thumb-colors')) return;

            if (!isGuest) {
                // 点击选择圆圈 → 进入选择模式 + 切换选中
                if (e.target.closest('.thumb-select-circle')) {
                    if (!Selection.isActive) Selection.activate();
                    Selection.toggle(file.id, item, e);
                    return;
                }

                // Ctrl/Cmd + 点击 → 切换单个选中
                if (e.ctrlKey || e.metaKey) {
                    if (!Selection.isActive) Selection.activate();
                    Selection.toggle(file.id, item, e);
                    return;
                }

                // Shift + 点击 → 范围连选
                if (e.shiftKey) {
                    if (!Selection.isActive) Selection.activate();
                    Selection.toggle(file.id, item, e);
                    return;
                }

                // 选择模式下普通点击 → 切换选中
                if (App.state.selectionMode) {
                    Selection.toggle(file.id, item, e);
                    return;
                }
            }

            // 正常点击 → 打开查看器
            this.openViewer(file);
        });
        return item;
    },

    _appendVideoSearchSegments(item, file) {
        const summary = document.createElement('div');
        summary.className = 'thumb-video-search-summary';
        summary.innerHTML = `
            <span class="thumb-video-search-score">${GalleryI18n.format('gallery.highest_similarity', {
                value: Number(file.best_similarity || file.similarity || 0).toFixed(1),
            })}</span>
            <span class="thumb-video-search-best">${GalleryI18n.format('gallery.best_match', {
                time: this._formatSeconds(file.best_match_time_sec || 0),
            })}</span>
        `;
        item.appendChild(summary);

        const list = document.createElement('div');
        list.className = 'thumb-video-search-segments';

        file.match_segments.forEach((segment) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'thumb-video-search-segment';
            btn.innerHTML = `
                <span class="segment-time">${this._formatSegment(segment)}</span>
                <span class="segment-score">${Number(segment.best_similarity || 0).toFixed(1)}%</span>
            `;
            btn.addEventListener('click', (event) => {
                event.stopPropagation();
                this.openViewer(file, { seekSec: segment.start_sec });
            });
            list.appendChild(btn);
        });

        item.appendChild(list);
    },

    _formatSeconds(totalSeconds) {
        const value = Math.max(0, Math.floor(Number(totalSeconds) || 0));
        const h = Math.floor(value / 3600);
        const m = Math.floor((value % 3600) / 60);
        const s = value % 60;
        if (h > 0) {
            return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
        }
        return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    },

    _formatSegment(segment) {
        const start = this._formatSeconds(segment.start_sec || 0);
        const end = this._formatSeconds(segment.end_sec || 0);
        const best = this._formatSeconds(segment.best_time_sec || segment.start_sec || 0);
        return GalleryI18n.format('gallery.segment_match', { start, end, best });
    },

    /**
     * 在缩略图下方渲染色调色块条
     */
    _appendColorSwatches(item, file) {
        if (!file.dominant_colors) return;
        let colors;
        try { colors = JSON.parse(file.dominant_colors); } catch { return; }
        if (!colors || !colors.length) return;

        // 选取最具代表性的鲜明主色作为卡片悬停边缘辉光（Adaptive Color Bleed）
        const vivid = colors.find(c => c && c.hex && Number(c.s) >= 22 && Number(c.l) >= 18 && Number(c.l) <= 85) || colors[0];
        if (vivid && vivid.hex) {
            item.style.setProperty('--card-glow', vivid.hex);
        }

        const bar = document.createElement('div');
        bar.className = 'thumb-colors';

        colors.forEach(c => {
            const dot = document.createElement('span');
            dot.className = 'thumb-color-dot';
            dot.style.backgroundColor = c.hex;
            dot.title = GalleryI18n.format('gallery.color_copy_hint', { hex: c.hex, pct: c.pct });

            // 左键单击：复制色值并在页面提示
            dot.addEventListener('click', (e) => {
                e.stopPropagation();
                this._copyColorHex(c.hex, dot, c.pct);
            });

            // 右键：同样复制色值（防误弹浏览器菜单）
            dot.addEventListener('contextmenu', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this._copyColorHex(c.hex, dot, c.pct);
            });

            bar.appendChild(dot);
        });

        // 鼠标悬停色点条时弹出完整 10 色悬浮条（视口边缘自动防裁切，单击复制色值）
        bar.addEventListener('mouseenter', () => {
            this._showColorPopover(bar, colors);
        });
        bar.addEventListener('mouseleave', () => {
            this._scheduleHideColorPopover();
        });

        item.appendChild(bar);
    },

    _ensureColorPopover() {
        if (this._colorPopoverEl) return this._colorPopoverEl;
        const pop = document.createElement('div');
        pop.id = 'thumb-color-popover';
        pop.className = 'thumb-color-popover';
        pop.addEventListener('mouseenter', () => {
            if (this._colorPopoverTimer) {
                clearTimeout(this._colorPopoverTimer);
                this._colorPopoverTimer = null;
            }
        });
        pop.addEventListener('mouseleave', () => {
            this._scheduleHideColorPopover();
        });
        document.body.appendChild(pop);
        const scroller = document.getElementById('gallery-container');
        if (scroller && !this._colorPopoverScrollBound) {
            this._colorPopoverScrollBound = true;
            scroller.addEventListener('scroll', () => this._hideColorPopover(), { passive: true });
        }
        this._colorPopoverEl = pop;
        return pop;
    },

    _showColorPopover(bar, colors) {
        if (!Array.isArray(colors) || colors.length === 0) return;
        if (this._colorPopoverTimer) {
            clearTimeout(this._colorPopoverTimer);
            this._colorPopoverTimer = null;
        }
        const pop = this._ensureColorPopover();
        pop.innerHTML = '';
        colors.forEach(c => {
            const dot = document.createElement('span');
            dot.className = 'thumb-color-dot';
            dot.style.backgroundColor = c.hex;
            dot.title = GalleryI18n.format('gallery.color_copy_hint', { hex: c.hex, pct: c.pct });
            dot.addEventListener('click', (e) => {
                e.stopPropagation();
                this._copyColorHex(c.hex, dot, c.pct);
            });
            dot.addEventListener('contextmenu', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this._copyColorHex(c.hex, dot, c.pct);
            });
            pop.appendChild(dot);
        });
        pop.classList.add('show');
        const anchor = bar.getBoundingClientRect();
        const rect = pop.getBoundingClientRect();
        const left = Math.max(8, Math.min(anchor.left + (anchor.width - rect.width) / 2, window.innerWidth - rect.width - 8));
        const top = Math.max(8, Math.min(anchor.top + (anchor.height - rect.height) / 2, window.innerHeight - rect.height - 8));
        pop.style.left = `${Math.round(left)}px`;
        pop.style.top = `${Math.round(top)}px`;
    },

    _scheduleHideColorPopover() {
        if (this._colorPopoverTimer) clearTimeout(this._colorPopoverTimer);
        this._colorPopoverTimer = setTimeout(() => this._hideColorPopover(), 120);
    },

    _hideColorPopover() {
        if (this._colorPopoverTimer) {
            clearTimeout(this._colorPopoverTimer);
            this._colorPopoverTimer = null;
        }
        if (this._colorPopoverEl) {
            this._colorPopoverEl.classList.remove('show');
        }
    },

    /**
     * 复制色值并在页面显眼位置展示当前复制的色块与 HEX 值（支持非 HTTPS 局域网回退）
     */
    _copyColorHex(hex, dot, pct) {
        const value = String(hex || '').toUpperCase();
        if (!value) return;

        const onCopied = () => {
            if (dot) {
                dot.title = `${GalleryI18n.t('common.copied')} ${value}`;
                setTimeout(() => {
                    dot.title = GalleryI18n.format('gallery.color_copy_hint', { hex: value, pct: pct ?? '' });
                }, 1500);
            }
            this._showColorCopyToast(value);
        };

        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(value).then(onCopied).catch(() => {
                this._fallbackCopyText(value);
                onCopied();
            });
        } else {
            this._fallbackCopyText(value);
            onCopied();
        }
    },

    _fallbackCopyText(text) {
        try {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.setAttribute('readonly', '');
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            document.execCommand('copy');
            ta.remove();
        } catch (_) {}
    },

    _showColorCopyToast(hex) {
        let toast = document.getElementById('color-copy-toast');
        if (!toast) {
            toast = document.createElement('div');
            toast.id = 'color-copy-toast';
            toast.className = 'color-copy-toast';
            document.body.appendChild(toast);
        }
        toast.innerHTML = '';
        const swatch = document.createElement('span');
        swatch.className = 'color-copy-swatch';
        swatch.style.backgroundColor = hex;
        const label = document.createElement('span');
        label.className = 'color-copy-text';
        label.textContent = GalleryI18n.format('gallery.color_copied_toast', { hex });
        toast.appendChild(swatch);
        toast.appendChild(label);

        toast.classList.add('show');
        if (this._colorCopyToastTimer) clearTimeout(this._colorCopyToastTimer);
        this._colorCopyToastTimer = setTimeout(() => {
            toast.classList.remove('show');
        }, 2200);
    },

    switchLayout(layout) {
        const grid = document.getElementById('gallery-grid');
        if (!grid) return;

        // 防止 renderFiles → switchLayout 无限循环
        if (this._switchingLayout) return;
        this._switchingLayout = true;

        // 统一走 renderFiles：先清 DOM 再重新构建，杜绝叠加
        this.renderFiles(this._lastRenderedFiles, this._lastRenderOptions || {});

        // 非 justified 且非虚拟滚动时，确保 CSS 类正确
        if (!this._vs.enabled && layout !== 'justified' && !(this._lastRenderOptions && this._lastRenderOptions.forceLayout)) {
            this._applyStaticLayout(layout);
        }

        this._switchingLayout = false;
    },

    /**
     * Justified 时间流布局：按日期分组 + Flickr justified-layout 算法
     * 效果类似 Synology Photos / Google Photos
     */
    _renderJustifiedLayout(files, grid, options = {}) {
        grid.className = 'layout-justified';
        grid.style.cssText = '';

        const containerWidth = this._galleryContentWidth();
        if (containerWidth <= 0) return;
        const isMobile = window.innerWidth <= 768;
        const TARGET_ROW_HEIGHT = isMobile ? (window.innerWidth <= 480 ? 120 : 150) : 200;
        const SPACING = isMobile ? 2 : 2;

        // 不按日期分组（以图搜图等场景，保持传入顺序）
        if (options.groupByDate === false) {
            const ratios = files.map(f => {
                return this._ratioForFile(f);
            });
            const geometry = justifiedLayout(ratios, {
                containerWidth, containerPadding: 0, boxSpacing: SPACING,
                targetRowHeight: TARGET_ROW_HEIGHT, targetRowHeightTolerance: 0.2,
                widowLayoutStyle: 'left',
            });
            const groupContainer = document.createElement('div');
            groupContainer.className = 'justified-group';
            groupContainer.style.position = 'relative';
            groupContainer.style.width = containerWidth + 'px';
            groupContainer.style.height = geometry.containerHeight + 'px';
            files.forEach((file, idx) => {
                const box = geometry.boxes[idx];
                if (!box) return;
                const item = this.createThumbItem(file);
                item.style.position = 'absolute';
                item.style.left = box.left + 'px';
                item.style.top = box.top + 'px';
                item.style.width = box.width + 'px';
                item.style.height = box.height + 'px';
                item.style.overflow = 'hidden';
                const img = item.querySelector('img');
                if (img) {
                    const hasDimensions = file.width > 0 && file.height > 0;
                    img.style.width = '100%';
                    img.style.height = '100%';
                    img.style.objectFit = hasDimensions ? 'cover' : 'contain';
                    img.style.display = 'block';
                    img.style.minHeight = '0';
                }
                groupContainer.appendChild(item);
            });
            grid.appendChild(groupContainer);
            return;
        }

        // 1. 按日期分组
        const groups = new Map(); // dateKey → [file, ...]
        files.forEach(f => {
            let dateKey = '__unknown_date__';
            if (f.modified_time) {
                dateKey = f.modified_time.substring(0, 10); // "YYYY-MM-DD"
            }
            if (!groups.has(dateKey)) groups.set(dateKey, []);
            groups.get(dateKey).push(f);
        });

        // 2. 按排序方向排列日期分组（默认降序；修改时间/创建时间升序时升序，未知日期置底）
        const sortAsc = typeof App !== 'undefined'
            && (App.state.sortBy === 'modified_time' || App.state.sortBy === 'created_time')
            && App.state.sortOrder === 'asc';
        const sortedKeys = [...groups.keys()].sort((a, b) => {
            if (a === '__unknown_date__') return 1;
            if (b === '__unknown_date__') return -1;
            return sortAsc ? a.localeCompare(b) : b.localeCompare(a);
        });

        // 记录界面实际显示顺序（日期降序 + 组内保持原序）→ 查看器 prev/next 与此一致
        this._displayOrder = sortedKeys.flatMap(dateKey => groups.get(dateKey));

        // 3. 渲染每个日期分组
        sortedKeys.forEach(dateKey => {
            const groupFiles = groups.get(dateKey);

            // 日期标题
            const header = document.createElement('div');
            header.className = 'justified-date-header';
            header.textContent = this._formatDateLabel(dateKey);
            grid.appendChild(header);

            // 计算 justified layout
            const ratios = groupFiles.map(f => {
                return this._ratioForFile(f);
            });

            const geometry = justifiedLayout(ratios, {
                containerWidth: containerWidth,
                containerPadding: 0,
                boxSpacing: SPACING,
                targetRowHeight: TARGET_ROW_HEIGHT,
                targetRowHeightTolerance: 0.2,
                widowLayoutStyle: 'left',
            });

            // 渲染该组的图片容器
            const groupContainer = document.createElement('div');
            groupContainer.className = 'justified-group';
            groupContainer.style.position = 'relative';
            groupContainer.style.width = containerWidth + 'px';
            groupContainer.style.height = geometry.containerHeight + 'px';

            groupFiles.forEach((file, idx) => {
                const box = geometry.boxes[idx];
                if (!box) return;

                const item = this.createThumbItem(file);
                item.style.position = 'absolute';
                item.style.left = box.left + 'px';
                item.style.top = box.top + 'px';
                item.style.width = box.width + 'px';
                item.style.height = box.height + 'px';
                item.style.overflow = 'hidden';

                // 让图片填满容器
                const img = item.querySelector('img');
                if (img) {
                    const hasDimensions = file.width > 0 && file.height > 0;
                    img.style.width = '100%';
                    img.style.height = '100%';
                    img.style.objectFit = hasDimensions ? 'cover' : 'contain';
                    img.style.display = 'block';
                    img.style.minHeight = '0';
                }
                const ph = item.querySelector('.thumb-placeholder');
                if (ph) {
                    ph.style.width = '100%';
                    ph.style.height = '100%';
                }

                groupContainer.appendChild(item);
            });

            grid.appendChild(groupContainer);
        });
    },

    _ratioForFile(file) {
        if (file && file.width > 0 && file.height > 0) {
            return file.width / file.height;
        }
        return 1;
    },

    /**
     * 格式化日期标签
     */
    _formatDateLabel(dateKey) {
        if (dateKey === '__unknown_date__') return GalleryI18n.t('gallery.unknown_date');
        try {
            const d = new Date(dateKey + 'T00:00:00');
            const today = new Date();
            today.setHours(0, 0, 0, 0);
            const diff = Math.floor((today - d) / 86400000);
            const dateLocale = GalleryI18n.getLocale() === 'zh' ? 'zh-CN' : 'en-US';

            if (diff === 0) return GalleryI18n.t('gallery.today');
            if (diff === 1) return GalleryI18n.t('gallery.yesterday');
            if (diff > 1 && diff < 7) {
                return new Intl.DateTimeFormat(dateLocale, { weekday: 'long' }).format(d);
            }

            const options = d.getFullYear() === today.getFullYear()
                ? { month: 'long', day: 'numeric', weekday: 'long' }
                : { year: 'numeric', month: 'long', day: 'numeric' };
            return new Intl.DateTimeFormat(dateLocale, options).format(d);
        } catch {
            return dateKey;
        }
    },

    _initLazyLoad() {
        const images = document.querySelectorAll('img.lazy');
        if (!images.length) return;
        if (!this._lazyObserver) {
            this._lazyObserver = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        const img = entry.target;
                        if (img.dataset.src) {
                            // 批量加载（打破 6 连接墙）；relPath 缺失时退回直连
                            if (img.dataset.relPath && this.requestThumb) {
                                this.requestThumb(img.dataset.relPath, img);
                            } else {
                                img.src = img.dataset.src;
                            }
                            img.classList.remove('lazy');
                            img.style.minHeight = '';
                            this._lazyObserver.unobserve(img);
                        }
                    }
                });
            }, { rootMargin: '800px 0px' });  // 800px 预取窗口：批量接口下放大提前量，接近可视区已在飞
        }
        images.forEach(img => { if (img.dataset.src && !img.src) this._lazyObserver.observe(img); });
    },

    toggleSelection(item, fileId, event) {
        if (event.shiftKey && App.state.lastSelectedId) {
            const items = document.querySelectorAll('.thumb-item');
            const allIds = Array.from(items).map(el => parseInt(el.dataset.fileId));
            const lastIdx = allIds.indexOf(App.state.lastSelectedId);
            const currIdx = allIds.indexOf(fileId);
            if (lastIdx >= 0 && currIdx >= 0) {
                const s = Math.min(lastIdx, currIdx), e = Math.max(lastIdx, currIdx);
                for (let i = s; i <= e; i++) { App.state.selectedFiles.add(allIds[i]); items[i].classList.add('selected'); }
            }
        } else {
            if (App.state.selectedFiles.has(fileId)) { App.state.selectedFiles.delete(fileId); item.classList.remove('selected'); }
            else { App.state.selectedFiles.add(fileId); item.classList.add('selected'); }
        }
        App.state.lastSelectedId = fileId;
    },

    openViewer(file, options = {}) {
        // justified 布局按日期重排过界面顺序 → 用实际显示顺序；
        // 其他布局界面顺序 = 数据数组顺序
        const fileList = this._displayOrder || this._lastRenderedFiles;
        const idx = fileList.findIndex(f => f.id === file.id);
        Viewer.open(file, fileList, idx >= 0 ? idx : 0, options);
    },

    _cleanup() {
        const vs = this._vs;
        const container = document.getElementById('gallery-container');
        if (vs._scrollHandler && container) container.removeEventListener('scroll', vs._scrollHandler);
        if (vs._resizeObserver) vs._resizeObserver.disconnect();
        if (this._lazyObserver) { this._lazyObserver.disconnect(); this._lazyObserver = null; }
        if (this._thumbFlushTimer) {
            clearTimeout(this._thumbFlushTimer);
            this._thumbFlushTimer = null;
        }
        if (this._hoverIntentTimer) {
            clearTimeout(this._hoverIntentTimer);
            this._hoverIntentTimer = null;
        }
        this._thumbQueue = [];
        this._thumbPending.clear();
        vs.rendered.clear();
        vs.enabled = false;
    },

    /**
     * 窗口尺寸变化后重新计算布局（防抖）
     */
    _onResize() {
        clearTimeout(this._resizeTimer);
        this._resizeTimer = setTimeout(() => {
            if (!this._lastRenderedFiles.length) return;
            if (App.state.layout === 'justified') {
                // justified 需要完全重新渲染（容器宽度变化影响行分配）
                this.renderFiles(this._lastRenderedFiles, this._lastRenderOptions || {});
            } else if (this._vs.enabled) {
                this._recalcLayout();
                const grid = document.getElementById('gallery-grid');
                if (grid) {
                    grid.style.height = (Math.ceil(this._vs.items.length / this._vs.columns) * this._vs.itemHeight) + 'px';
                    for (const [, el] of this._vs.rendered) el.remove();
                    this._vs.rendered.clear();
                    this._renderVisibleItems();
                }
            }
            // 非虚拟滚动的 grid/square/waterfall 由 CSS 自动响应
        }, 200);
    },
};

// 窗口尺寸变化监听（处理旋转屏幕、抽屉开关等场景）
window.addEventListener('resize', () => Gallery._onResize());
window.addEventListener('gallery:locale-changed', () => {
    if (Gallery._lastRenderedFiles.length) {
        Gallery.renderFiles(Gallery._lastRenderedFiles, Gallery._lastRenderOptions || {});
    }
});
