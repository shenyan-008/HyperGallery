/**
 * AISmart Gallery - 时间线模块
 * 年/月折叠 + 单选/多选(Ctrl)/连续选(Shift)
 */

const Timeline = {
    data: [],
    selectedMonths: new Set(),
    lastClickedMonth: null,
    _requestSeq: 0,
    _abortController: null,

    init() {
        window.addEventListener('gallery:locale-changed', () => this.render());
        // 普通画廊在首屏卡片渲染后由 App._loadTimelineAfterGallery() 触发；
        // 这里不再单独发起一次请求，避免与首页加载重复争用磁盘。
    },

    cancel(clear = false) {
        this._abortController?.abort();
        this._abortController = null;
        this._requestSeq += 1;
        if (clear) {
            this.clearSelection();
            this.data = [];
            this.render();
        }
    },

    /**
     * 清除时间线筛选及其视觉选中态。
     * 由首页、目录/人物/标签视图切换共同调用，避免只清 App 状态而
     * 在下一次时间线渲染时又把旧月份画成 selected。
     */
    clearSelection() {
        this.selectedMonths.clear();
        this.lastClickedMonth = null;
        if (typeof App !== 'undefined' && App.state) {
            App.state.selectedTimeline = [];
        }
        this._updateUI();
    },

    // 兼容 App 早期调用名，并让旧入口也真正清除选中态。
    _clearHighlights() {
        this.clearSelection();
    },

    async load(params) {
        if (typeof GuestAccess !== 'undefined' && !GuestAccess.canArea('timeline')) return;
        // params: {folder, tag, person_id, favorite} —— 时间线跟随当前视图维度
        const p = params || {};
        const qs = new URLSearchParams();
        if (p.folder) qs.set('folder', p.folder);
        if (p.tag) qs.set('tag', p.tag);
        if (p.person_id) qs.set('person_id', p.person_id);
        if (p.favorite) qs.set('favorite', 1);
        if (p.file_type) qs.set('file_type', p.file_type);
        if (p.extensions) qs.set('extensions', p.extensions);
        if (p.wd_min) qs.set('wd_min', p.wd_min);
        if (p.ram_min) qs.set('ram_min', p.ram_min);
        if (p.scene_top_k) qs.set('scene_top_k', p.scene_top_k);
        const query = qs.toString();
        this._abortController?.abort();
        const controller = new AbortController();
        this._abortController = controller;
        const requestId = ++this._requestSeq;
        try {
            const response = await fetch(`/api/timeline${query ? '?' + query : ''}`, {
                signal: controller.signal,
            });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const result = await response.json();
            if (requestId !== this._requestSeq) return;
            this.data = result.timeline || [];
            this.render();
        } catch (e) {
            if (e.name === 'AbortError') return;
            console.error('加载时间线失败:', e);
        } finally {
            if (this._abortController === controller) this._abortController = null;
        }
    },

    render() {
        const container = document.getElementById('timeline-list');
        if (!container) return;

        container.innerHTML = '';

        this.data.forEach((yearData, yi) => {
            const isUnknown = yearData.year === 0;
            const yearEl = document.createElement('div');
            yearEl.className = 'timeline-year' + (yi === 0 || isUnknown ? ' expanded' : '');

            const yearHeader = document.createElement('div');
            yearHeader.className = 'timeline-year-header';
            yearHeader.innerHTML = isUnknown
                ? `<span class="year-icon">&#9654;</span> ${GalleryI18n.t('timeline.unknown')}`
                : `<span class="year-icon">&#9654;</span> ${yearData.year}`;

            yearHeader.addEventListener('click', () => {
                yearEl.classList.toggle('expanded');
            });

            const monthsEl = document.createElement('div');
            monthsEl.className = 'timeline-months';

            yearData.months.forEach(monthData => {
                const key = isUnknown
                    ? 'unknown'
                    : `${yearData.year}-${String(monthData.month).padStart(2, '0')}`;
                const monthEl = document.createElement('div');
                monthEl.className = 'timeline-month';
                monthEl.dataset.key = key;
                monthEl.innerHTML = isUnknown
                    ? `<span>${GalleryI18n.t('timeline.unknown')}</span>
                       <span class="month-count">${monthData.count}</span>`
                    : `<span>${yearData.year}-${String(monthData.month).padStart(2, '0')}</span>
                       <span class="month-count">${monthData.count}</span>`;

                if (this.selectedMonths.has(key)) {
                    monthEl.classList.add('selected');
                }
                monthEl.setAttribute('aria-pressed', String(this.selectedMonths.has(key)));

                monthEl.addEventListener('click', (e) => {
                    this._onMonthClick(key, e);
                });

                monthsEl.appendChild(monthEl);
            });

            yearEl.appendChild(yearHeader);
            yearEl.appendChild(monthsEl);
            container.appendChild(yearEl);
        });
    },

    _onMonthClick(key, event) {
        if (event.ctrlKey || event.metaKey) {
            // Ctrl + 点击: 多选
            if (this.selectedMonths.has(key)) {
                this.selectedMonths.delete(key);
            } else {
                this.selectedMonths.add(key);
            }
        } else if (event.shiftKey && this.lastClickedMonth) {
            // Shift + 点击: 连续选
            this._selectRange(this.lastClickedMonth, key);
        } else {
            // 普通点击：点已选月份就取消该月份；点未选月份则切换为单选。
            if (this.selectedMonths.has(key)) {
                this.selectedMonths.delete(key);
            } else {
                this.selectedMonths.clear();
                this.selectedMonths.add(key);
            }
        }

        this.lastClickedMonth = key;
        this._updateUI();
        this._applyFilter();
    },

    _selectRange(from, to) {
        const allKeys = [];
        this.data.forEach(yearData => {
            const isUnknown = yearData.year === 0;
            yearData.months.forEach(m => {
                allKeys.push(
                    isUnknown
                        ? 'unknown'
                        : `${yearData.year}-${String(m.month).padStart(2, '0')}`
                );
            });
        });

        const fromIdx = allKeys.indexOf(from);
        const toIdx = allKeys.indexOf(to);
        if (fromIdx < 0 || toIdx < 0) return;

        const start = Math.min(fromIdx, toIdx);
        const end = Math.max(fromIdx, toIdx);

        this.selectedMonths.clear();
        for (let i = start; i <= end; i++) {
            this.selectedMonths.add(allKeys[i]);
        }
    },

    _updateUI() {
        document.querySelectorAll('.timeline-month').forEach(el => {
            const selected = this.selectedMonths.has(el.dataset.key);
            el.classList.toggle('selected', selected);
            el.setAttribute('aria-pressed', String(selected));
        });
    },

    _applyFilter() {
        App.state.selectedTimeline = Array.from(this.selectedMonths);
        App.state.currentPage = 1;
        App.state.searchActive = false;
        App.state.searchType = '';
        App.state.searchQuery = '';
        App._reloadCurrentView();
    },
};

document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Timeline.init()));
