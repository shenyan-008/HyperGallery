/**
 * AISmart Gallery - 移动端适配模块
 * 侧边栏 / 时间线抽屉切换 + 遮罩层
 */

const Mobile = {
    _isMobile: false,

    init() {
        this._checkMobile();
        this._bindEvents();
        window.addEventListener('resize', () => this._checkMobile());
        window.addEventListener('gallery:locale-changed', () => {
            if (typeof DesktopPanels !== 'undefined' && DesktopPanels._updatePanelTitles) {
                DesktopPanels._updatePanelTitles();
            }
        });
    },

    /** 判断当前是否为移动视口 */
    _checkMobile() {
        this._isMobile = window.innerWidth <= 768;
        // 桌面端自动关闭抽屉
        if (!this._isMobile) {
            this._closeAllDrawers();
        }
    },

    /** 绑定按钮和遮罩事件 */
    _bindEvents() {
        const sidebarBtn = document.getElementById('mobile-sidebar-toggle');
        const timelineBtn = document.getElementById('mobile-timeline-toggle');
        const overlay = document.getElementById('mobile-overlay');

        if (sidebarBtn) {
            sidebarBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this._toggleSidebar();
            });
        }

        if (timelineBtn) {
            timelineBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                this._toggleTimeline();
            });
        }

        if (overlay) {
            overlay.addEventListener('click', () => this._closeAllDrawers());
        }

        // 手势支持：从左侧边缘右滑打开侧边栏
        let touchStartX = 0;
        let touchStartY = 0;
        let touchStartTime = 0;
        let touchIgnored = false;

        document.addEventListener('touchstart', (e) => {
            if (!this._isMobile || (typeof Viewer !== 'undefined' && Viewer.isOpen)) {
                touchIgnored = true;
                return;
            }
            touchIgnored = false;
            touchStartX = e.touches[0].clientX;
            touchStartY = e.touches[0].clientY;
            touchStartTime = Date.now();
        }, { passive: true });

        document.addEventListener('touchend', (e) => {
            if (!this._isMobile || touchIgnored || (typeof Viewer !== 'undefined' && Viewer.isOpen)) return;
            const deltaX = e.changedTouches[0].clientX - touchStartX;
            const deltaY = e.changedTouches[0].clientY - touchStartY;
            const elapsed = Date.now() - touchStartTime;

            // 快速水平滑动 (避免误触)
            if (elapsed > 500 || Math.abs(deltaY) > Math.abs(deltaX)) return;

            const sidebar = document.getElementById('sidebar');
            const timeline = document.getElementById('timeline-panel');
            if (!sidebar || !timeline) return;

            // 从左边缘右滑 → 打开侧边栏
            if (touchStartX < 30 && deltaX > 60 && !sidebar.classList.contains('mobile-open')) {
                this._openSidebar();
                return;
            }

            // 从右边缘左滑 → 打开时间线
            if (touchStartX > window.innerWidth - 30 && deltaX < -60 && !timeline.classList.contains('mobile-open')) {
                this._openTimeline();
                return;
            }

            // 侧边栏打开时左滑关闭
            if (sidebar.classList.contains('mobile-open') && deltaX < -60) {
                this._closeAllDrawers();
                return;
            }

            // 时间线打开时右滑关闭
            if (timeline.classList.contains('mobile-open') && deltaX > 60) {
                this._closeAllDrawers();
                return;
            }
        }, { passive: true });

        // Auto-close drawers when user navigates via sidebar/timeline
        const sidebar = document.getElementById('sidebar');
        if (sidebar) {
            sidebar.addEventListener('click', (e) => {
                if (!this._isMobile) return;
                const target = e.target.closest('.tag-folder, .tree-node, #btn-favorites, .person-item');
                if (target) {
                    // 延迟关闭, 让原有点击事件先处理
                    setTimeout(() => this._closeAllDrawers(), 150);
                }
            });
        }

        const timelinePanel = document.getElementById('timeline-panel');
        if (timelinePanel) {
            timelinePanel.addEventListener('click', (e) => {
                if (!this._isMobile) return;
                const target = e.target.closest('.timeline-month');
                if (target) {
                    setTimeout(() => this._closeAllDrawers(), 150);
                }
            });
        }
    },

    /* ── 侧边栏 ── */
    _toggleSidebar() {
        const sidebar = document.getElementById('sidebar');
        if (sidebar.classList.contains('mobile-open')) {
            this._closeAllDrawers();
        } else {
            this._openSidebar();
        }
    },

    _openSidebar() {
        const sidebar = document.getElementById('sidebar');
        const timeline = document.getElementById('timeline-panel');
        const overlay = document.getElementById('mobile-overlay');

        // 先关闭时间线
        timeline.classList.remove('mobile-open');
        sidebar.classList.add('mobile-open');
        overlay.classList.add('show');
        document.body.style.overflow = 'hidden';
    },

    /* ── 时间线 ── */
    _toggleTimeline() {
        const timeline = document.getElementById('timeline-panel');
        if (timeline.classList.contains('mobile-open')) {
            this._closeAllDrawers();
        } else {
            this._openTimeline();
        }
    },

    _openTimeline() {
        const sidebar = document.getElementById('sidebar');
        const timeline = document.getElementById('timeline-panel');
        const overlay = document.getElementById('mobile-overlay');

        // 先关闭侧边栏
        sidebar.classList.remove('mobile-open');
        timeline.classList.add('mobile-open');
        overlay.classList.add('show');
        document.body.style.overflow = 'hidden';
    },

    /* ── 关闭 ── */
    _closeAllDrawers() {
        const sidebar = document.getElementById('sidebar');
        const timeline = document.getElementById('timeline-panel');
        const overlay = document.getElementById('mobile-overlay');

        if (sidebar) sidebar.classList.remove('mobile-open');
        if (timeline) timeline.classList.remove('mobile-open');
        if (overlay) overlay.classList.remove('show');
        document.body.style.overflow = '';
    },
};

/**
 * PC 端面板收起/展开 + 拖拽调宽（任务7）
 */
const DesktopPanels = {
    // 拖拽宽度边界（与 main.css 的 min/max-width 保持一致）
    _sidebarMin: 160, _sidebarMax: 600,
    _timelineMin: 120, _timelineMax: 400,

    init() {
        this._bindSidebarToggle();
        this._bindTimelineToggle();
        this._bindResizeHandles();
        this._watchNarrowScreens();
        this._restoreState();
    },

    _bindSidebarToggle() {
        const btn = document.getElementById('desktop-sidebar-toggle');
        if (!btn) return;
        btn.addEventListener('click', () => this.toggleSidebar());
    },

    _bindTimelineToggle() {
        const btn = document.getElementById('desktop-timeline-toggle');
        if (!btn) return;
        btn.addEventListener('click', () => this.toggleTimeline());
    },

    _bindResizeHandles() {
        const left = document.getElementById('sidebar-resize-handle');
        const right = document.getElementById('timeline-resize-handle');
        const bind = (handle, which) => {
            if (!handle) return;
            handle.addEventListener('mousedown', (e) => {
                // 按钮位于拉杆内，但点击按钮不能同时启动拖拽。
                if (e.target?.closest?.('.desktop-panel-toggle')) return;
                this._startResize(e, which);
            });
        };
        bind(left, 'sidebar');
        bind(right, 'timeline');
    },

    _syncHandleState(which, collapsed) {
        const handle = document.getElementById(
            which === 'sidebar' ? 'sidebar-resize-handle' : 'timeline-resize-handle');
        if (!handle) return;
        // 平板/手机由移动端规则接管，不使用桌面按钮的左右切换定位。
        handle.classList.toggle('panel-collapsed', Boolean(collapsed && window.innerWidth > 1024));
    },

    /**
     * 拖拽调宽：改 CSS 变量（不写面板 inline width）。
     * 用 CSS 变量的原因：mobile.css ≤768px 的抽屉宽度用 !important 固定，
     * 变量方式天然不破坏移动端布局，且一处定义驱动 width/min-width。
     */
    _startResize(e, which) {
        if (e.button !== 0) return;
        if (window.innerWidth <= 1024) return;
        e.preventDefault();
        const isSidebar = which === 'sidebar';
        const panel = document.getElementById(isSidebar ? 'sidebar' : 'timeline-panel');
        const handle = document.getElementById(
            isSidebar ? 'sidebar-resize-handle' : 'timeline-resize-handle');
        if (!panel) return;

        const startX = e.clientX;
        const min = isSidebar ? this._sidebarMin : this._timelineMin;
        const max = isSidebar ? this._sidebarMax : this._timelineMax;
        const cssVar = isSidebar ? '--sidebar-width' : '--timeline-width';
        const collapsedKey = isSidebar ? 'sidebar_collapsed' : 'timeline_collapsed';
        const collapsed = panel.classList.contains('desktop-collapsed');
        const remembered = parseInt(localStorage.getItem(isSidebar ? 'sidebar_width' : 'timeline_width'), 10);
        const fallback = isSidebar ? 240 : 180;
        const startWidth = collapsed
            ? (Number.isFinite(remembered) ? Math.max(min, Math.min(max, remembered)) : fallback)
            : panel.getBoundingClientRect().width;
        let openedFromDrag = !collapsed;

        if (handle) handle.classList.add('active');
        document.body.classList.add('panel-resizing');  // 禁过渡 + 锁选择

        const onMove = (ev) => {
            // 左手柄向右拖变宽；右手柄向左拖变宽
            const dx = isSidebar ? (ev.clientX - startX) : (startX - ev.clientX);
            if (collapsed && !openedFromDrag) {
                // 收起状态只接受向画廊方向的拖动来打开，反向微移不改变状态。
                if (dx <= 0) return;
                panel.classList.remove('desktop-collapsed');
                const btn = document.getElementById(
                    isSidebar ? 'desktop-sidebar-toggle' : 'desktop-timeline-toggle');
                if (btn) {
                    btn.innerHTML = isSidebar ? '&#9664;' : '&#9654;';
                    btn.title = GalleryI18n.t(isSidebar
                        ? 'panels.collapse_sidebar' : 'panels.collapse_timeline');
                }
                this._syncHandleState(which, false);
                localStorage.setItem(collapsedKey, '0');
                openedFromDrag = true;
            }
            const w = Math.round(Math.max(min, Math.min(max, startWidth + dx)));
            document.documentElement.style.setProperty(cssVar, w + 'px');
        };
        const onUp = () => {
            document.removeEventListener('mousemove', onMove);
            document.removeEventListener('mouseup', onUp);
            if (handle) handle.classList.remove('active');
            document.body.classList.remove('panel-resizing');
            const finalW = Math.round(panel.getBoundingClientRect().width);
            if (finalW >= min && finalW <= max) {
                localStorage.setItem(isSidebar ? 'sidebar_width' : 'timeline_width', String(finalW));
            }
            this._triggerRelayout();  // 画廊 justified 布局随新宽度重排
        };
        document.addEventListener('mousemove', onMove);
        document.addEventListener('mouseup', onUp);
    },

    /** 恢复 localStorage 保存的宽度（clamp 后写入 CSS 变量） */
    _applyStoredWidths() {
        const sw = parseInt(localStorage.getItem('sidebar_width'), 10);
        const tw = parseInt(localStorage.getItem('timeline_width'), 10);
        if (Number.isFinite(sw)) {
            document.documentElement.style.setProperty('--sidebar-width',
                Math.max(this._sidebarMin, Math.min(this._sidebarMax, sw)) + 'px');
        }
        if (Number.isFinite(tw)) {
            document.documentElement.style.setProperty('--timeline-width',
                Math.max(this._timelineMin, Math.min(this._timelineMax, tw)) + 'px');
        }
    },

    /**
     * 窄屏保护（≤1024px）：清除拖拽写入的 inline CSS 变量。
     * inline 变量优先级高于媒体查询的 :root 规则，不清除的话
     * 拖宽过的宽度会原样带进窄屏破坏布局；回到宽屏时恢复存的宽度。
     */
    _watchNarrowScreens() {
        const mq = window.matchMedia('(max-width: 1024px)');
        const apply = () => {
            if (mq.matches) {
                document.documentElement.style.removeProperty('--sidebar-width');
                document.documentElement.style.removeProperty('--timeline-width');
            } else {
                this._applyStoredWidths();
            }
            const sidebar = document.getElementById('sidebar');
            const timeline = document.getElementById('timeline-panel');
            this._syncHandleState('sidebar', !mq.matches && sidebar?.classList.contains('desktop-collapsed'));
            this._syncHandleState('timeline', !mq.matches && timeline?.classList.contains('desktop-collapsed'));
        };
        if (mq.addEventListener) {
            mq.addEventListener('change', apply);
        }
        apply();
    },

    toggleSidebar() {
        const sidebar = document.getElementById('sidebar');
        const btn = document.getElementById('desktop-sidebar-toggle');
        if (!sidebar || !btn) return;

        const collapsed = sidebar.classList.toggle('desktop-collapsed');
        this._syncHandleState('sidebar', collapsed);
        btn.innerHTML = collapsed ? '&#9654;' : '&#9664;';  // ▶ or ◀
        btn.title = collapsed
            ? GalleryI18n.t('panels.expand_sidebar')
            : GalleryI18n.t('panels.collapse_sidebar');

        localStorage.setItem('sidebar_collapsed', collapsed ? '1' : '0');
        this._triggerRelayout();
    },

    toggleTimeline() {
        const timeline = document.getElementById('timeline-panel');
        const btn = document.getElementById('desktop-timeline-toggle');
        if (!timeline || !btn) return;

        const collapsed = timeline.classList.toggle('desktop-collapsed');
        this._syncHandleState('timeline', collapsed);
        btn.innerHTML = collapsed ? '&#9664;' : '&#9654;';  // ◀ or ▶
        btn.title = collapsed
            ? GalleryI18n.t('panels.expand_timeline')
            : GalleryI18n.t('panels.collapse_timeline');

        localStorage.setItem('timeline_collapsed', collapsed ? '1' : '0');
        this._triggerRelayout();
    },

    /** 从 localStorage 恢复上次的收起状态 */
    _restoreState() {
        const sidebarState = localStorage.getItem('sidebar_collapsed');
        const sidebarCollapsed = sidebarState !== '0';
        if (sidebarCollapsed) {
            const sidebar = document.getElementById('sidebar');
            const btn = document.getElementById('desktop-sidebar-toggle');
            if (sidebar) sidebar.classList.add('desktop-collapsed');
            if (btn) {
                btn.innerHTML = '&#9654;';
                btn.title = GalleryI18n.t('panels.expand_sidebar');
            }
        }
        this._syncHandleState('sidebar', sidebarCollapsed);
        const timelineState = localStorage.getItem('timeline_collapsed');
        const timelineCollapsed = timelineState !== '0';
        if (timelineCollapsed) {
            const timeline = document.getElementById('timeline-panel');
            const btn = document.getElementById('desktop-timeline-toggle');
            if (timeline) timeline.classList.add('desktop-collapsed');
            if (btn) {
                btn.innerHTML = '&#9664;';
                btn.title = GalleryI18n.t('panels.expand_timeline');
            }
        }
        this._syncHandleState('timeline', timelineCollapsed);
    },

    _updatePanelTitles() {
        const sidebar = document.getElementById('sidebar');
        const sidebarButton = document.getElementById('desktop-sidebar-toggle');
        if (sidebar && sidebarButton) {
            sidebarButton.title = sidebar.classList.contains('desktop-collapsed')
                ? GalleryI18n.t('panels.expand_sidebar')
                : GalleryI18n.t('panels.collapse_sidebar');
        }
        const timeline = document.getElementById('timeline-panel');
        const timelineButton = document.getElementById('desktop-timeline-toggle');
        if (timeline && timelineButton) {
            timelineButton.title = timeline.classList.contains('desktop-collapsed')
                ? GalleryI18n.t('panels.expand_timeline')
                : GalleryI18n.t('panels.collapse_timeline');
        }
    },

    /** 收起/展开面板后触发画廊重新布局 */
    _triggerRelayout() {
        // 等 CSS transition 结束后再重新计算
        setTimeout(() => {
            if (typeof Gallery !== 'undefined' && Gallery._onResize) {
                Gallery._onResize();
            }
        }, 280);
    },
};

// 自动初始化
document.addEventListener('DOMContentLoaded', () => {
    GalleryI18n.ready.then(() => {
        Mobile.init();
        DesktopPanels.init();
    });
});
