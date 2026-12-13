/**
 * AISmart Gallery - 分页模块
 * 负责分页导航逻辑
 */

const Pagination = {
    _lastState: null,

    /**
     * 更新分页 UI
     */
    update(currentPage, totalPages, totalFiles) {
        this._lastState = { currentPage, totalPages, totalFiles };
        const pageInfo = document.getElementById('page-info');
        const totalInfo = document.getElementById('total-info');
        const jumpInput = document.getElementById('page-jump-input');
        const btnFirst = document.getElementById('btn-first');
        const btnPrev = document.getElementById('btn-prev');
        const btnNext = document.getElementById('btn-next');
        const btnLast = document.getElementById('btn-last');

        if (pageInfo) {
            pageInfo.textContent = GalleryI18n.format('pagination.page_info', {
                current: currentPage,
                total: totalPages,
            });
        }
        if (totalInfo) {
            totalInfo.textContent = GalleryI18n.format('pagination.total_files', {
                total: totalFiles,
            });
        }
        if (jumpInput) {
            jumpInput.value = currentPage;
            jumpInput.max = totalPages;
            jumpInput.disabled = false;
        }

        // 按钮禁用状态
        const isFirst = currentPage <= 1;
        const isLast = currentPage >= totalPages;
        const btnJump = document.getElementById('btn-jump');

        if (btnFirst) btnFirst.disabled = isFirst;
        if (btnPrev) btnPrev.disabled = isFirst;
        if (btnNext) btnNext.disabled = isLast;
        if (btnLast) btnLast.disabled = isLast;
        if (btnJump) btnJump.disabled = false;
    },

    /**
     * 标签精确总数尚未返回时的有限分页状态。
     * 已知当前页是否还有下一页，但不能安全地显示末页或允许任意跳页。
     */
    updatePending(currentPage, hasMore, failed = false) {
        this._lastState = {
            currentPage,
            totalPages: 0,
            totalFiles: null,
            pending: true,
            failed: Boolean(failed),
            hasMore: Boolean(hasMore),
        };
        const pageInfo = document.getElementById('page-info');
        const totalInfo = document.getElementById('total-info');
        const jumpInput = document.getElementById('page-jump-input');
        const btnFirst = document.getElementById('btn-first');
        const btnPrev = document.getElementById('btn-prev');
        const btnNext = document.getElementById('btn-next');
        const btnLast = document.getElementById('btn-last');
        if (pageInfo) {
            pageInfo.textContent = GalleryI18n.format('pagination.page_pending', {
                current: currentPage,
            });
        }
        if (totalInfo) {
            totalInfo.textContent = GalleryI18n.t(
                failed ? 'pagination.total_failed' : 'pagination.total_pending'
            );
        }
        if (jumpInput) {
            jumpInput.value = currentPage;
            jumpInput.removeAttribute('max');
            jumpInput.disabled = true;
        }
        if (btnFirst) btnFirst.disabled = currentPage <= 1;
        if (btnPrev) btnPrev.disabled = currentPage <= 1;
        if (btnNext) btnNext.disabled = !hasMore;
        if (btnLast) btnLast.disabled = true;
        const btnJump = document.getElementById('btn-jump');
        if (btnJump) btnJump.disabled = true;
    },

    /**
     * 初始化分页事件
     */
    init() {
        const btnFirst = document.getElementById('btn-first');
        const btnPrev = document.getElementById('btn-prev');
        const btnNext = document.getElementById('btn-next');
        const btnLast = document.getElementById('btn-last');
        const btnJump = document.getElementById('btn-jump');
        const jumpInput = document.getElementById('page-jump-input');

        if (btnFirst) {
            btnFirst.addEventListener('click', () => this.goToPage(1));
        }
        if (btnPrev) {
            btnPrev.addEventListener('click', () => {
                this.goToPage(App.state.currentPage - 1);
            });
        }
        if (btnNext) {
            btnNext.addEventListener('click', () => {
                this.goToPage(App.state.currentPage + 1);
            });
        }
        if (btnLast) {
            btnLast.addEventListener('click', () => {
                this.goToPage(App.state.totalPages);
            });
        }
        if (btnJump && jumpInput) {
            btnJump.addEventListener('click', () => {
                const page = parseInt(jumpInput.value);
                if (page >= 1 && page <= App.state.totalPages) {
                    this.goToPage(page);
                }
            });
            jumpInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    const page = parseInt(jumpInput.value);
                    if (page >= 1 && page <= App.state.totalPages) {
                        this.goToPage(page);
                    }
                }
            });
        }
        window.addEventListener('gallery:locale-changed', () => {
            if (this._lastState) {
                if (this._lastState.pending) {
                    this.updatePending(
                        this._lastState.currentPage,
                        this._lastState.hasMore,
                        this._lastState.failed,
                    );
                } else {
                    this.update(
                        this._lastState.currentPage,
                        this._lastState.totalPages,
                        this._lastState.totalFiles,
                    );
                }
            }
        });
    },

    /**
     * 跳转到指定页
     */
    goToPage(page) {
        if (!Number.isFinite(page) || page < 1) page = 1;
        const tagPending = typeof Sidebar !== 'undefined'
            && Sidebar._tagFilterActive && this._lastState?.pending;
        if (tagPending) {
            if (page > App.state.currentPage + 1 || page === App.state.currentPage + 1
                && !this._lastState.hasMore) return;
        } else {
            const totalPages = Number(App.state.totalPages) || 0;
            if (totalPages <= 0) {
                page = 1;
            } else if (page > totalPages) {
                page = totalPages;
            }
        }

        App.state.currentPage = page;
        App._scrollToTopAfterRender = true;
        App._reloadCurrentView();

    },
};

// 页面加载后初始化分页事件
document.addEventListener('DOMContentLoaded', () => GalleryI18n.ready.then(() => Pagination.init()));
