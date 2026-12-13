/**
 * AISmart Gallery - 排序模块
 * 8 种排序方式：文件名/日期/大小/分辨率 × 升序/降序
 */

const Sort = {
    currentSortBy: 'filename',
    currentSortOrder: 'asc',

    init() {
        const select = document.getElementById('sort-select');
        if (!select) return;

        // 同步初始值
        const [initBy, initOrder] = (select.value || 'modified_time-desc').split('-');
        this.currentSortBy = initBy;
        this.currentSortOrder = initOrder;
        App.state.sortBy = initBy;
        App.state.sortOrder = initOrder;

        select.addEventListener('change', (e) => {
            const [sortBy, sortOrder] = e.target.value.split('-');
            this.currentSortBy = sortBy;
            this.currentSortOrder = sortOrder;
            App.state.sortBy = sortBy;
            App.state.sortOrder = sortOrder;
            App.state.currentPage = 1;
            App._reloadCurrentView();
        });
    },
};

document.addEventListener('DOMContentLoaded', () => Sort.init());
