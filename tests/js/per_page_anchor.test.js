// PURPOSE: Lock the per-page switch contract: keep the browsing position instead of
// jumping back to page 1 (user-reported, 2026-09-14).
// WHEN: app.js per-page selector / gallery render restore changes.
// MAINTAIN: Synthetic DOM only; no browser, no service.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const appSource = fs.readFileSync(
    path.resolve(__dirname, '../../static/js/app.js'), 'utf8'
);

const ITEM_HEIGHT = 100;


function makeCard(fileId, index, container) {
    return {
        dataset: {fileId: String(fileId)},
        getBoundingClientRect() {
            const top = index * ITEM_HEIGHT - container.scrollTop;
            return {top, bottom: top + ITEM_HEIGHT};
        },
    };
}


function makePage(firstFileId, count, container) {
    return Array.from({length: count}, (_, i) => makeCard(firstFileId + i, i, container));
}


function loadApp() {
    const container = {
        scrollTop: 0,
        clientHeight: 900,
        getBoundingClientRect: () => ({top: 0, bottom: 900}),
    };
    const grid = {cards: []};
    grid.querySelectorAll = () => grid.cards;
    grid.querySelector = selector => {
        const match = /data-file-id="(\d+)"/.exec(selector);
        if (!match) return null;
        return grid.cards.find(card => card.dataset.fileId === match[1]) || null;
    };
    const elements = {
        'gallery-container': container,
        'gallery-grid': grid,
    };
    const select = {
        value: '200',
        handlers: {},
        addEventListener(type, handler) { select.handlers[type] = handler; },
    };
    elements['per-page-select'] = select;

    const document = {
        addEventListener() {},
        getElementById: id => elements[id] || null,
        querySelectorAll: () => [],
        createElement: () => ({
            style: {}, dataset: {}, classList: {add() {}, remove() {}, contains: () => false},
            appendChild() {}, addEventListener() {}, replaceChildren() {},
        }),
        body: {appendChild() {}},
    };
    const window = {
        addEventListener() {},
        __CONFIG__: {DEFAULT_PAGE_SIZE: 200},
        location: {search: '', pathname: '/', href: 'http://127.0.0.1:37423/'},
    };
    const context = {
        AbortController,
        URLSearchParams,
        console,
        document,
        window,
        localStorage: {getItem: () => null, setItem() {}},
        setTimeout,
        clearTimeout,
        requestAnimationFrame: callback => callback(),
        fetch: async () => ({ok: true, json: async () => ({})}),
        GalleryI18n: {ready: Promise.resolve(), t: key => key, format: () => ''},
        Gallery: {_vs: {enabled: false}},
        Sidebar: {},
        Pagination: {},
        Timeline: {},
        Filter: {},
        Search: {},
        Sort: {},
        Viewer: {},
        Selection: {},
        UpdateManager: {},
    };
    vm.runInNewContext(`${appSource}\n;globalThis.__App = App;`, context);
    return {App: context.__App, container, grid, select};
}


test('per-page switch keeps the first visible card and its viewport offset', () => {
    const {App, container, grid, select} = loadApp();
    let reloads = 0;
    App._reloadCurrentView = () => { reloads += 1; };

    // 正在看第 3 页（每页 200 张 → 全局第 400~599 张），并向下滚了 2550px
    App.state.perPage = 200;
    App.state.currentPage = 3;
    App.state.totalPages = 10;
    container.scrollTop = 2550;
    grid.cards = makePage(1400, 200, container);

    App.bindEvents();
    select.handlers.change({target: {value: '100'}});

    const anchor = App._pendingGalleryAnchor;
    assert.ok(anchor, 'changing per page must record an anchor');
    assert.equal(anchor.fileId, '1425', '锚点=视口内第一张可见卡片');
    assert.equal(anchor.offsetY, -50, '锚点相对视口顶部的偏移');
    assert.equal(anchor.globalIndex, 425);
    assert.equal(anchor.page, 5, '每页 100 张时同一张图在第 5 页');
    assert.equal(App.state.perPage, 100);
    assert.equal(App.state.currentPage, 5, '禁止跳回第 1 页');
    assert.equal(reloads, 1);

    // 新一页渲染完成：同一张图回到原来的视口偏移
    grid.cards = makePage(1400, 100, container);
    container.scrollTop = 0;
    App._restoreGalleryAnchor();
    const restored = grid.cards.find(card => card.dataset.fileId === '1425');
    assert.equal(
        restored.getBoundingClientRect().top - 0,
        -50,
        '恢复后锚点卡片必须回到同一个视口偏移',
    );
    assert.equal(App._pendingGalleryAnchor, null);
});


test('per-page switch without rendered cards still falls back to page 1', () => {
    const {App, grid, select} = loadApp();
    let reloads = 0;
    App._reloadCurrentView = () => { reloads += 1; };
    App.state.perPage = 200;
    App.state.currentPage = 4;
    grid.cards = [];

    App.bindEvents();
    select.handlers.change({target: {value: '500'}});

    assert.equal(App._pendingGalleryAnchor, null);
    assert.equal(App.state.perPage, 500);
    assert.equal(App.state.currentPage, 1, '没有卡片时保持原有回第 1 页的行为');
    assert.equal(reloads, 1);
});


test('per-page switch never leaves the anchor to hijack a later render', () => {
    const {App, container, grid, select} = loadApp();
    App._reloadCurrentView = () => {};
    App.state.perPage = 200;
    App.state.currentPage = 2;
    App.state.totalPages = 5;
    container.scrollTop = 100;
    grid.cards = makePage(200, 200, container);

    App.bindEvents();
    select.handlers.change({target: {value: '50'}});
    assert.ok(App._pendingGalleryAnchor);

    // 3 秒后仍未渲染出来 → 放弃，且下次普通渲染不受影响
    App._pendingGalleryAnchor.at = Date.now() - 5000;
    grid.cards = [];
    App._restoreGalleryAnchor();
    assert.equal(App._pendingGalleryAnchor, null);
});
