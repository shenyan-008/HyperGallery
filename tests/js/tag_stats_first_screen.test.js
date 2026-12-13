// PURPOSE: Lock the tag catalog-first paint and shared statistics orchestration.
// WHEN: Sidebar/Tags catalog, stats, or request-ordering code changes.
// MAINTAIN: Synthetic DOM/network only; names render before statistics and stale responses never win.
// DO NOT: Start a browser, service, or database.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');


function response(data) {
    return {ok: true, status: 200, json: async () => data};
}


function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return {promise, resolve, reject};
}




test('tag catalog/stats reuse cache validators instead of forcing full re-downloads', () => {
    const sidebar = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/sidebar.js'), 'utf8'
    );
    // 两个接口都必须允许再验证（no-cache），否则服务端 ETag/304 永远用不上：
    // catalog 每次 4.1MB、stats 每次服务端 ~637ms。
    assert.match(sidebar, /api\/tags\/catalog\?\$\{query\.toString\(\)\}`, \{cache: 'no-cache'\}/);
    assert.match(sidebar, /api\/tags\/stats\?\$\{query\.toString\(\)\}`, \{cache: 'no-cache'\}/);
    assert.doesNotMatch(sidebar, /api\/tags\/(catalog|stats)[^\n]*no-store/);
    assert.ok(sidebar.includes('response.status === 304'));
});


test('tag stats polling backs off so it cannot hog the server event loop', () => {
    const sidebar = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/sidebar.js'), 'utf8'
    );
    assert.ok(sidebar.includes('_tagStatsPollStartDelayMs: 1000'));
    assert.ok(sidebar.includes('_tagStatsPollMaxDelayMs: 10000'));
    assert.match(sidebar, /this\._tagStatsPollDelayMs = Math\.min\(/);
    assert.match(sidebar, /delay \* 2, this\._tagStatsPollMaxDelayMs,/);
    // 仍然必须退避后重新拉取（不能因为退避就停止刷新）
    assert.ok(sidebar.includes('this.refreshTagStats({force: true});'));
});


class FakeClassList {
    constructor() { this.values = new Set(); }
    add(...values) { values.forEach(value => this.values.add(value)); }
    remove(...values) { values.forEach(value => this.values.delete(value)); }
    contains(value) { return this.values.has(value); }
    toggle(value, force) {
        const next = force === undefined ? !this.contains(value) : Boolean(force);
        if (next) this.add(value); else this.remove(value);
        return next;
    }
}


class FakeElement {
    constructor(kind = 'element') {
        this.kind = kind;
        this.children = [];
        this.dataset = {};
        this.classList = new FakeClassList();
        this.textContent = '';
        this.innerHTML = '';
        this.isConnected = true;
        this.attributes = {};
    }
    appendChild(child) {
        if (child.kind === 'fragment') this.children.push(...child.children);
        else this.children.push(child);
        return child;
    }
    append(...children) { children.forEach(child => this.appendChild(child)); }
    addEventListener() {}
    querySelectorAll() { return []; }
    querySelector(selector) {
        if (selector === '.tag-folder-label') return this.label || null;
        return null;
    }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return this.attributes[name] || null; }
}


function loadSidebar(fetchImpl = async url => {
    if (url === '/api/tags/hidden') return response({});
    throw new Error(`unexpected URL: ${url}`);
}) {
    const events = [];
    const container = new FakeElement();
    const document = {
        addEventListener() {},
        createDocumentFragment: () => new FakeElement('fragment'),
        createElement: () => new FakeElement(),
        createTextNode: text => ({textContent: text}),
        getElementById: id => id === 'tag-results' ? container : null,
        querySelectorAll: () => [],
        querySelector: () => null,
    };
    const i18n = {
        ready: Promise.resolve(),
        getLocale: () => 'en',
        t: key => key,
        format: (key, values) => `${key}:${values?.current ?? values?.total ?? ''}`,
    };
    const App = {
        state: {
            perPage: 50, currentPage: 1, totalPages: 0, totalFiles: null,
            selectedTimeline: [], filterType: '', filterExtensions: '',
        },
        _customViewOverride: null,
    };
    const context = {
        AbortController,
        App,
        Gallery: {renderFiles() {}},
        GalleryI18n: i18n,
        Pagination: {update() {}, updatePending() {}},
        Timeline: {load() {}, cancel() {}},
        URLSearchParams,
        console,
        document,
        fetch: fetchImpl,
        localStorage: {getItem: () => null, setItem() {}},
        requestAnimationFrame: callback => callback(),
        setTimeout,
        clearTimeout,
        window: {GalleryI18n: i18n, __CONFIG__: {DEFAULT_PAGE_SIZE: 50}, addEventListener() {}},
    };
    const source = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/sidebar.js'), 'utf8'
    );
    vm.runInNewContext(`${source}\n;globalThis.__Sidebar = Sidebar;`, context);
    const Sidebar = context.__Sidebar;
    Sidebar._tagFilters = {wdMin: '0.75', ramMin: '0.75', sceneTopK: '5'};
    Sidebar._tagLocale = 'en';
    Sidebar._tagFilterActive = false;
    Sidebar._tagRows = [];
    return {context, Sidebar, container, events};
}


test('catalog is rendered before the statistics request can complete', async () => {
    const catalog = deferred();
    const stats = deferred();
    const {Sidebar, events} = loadSidebar();
    Sidebar.getTagCatalog = () => catalog.promise;
    Sidebar.refreshTagStats = async () => {
        events.push('stats-start');
        return stats.promise;
    };
    Sidebar._renderTags = rows => events.push(`render:${rows[0]?.name}`);

    const loading = Sidebar.loadTags();
    catalog.resolve({
        catalog_revision: 'catalog-1',
        items: [{id: 'wd:1', source: 'wd', name: 'first', file_count: null, category_key: 'general'}],
    });
    await Promise.resolve();
    await Promise.resolve();
    assert.deepEqual(events, ['render:first', 'stats-start']);
    stats.resolve({state: 'ready', stats_revision: 'stats-1', items: []});
    await loading;
});


test('pending statistics never render an unknown count as zero', () => {
    const {Sidebar} = loadSidebar();
    const row = {id: 'wd:1', name: 'pending-name', file_count: null};
    Sidebar._tagRows = [row];
    Sidebar._tagStatsState = 'building';
    assert.equal(Sidebar._tagLabelText(row), 'pending-name (…)');
    assert.equal(Sidebar._tagCountLabel([row]), '(…)');
    Sidebar._applyTagStats({state: 'building', items: []});
    assert.equal(row.file_count, null);
    assert.notEqual(Sidebar._tagLabelText(row), 'pending-name (0)');
});


test('building statistics reorder as soon as real counts are available', () => {
    const {Sidebar} = loadSidebar();
    Sidebar._tagRows = [
        {id: 'wd:1', name: 'low', file_count: null},
        {id: 'wd:2', name: 'high', file_count: null},
    ];
    let renderCalls = 0;
    Sidebar._renderTags = () => { renderCalls += 1; };
    Sidebar._applyTagStats({
        state: 'building', stats_revision: 'stats-building-1',
        items: [
            {id: 'wd:1', file_count: 2},
            {id: 'wd:2', file_count: 9},
        ],
    });
    assert.equal(renderCalls, 1);
    assert.deepEqual(
        [...Sidebar._tagRows]
            .sort((a, b) => Sidebar._compareTagRows(a, b))
            .map(tag => tag.id),
        ['wd:2', 'wd:1'],
    );
});


test('ready stats backfill labels and request one reordered render', () => {
    const {Sidebar} = loadSidebar();
    const row = {id: 'wd:1', name: 'first', file_count: null};
    const label = new FakeElement();
    const item = new FakeElement();
    item.label = label;
    const groupCount = new FakeElement();
    Sidebar._tagRows = [row];
    Sidebar._tagRowsById = new Map([['wd:1', row]]);
    Sidebar._tagDomItems = new Map([['wd:1', item]]);
    Sidebar._tagCountGroups = new Map([['wd:general', {tags: [row], countEl: groupCount}]]);
    let renderCalls = 0;
    Sidebar._renderTags = () => { renderCalls += 1; };

    Sidebar._applyTagStats({
        state: 'ready', stats_revision: 'stats-1',
        items: [{id: 'wd:1', file_count: 42, avg_conf: 812.5}],
    });

    assert.equal(row.file_count, 42);
    assert.equal(row.avg_conf, 812.5);
    assert.equal(renderCalls, 1);
});


test('ready statistics sort every tag hierarchy level by total count', () => {
    const {Sidebar} = loadSidebar();
    Sidebar._tagStatsState = 'ready';
    const tags = [
        {id: 'wd:1', name: 'low', display_name_en: 'Low', file_count: 3,
            category_key: 'general', group_key: 'clothing', group_en: 'Clothing',
            subcategory_key: 'shirts', subcategory_en: 'Shirts'},
        {id: 'wd:2', name: 'high', display_name_en: 'High', file_count: 8,
            category_key: 'general', group_key: 'body', group_en: 'Body',
            subcategory_key: 'parts', subcategory_en: 'Parts'},
        {id: 'wd:3', name: 'mid', display_name_en: 'Mid', file_count: 5,
            category_key: 'general', group_key: 'clothing', group_en: 'Clothing',
            subcategory_key: 'shirts', subcategory_en: 'Shirts'},
        {id: 'wd:4', name: 'button', display_name_en: 'Button', file_count: 9,
            category_key: 'general', group_key: 'clothing', group_en: 'Clothing',
            subcategory_key: 'buttons', subcategory_en: 'Buttons'},
    ];

    assert.deepEqual(
        [...tags].sort((a, b) => Sidebar._compareTagRows(a, b)).map(tag => tag.id),
        ['wd:4', 'wd:2', 'wd:3', 'wd:1'],
    );

    const categoryBody = new FakeElement();
    Sidebar._tagRenderToken = 1;
    Sidebar._renderCategoryBody(categoryBody, 'wd', 'general', tags, 1, new Set());
    const groupLabels = categoryBody.children
        .filter(child => child.className === 'tag-category-header tag-group-header')
        .map(header => header.children[1].textContent.trim());
    assert.deepEqual(groupLabels, ['Clothing', 'Body']);

    const groupBody = new FakeElement();
    groupBody.dataset.groupKey = 'wd:general:clothing';
    Sidebar._renderGroupBody(groupBody, 'clothing', tags.filter(tag => tag.group_key === 'clothing'), 1, new Set());
    const subLabels = groupBody.children
        .filter(child => child.className === 'tag-category-header tag-subcategory-header')
        .map(header => header.children[1].textContent.trim());
    assert.deepEqual(subLabels, ['Buttons', 'Shirts']);
});


test('out-of-order stats responses are suppressed by request sequence', async () => {
    const first = deferred();
    const second = deferred();
    let statsCall = 0;
    const fetchImpl = (url, options = {}) => {
        if (!url.startsWith('/api/tags/stats?')) throw new Error(url);
        statsCall += 1;
        const pending = statsCall === 1 ? first : second;
        // Simulate a transport that ignores abort and still resolves later.
        options.signal?.addEventListener('abort', () => {}, {once: true});
        return pending.promise;
    };
    const {Sidebar} = loadSidebar(fetchImpl);
    Sidebar._tagRows = [{id: 'wd:1', name: 'first', file_count: null}];
    const oldRequest = Sidebar.refreshTagStats();
    Sidebar._tagFilters = {wdMin: '0.80', ramMin: '0.75', sceneTopK: '5'};
    const newRequest = Sidebar.refreshTagStats();
    second.resolve(response({state: 'ready', stats_revision: 'new', items: [
        {id: 'wd:1', file_count: 2, avg_conf: 900},
    ]}));
    await newRequest;
    first.resolve(response({state: 'ready', stats_revision: 'old', items: [
        {id: 'wd:1', file_count: 99, avg_conf: 1},
    ]}));
    await oldRequest;

    assert.equal(Sidebar._tagRows[0].file_count, 2);
    assert.equal(Sidebar._tagStatsRevision, 'new');
});


test('sidebar and viewer whitelist share one catalog transport', async () => {
    const pending = deferred();
    let catalogCalls = 0;
    const fetchImpl = url => {
        if (url === '/api/tags/hidden') return Promise.resolve(response({}));
        if (url.startsWith('/api/tags/catalog?')) {
            catalogCalls += 1;
            return pending.promise;
        }
        throw new Error(url);
    };
    const {context, Sidebar} = loadSidebar(fetchImpl);
    const tagsSource = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/tags.js'), 'utf8'
    );
    vm.runInNewContext(`${tagsSource}\n;globalThis.__Tags = Tags;`, context);
    const Tags = context.__Tags;
    const names = [];
    Tags.tagifyInstance = {whitelist: names};

    const sidebarRequest = Sidebar.getTagCatalog({locale: 'en'});
    const whitelistRequest = Tags._loadWhitelist();
    pending.resolve(response({
        catalog_revision: 'catalog-1',
        items: [
            {id: 'wd:1', source: 'wd', name: 'first'},
            {id: 'user:1', source: 'user', name: 'manual'},
        ],
    }));
    await Promise.all([sidebarRequest, whitelistRequest]);

    assert.equal(catalogCalls, 1);
    assert.deepEqual(Tags.tagifyInstance.whitelist, ['first', 'manual']);
});
