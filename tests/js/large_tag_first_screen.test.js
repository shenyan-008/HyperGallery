// PURPOSE: Lock tag first-paint ordering, cancellation, and cursor fallback behavior.
// WHEN: Sidebar/Pagination/Timeline tag request orchestration changes.
// MAINTAIN: Synthetic DOM/network only; cards must render before total and timeline.
// DO NOT: Start a browser or local service.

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


function loadSidebar(fetchImpl, events) {
    const document = {
        addEventListener() {},
        getElementById: () => null,
        querySelectorAll: () => [],
    };
    const App = {
        state: {
            perPage: 50,
            currentPage: 1,
            totalPages: 0,
            totalFiles: null,
            selectedTimeline: [],
            filterType: '',
            filterExtensions: '',
        },
        _customViewOverride: null,
    };
    const context = {
        AbortController,
        App,
        Gallery: {renderFiles(files, options) { events.push(`cards:${files[0]?.id ?? 'empty'}`); events.push(`options:${options?.groupByDate}`); }},
        GalleryI18n: {ready: Promise.resolve(), t: key => key},
        Pagination: {
            update(_page, _pages, total) { events.push(`total:${total}`); },
            updatePending() { events.push('pending'); },
        },
        Timeline: {load() { events.push('timeline'); }},
        URLSearchParams,
        console,
        document,
        fetch: fetchImpl,
        localStorage: {getItem: () => null, setItem() {}},
        window: {__CONFIG__: {DEFAULT_PAGE_SIZE: 50}},
    };
    const source = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/sidebar.js'), 'utf8'
    );
    vm.runInNewContext(`${source}\n;globalThis.__Sidebar = Sidebar;`, context);
    const Sidebar = context.__Sidebar;
    Sidebar._tagFilterActive = true;
    Sidebar._activeTagKey = 'wd:1';
    Sidebar._tagFilters = {wdMin: '0.75', ramMin: '0.75', sceneTopK: '5'};
    return {Sidebar, App};
}


test('cards and timeline render before the exact total resolves', async () => {
    const events = [];
    const total = deferred();
    const fetchImpl = async url => {
        if (url.startsWith('/api/gallery?')) {
            return response({
                files: [{id: 1}], page: 1, total: null, total_pages: null,
                total_pending: true, has_more: true, next_cursor: 50,
            });
        }
        if (url.startsWith('/api/gallery/tag-total?')) return total.promise;
        throw new Error(url);
    };
    const {Sidebar} = loadSidebar(fetchImpl, events);

    const result = await Sidebar._renderCustomViewPage(1);
    // The exact total can take tens of seconds on very large tags, so the
    // timeline must load without waiting for it.
    assert.deepEqual(events, ['cards:1', 'options:false', 'pending', 'timeline']);
    // Paginated tag views must keep the server order: date grouping would
    // re-sort each page and make 100/ vs 1000/ differ on screen.
    total.resolve(response({total: 1234, total_pages: 25}));
    await result.totalPromise;
    await Promise.resolve();
    assert.deepEqual(events, ['cards:1', 'options:false', 'pending', 'timeline', 'total:1234']);
});


test('rapid tag switch aborts and suppresses the stale gallery response', async () => {
    const events = [];
    const first = deferred();
    const urls = [];
    const fetchImpl = (url, options = {}) => {
        urls.push(url);
        if (url.includes('tag=wd%3A1')) {
            options.signal.addEventListener('abort', () => {
                const error = new Error('aborted');
                error.name = 'AbortError';
                first.reject(error);
            }, {once: true});
            return first.promise;
        }
        if (url.includes('tag=wd%3A2')) {
            return Promise.resolve(response({
                files: [{id: 2}], page: 1, total: 1, total_pages: 1,
                total_pending: false, has_more: false, next_cursor: null,
            }));
        }
        throw new Error(url);
    };
    const {Sidebar} = loadSidebar(fetchImpl, events);
    const stale = Sidebar._renderCustomViewPage(1);
    Sidebar._activeTagKey = 'wd:2';
    const current = await Sidebar._renderCustomViewPage(1);

    assert.equal((await stale).stale, true);
    assert.equal(current.files[0].id, 2);
    assert.deepEqual(events.filter(value => value.startsWith('cards:')), ['cards:2']);
    assert.ok(urls.some(url => url.includes('tag=wd%3A1')));
    assert.ok(urls.some(url => url.includes('tag=wd%3A2')));
});


test('sequential next page uses cursor while arbitrary jump keeps OFFSET fallback', async () => {
    const events = [];
    const urls = [];
    const fetchImpl = async url => {
        urls.push(url);
        const query = new URLSearchParams(url.split('?')[1]);
        const page = Number(query.get('page'));
        return response({
            files: [{id: page * 100}], page, total: 1000, total_pages: 20,
            total_pending: false, has_more: true,
            next_cursor: page === 1 ? 50 : page * 100,
        });
    };
    const {Sidebar} = loadSidebar(fetchImpl, events);

    await Sidebar._renderCustomViewPage(1);
    await Sidebar._renderCustomViewPage(2);
    await Sidebar._renderCustomViewPage(10);

    const second = new URLSearchParams(urls[1].split('?')[1]);
    const tenth = new URLSearchParams(urls[2].split('?')[1]);
    assert.equal(second.get('cursor'), '50');
    assert.equal(tenth.has('cursor'), false);
});


test('pending pagination disables last/jump but keeps a valid next action', () => {
    const nodes = Object.fromEntries([
        'page-info', 'total-info', 'page-jump-input', 'btn-first', 'btn-prev',
        'btn-next', 'btn-last', 'btn-jump',
    ].map(id => [id, {
        id, disabled: false, value: '', textContent: '',
        removeAttribute(name) { delete this[name]; },
    }]));
    const document = {
        addEventListener() {},
        getElementById: id => nodes[id] || null,
    };
    const context = {
        App: {state: {currentPage: 1, totalPages: 0}},
        GalleryI18n: {
            ready: Promise.resolve(),
            t: key => key,
            format: (key, values) => `${key}:${values.current ?? values.total}`,
        },
        Sidebar: {_tagFilterActive: true},
        document,
        window: {addEventListener() {}},
    };
    const source = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/pagination.js'), 'utf8'
    );
    vm.runInNewContext(`${source}\n;globalThis.__Pagination = Pagination;`, context);
    context.__Pagination.updatePending(1, true);

    assert.equal(nodes['btn-next'].disabled, false);
    assert.equal(nodes['btn-last'].disabled, true);
    assert.equal(nodes['btn-jump'].disabled, true);
    assert.equal(nodes['page-jump-input'].disabled, true);
});


test('timeline cancellation prevents an older tag response from winning', async () => {
    const first = deferred();
    const second = deferred();
    let call = 0;
    const fetchImpl = (_url, options = {}) => {
        call += 1;
        const target = call === 1 ? first : second;
        options.signal.addEventListener('abort', () => {
            const error = new Error('aborted');
            error.name = 'AbortError';
            target.reject(error);
        }, {once: true});
        return target.promise;
    };
    const document = {addEventListener() {}, getElementById: () => null};
    const context = {
        AbortController,
        App: {_reloadCurrentView() {}, state: {selectedTimeline: []}},
        GalleryI18n: {ready: Promise.resolve(), t: key => key},
        URLSearchParams,
        console,
        document,
        fetch: fetchImpl,
        window: {addEventListener() {}},
    };
    const source = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/timeline.js'), 'utf8'
    );
    vm.runInNewContext(`${source}\n;globalThis.__Timeline = Timeline;`, context);
    const Timeline = context.__Timeline;
    const oldLoad = Timeline.load({tag: 'wd:1'});
    const newLoad = Timeline.load({tag: 'wd:2'});
    second.resolve(response({timeline: [{year: 2024, months: []}]}));
    await Promise.all([oldLoad, newLoad]);
    assert.equal(Timeline.data[0].year, 2024);
});
