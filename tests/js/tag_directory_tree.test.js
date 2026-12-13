// PURPOSE: Lock the hierarchical tag-directory request/render contract and
// first-paint scheduling without starting a browser or Gallery service.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');
const sidebarSource = fs.readFileSync(
    path.join(ROOT, 'static/js/sidebar.js'), 'utf8'
);
const appSource = fs.readFileSync(path.join(ROOT, 'static/js/app.js'), 'utf8');
const timelineSource = fs.readFileSync(
    path.join(ROOT, 'static/js/timeline.js'), 'utf8'
);


function makeElement(tag = 'div') {
    const el = {
        tagName: String(tag).toUpperCase(),
        className: '',
        textContent: '',
        innerHTML: '',
        style: {},
        dataset: {},
        children: [],
        parentElement: null,
        handlers: {},
        addEventListener(type, handler) {
            (el.handlers[type] = el.handlers[type] || []).push(handler);
        },
        appendChild(child) {
            el.children.push(child);
            child.parentElement = el;
            return child;
        },
        querySelector(selector) {
            return findChild(el, selector);
        },
        querySelectorAll() {
            return [];
        },
        scrollIntoView() {},
        classList: {
            add(...names) {
                const set = new Set(
                    el.className.split(/\s+/).filter(Boolean).concat(names)
                );
                el.className = Array.from(set).join(' ');
            },
            remove(...names) {
                const dropped = new Set(names);
                el.className = el.className.split(/\s+/)
                    .filter(name => name && !dropped.has(name)).join(' ');
            },
            contains(name) {
                return el.className.split(/\s+/).includes(name);
            },
            toggle(name, force) {
                const on = force === undefined ? !el.classList.contains(name) : force;
                if (on) el.classList.add(name);
                else el.classList.remove(name);
                return on;
            },
        },
    };
    return el;
}


function classSelectorMatch(element, selector) {
    if (!element || !selector.startsWith('.')) return false;
    return element.className.split(/\s+/).includes(selector.slice(1));
}


function findChild(root, selector) {
    for (const child of root.children) {
        if (classSelectorMatch(child, selector)) return child;
        const nested = findChild(child, selector);
        if (nested) return nested;
    }
    return null;
}


function loadSidebarEnv() {
    const context = {
        AbortController,
        App: {
            state: {
                currentFolder: 'M\\MetArt.com',
                selectedTimeline: ['2024-01'],
                filterType: 'image',
                filterExtensions: '.jpg,.png',
                perPage: 200,
            },
            navigateToFolder() {},
        },
        Gallery: {renderFiles() {}},
        GalleryI18n: {ready: Promise.resolve(), t: key => key, format: () => ''},
        Pagination: {update() {}, updatePending() {}},
        Timeline: {cancel() {}, load() {}},
        URLSearchParams,
        console,
        document: {
            addEventListener() {},
            getElementById() { return null; },
            querySelectorAll() { return []; },
            createElement: tag => makeElement(tag),
        },
        fetch: async () => ({ok: true, json: async () => []}),
        apiFetch: async () => ({ok: true, json: async () => ({})}),
        localStorage: {getItem: () => null, setItem() {}},
        window: {addEventListener() {}, __CONFIG__: {DEFAULT_PAGE_SIZE: 200}},
        setTimeout,
        clearTimeout,
        requestAnimationFrame: callback => callback(),
    };
    vm.runInNewContext(`${sidebarSource}\n;globalThis.__Sidebar = Sidebar;`, context);
    return {sidebar: context.__Sidebar, context};
}


function loadSidebar() {
    return loadSidebarEnv().sidebar;
}


test('tag directory uses a separate hierarchical endpoint, not page files', () => {
    assert.match(sidebarSource, /\/api\/tag_file_tree\?/);
    assert.match(sidebarSource, /_tagDirectoryCurrent/);
    assert.match(sidebarSource, /_toggleTagTreeNode/);
    assert.doesNotMatch(sidebarSource, /_showTagDirectories\(/);
    assert.doesNotMatch(sidebarSource, /parts\.slice\(-2\)/);
    assert.match(sidebarSource, /void this\._loadTagDirectoryTree\(\)/);
});


test('tag directory URL carries the complete current filter snapshot', () => {
    const sidebar = loadSidebar();
    sidebar._activeTagKey = 'wd:631';
    sidebar._tagFilters = {wdMin: '0.75', ramMin: '0.80', sceneTopK: '7'};
    const context = {
        tagKey: 'wd:631',
        filters: sidebar._tagFilters,
        timeline: ['2024-01', 'unknown'],
        fileType: 'image',
        extensions: '.jpg,.png',
    };
    const params = new URLSearchParams(
        sidebar._tagDirectoryUrl('M\\MetArt.com', context).split('?')[1]
    );
    assert.equal(params.get('tag'), 'wd:631');
    assert.equal(params.get('path'), 'M\\MetArt.com');
    assert.equal(params.get('wd_min'), '0.75');
    assert.equal(params.get('ram_min'), '0.80');
    assert.equal(params.get('scene_top_k'), '7');
    assert.equal(params.get('timeline'), '2024-01,unknown');
    assert.equal(params.get('file_type'), 'image');
    assert.equal(params.get('extensions'), '.jpg,.png');
});


test('tag folder view keeps the tag and adds the folder to all view requests', () => {
    const sidebar = loadSidebar();
    sidebar._activeTagKey = 'wd:631';
    sidebar._tagFilterActive = true;
    const params = sidebar._tagViewParams(1, 200);
    assert.equal(params.get('tag'), 'wd:631');
    assert.equal(params.get('folder'), 'M\\MetArt.com');
    assert.match(sidebarSource, /App\.state\.currentFolder = node\.data\.path/);
    assert.match(sidebarSource, /void this\._renderCustomViewPage\(1\)/);
    assert.match(sidebarSource, /timelineParams\.set\('folder', App\.state\.currentFolder\)/);
    const branchStart = sidebarSource.indexOf('if (isTagTree) {');
    const branchEnd = sidebarSource.indexOf('\n                }', branchStart);
    assert.ok(branchStart >= 0 && branchEnd > branchStart);
    const branch = sidebarSource.slice(branchStart, branchEnd);
    assert.doesNotMatch(branch, /_activeTagKey = null|navigateToFolder\(|loadFileTree\(/);
    assert.match(
        sidebarSource,
        /nodeEl, node, depth, treeContext, !alreadyExpanded/
    );
    assert.match(sidebarSource, /forceExpand = false/);
});


test('known tag counts sort while the stats snapshot is still building', () => {
    const sidebar = loadSidebar();
    sidebar._tagStatsState = 'building';
    const tags = [
        {file_count: 2, display_name_zh: '小', name: 'small'},
        {file_count: 9, display_name_zh: '大', name: 'large'},
    ];
    assert.equal(sidebar._tagCountOrderReady(tags), true);
    tags.sort((a, b) => sidebar._compareTagRows(a, b));
    assert.deepEqual(tags.map(tag => tag.name), ['large', 'small']);
});


test('folder-name expansion never collapses an already open tag directory', async () => {
    const sidebar = loadSidebar();
    sidebar._tagDirectoryCurrent = () => true;
    const child = {style: {display: 'none'}};
    const icon = {textContent: '\u25B6'};
    const nodeEl = {
        dataset: {tagTreeLoaded: '1'},
        querySelector(selector) {
            if (selector === '.tree-children') return child;
            if (selector === '.node-icon') return icon;
            return null;
        },
    };
    const node = {data: {path: 'M'}, children: true};

    await sidebar._toggleTagTreeNode(nodeEl, node, 0, {}, true);
    assert.equal(child.style.display, 'block');
    assert.equal(icon.textContent, '\u25BC');
    await sidebar._toggleTagTreeNode(nodeEl, node, 0, {}, true);
    assert.equal(child.style.display, 'block');
    await sidebar._toggleTagTreeNode(nodeEl, node, 0, {}, false);
    assert.equal(child.style.display, 'none');
});


test('ordinary timeline has one post-gallery trigger and init is passive', () => {
    const initBody = timelineSource.split('init() {')[1].split('\n    },', 1)[0];
    assert.doesNotMatch(initBody, /this\.load\(/);
    assert.match(appSource, /_loadTimelineAfterGallery\(requestId\)/);
    const paginationAt = appSource.indexOf('Pagination.update(data.page, data.total_pages, data.total);');
    const timelineAt = appSource.indexOf('this._loadTimelineAfterGallery(requestId);');
    assert.ok(paginationAt >= 0 && timelineAt > paginationAt);
    const loadBody = appSource.split('async loadGallery() {')[1].split('\n    },', 1)[0];
    const firstTimeline = loadBody.indexOf('Timeline.load(');
    assert.equal(firstTimeline, -1);
    assert.match(appSource, /file_type: this\.state\.filterType/);
    assert.match(appSource, /extensions: this\.state\.filterExtensions/);
    assert.match(appSource, /timelineViewKey/);
});


test('eager thumbnail paths are excluded from warm batches', () => {
    const warmBody = appSource.split('_warmPageThumbs(pageData, limit = 48)')[1]
        .split('\n    },', 1)[0];
    assert.match(warmBody, /eagerPaths/);
    assert.match(warmBody, /eagerPaths\.has\(key\)/);
    assert.match(warmBody, /Gallery\.warmThumbs\(paths\)/);
});


function hasClass(element, name) {
    return Boolean(element) && element.className.split(/\s+/).includes(name);
}


function folderHeader(wrap) {
    return wrap.children.find(child => hasClass(child, 'tree-node'));
}


function folderChildren(wrap) {
    return wrap.children.find(child => hasClass(child, 'tree-children'));
}


function folderIcon(wrap) {
    const header = folderHeader(wrap);
    return header && header.children.find(child => hasClass(child, 'node-icon'));
}


const flushTasks = () => new Promise(resolve => setImmediate(resolve));


test('file tree folder name click cancels the active folder on the second click', async () => {
    const {sidebar, context} = loadSidebarEnv();
    const navigated = [];
    context.App.navigateToFolder = path => navigated.push(path);
    const container = makeElement('div');
    sidebar._renderTreeNodes(
        [{data: {path: 'M', name: 'M', file_count: 12}, children: true}],
        container,
        0,
        null
    );

    const wrap = container.children[0];
    const header = folderHeader(wrap);
    const children = folderChildren(wrap);
    const icon = folderIcon(wrap);
    const onClick = header.handlers.click[0];

    await onClick({stopPropagation() {}});
    assert.equal(children.style.display, 'block');
    assert.equal(icon.textContent, '\u25BC');
    assert.deepEqual(navigated, ['M']);
    assert.equal(sidebar.currentFolder, 'M');
    assert.equal(header.classList.contains('active'), true);

    await onClick({stopPropagation() {}});
    assert.equal(children.style.display, 'none', '再次点击名称同时收起');
    assert.equal(icon.textContent, '\u25B6');
    assert.deepEqual(navigated, ['M', ''], '取消文件夹筛选后回到全部视图');
    assert.equal(sidebar.currentFolder, '');
    assert.equal(header.classList.contains('active'), false, '取消后不保留选中态');

    await onClick({stopPropagation() {}});
    assert.equal(children.style.display, 'block', '第三次点击重新展开');
    assert.deepEqual(navigated, ['M', '', 'M']);
});


test('file tree leaf folder name click still navigates without children', async () => {
    const {sidebar, context} = loadSidebarEnv();
    const navigated = [];
    context.App.navigateToFolder = path => navigated.push(path);
    const container = makeElement('div');
    sidebar._renderTreeNodes(
        [{data: {path: 'L', name: 'L', file_count: 1}, children: false}],
        container,
        0,
        null
    );

    const wrap = container.children[0];
    const header = folderHeader(wrap);
    assert.equal(folderChildren(wrap), undefined);
    assert.equal(folderIcon(wrap).textContent, '\u2022');

    await header.handlers.click[0]({stopPropagation() {}});
    assert.deepEqual(navigated, ['L']);
    assert.equal(header.classList.contains('active'), true);

    await header.handlers.click[0]({stopPropagation() {}});
    assert.deepEqual(navigated, ['L', '']);
    assert.equal(header.classList.contains('active'), false);
});


test('tag directory folder name click cancels only the folder filter on the second click', async () => {
    const {sidebar} = loadSidebarEnv();
    sidebar._tagDirectoryCurrent = () => true;
    sidebar._activeTagKey = 'wd:631';
    let renders = 0;
    sidebar._renderCustomViewPage = () => { renders += 1; };
    const treeContext = sidebar._tagDirectoryContext(new AbortController(), 1);
    const container = makeElement('div');
    sidebar._renderTreeNodes(
        [{data: {path: 'M', name: 'M', file_count: 5}, children: true}],
        container,
        0,
        treeContext
    );

    const wrap = container.children[0];
    const header = folderHeader(wrap);
    const children = folderChildren(wrap);
    const onClick = header.handlers.click[0];

    await onClick({stopPropagation() {}});
    await flushTasks();
    assert.equal(children.style.display, 'block');
    assert.equal(renders, 1);
    assert.equal(header.classList.contains('active'), true);

    await onClick({stopPropagation() {}});
    await flushTasks();
    assert.equal(children.style.display, 'none', '标签模式再次点击名称同时收起');
    assert.equal(folderIcon(wrap).textContent, '\u25B6');
    assert.equal(renders, 2, '取消目录筛选后重新渲染标签根视图');
    assert.equal(sidebar._activeTagKey, 'wd:631', '收起不得清除活动标签');
    assert.equal(sidebar.currentFolder, '');
    assert.equal(header.classList.contains('active'), false, '取消后目录不高亮');

    await onClick({stopPropagation() {}});
    await flushTasks();
    assert.equal(children.style.display, 'block', '第三次点击重新展开');
    assert.equal(renders, 3);
});
