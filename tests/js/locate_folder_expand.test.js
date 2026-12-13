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

function makeElement(tag = 'div', attrs = {}) {
    const attributes = { ...attrs };
    const el = {
        tagName: String(tag).toUpperCase(),
        id: attrs.id || '',
        className: attrs.className || '',
        textContent: attrs.textContent || '',
        innerHTML: '',
        style: {},
        dataset: {},
        children: [],
        childNodes: [],
        parentElement: null,
        scrollTop: 0,
        clientHeight: 600,
        scrollHeight: 2000,
        handlers: {},
        _rect: { top: 0, height: 28 },
        getAttribute(name) {
            return Object.prototype.hasOwnProperty.call(attributes, name) ? attributes[name] : null;
        },
        setAttribute(name, val) {
            attributes[name] = String(val);
        },
        addEventListener(type, handler) {
            (el.handlers[type] = el.handlers[type] || []).push(handler);
        },
        appendChild(child) {
            el.children.push(child);
            el.childNodes.push(child);
            child.parentElement = el;
            return child;
        },
        getBoundingClientRect() {
            return el._rect;
        },
        querySelector(selector) {
            return findAll(el, selector)[0] || null;
        },
        querySelectorAll(selector) {
            return findAll(el, selector);
        },
        scrollIntoView() {
            el._scrolledIntoView = true;
        },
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

function matchesSelector(el, selector) {
    if (!el) return false;
    if (selector === '.tree-node-wrap') return el.classList.contains('tree-node-wrap');
    if (selector === '.tree-node') return el.classList.contains('tree-node');
    if (selector === '.tree-children') return el.classList.contains('tree-children');
    if (selector === '.node-icon') return el.classList.contains('node-icon');
    if (selector === '.active' || selector === '#sidebar .active') return el.classList.contains('active');
    const toggleMatch = selector.match(/^\.sidebar-toggle\[data-target="([^"]+)"\]$/);
    if (toggleMatch) {
        return el.classList.contains('sidebar-toggle') && el.getAttribute('data-target') === toggleMatch[1];
    }
    if (selector === '.sidebar-toggle[data-target]' || selector === '.sidebar-toggle') {
        return el.classList.contains('sidebar-toggle') && Boolean(el.getAttribute('data-target'));
    }
    return false;
}

function findAll(root, selector, out = []) {
    for (const child of root.children || []) {
        if (matchesSelector(child, selector)) out.push(child);
        findAll(child, selector, out);
    }
    return out;
}

function createHarness(treeApiMap, { sidebarCollapsed = false } = {}) {
    const rootDoc = makeElement('body');
    const sidebar = makeElement('aside', {
        id: 'sidebar',
        className: sidebarCollapsed ? 'desktop-collapsed' : '',
    });
    sidebar._rect = { top: 10, height: 600 };
    sidebar.clientHeight = 600;
    sidebar.scrollHeight = 2000;

    const section = makeElement('div', { className: 'sidebar-section' });
    const toggle = makeElement('div', {
        className: 'sidebar-header sidebar-toggle',
        'data-target': 'file-tree',
    });
    const toggleTextNode = { nodeType: 3, nodeValue: '\u25B6 文件目录' };
    toggle.childNodes.push(toggleTextNode);
    toggle.textContent = '\u25B6 文件目录';

    const fileTree = makeElement('div', {
        id: 'file-tree',
        className: 'sidebar-body collapsed',
    });
    fileTree.scrollTop = 123;

    section.appendChild(toggle);
    section.appendChild(fileTree);
    sidebar.appendChild(section);
    rootDoc.appendChild(sidebar);

    const byId = {
        sidebar,
        'file-tree': fileTree,
    };

    const windowListeners = {};
    let desktopToggleCalls = 0;

    const context = {
        console,
        setTimeout,
        clearTimeout,
        requestAnimationFrame: (cb) => cb(),
        encodeURIComponent,
        URLSearchParams,
        GalleryI18n: {
            ready: Promise.resolve(),
            t: (k) => k,
        },
        DesktopPanels: {
            toggleSidebar() {
                desktopToggleCalls += 1;
                sidebar.classList.toggle('desktop-collapsed');
            },
        },
        App: {
            state: { currentFolder: '' },
            navigateToFolder() {},
        },
        window: {
            addEventListener(type, fn) {
                (windowListeners[type] = windowListeners[type] || []).push(fn);
            },
            dispatchEvent(evt) {
                (windowListeners[evt.type] || []).forEach(fn => fn(evt));
            },
        },
        document: {
            getElementById(id) {
                return byId[id] || null;
            },
            createElement(tag) {
                return makeElement(tag);
            },
            querySelector(selector) {
                return findAll(rootDoc, selector)[0] || null;
            },
            querySelectorAll(selector) {
                return findAll(rootDoc, selector);
            },
            addEventListener() {},
        },
        fetch: async (url) => {
            const parsed = new URL(url, 'http://127.0.0.1');
            const reqPath = parsed.searchParams.get('path') || '';
            const payload = treeApiMap[reqPath] || [];
            return {
                ok: true,
                json: async () => payload,
            };
        },
    };

    vm.runInNewContext(`${sidebarSource}\nthis.Sidebar = Sidebar;`, context);

    return {
        Sidebar: context.Sidebar,
        sidebar,
        toggle,
        toggleTextNode,
        fileTree,
        window: context.window,
        getDesktopToggleCalls: () => desktopToggleCalls,
    };
}

test('expandToPath expands collapsed file-tree section, desktop sidebar, all ancestors, and centers scroll', async () => {
    const treeMap = {
        '': [
            { data: { name: 'MobileBackup', path: 'MobileBackup', file_count: 20224 }, children: true },
            { data: { name: 'PhotoLibrary', path: 'PhotoLibrary', file_count: 16 }, children: true },
        ],
        'MobileBackup': [
            { data: { name: 'OZ', path: 'MobileBackup\\OZ', file_count: 5959 }, children: true },
            { data: { name: 'Redmi Note 12 Turbo', path: 'MobileBackup\\Redmi Note 12 Turbo', file_count: 14265 }, children: true },
        ],
        'MobileBackup\\Redmi Note 12 Turbo': [
            { data: { name: 'DCIM', path: 'MobileBackup\\Redmi Note 12 Turbo\\DCIM', file_count: 4259 }, children: true },
            { data: { name: 'taobao', path: 'MobileBackup\\Redmi Note 12 Turbo\\taobao', file_count: 66 }, children: true },
        ],
        'MobileBackup\\Redmi Note 12 Turbo\\taobao': [
            { data: { name: '2025', path: 'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2025', file_count: 15 }, children: true },
            { data: { name: '2026', path: 'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026', file_count: 8 }, children: true },
        ],
        'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026': [
            { data: { name: '06', path: 'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026\\06', file_count: 1 }, children: false },
            { data: { name: '12', path: 'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026\\12', file_count: 1 }, children: false },
        ],
    };

    const h = createHarness(treeMap, { sidebarCollapsed: true });
    await h.Sidebar.loadFileTree();

    // Assign realistic vertical position for the target leaf header once expanded
    // (viewport rect.top shifts upward as sidebar.scrollTop increases)
    const origScroll = h.Sidebar._scrollSidebarNodeToCenter.bind(h.Sidebar);
    h.Sidebar._scrollSidebarNodeToCenter = (header) => {
        header.getBoundingClientRect = () => ({
            top: 910 - h.sidebar.scrollTop,
            height: 28,
        });
        origScroll(header);
    };

    await h.Sidebar.expandToPath('MobileBackup/Redmi Note 12 Turbo/taobao/2026/12');

    // 1. Desktop sidebar automatically uncollapsed
    assert.equal(h.sidebar.classList.contains('desktop-collapsed'), false);
    assert.equal(h.getDesktopToggleCalls(), 1);

    // 2. "文件目录" section automatically expanded & arrow flipped to ▼ & internal scroll reset
    assert.equal(h.fileTree.classList.contains('collapsed'), false);
    assert.equal(h.fileTree.classList.contains('expanded'), true);
    assert.equal(h.fileTree.scrollTop, 0);
    assert.equal(h.toggleTextNode.nodeValue, '\u25BC 文件目录');

    // 3. Full ancestor hierarchy expanded (all 4 ancestors visible with ▼ icon)
    const wraps = h.fileTree.querySelectorAll('.tree-node-wrap');
    const byPath = new Map(wraps.map(w => [w.dataset.path, w]));
    for (const anc of [
        'MobileBackup',
        'MobileBackup\\Redmi Note 12 Turbo',
        'MobileBackup\\Redmi Note 12 Turbo\\taobao',
        'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026',
    ]) {
        const wrap = byPath.get(anc);
        assert.ok(wrap, `Expected ancestor ${anc} to be rendered`);
        const childrenEl = wrap.querySelector('.tree-children');
        assert.equal(childrenEl.style.display, 'block', `Ancestor ${anc} should be expanded`);
        assert.equal(wrap.querySelector('.node-icon').textContent, '\u25BC');
    }

    // 4. Target leaf highlighted and siblings rendered
    assert.ok(byPath.get('MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026\\06'));
    const leaf = byPath.get('MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026\\12');
    assert.ok(leaf);
    assert.equal(leaf.querySelector('.tree-node').classList.contains('active'), true);
    assert.equal(h.Sidebar.currentFolder, 'MobileBackup\\Redmi Note 12 Turbo\\taobao\\2026\\12');

    // 5. Sidebar scrolled so target node lands in the vertical middle:
    // targetTop = 0 + (910 - 10) - (600 - 28) / 2 = 900 - 286 = 614
    assert.equal(h.sidebar.scrollTop, 614);
});

test('sidebar toggle arrow stays synced with expanded state across locale changes', () => {
    const h = createHarness({});
    h.Sidebar._bindToggle();
    h.Sidebar._setSectionExpanded('file-tree', true);
    assert.equal(h.toggleTextNode.nodeValue, '\u25BC 文件目录');

    // Simulate i18n.apply() resetting the text to ▶ Folders
    h.toggleTextNode.nodeValue = '\u25B6 Folders';
    h.window.dispatchEvent({ type: 'gallery:locale-changed' });
    assert.equal(h.toggleTextNode.nodeValue, '\u25BC Folders');
});
