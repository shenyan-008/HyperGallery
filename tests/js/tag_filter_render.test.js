// PURPOSE: Prove filtered tag rendering drains every key in bounded animation frames.
// WHEN: Sidebar tag filters, request query state, or lazy tag rendering changes.
// MAINTAIN: Use a synthetic DOM only; assert exact final keys and a <=200 frame bound.
// DO NOT: Start a browser, service, network request, or inspect media.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');


class FakeClassList {
    constructor() {
        this.values = new Set();
    }

    add(value) {
        this.values.add(value);
    }

    contains(value) {
        return this.values.has(value);
    }
}


class FakeElement {
    constructor(kind = 'element') {
        this.kind = kind;
        this.children = [];
        this.dataset = {};
        this.classList = new FakeClassList();
        this.textContent = '';
    }

    addEventListener() {}

    appendChild(child) {
        if (child.kind === 'fragment') {
            this.children.push(...child.children);
        } else {
            this.children.push(child);
        }
        return child;
    }
}


function loadSidebar() {
    const frames = [];
    const document = {
        addEventListener() {},
        createDocumentFragment: () => new FakeElement('fragment'),
        createElement: () => new FakeElement(),
    };
    const i18n = {
        ready: Promise.resolve(),
        getLocale: () => 'en',
        t: key => key,
    };
    const context = {
        AbortController,
        App: {},
        GalleryI18n: i18n,
        URLSearchParams,
        console,
        document,
        localStorage: {getItem: () => null, setItem() {}},
        requestAnimationFrame: callback => frames.push(callback),
        window: {GalleryI18n: i18n},
    };
    const source = fs.readFileSync(
        path.resolve(__dirname, '../../static/js/sidebar.js'), 'utf8'
    );
    vm.runInNewContext(`${source}\n;globalThis.__Sidebar = Sidebar;`, context);
    return {Sidebar: context.__Sidebar, frames};
}


test('filter query carries one normalized policy for list and files', () => {
    const {Sidebar} = loadSidebar();
    Sidebar._tagFilters = {wdMin: '0.750', ramMin: '0.625', sceneTopK: '9'};

    const values = new URLSearchParams(Sidebar._tagFilterQuery('en'));

    assert.equal(values.get('lang'), 'en');
    assert.equal(values.get('wd_min'), '0.750');
    assert.equal(values.get('ram_min'), '0.625');
    assert.equal(values.get('scene_top_k'), '9');
});


test('lazy rendering drains every filtered tag in bounded frames', () => {
    const {Sidebar, frames} = loadSidebar();
    const container = new FakeElement();
    const tags = Array.from({length: 521}, (_, index) => ({
        id: `wd:${index + 1}`,
        name: `tag_${index + 1}`,
        display_name_en: `Tag ${index + 1}`,
        file_count: 1,
    }));
    const frameSizes = [];
    const append = container.appendChild.bind(container);
    container.appendChild = fragment => {
        frameSizes.push(fragment.children.length);
        return append(fragment);
    };
    Sidebar._tagLocale = 'en';
    Sidebar._tagRenderToken = 1;

    Sidebar._renderTagChunk(container, tags, 1);
    while (frames.length) frames.shift()();

    assert.ok(frameSizes.every(size => size <= 200), frameSizes.join(','));
    assert.deepEqual(
        container.children.map(item => item.dataset.tagId),
        tags.map(tag => tag.id),
    );
});
