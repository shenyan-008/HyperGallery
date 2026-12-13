// PURPOSE: Lock color swatch select/toggle-off behavior.
// WHEN: Search color palette click handling changes.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');

class FakeClassList {
    constructor() { this.values = new Set(); }
    add(name) { this.values.add(name); }
    remove(name) { this.values.delete(name); }
    contains(name) { return this.values.has(name); }
    toggle(name, force) {
        const next = force === undefined ? !this.values.has(name) : Boolean(force);
        if (next) this.values.add(name);
        else this.values.delete(name);
        return next;
    }
}

function makeElement() {
    return {
        dataset: {},
        className: '',
        classList: new FakeClassList(),
        style: {},
        handlers: {},
        addEventListener(type, handler) {
            (this.handlers[type] = this.handlers[type] || []).push(handler);
        },
        appendChild() {},
        setAttribute() {},
        querySelector() { return null; },
        querySelectorAll() { return []; },
    };
}

function loadSearch() {
    const swatch = makeElement();
    swatch.dataset.color = '#FF4D4F';
    swatch.classList.add('selected');
    const palette = makeElement();
    palette.querySelectorAll = selector => selector === '.color-swatch' ? [swatch] : [];
    const searchArea = makeElement();
    let loads = 0;
    const context = {
        App: {
            state: {
                searchActive: true,
                searchType: 'color',
                searchQuery: '#ff4d4f',
                currentPage: 2,
            },
            loadGallery() { loads += 1; },
        },
        GalleryI18n: {ready: Promise.resolve(), t: key => key, format: key => key},
        Gallery: {},
        Pagination: {},
        URLSearchParams,
        console,
        fetch: async () => ({ok: true, json: async () => ({})}),
        document: {
            addEventListener() {},
            createElement() { return palette; },
            getElementById() { return null; },
            querySelector(selector) { return selector === '.search-area' ? searchArea : null; },
            querySelectorAll(selector) {
                return selector === '.color-swatch.selected' ? [swatch] : [];
            },
        },
    };
    const source = fs.readFileSync(path.join(ROOT, 'static/js/search.js'), 'utf8');
    vm.runInNewContext(`${source}\n;globalThis.__Search = Search;`, context);
    const Search = context.__Search;
    Search._applyColorPaletteLocale = () => {};
    Search._doColorSearch = () => { throw new Error('same color must clear'); };
    Search._createColorPalette();
    return {Search, swatch, App: context.App, getLoads: () => loads};
}

test('color swatch click toggles the active color search off', () => {
    const {swatch, App, getLoads} = loadSearch();
    assert.equal(swatch.handlers.click.length, 1);

    swatch.handlers.click[0]();

    assert.equal(App.state.searchActive, false);
    assert.equal(App.state.searchType, '');
    assert.equal(App.state.searchQuery, '');
    assert.equal(swatch.classList.contains('selected'), false);
    assert.equal(getLoads(), 1);
});

