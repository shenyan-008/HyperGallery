// PURPOSE: Lock the click-to-select / click-again-to-clear contract for the
// timeline month and media-type filters.
// WHEN: Timeline or toolbar filter click handling changes.
// MAINTAIN: Exercise the actual browser-side handlers in a small synthetic DOM.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '../..');

class FakeClassList {
    constructor() {
        this.values = new Set();
    }

    add(...names) {
        names.forEach(name => this.values.add(name));
    }

    remove(...names) {
        names.forEach(name => this.values.delete(name));
    }

    contains(name) {
        return this.values.has(name);
    }

    toggle(name, force) {
        const next = force === undefined ? !this.values.has(name) : Boolean(force);
        if (next) this.values.add(name);
        else this.values.delete(name);
        return next;
    }
}

function makeElement(dataset = {}) {
    const element = {
        dataset,
        classList: new FakeClassList(),
        attributes: {},
        handlers: {},
        addEventListener(type, handler) {
            (this.handlers[type] = this.handlers[type] || []).push(handler);
        },
        setAttribute(name, value) {
            this.attributes[name] = String(value);
        },
    };
    return element;
}

function loadTimeline() {
    const months = [makeElement({key: '2025-07'}), makeElement({key: '2025-08'})];
    let reloads = 0;
    const context = {
        AbortController,
        App: {
            state: {
                selectedTimeline: [],
                currentPage: 3,
                searchActive: true,
                searchType: 'filename',
                searchQuery: 'old',
            },
            _reloadCurrentView() {
                reloads += 1;
            },
        },
        GalleryI18n: {ready: Promise.resolve(), t: key => key},
        URLSearchParams,
        console,
        document: {
            addEventListener() {},
            getElementById() { return null; },
            querySelectorAll(selector) {
                return selector === '.timeline-month' ? months : [];
            },
        },
        fetch: async () => ({ok: true, json: async () => ({timeline: []})}),
        window: {addEventListener() {}},
    };
    const source = fs.readFileSync(path.join(ROOT, 'static/js/timeline.js'), 'utf8');
    vm.runInNewContext(`${source}\n;globalThis.__Timeline = Timeline;`, context);
    return {Timeline: context.__Timeline, App: context.App, months, getReloads: () => reloads};
}

function loadFilter() {
    const all = makeElement({type: ''});
    const image = makeElement({type: 'image'});
    const video = makeElement({type: 'video'});
    const language = makeElement({locale: 'zh'});
    const typeButtons = [all, image, video];
    let reloads = 0;
    const context = {
        App: {
            state: {filterType: '', filterExtensions: '', currentPage: 4},
            _reloadCurrentView() { reloads += 1; },
        },
        GalleryI18n: {ready: Promise.resolve(), t: key => key, format: key => key},
        bindToolbarMenu() {},
        console,
        document: {
            addEventListener() {},
            getElementById() { return null; },
            querySelectorAll(selector) {
                if (selector === '.filter-type-btn[data-type]') return typeButtons;
                if (selector === '.filter-type-btn') return [...typeButtons, language];
                return [];
            },
        },
        window: {addEventListener() {}},
        fetch: async () => ({json: async () => ({})}),
    };
    const source = fs.readFileSync(path.join(ROOT, 'static/js/filter.js'), 'utf8');
    vm.runInNewContext(`${source}\n;globalThis.__Filter = Filter;`, context);
    const Filter = context.__Filter;
    Filter._renderExtTags = () => {};
    Filter._updateTriggerText = () => {};
    Filter._updateClearButton = () => {};
    Filter.loadExtensions = () => {};
    return {Filter, App: context.App, all, image, video, language, getReloads: () => reloads};
}

test('timeline month click toggles a single selection off', () => {
    const {Timeline, App, months, getReloads} = loadTimeline();

    Timeline._onMonthClick('2025-07', {});
    assert.deepEqual([...Timeline.selectedMonths], ['2025-07']);
    assert.deepEqual(Array.from(App.state.selectedTimeline), ['2025-07']);
    assert.equal(months[0].classList.contains('selected'), true);
    assert.equal(months[0].attributes['aria-pressed'], 'true');

    Timeline._onMonthClick('2025-07', {});
    assert.deepEqual([...Timeline.selectedMonths], []);
    assert.deepEqual(Array.from(App.state.selectedTimeline), []);
    assert.equal(months[0].classList.contains('selected'), false);
    assert.equal(months[0].attributes['aria-pressed'], 'false');
    assert.equal(getReloads(), 2);
});

test('timeline modifier selection keeps multi-select and range semantics', () => {
    const {Timeline, App} = loadTimeline();

    Timeline.data = [{year: 2025, months: [{month: 7}, {month: 8}, {month: 9}]}];
    Timeline._onMonthClick('2025-07', {});
    Timeline._onMonthClick('2025-08', {ctrlKey: true});
    assert.deepEqual([...Timeline.selectedMonths], ['2025-07', '2025-08']);
    Timeline._onMonthClick('2025-08', {ctrlKey: true});
    assert.deepEqual([...Timeline.selectedMonths], ['2025-07']);
    Timeline._onMonthClick('2025-07', {});
    assert.deepEqual([...Timeline.selectedMonths], []);

    Timeline._onMonthClick('2025-09', {shiftKey: true});
    assert.deepEqual([...Timeline.selectedMonths], ['2025-07', '2025-08', '2025-09']);
    assert.deepEqual(Array.from(App.state.selectedTimeline), ['2025-07', '2025-08', '2025-09']);
});

test('timeline clearSelection removes state and stale visual selection', () => {
    const {Timeline, App, months} = loadTimeline();

    Timeline._onMonthClick('2025-07', {});
    Timeline.clearSelection();
    assert.deepEqual([...Timeline.selectedMonths], []);
    assert.equal(Timeline.lastClickedMonth, null);
    assert.deepEqual(Array.from(App.state.selectedTimeline), []);
    assert.equal(months[0].classList.contains('selected'), false);
    assert.equal(months[0].attributes['aria-pressed'], 'false');
});

test('media type click toggles the active filter and does not bind language buttons', () => {
    const {Filter, App, all, image, video, language, getReloads} = loadFilter();
    Filter._bindTypeButtons();

    image.handlers.click[0]();
    assert.equal(App.state.filterType, 'image');
    assert.equal(image.classList.contains('active'), true);
    assert.equal(all.classList.contains('active'), false);
    assert.equal(language.handlers.click, undefined);

    image.handlers.click[0]();
    assert.equal(App.state.filterType, '');
    assert.equal(all.classList.contains('active'), false);
    assert.equal(image.classList.contains('active'), false);
    assert.equal(all.classList.contains('selection-cancelled'), true);
    assert.equal(image.classList.contains('selection-cancelled'), true);

    video.handlers.click[0]();
    assert.equal(App.state.filterType, 'video');
    assert.equal(video.classList.contains('active'), true);
    video.handlers.click[0]();
    assert.equal(App.state.filterType, '');
    assert.equal(all.classList.contains('active'), false);
    assert.equal(image.classList.contains('active'), false);
    assert.equal(video.classList.contains('active'), false);
    assert.equal(video.classList.contains('selection-cancelled'), true);
    assert.equal(getReloads(), 4);
});

test('filter reset clears applied and pending extension state', () => {
    const {Filter, App, all} = loadFilter();
    Filter._appliedExts.add('.jpg');
    Filter._pendingExts.add('.png');
    App.state.filterType = 'image';
    App.state.filterExtensions = '.jpg,.png';

    Filter.reset();

    assert.equal(App.state.filterType, '');
    assert.equal(App.state.filterExtensions, '');
    assert.equal(Filter._appliedExts.size, 0);
    assert.equal(Filter._pendingExts.size, 0);
    assert.equal(all.classList.contains('active'), true);
});

test('format filter uses immediate toggle without duplicate apply/clear controls', () => {
    const source = require('node:fs').readFileSync(
        require('node:path').join(ROOT, 'static/js/filter.js'), 'utf8'
    );
    const template = require('node:fs').readFileSync(
        require('node:path').join(ROOT, 'templates/index.html'), 'utf8'
    );
    assert.match(source, /item\.addEventListener\('click',[\s\S]*?_applyExtFilter\(\)/);
    assert.doesNotMatch(source, /filter-ext-apply|_renderExtTags|_updateClearButton/);
    assert.doesNotMatch(template, /filter-ext-apply|filter-clear|filter-ext-tags/);
});
