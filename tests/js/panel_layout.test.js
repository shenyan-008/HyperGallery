// Placement policy tests; no DOM, server, or production data access.
'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const PanelColumns = require('../../static/js/panel_layout.js');

const item = (id, side, height = 100, width = 720) => ({id, side, height, width});
const viewport = {width: 3200, height: 900, margin: 20, gap: 12};
const at = (layout, id) => layout.positions.get(id);

test('first left and second right retain their full natural heights', () => {
    const first = PanelColumns.arrange([item('settings', 'left', 850, 860)], viewport);
    const second = PanelColumns.arrange([
        item('settings', 'left', 850, 860), item('caption', 'right', 400),
    ], viewport, first.columns);
    assert.deepEqual(at(second, 'settings'), at(first, 'settings'));
    assert.equal(at(second, 'settings').height, 850);
    assert.equal(at(second, 'settings').left, 20);
    assert.equal(at(second, 'caption').left, 2460);
    assert.equal(at(second, 'caption').top, 0);
    assert.equal(at(second, 'caption').height, 400);
});

test('same side stacks only when the complete panel fits', () => {
    const layout = PanelColumns.arrange([
        item('l1', 'left', 400), item('r1', 'right', 850),
        item('l2', 'left', 400), item('r2', 'right', 200), item('l3', 'left', 150),
    ], viewport);
    assert.equal(at(layout, 'l2').top, 412);
    assert.equal(at(layout, 'l2').left, 20);
    assert.equal(at(layout, 'l3').top, 0);
    assert.equal(at(layout, 'l3').left, 752);
    assert.equal(at(layout, 'r2').top, 0);
    assert.equal(at(layout, 'r2').left, 1728);
    assert.equal(at(layout, 'r1').height, 850);
});

test('horizontal exhaustion grows the canvas without squeezing existing panels', () => {
    const small = {...viewport, width: 1280, height: 300};
    const items = [item('l1', 'left', 200), item('r1', 'right', 200), item('l2', 'left', 200)];
    const first = PanelColumns.arrange(items.slice(0, 1), small);
    const second = PanelColumns.arrange(items.slice(0, 2), small, first.columns);
    const third = PanelColumns.arrange(items, small, second.columns);
    assert.deepEqual(at(third, 'l1'), at(first, 'l1'));
    assert.deepEqual(at(third, 'r1'), at(second, 'r1'));
    assert.ok(third.width > small.width);
    assert.equal(at(third, 'l2').width, 720);
    assert.equal(at(third, 'l2').height, 200);
});

test('a panel wider than the viewport keeps its natural width when the viewport is small', () => {
    const small = {width: 320, height: 300, margin: 20, gap: 12};
    const layout = PanelColumns.arrange([item('wide', 'left', 200, 720)], small);
    assert.equal(at(layout, 'wide').width, 720);
    assert.equal(at(layout, 'wide').left, 20);
    assert.ok(layout.width > small.width);
});

test('closing left panels fills only left vacancies, then closing right does the same', () => {
    const small = {...viewport, height: 300};
    const items = [item('l1', 'left'), item('r1', 'right'), item('l2', 'left'),
        item('r2', 'right'), item('l3', 'left'), item('r3', 'right')];
    const before = PanelColumns.arrange(items, small);
    const leftClosed = PanelColumns.arrange(items.filter(p => p.id !== 'l1'), small, before.columns);
    assert.deepEqual(at(leftClosed, 'l2'), at(before, 'l1'));
    assert.deepEqual(at(leftClosed, 'l3'), at(before, 'l2'));
    for (const id of ['r1', 'r2', 'r3']) assert.deepEqual(at(leftClosed, id), at(before, id));
    const bothClosed = PanelColumns.arrange(items.filter(p => !['l1', 'r1'].includes(p.id)), small, leftClosed.columns);
    assert.deepEqual(at(bothClosed, 'r2'), at(before, 'r1'));
    assert.deepEqual(at(bothClosed, 'r3'), at(before, 'r2'));
    for (const id of ['l2', 'l3']) assert.deepEqual(at(bothClosed, id), at(leftClosed, id));
});

test('only a panel larger than the viewport is height-limited', () => {
    const layout = PanelColumns.arrange([item('short', 'left', 300), item('tall', 'right', 2000)], viewport);
    assert.equal(at(layout, 'short').height, 300);
    assert.equal(at(layout, 'tall').height, 900);
});

test('growing a right column for a wider panel does not move its earlier panel', () => {
    const first = PanelColumns.arrange([item('r1', 'right', 100, 720)], viewport);
    const grown = PanelColumns.arrange([item('r1', 'right', 100, 720), item('r2', 'right', 100, 860)], viewport, first.columns);
    assert.deepEqual(at(grown, 'r1'), at(first, 'r1'));
    assert.equal(at(grown, 'r2').left + at(grown, 'r2').width, viewport.width - viewport.margin);
});

test('all fourteen panels remain distinct and nonoverlapping as they open', () => {
    const items = [];
    let layout = {positions: new Map(), columns: []};
    for (let i = 0; i < 14; i++) {
        items.push(item(String(i), i % 2 ? 'right' : 'left', [180, 1100, 450, 220][i % 4], i % 3 ? 720 : 860));
        const next = PanelColumns.arrange(items, viewport, layout.columns);
        for (const [id, position] of layout.positions) assert.deepEqual(at(next, id), position);
        layout = next;
    }
    const rectangles = Array.from(layout.positions.values());
    for (let i = 0; i < rectangles.length; i++) for (let j = i + 1; j < rectangles.length; j++) {
        const a = rectangles[i], b = rectangles[j];
        const overlap = a.left < b.left + b.width && a.left + a.width > b.left
            && a.top < b.top + b.height && a.top + a.height > b.top;
        assert.equal(overlap, false, `${i} overlaps ${j}`);
    }
});
