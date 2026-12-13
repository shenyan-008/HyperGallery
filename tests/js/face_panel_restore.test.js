// PURPOSE: Guard face-panel status normalization for running and completed CLI snapshots.
// WHEN: Face scan start/poll/restore code changes.
// MAINTAIN: Synthetic DOM only; never start a real task or service.

'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const appSource = fs.readFileSync(path.resolve(__dirname, '../../static/js/app.js'), 'utf8');
const facesSource = fs.readFileSync(
    path.resolve(__dirname, '../../static/js/faces.js'), 'utf8',
);

function makeContext() {
    const elements = new Map();
    const getElement = id => {
        if (!elements.has(id)) {
            elements.set(id, {
                id,
                textContent: '',
                disabled: false,
                style: { width: '' },
            });
        }
        return elements.get(id);
    };
    const context = vm.createContext({
        console,
        document: {
            getElementById: getElement,
            addEventListener() {},
        },
        window: {addEventListener() {}},
        setTimeout,
        clearTimeout,
        GalleryI18n: {
            ready: Promise.resolve(),
            t: key => key,
            format: (key, values) => `${key}:${JSON.stringify(values || {})}`,
        },
    });
    vm.runInContext(
        `${appSource}\n${facesSource}\nglobalThis.__Faces = Faces;`,
        context,
    );
    return { context, elements };
}

test('face panel merges outer CLI state with nested progress', () => {
    const { context, elements } = makeContext();
    const faces = context.__Faces;

    const running = faces._applyRestoredScanStatus({
        status: 'running',
        running: true,
        progress: { done: 4, total: 10, success: 2 },
    });
    assert.equal(running, true);
    assert.equal(elements.get('fs-percent').textContent, '40%');
    assert.equal(elements.get('fs-btn-start').disabled, true);
    assert.equal(elements.get('fs-btn-cancel').disabled, false);

    const done = faces._applyRestoredScanStatus({
        status: 'done',
        running: false,
        progress: { done: 10, total: 10, success: 10 },
    });
    assert.equal(done, false);
    assert.equal(elements.get('fs-percent').textContent, '100%');
    assert.match(elements.get('fs-current').textContent, /faces\.scan_done_clustering/);
    assert.equal(elements.get('fs-btn-start').disabled, false);
    assert.equal(elements.get('fs-btn-cancel').disabled, true);
});
