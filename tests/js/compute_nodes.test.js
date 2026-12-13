const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '..', '..');

function loadComputeNodesHarness() {
    const code = fs.readFileSync(path.join(ROOT, 'static', 'js', 'compute_nodes.js'), 'utf8');
    const elements = new Map();

    function makeEl(tag, id = '') {
        const el = {
            tagName: tag.toUpperCase(),
            id,
            className: '',
            textContent: '',
            value: '',
            checked: false,
            disabled: false,
            hidden: false,
            dataset: {},
            children: [],
            listeners: {},
            attributes: {},
            setAttribute(k, v) { this.attributes[k] = String(v); },
            appendChild(child) { this.children.push(child); return child; },
            replaceChildren(...kids) { this.children = [...kids]; },
            addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
            querySelectorAll() { return []; },
        };
        if (id) elements.set(id, el);
        return el;
    }

    ['compute-nodes-page', 'main-container', 'pagination-bar', 'compute-nodes-toggle',
     'compute-nodes-status', 'compute-nodes-body', 'compute-policy-mode',
     'compute-policy-allow-lan-http', 'compute-policy-prefer-nvenc',
     'compute-policy-concurrency', 'compute-policy-batch-size',
     'compute-policy-video-batch-size', 'compute-policy-cpu-threads',
     'compute-policy-avif-speed', 'compute-workloads-advanced-toggle',
     'compute-policy-workloads', 'compute-policy-save', 'compute-lan-node-id',
     'compute-lan-endpoint', 'compute-lan-access-key', 'compute-lan-priority',
     'compute-lan-submit'].forEach((id) => makeEl('div', id));
    elements.get('compute-policy-avif-speed').options = [{ value: '6' }, { value: '8' }, { value: '10' }];
    elements.get('compute-nodes-page').hidden = true;

    const calls = [];
    const context = {
        document: {
            getElementById: (id) => elements.get(id) || null,
            createElement: (tag) => makeEl(tag),
            querySelectorAll: (sel) => {
                const walk = (node, out, pred) => {
                    if (pred(node)) out.push(node);
                    (node.children || []).forEach((child) => walk(child, out, pred));
                };
                const root = elements.get('compute-policy-workloads');
                if (!root) return [];
                const out = [];
                if (sel === '#compute-policy-workloads select[data-workload]') {
                    walk(root, out, (n) => n.tagName === 'SELECT' && n.dataset && n.dataset.workload);
                } else if (sel === '#compute-policy-workloads [data-wl-device]') {
                    walk(root, out, (n) => n.dataset && n.dataset.wlDevice);
                } else if (sel === '#compute-policy-workloads [data-wl-gpu-ids]') {
                    walk(root, out, (n) => n.dataset && n.dataset.wlGpuIds);
                } else if (sel === '#compute-policy-workloads [data-wl-node]') {
                    walk(root, out, (n) => n.dataset && n.dataset.wlNode);
                } else if (sel === '#compute-policy-workloads [data-wl-concurrency]') {
                    walk(root, out, (n) => n.dataset && n.dataset.wlConcurrency);
                } else if (sel === '#compute-policy-workloads [data-wl-batch-size]') {
                    walk(root, out, (n) => n.dataset && n.dataset.wlBatchSize);
                }
                return out;
            },
            addEventListener: () => {},
        },
        window: {
            addEventListener: () => {},
            confirm: () => true,
        },
        GalleryI18n: {
            ready: Promise.resolve(),
            t: (k, fb) => fb || k,
            format: (k, params) => `${k}:${JSON.stringify(params)}`,
        },
        fetch: async (url, opts = {}) => {
            calls.push({ url, opts });
            if (url === '/api/compute/policy' && opts.method === 'POST') {
                return { ok: true, status: 200, json: async () => JSON.parse(opts.body) };
            }
            if (url === '/api/compute/policy') {
                return {
                    ok: true, status: 200,
                    json: async () => ({
                        mode: 'remote_only',
                        allow_lan_http: true,
                        prefer_nvenc: true,
                        remote_concurrency: 6,
                        remote_batch_size: 32,
                        remote_video_batch_size: 3,
                        avif_speed: 10,
                        workloads: { color: 'remote_preferred' },
                    }),
                };
            }
            if (url === '/api/compute/nodes/lan') {
                return { ok: true, status: 200, json: async () => ({ node_id: 'home-pc', latency_ms: 4.2 }) };
            }
            if (url === '/api/compute/nodes') {
                return {
                    ok: true, status: 200,
                    json: async () => ([{
                        node_id: 'home-pc', enabled: true, endpoint: 'http://192.168.1.100:8790', load: 0,
                        summary: { worker_role: 'auto', cpu_count: 16, gpu_labels: ['Tesla T10 (16384 MB)'], workloads: ['thumbnail', 'color', 'search'] },
                    }]),
                };
            }
            return { ok: true, status: 200, json: async () => ({ online: true, latency_ms: 3.1 }) };
        },
        URL: { createObjectURL: () => 'blob:1', revokeObjectURL: () => {} },
        Blob: class Blob {},
        console,
    };
    vm.runInNewContext(code + '\nthis.__ComputeNodes = ComputeNodes;', context);
    return { ComputeNodes: context.__ComputeNodes, elements, calls };
}

test('ComputeNodes renders policy, saves overrides, and adds LAN node without retaining key', async () => {
    const { ComputeNodes, elements, calls } = loadComputeNodesHarness();

    await ComputeNodes.loadPolicy();
    assert.equal(elements.get('compute-policy-mode').value, 'remote_only');
    assert.equal(elements.get('compute-policy-allow-lan-http').checked, true);
    assert.equal(elements.get('compute-policy-concurrency').value, '6');
    assert.equal(elements.get('compute-policy-batch-size').value, '32');
    assert.equal(elements.get('compute-policy-video-batch-size').value, '3');
    assert.equal(elements.get('compute-policy-avif-speed').value, '10');
    assert.equal(elements.get('compute-policy-workloads').children.length, 10);

    await ComputeNodes.savePolicy();
    const saveCall = calls.find((c) => c.url === '/api/compute/policy' && c.opts.method === 'POST');
    assert.ok(saveCall);
    const body = JSON.parse(saveCall.opts.body);
    assert.equal(body.mode, 'remote_only');
    assert.equal(body.remote_concurrency, 6);
    assert.equal(body.remote_batch_size, 32);
    assert.equal(body.remote_video_batch_size, 3);
    assert.equal(body.avif_speed, 10);
    assert.equal(body.workloads.color, 'remote_preferred');

    elements.get('compute-lan-node-id').value = 'home-pc';
    elements.get('compute-lan-endpoint').value = 'http://192.168.1.100:8790';
    elements.get('compute-lan-access-key').value = 'secret-test-key-1234';
    elements.get('compute-lan-priority').value = '50';

    await ComputeNodes.addLanNode();
    // Password field MUST be wiped after submission!
    assert.equal(elements.get('compute-lan-access-key').value, '');
    assert.equal(elements.get('compute-nodes-body').children.length, 1);
    assert.match(elements.get('compute-nodes-status').textContent, /compute\.lan\.added/);
    const hwText = ComputeNodes.formatHardware(ComputeNodes.nodes[0]);
    assert.match(hwText, /16C CPU/);
    assert.match(hwText, /Tesla T10/);

    // Probe must preserve its online/latency status banner after refreshing the table
    const probeBtn = { dataset: { node: 'home-pc' }, disabled: false };
    await ComputeNodes.probeNode(probeBtn);
    assert.match(elements.get('compute-nodes-status').textContent, /compute\.probe_ok/);
    assert.match(elements.get('compute-nodes-status').textContent, /3\.1/);
});

test('ComputeNodes parses GPU ID ranges, formats 10-GPU hardware, and saves node & workload overrides', async () => {
    const { ComputeNodes, elements, calls } = loadComputeNodesHarness();

    assert.deepEqual(Array.from(ComputeNodes.parseGpuIdsText('0-3,5,7')), [0, 1, 2, 3, 5, 7]);
    assert.deepEqual(Array.from(ComputeNodes.parseGpuIdsText('gpu:1,2')), [1, 2]);
    assert.equal(ComputeNodes.parseGpuIdsText('abc'), null);
    assert.equal(ComputeNodes.parseGpuIdsText('5-2'), null);

    const tenGpuNode = {
        node_id: 't10-10gpu',
        enabled: true,
        endpoint: 'http://10.20.0.10:8790',
        load: 4,
        summary: {
            worker_role: 'auto',
            cpu_count: 64,
            gpus: Array.from({ length: 10 }, (_, i) => ({ id: i, name: 'Tesla T10', total_memory_mb: 16384 })),
            gpu_labels: Array.from({ length: 10 }, (_, i) => `GPU ${i}: Tesla T10 (16384 MB)`),
            workloads: ['thumbnail', 'search', 'wd', 'face'],
        },
        node_config: { cpu_threads: 48, gpu_ids: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], max_concurrency: 0 },
    };
    ComputeNodes.render([tenGpuNode]);
    const hw10 = ComputeNodes.formatHardware(tenGpuNode);
    assert.match(hw10, /64C CPU \(48T\)/);
    assert.match(hw10, /10\/10× Tesla T10/);

    // Expand node quota panel and save a subset of GPUs
    ComputeNodes.expandedNodeConfigs.add('t10-10gpu');
    ComputeNodes.render([tenGpuNode]);
    assert.equal(elements.get('compute-nodes-body').children.length, 2);
    await ComputeNodes.saveNodeConfig('t10-10gpu', { cpu_threads: 32, max_concurrency: 10, gpu_ids: [0, 1, 2, 3] });
    const nodeSave = calls.filter((c) => c.url === '/api/compute/policy' && c.opts.method === 'POST').at(-1);
    assert.ok(nodeSave);
    const nodePayload = JSON.parse(nodeSave.opts.body);
    assert.deepEqual(nodePayload.node_configs['t10-10gpu'].gpu_ids, [0, 1, 2, 3]);

    // Render and save per-workload GPU IDs + concurrency + worker_cpu_threads
    ComputeNodes.renderPolicy({
        mode: 'remote_only',
        allow_lan_http: true,
        prefer_nvenc: true,
        remote_concurrency: 32,
        remote_batch_size: 64,
        remote_video_batch_size: 8,
        worker_cpu_threads: 16,
        avif_speed: 8,
        workloads: { search: 'remote_only' },
        workload_configs: {
            search: { device: 'gpu:0,1', node_id: 't10-10gpu', concurrency: 20, batch_size: 48 },
        },
    });
    await ComputeNodes.savePolicy();
    const wlSave = calls.filter((c) => c.url === '/api/compute/policy' && c.opts.method === 'POST').at(-1);
    const wlBody = JSON.parse(wlSave.opts.body);
    assert.equal(wlBody.worker_cpu_threads, 16);
    assert.equal(wlBody.remote_concurrency, 32);
    assert.equal(wlBody.workload_configs.search.device, 'gpu:0,1');
    assert.equal(wlBody.workload_configs.search.node_id, 't10-10gpu');
    assert.equal(wlBody.workload_configs.search.concurrency, 20);
    assert.equal(wlBody.workload_configs.search.batch_size, 48);
});
