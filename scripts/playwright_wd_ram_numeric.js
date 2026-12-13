// PURPOSE: Validate WD and RAM completion in the real impact-analysis UI without loading media or labels.
// WHEN: Close test-profile tagger acceptance after signatures and persistence are complete.
// MAINTAIN: Return numeric dimension counts and input-source enums only.
// DO NOT: Screenshot, read labels or file metadata, mutate settings, or allow media responses.
async (page) => {
    let blockedMedia = 0;
    let successfulMedia = 0;
    page.on('response', (response) => {
        if (['image', 'media', 'font'].includes(response.request().resourceType())) successfulMedia += 1;
    });
    await page.route('**/*', async (route) => {
        const request = route.request();
        const requestUrl = request.url();
        const localRequest = requestUrl.startsWith('http://127.0.0.1:37424/')
            || requestUrl.startsWith('http://localhost:37424/');
        const type = request.resourceType();
        if (['image', 'media', 'font'].includes(type) || !localRequest) {
            blockedMedia += 1;
            await route.abort();
            return;
        }
        const path = requestUrl.replace(/^https?:\/\/[^/]+/, '').split('?')[0];
        if (path.startsWith('/api/gallery')) {
            await route.fulfill({ json: { files: [], total: 0, page: 1, pages: 0 } });
            return;
        }
        if (path.startsWith('/api/file_tree') || path === '/api/tags') {
            await route.fulfill({ json: [] });
            return;
        }
        if (path.startsWith('/api/favorites')) {
            await route.fulfill({ json: { files: [], total: 0 } });
            return;
        }
        if (path === '/static/config/tag_categories.json') {
            await route.fulfill({ json: {} });
            return;
        }
        await route.continue();
    });

    await page.goto('http://127.0.0.1:37424/', { waitUntil: 'domcontentloaded' });
    await page.locator('.update-action-btn[data-action="all"]').click();
    await page.locator('#update-status-panel').waitFor({ state: 'visible' });
    await page.locator('#impact-query-btn').click();
    await page.waitForFunction(() => (
        document.querySelector('#impact-tbody select.dimension-input-source[data-dim="tags_wd"]')
        && document.querySelector('#impact-tbody select.dimension-input-source[data-dim="tags_ram"]')
    ), null, { timeout: 60000 });

    const api = await page.evaluate(async () => fetch('/api/impact').then((response) => response.json()));
    const dimensions = api.dimensions || {};
    for (const name of ['tags_wd', 'tags_ram']) {
        const value = dimensions[name] || {};
        if (value.current !== value.total || value.stale !== 0 || value.missing !== 0) {
            throw new Error(`${name} impact counts are not complete`);
        }
    }
    const dom = await page.evaluate(() => {
        const read = (dimension) => {
            const source = document.querySelector(
                `#impact-tbody select.dimension-input-source[data-dim="${dimension}"]`
            );
            const cells = source.closest('tr').querySelectorAll('td');
            return {
                source: source.value,
                current: Number(cells[2].textContent),
                stale: Number(cells[3].textContent),
                missing: Number(cells[4].textContent),
            };
        };
        return { wd: read('tags_wd'), ram: read('tags_ram') };
    });
    if (
        dom.wd.current !== dimensions.tags_wd.current
        || dom.ram.current !== dimensions.tags_ram.current
        || dom.wd.stale !== 0 || dom.wd.missing !== 0
        || dom.ram.stale !== 0 || dom.ram.missing !== 0
        || !['original', 'thumbnail'].includes(dom.wd.source)
        || !['original', 'thumbnail'].includes(dom.ram.source)
        || successfulMedia !== 0
    ) {
        throw new Error('WD/RAM impact DOM does not match the numeric API audit');
    }
    return {
        wd_total: dimensions.tags_wd.total,
        wd_current: dimensions.tags_wd.current,
        wd_stale: dimensions.tags_wd.stale,
        wd_missing: dimensions.tags_wd.missing,
        ram_total: dimensions.tags_ram.total,
        ram_current: dimensions.tags_ram.current,
        ram_stale: dimensions.tags_ram.stale,
        ram_missing: dimensions.tags_ram.missing,
        blocked_media_requests: blockedMedia,
        successful_media_responses: successfulMedia,
    };
}
