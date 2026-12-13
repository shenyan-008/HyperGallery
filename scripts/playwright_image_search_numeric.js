// PURPOSE: Validate a real test-profile image self-search through the browser without rendering media.
// WHEN: Close P100 image-search UI acceptance after signatures and the durable index are complete.
// MAINTAIN: Return IDs, counts, similarities, and error counters only.
// DO NOT: Screenshot, read names or paths, print the query path, or allow media responses.
async (page) => {
    const queryPath = process.env.AISMART_BROWSER_QUERY_PATH;
    const expectedId = Number(process.env.AISMART_BROWSER_QUERY_FILE_ID || 0);
    if (!queryPath || !expectedId) throw new Error('numeric browser search sample is required');
    let blockedMedia = 0;
    let successfulMedia = 0;
    let pageErrors = 0;
    page.on('pageerror', () => { pageErrors += 1; });
    page.on('response', (response) => {
        if (['image', 'media', 'font'].includes(response.request().resourceType())) successfulMedia += 1;
    });
    await page.route('**/*', async (route) => {
        const request = route.request();
        const requestUrl = request.url();
        const path = requestUrl.replace(/^https?:\/\/[^/]+/, '').split('?')[0];
        const localRequest = requestUrl.startsWith('http://127.0.0.1:37424/')
            || requestUrl.startsWith('http://localhost:37424/');
        if (
            ['image', 'media', 'font'].includes(request.resourceType())
            || !localRequest
            || path.startsWith('/api/thumbnail/')
            || path.includes('/thumbs/')
        ) {
            blockedMedia += 1;
            await route.abort();
            return;
        }
        if (path.startsWith('/api/gallery')) {
            await route.fulfill({ json: { files: [], total: 0, page: 1, pages: 0 } });
            return;
        }
        await route.continue();
    });

    await page.goto('http://127.0.0.1:37424/', { waitUntil: 'domcontentloaded' });
    await page.locator('#image-search-file').waitFor({ state: 'attached' });
    await page.locator('#search-type').selectOption('image');
    const responsePromise = page.waitForResponse(
        (response) => response.url().replace(/^https?:\/\/[^/]+/, '').split('?')[0] === '/api/search/image'
            && response.request().method() === 'POST',
        { timeout: 120000 }
    );
    await page.locator('#image-search-file').setInputFiles(queryPath);
    const response = await responsePromise;
    if (response.status() !== 200) throw new Error('image search API did not return HTTP 200');
    const payload = await response.json();
    const files = Array.isArray(payload.files) ? payload.files : [];
    const apiSimilarities = files.map((item) => Number(item.similarity || 0));
    if (
        !files.length || Number(files[0].id) !== expectedId || apiSimilarities[0] < 99
        || apiSimilarities.some((value, index) => index && value > apiSimilarities[index - 1])
    ) {
        throw new Error('image search API self-match or ordering failed');
    }
    await page.waitForFunction((count) => (
        document.querySelectorAll('#gallery-grid .thumb-item').length === count
    ), files.length, { timeout: 30000 });
    const dom = await page.evaluate(() => {
        const cards = Array.from(document.querySelectorAll('#gallery-grid .thumb-item'));
        const similarities = cards.map((card) => Number(
            (card.querySelector('.thumb-sim-badge')?.textContent || '0').replace('%', '')
        ));
        return {
            count: cards.length,
            firstId: Number(cards[0]?.dataset.fileId || 0),
            similarities,
            searchActive: App.state.searchActive === true,
            searchTypeImage: App.state.searchType === 'image',
        };
    });
    if (
        dom.count !== files.length || dom.firstId !== expectedId || dom.similarities[0] < 99
        || dom.similarities.some((value, index) => index && value > dom.similarities[index - 1])
        || !dom.searchActive || !dom.searchTypeImage || successfulMedia !== 0 || pageErrors !== 0
    ) {
        throw new Error('image search DOM acceptance failed');
    }
    return {
        query_file_id: expectedId,
        api_results: files.length,
        api_first_similarity: apiSimilarities[0],
        dom_results: dom.count,
        dom_first_similarity: dom.similarities[0],
        blocked_media_requests: blockedMedia,
        successful_media_responses: successfulMedia,
        page_errors: pageErrors,
    };
}
