// PURPOSE: Validate Places365 tag API and DOM counts with all media resources blocked.
// WHEN: Close a Photos_TEST full-scene run without viewing labels, paths, or media content.
// MAINTAIN: Read numeric expectations from the process environment and return numbers only.
// DO NOT: Screenshot, print tag names or file metadata, mutate data, or allow media requests.
async (page) => {
    const parameters = await page.evaluate(() => ({
        tagId: Number(window.__SCENE_TAG_ID || 0),
        expectedFiles: Number(window.__SCENE_EXPECTED_FILES || 0),
    }));
    const sampleTagId = parameters.tagId;
    const expectedFiles = parameters.expectedFiles;
    const pageUrl = 'http://127.0.0.1:37424/';
    if (!sampleTagId || !expectedFiles) {
        throw new Error('numeric scene tag expectations are required');
    }

    let blockedRequests = 0;
    let successfulMediaResponses = 0;
    page.on('response', (response) => {
        if (['image', 'media', 'font'].includes(response.request().resourceType())) {
            successfulMediaResponses += 1;
        }
    });
    await page.route('**/*', async (route) => {
        const resourceType = route.request().resourceType();
        if (['image', 'media', 'font'].includes(resourceType)) {
            blockedRequests += 1;
            await route.abort();
            return;
        }
        await route.continue();
    });
    await page.goto(pageUrl, { waitUntil: 'domcontentloaded' });
    const tagSelector = `#tags-list [data-tag-id="${sampleTagId}"]`;
    await page.waitForSelector(tagSelector, { timeout: 30000 });

    const api = await page.evaluate(async ({ tagId }) => {
        const tags = await fetch('/api/tags').then((response) => response.json());
        const tag = tags.find((item) => Number(item.id) === tagId);
        const filtered = await fetch(`/api/tags/${tagId}/files`).then(
            (response) => response.json()
        );
        return {
            tagPresent: Boolean(tag),
            tagFileCount: tag ? Number(tag.file_count) : 0,
            filterTotal: Number(filtered.total || 0),
            filterFilesLength: Array.isArray(filtered.files) ? filtered.files.length : 0,
            apiTagCount: Array.isArray(tags) ? tags.length : 0,
        };
    }, { tagId: sampleTagId });
    if (
        !api.tagPresent
        || api.tagFileCount !== expectedFiles
        || api.filterTotal !== expectedFiles
        || api.filterFilesLength !== expectedFiles
    ) {
        throw new Error('Places365 tag API numeric counts do not match the database audit');
    }

    await page.locator(tagSelector).evaluate((element) => element.click());
    await page.waitForFunction(
        ({ expected }) => (
            typeof Sidebar !== 'undefined'
            && Sidebar._allCustomViewFiles.length === expected
        ),
        { expected: expectedFiles },
        { timeout: 30000 }
    );
    await page.waitForTimeout(500);
    const dom = await page.evaluate(({ tagId }) => ({
        activeTagCount: document.querySelectorAll(
            `#tags-list [data-tag-id="${tagId}"].active`
        ).length,
        filteredFiles: Sidebar._allCustomViewFiles.length,
        renderedCards: document.querySelectorAll('#gallery-grid .thumb-item').length,
    }), { tagId: sampleTagId });
    if (dom.activeTagCount !== 1 || dom.filteredFiles !== expectedFiles) {
        throw new Error('Places365 DOM filter did not activate the audited scene tag');
    }
    return {
        api_tag_count: api.apiTagCount,
        api_sample_file_count: api.tagFileCount,
        api_filter_total: api.filterTotal,
        api_filter_files_length: api.filterFilesLength,
        dom_active_tag_count: dom.activeTagCount,
        dom_filtered_files: dom.filteredFiles,
        dom_rendered_cards: dom.renderedCards,
        blocked_media_requests: blockedRequests,
        successful_media_responses: successfulMediaResponses,
    };
}
