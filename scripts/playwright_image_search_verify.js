// PURPOSE: Verify a hidden-upload image self-search through API and DOM numbers only.
// WHEN: The prepare script and CLI upload have completed for the current RTX test profile.
// MAINTAIN: Validate ordering, self-match, counters, and media-response isolation.
// DO NOT: Read paths, names, pixels, labels, screenshots, or binary response bodies.
async (page) => {
    await page.waitForFunction(() => Boolean(window.__SEARCH_RESPONSE), null, { timeout: 120000 });
    const result = await page.evaluate(() => ({
        expectedId: Number(window.__SEARCH_EXPECTED_ID || 0),
        response: window.__SEARCH_RESPONSE,
        blockedMedia: Number(window.__SEARCH_BLOCKED_MEDIA || 0),
        successfulMedia: Number(window.__SEARCH_SUCCESSFUL_MEDIA || 0),
        pageErrors: Number(window.__SEARCH_PAGE_ERRORS || 0),
    }));
    const payload = result.response.body || {};
    const files = Array.isArray(payload.files) ? payload.files : [];
    const similarities = files.map((item) => Number(item.similarity || 0));
    if (
        result.response.status !== 200
        || !result.expectedId
        || !files.length
        || Number(files[0].id) !== result.expectedId
        || similarities[0] < 99
        || similarities.some((value, index) => index && value > similarities[index - 1])
    ) {
        throw new Error('image search API self-match or ordering failed');
    }
    await page.waitForFunction((count) => (
        document.querySelectorAll('#gallery-grid .thumb-item').length === count
    ), files.length, { timeout: 30000 });
    const dom = await page.evaluate(() => {
        const cards = Array.from(document.querySelectorAll('#gallery-grid .thumb-item'));
        const domSimilarities = cards.map((card) => Number(
            (card.querySelector('.thumb-sim-badge')?.textContent || '0').replace('%', '')
        ));
        return {
            count: cards.length,
            firstId: Number(cards[0]?.dataset.fileId || 0),
            similarities: domSimilarities,
            searchActive: App.state.searchActive === true,
            searchTypeImage: App.state.searchType === 'image',
        };
    });
    if (
        dom.count !== files.length
        || dom.firstId !== result.expectedId
        || dom.similarities[0] < 99
        || dom.similarities.some((value, index) => index && value > dom.similarities[index - 1])
        || !dom.searchActive
        || !dom.searchTypeImage
        || result.successfulMedia !== 0
        || result.pageErrors !== 0
    ) {
        throw new Error('image search DOM acceptance failed');
    }
    return {
        query_file_id: result.expectedId,
        api_results: files.length,
        api_first_similarity: similarities[0],
        dom_results: dom.count,
        dom_first_similarity: dom.similarities[0],
        blocked_media_requests: result.blockedMedia,
        successful_media_responses: result.successfulMedia,
        page_errors: result.pageErrors,
    };
}
