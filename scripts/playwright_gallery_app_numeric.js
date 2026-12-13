// PURPOSE: Prove the final App loads real Photos_TEST counts without allowing media or external responses.
// WHEN: Run against final CLI, Docker, restart, and package-replay deployments on port 37423.
// MAINTAIN: Return numbers only and keep the fixed 3,977/3,967/51 acceptance contract.
// DO NOT: Screenshot, inspect labels or paths, mutate data, allow media, or contact external hosts.
async (page) => {
    let blockedMediaRequests = 0;
    let blockedExternalRequests = 0;
    let successfulMediaResponses = 0;
    let pageErrors = 0;
    page.on('pageerror', () => { pageErrors += 1; });
    page.on('response', (response) => {
        if (['image', 'media', 'font'].includes(response.request().resourceType())) {
            successfulMediaResponses += 1;
        }
    });
    await page.route('**/*', async (route) => {
        const request = route.request();
        const type = request.resourceType();
        const requestUrl = request.url();
        const isLocal = (
            requestUrl.startsWith('http://127.0.0.1:37423/')
            || requestUrl.startsWith('http://localhost:37423/')
        );
        if (['image', 'media', 'font'].includes(type)) {
            blockedMediaRequests += 1;
            await route.abort();
            return;
        }
        if (!isLocal) {
            blockedExternalRequests += 1;
            await route.abort();
            return;
        }
        await route.continue();
    });

    await page.goto('http://127.0.0.1:37423/', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => (
        document.querySelectorAll('.thumb-item').length > 0
        && (document.querySelector('#total-info')?.textContent || '').includes('3977')
    ), null, { timeout: 60000 });

    const result = await page.evaluate(async () => {
        const [stats, gallery, impact, persons] = await Promise.all([
            fetch('/api/gallery/stats').then((response) => response.json()),
            fetch('/api/gallery?page=1&per_page=50').then((response) => response.json()),
            fetch('/api/impact').then((response) => response.json()),
            fetch('/api/faces/persons?page=1&page_size=100').then((response) => response.json()),
        ]);
        return {
            stats,
            galleryTotal: Number(gallery.total || 0),
            galleryItems: Array.isArray(gallery.files) ? gallery.files.length : 0,
            impact: impact.dimensions || {},
            persons,
            domItems: document.querySelectorAll('.thumb-item').length,
            totalText: document.querySelector('#total-info')?.textContent || '',
        };
    });

    if (
        result.stats.total !== 3977
        || result.stats.by_type?.image !== 3967
        || result.galleryTotal !== 3977
        || result.galleryItems <= 0
        || result.domItems <= 0
        || !result.totalText.includes('3977')
        || result.persons.total !== 51
    ) {
        throw new Error('real Photos_TEST gallery counts are not visible');
    }
    for (const name of ['face', 'scene', 'search', 'tags_ram', 'tags_wd', 'thumbnail']) {
        const value = result.impact[name] || {};
        if (value.current !== 3967 || value.stale !== 0 || value.missing !== 0) {
            throw new Error(`${name} is not complete in the real impact API`);
        }
    }
    if (successfulMediaResponses !== 0 || pageErrors !== 0) {
        throw new Error('browser privacy or page-error acceptance failed');
    }
    const acceptance = {
        registered_files: result.galleryTotal,
        images: result.stats.by_type.image,
        people: result.persons.total,
        visible_items: result.domItems,
        blocked_media_requests: blockedMediaRequests,
        blocked_external_requests: blockedExternalRequests,
        successful_media_responses: successfulMediaResponses,
        page_errors: pageErrors,
    };
    await page.evaluate((value) => { window.__galleryAcceptance = value; }, acceptance);
    return acceptance;
}
