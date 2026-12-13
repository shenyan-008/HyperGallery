// PURPOSE: Prepare a media-blocked image-search page for a hidden CLI upload.
// WHEN: Real RTX browser acceptance must keep the query path out of logs and code output.
// MAINTAIN: Store only response JSON and numeric counters in page globals.
// DO NOT: Screenshot, print paths, allow media responses, or mutate profile data.
async (page) => {
    let blockedMedia = 0;
    let successfulMedia = 0;
    let pageErrors = 0;

    const publishCounters = async () => {
        await page.evaluate(({ blocked, successful, errors }) => {
            window.__SEARCH_BLOCKED_MEDIA = blocked;
            window.__SEARCH_SUCCESSFUL_MEDIA = successful;
            window.__SEARCH_PAGE_ERRORS = errors;
        }, { blocked: blockedMedia, successful: successfulMedia, errors: pageErrors });
    };

    page.on('pageerror', () => {
        pageErrors += 1;
        publishCounters().catch(() => {});
    });
    page.on('response', async (response) => {
        if (['image', 'media', 'font'].includes(response.request().resourceType())) {
            successfulMedia += 1;
            publishCounters().catch(() => {});
        }
        const responsePath = response.url().replace(/^https?:\/\/[^/]+/, '').split('?')[0];
        if (responsePath === '/api/search/image' && response.request().method() === 'POST') {
            try {
                const payload = await response.json();
                await page.evaluate(({ status, body }) => {
                    window.__SEARCH_RESPONSE = { status, body };
                }, { status: response.status(), body: payload });
            } catch (_error) {
                await page.evaluate(() => { window.__SEARCH_RESPONSE = { status: 0, body: {} }; });
            }
        }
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
            publishCounters().catch(() => {});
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
    await page.locator('#image-search-file').evaluate((element) => {
        element.style.display = 'block';
        element.style.position = 'fixed';
        element.style.top = '0';
        element.style.left = '0';
        element.style.width = '1px';
        element.style.height = '1px';
        element.style.opacity = '0.01';
        element.style.zIndex = '2147483647';
    });
    await page.evaluate(() => { window.__SEARCH_RESPONSE = null; });
    await publishCounters();
    return { prepared: true };
}
