/**
 * Release checks for a local portal built with --prerender. Intercept only
 * local test requests. Use fresh browsing contexts and synthetic progress.
 */
import assert from 'node:assert/strict';
import {after, before, test} from 'node:test';
import {chromium} from 'playwright';

const base = process.env.PORTAL_TEST_URL || 'http://127.0.0.1:8767/';
const origin = new URL(base);
assert.ok(['127.0.0.1', 'localhost'].includes(origin.hostname));
let browser;

before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function open(t, route) {
  const page = await browser.newPage({viewport:{width:390, height:844}, reducedMotion:'reduce'});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  await page.goto(new URL('#/' + route, base).href);
  await page.locator('#main h1').first().waitFor();
  await page.waitForLoadState('networkidle');
  return page;
}

async function holdRequests(page, pattern) {
  const first = Promise.withResolvers();
  const gate = Promise.withResolvers();
  let count = 0;
  await page.route(pattern, async route => {
    count++;
    first.resolve();
    await gate.promise;
    await route.continue();
  });
  return {first:first.promise, release:gate.resolve, count:() => count};
}

test('a cold study desk uses a small request budget without starting experiments or search', async t => {
  const page = await open(t, 'home');
  const resources = await page.evaluate(() => [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')]
    .map(entry => ({path:new URL(entry.name).pathname, bytes:entry.decodedBodySize})));
  assert.equal(resources.filter(r => r.path.endsWith('/catalog.json')).length, 0);
  assert.ok(resources.length <= 10, 'Home requested ' + resources.length + ' resources');
  assert.ok(resources.reduce((total, r) => total + r.bytes, 0) < 680_000);
  assert.ok(!resources.some(r => /search\.json|\/assets\/study-lab|mermaid|echarts|\/plots\.js/.test(r.path)));
});

test('a guide shows a zoomable diagram without fetching the diagram engine', async t => {
  const page = await open(t, 'lesson/09?view=guide');
  await page.locator('.mermaid svg').first().waitFor();
  assert.equal(await page.evaluate(() => performance.getEntriesByType('resource')
    .some(resource => resource.name.includes('/vendor/mermaid/'))), false);
  await page.locator('.mermaid + .figure-zoom').first().click();
  const preview = page.locator('.figure-dialog img');
  await preview.waitFor();
  await preview.evaluate(image => image.decode());
  await page.keyboard.press('Escape');
  await page.locator('.figure-dialog').waitFor({state:'detached'});
});

test('reopening search while it loads shares one request and uses the latest query', async t => {
  const page = await open(t, 'home');
  const requests = await holdRequests(page, '**/search.json');
  await page.locator('#search-button').click();
  await requests.first;
  await page.keyboard.press('Escape');
  await page.locator('#search-button').click();
  await page.locator('#search-input').fill('negative advantage');
  requests.release();
  await page.locator('.search-result').first().waitFor();
  assert.equal(requests.count(), 1);
  assert.ok(await page.locator('.search-result').count() <= 24);
});

test('two visits during a pending lesson fetch share the response and keep the latest view', async t => {
  const page = await open(t, 'home');
  const requests = await holdRequests(page, '**/content/*-notes.json');
  await page.goto(base + '#/lesson/09?view=lecture');
  await requests.first;
  await page.goto(base + '#/downloads');
  await page.locator('#download-week').waitFor({state:'attached'});
  await page.goto(base + '#/lesson/09?view=lecture');
  await page.locator('#main .loading').waitFor();
  requests.release();
  await page.locator('#article .katex-display').first().waitFor();
  assert.equal(requests.count(), 1);
  assert.equal(await page.locator('#lesson-material').inputValue(), 'lecture');
});

test('failed lesson requests can be retried', async t => {
  const page = await open(t, 'home');
  await page.route('**/content/*-notes.json', route => route.fulfill({status:503}), {times:1});
  await page.goto(base + '#/lesson/09?view=lecture');
  await page.locator('.error-panel').waitFor();
  await page.goto(base + '#/home');
  await page.locator('.error-panel').waitFor({state:'detached'});
  await page.goto(base + '#/lesson/09?view=lecture');
  await page.locator('#article .katex-display').first().waitFor();
});

test('resizing a long lecture batches layout work and keeps every overflowing equation keyboard accessible', async t => {
  const page = await open(t, 'lesson/12?view=lecture');
  await page.locator('.katex-display').first().waitFor();
  await page.evaluate(async () => { await document.fonts.ready; });
  const session = await page.context().newCDPSession(page);
  await session.send('Performance.enable');
  async function layouts() {
    const {metrics} = await session.send('Performance.getMetrics');
    return metrics.find(metric => metric.name === 'LayoutCount').value;
  }
  for (const size of ['130', '90']) {
    const before = await layouts();
    const {overflows, incorrect} = await page.evaluate(async value => {
      const control = document.querySelector('[data-reading-size]');
      control.value = value;
      control.dispatchEvent(new Event('change', {bubbles:true}));
      // Allow a resize notification, its animation frame, and follow-up layout.
      for (let frame = 0; frame < 6; frame++) await new Promise(requestAnimationFrame);
      const math = [...document.querySelectorAll('#article .katex-display, #article .math.inline')];
      const overflow = node => node.scrollWidth > node.clientWidth + 1;
      const incorrect = math.filter(node => {
        const accessible = node.tabIndex === 0 && node.getAttribute('role') === 'region';
        return overflow(node) !== accessible;
      });
      return {overflows:math.filter(overflow).length, incorrect:incorrect.length};
    }, size);
    assert.ok(overflows > 0);
    assert.equal(incorrect, 0);
    const count = await layouts() - before;
    assert.ok(count <= 8, 'Changing reading size triggered ' + count + ' layouts');
  }
});

async function waitForReflow(page) {
  await page.waitForFunction(() => {
    const label = document.querySelector('.mermaid foreignObject');
    return label && Number(label.getAttribute('height')) > 1;
  });
}

async function clipFirstDiagram(route) {
  const response = await route.fetch();
  const doc = await response.json();
  doc.html = doc.html.replace(/(<foreignObject [^>]*height=")[^"]+/, (_, prefix) => prefix + '1');
  await route.fulfill({response, json:doc});
}

test('a clipped pre-rendered label triggers local reflow and leaves one working zoom control', async t => {
  const page = await open(t, 'home');
  await page.route('**/content/*-teaching-guide.json', clipFirstDiagram);
  const runtime = page.waitForRequest('**/vendor/mermaid/mermaid.esm.min.mjs');
  await page.goto(base + '#/lesson/09?view=guide');
  await runtime;
  await page.locator('.mermaid + .figure-zoom').waitFor();
  await waitForReflow(page);
  assert.equal(await page.locator('.mermaid ~ .figure-zoom').count(), 1);
});

test('the shared teaching model remains available without an extra script request', async t => {
  const page = await open(t, 'home');
  const api = await page.evaluate(() => Object.keys(globalThis.RL || {}).sort());
  assert.deepEqual(api, ['delivery', 'ppo', 'support', 'td']);
});

test('navigating away during a lazy load never mounts the old experiment', async t => {
  const page = await open(t, 'home');
  const requests = await holdRequests(page, '**/plots.js');
  await page.goto(base + '#/labs?experiment=bandits');
  await requests.first;
  await page.goto(base + '#/labs?experiment=timeline');
  await page.locator('.animation-stage').waitFor();
  const completed = page.waitForEvent('requestfinished', req => req.url().endsWith('/plots.js'));
  requests.release();
  await completed;
  await page.waitForLoadState('networkidle');
  assert.equal(await page.locator('.plot-instrument').count(), 0);
  assert.equal(await page.locator('.animation-stage').count(), 1);
  assert.ok(!await page.evaluate(() => performance.getEntriesByType('resource').some(r => r.name.includes('/echarts/'))));
  await page.goto(base + '#/labs?experiment=bandits');
  await page.locator('[data-chart="1"] svg').waitFor();
});

test('a reader left open on the prior release can run Mermaid over the new guide without replacing its SVG', async t => {
  const page = await open(t, 'lesson/09?view=guide');
  await page.locator('.mermaid + .figure-zoom').waitFor();
  const unchanged = await page.evaluate(async () => {
    const {default:mermaid} = await import('./vendor/mermaid/mermaid.esm.min.mjs');
    mermaid.initialize({startOnLoad:false, securityLevel:'strict'});
    // The preceding reader always ran Mermaid over every diagram in a lesson.
    const original = document.querySelector('.mermaid svg');
    await mermaid.run({nodes:[...document.querySelectorAll('pre.mermaid')]});
    return original.isConnected;
  });
  assert.equal(unchanged, true);
});

test('a failed diagram engine download preserves the pre-rendered figure and explanation', async t => {
  const page = await open(t, 'home');
  await page.route('**/content/*-teaching-guide.json', clipFirstDiagram);
  await page.route('**/vendor/mermaid/mermaid.esm.min.mjs', route => route.abort());
  await page.goto(base + '#/lesson/09?view=guide');
  await page.locator('#toast').filter({hasText:'diagram'}).waitFor();
  assert.equal(await page.locator('.mermaid svg.flowchart').count(), 1);
  assert.equal(await page.locator('.mermaid + .figure-zoom').count(), 1);
  assert.match(await page.locator('#article').innerText(), /Read the diagram/);
});

test('a mixed page reflows only the clipped figure and keeps one zoom control per diagram', async t => {
  const page = await open(t, 'home');
  await page.route('**/content/concept-atlas.json', clipFirstDiagram);
  await page.goto(base + '#/atlas');
  await waitForReflow(page);
  const figures = page.locator('.mermaid');
  const count = await figures.count();
  assert.ok(count > 1);
  assert.equal(await page.locator('.mermaid + .figure-zoom').count(), count);
  assert.equal(await page.locator('.figure-zoom + .figure-zoom').count(), 0);
  for (const index of [0, 1]) {
    await page.locator('.mermaid + .figure-zoom').nth(index).click();
    const modal = page.locator('.figure-dialog');
    assert.equal(await modal.count(), 1);
    await modal.locator('img').evaluate(image => image.decode());
    await page.keyboard.press('Escape');
    await modal.waitFor({state:'detached'});
  }
});

test('a previous tab can finish loading its styles and JavaScript modules across deployment', async t => {
  const page = await open(t, 'home');
  const ready = await page.evaluate(async () => {
    const styles = ['style', 'plots', 'reader', 'review', 'workbook', 'companion', 'reader-companion', 'companion-labs'];
    for (const name of styles) {
      const response = await fetch(name + '.css');
      if (!response.ok) throw new Error('Missing stylesheet for active tabs: ' + name);
    }
    const modules = await Promise.all([
      import('./llm-lab.js'), import('./state.js'), import('./progress-store.js'), import('./reader.js'),
      import('./review.js'), import('./review-model.js'), import('./notebooks.js'), import('./plots.js'),
      import('./statistics.js'), import('./animations.js'),
    ]);
    return ['openLabReading', 'searchDocuments', 'createProgressStore', 'mountReader', 'mountReview',
      'reviewStats', 'notebookLinks', 'PLOTS', 'STATISTICS_LABS', 'animations']
      .every((name, index) => name in modules[index]);
  });
  assert.ok(ready);
});

test('leaving a guide during diagram fallback keeps the next lesson intact', async t => {
  const page = await open(t, 'home');
  await page.route('**/content/*-teaching-guide.json', clipFirstDiagram, {times:1});
  const runtime = await holdRequests(page, '**/vendor/mermaid/mermaid.esm.min.mjs');
  await page.goto(base + '#/lesson/09?view=guide');
  await runtime.first;
  await page.goto(base + '#/lesson/08?view=guide');
  await page.locator('.mermaid + .figure-zoom').first().waitFor();
  const completed = page.waitForEvent('requestfinished', req => req.url().endsWith('/mermaid.esm.min.mjs'));
  runtime.release();
  await completed;
  await page.waitForLoadState('networkidle');
  assert.match(await page.locator('#breadcrumbs').innerText(), /Week 08/);
  assert.equal(await page.locator('.mermaid + .figure-zoom').count(), await page.locator('.mermaid').count());
  assert.equal(await page.locator('.figure-zoom + .figure-zoom, .figure-dialog').count(), 0);
});

test('a failed search retries when reopened and does not discard the pending query', async t => {
  const page = await open(t, 'home');
  await page.route('**/search.json', route => route.fulfill({status:503}), {times:1});
  await page.locator('#search-button').click();
  await page.locator('#search-input').fill('Bellman');
  await page.locator('#search-results').filter({hasText:'Search could not load'}).waitFor();
  await page.keyboard.press('Escape');
  await page.locator('#search-button').click();
  await page.locator('.search-result').first().waitFor();
  assert.equal(await page.locator('#search-input').inputValue(), 'Bellman');
});

test('first visit puts a short practice session on screen and keeps filters and all weeks available', async t => {
  const page = await open(t, 'review');
  const start = page.getByRole('button', {name:'Practise Week 1', exact:true});
  assert.equal(await start.count(), 1);
  const rect = await start.boundingBox();
  assert.ok(rect.y + rect.height <= page.viewportSize().height);
  await start.click();
  const cards = page.locator('[data-review-question]');
  assert.equal(await cards.count(), 3);
  assert.equal(await page.locator('[data-review-week]').inputValue(), '01');
  assert.ok(await cards.first().locator('h3').evaluate(el => document.activeElement === el));
  await page.locator('[data-review-filter]').selectOption('missed');
  assert.equal(await cards.count(), 0);
  assert.equal(await start.count(), 0);
  await page.locator('[data-review-all]').click();
  assert.equal(await page.locator('[data-review-week]').inputValue(), '');
  assert.equal(await cards.count(), 6);
  await page.locator('[data-review-page="next"]').click();
  assert.match(await page.locator('[data-review-queue-note]').innerText(), /7–12 of 78/);
});

test('workbook keeps the weekly ZIP visible and groups setup instructions with other downloads', async t => {
  const page = await open(t, 'lesson/09?view=workbook');
  const setup = page.locator('.notebook-options');
  const zip = page.locator('.notebook-bridge a[download][href$="week-09.zip"]');
  assert.ok(await zip.isVisible());
  assert.ok((await page.locator('.notebook-cell').first().boundingBox()).y < 690);
  assert.ok(!await setup.locator('a[download]').isVisible());
  await setup.locator('summary').click();
  assert.match(await setup.innerText(), /edit and run them in Jupyter/);
  assert.ok(await setup.locator('a[download]').isVisible());
  assert.ok(await zip.isVisible());
});

test('table of contents replaces the old target and never resumes an old scroll position', async t => {
  const page = await open(t, 'lesson/09?view=lecture&resume=1');
  const href = await page.locator('.toc a').first().getAttribute('href');
  assert.match(href, /^#\/lesson\/09\?view=lecture&section=.+/);
  await page.goto(base + href);
  const id = new URLSearchParams(href.split('?')[1]).get('section');
  await page.waitForFunction(target => document.activeElement.id === target, id);
});

test('long reading sessions retain older lessons offline with a bounded decoded working set', async t => {
  const page = await open(t, 'home');
  const session = await page.context().newCDPSession(page);
  async function heap() {
    await session.send('HeapProfiler.collectGarbage');
    return (await session.send('Runtime.getHeapUsage')).usedSize;
  }
  async function lecture(n) {
    const week = String(n).padStart(2, '0');
    await page.goto(base + '#/lesson/' + week + '?view=lecture');
    await page.locator('.lesson-heading .eyebrow').filter({hasText:'Week ' + week + ' of 26'}).waitFor();
    await page.locator('#article .katex').first().waitFor();
  }
  const start = await heap();
  for (let week = 1; week <= 26; week++) await lecture(week);
  await page.goto(base + '#/home');
  await page.locator('.companion-cover').waitFor();
  await page.waitForLoadState('networkidle');
  const growth = await heap() - start;
  await page.context().setOffline(true);
  await lecture(26);
  await lecture(1);
  await page.goBack();
  await page.locator('.lesson-heading .eyebrow').filter({hasText:'Week 26 of 26'}).waitFor();
  assert.ok(growth < 13_000_000, 'Retained ' + growth + ' additional JS heap bytes');
});

test('folder filters match full paths, escape the initial query and isolate maintenance entries', async t => {
  const page = await open(t, 'library?folder=week-09-ppo/project/&query=AGENT.py');
  const results = page.locator('#resource-results .resource-card');
  assert.equal(await results.count(), 1);
  assert.match(await results.first().innerText(), /week-09-ppo\/project\/agent.py/);
  await page.locator('#library-query').fill('');
  assert.ok(await results.count() > 1);
  for (const item of await results.allInnerTexts()) assert.match(item, /week-09-ppo\/project\//);
  const query = '"><b>literal</b>';
  await page.goto(base + '#/library?category=maintenance&query=' + encodeURIComponent(query));
  await page.waitForFunction(value => document.querySelector('#library-query')?.value === value, query);
  assert.equal(await page.locator('#resource-results b').count(), 0);
  await page.locator('#library-query').fill('');
  assert.equal(await results.count(), 5);
});
