/**
 * Run with node tests/benchmark.mjs http://127.0.0.1:8767/ [second URL].
 * Install Chromium with npx playwright install chromium first. Use identical
 * HTTP compression for both builds. Alternate fresh contexts to reduce drift.
 */
import assert from 'node:assert/strict';
import {chromium} from 'playwright';

const bases = process.argv.slice(2);
const runs = Number(process.env.RUNS || 5);
assert.ok(bases.length && Number.isInteger(runs) && runs > 0, 'Supply a server URL and a positive RUNS count');
const routes = [
  ['home', '#main h1'],
  ['lesson/09?view=lecture', '#article .katex-display'],
  // Mermaid inserts an empty SVG before it fetches the layout engine.
  // Both readers enable zoom once the finished diagram is in the article.
  ['lesson/09?view=guide', '#article .mermaid + .figure-zoom'],
  ['labs?experiment=bandits', '[data-chart="1"] svg'],
];

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2) return sorted[middle];
  return (sorted[middle - 1] + sorted[middle]) / 2;
}

async function sample(browser, base, route, selector) {
  const context = await browser.newContext({viewport:{width:390, height:844}, reducedMotion:'reduce'});
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (response.status() >= 400) errors.push(response.status() + ' ' + response.url());
    });
    const session = await context.newCDPSession(page);
    await session.send('Network.enable');
    await session.send('Network.emulateNetworkConditions', {
      offline:false, latency:70, downloadThroughput:10_000_000/8, uploadThroughput:2_000_000/8,
    });
    await session.send('Emulation.setCPUThrottlingRate', {rate:4});
    await page.addInitScript(target => {
      performance.setResourceTimingBufferSize(1000);
      function markWhenPainted(selector, name) {
        const observer = new MutationObserver(() => {
          if (!document.querySelector(selector)) return;
          observer.disconnect();
          requestAnimationFrame(() => requestAnimationFrame(() => performance.mark(name)));
        });
        observer.observe(document, {childList:true, subtree:true});
      }
      markWhenPainted(target, 'route-ready');
      document.addEventListener('click', event => {
        if (!event.target.closest('#search-button')) return;
        performance.mark('search-start');
        markWhenPainted('.search-result', 'search-ready');
      }, {capture:true});
    }, selector);
    await page.goto(new URL('#/' + route, base).href);
    await page.waitForFunction(() => performance.getEntriesByName('route-ready').length);
    await page.evaluate(async () => { await document.fonts.ready; });
    await page.waitForLoadState('networkidle');
    assert.deepEqual(errors, []);
    const metrics = await page.evaluate(() => {
      const resources = [...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')]
        .filter(entry => entry.name.startsWith(location.origin + '/'));
      return {
        readyMs:Math.round(performance.getEntriesByName('route-ready')[0].startTime),
        requests:resources.length,
        bodyBytes:resources.reduce((total, entry) => total + entry.encodedBodySize, 0),
      };
    });
    if (route === 'home') {
      await page.locator('#search-button').click();
      await page.locator('#search-input').fill('Bellman');
      await page.waitForFunction(() => performance.getEntriesByName('search-ready').length);
      metrics.firstSearchMs = await page.evaluate(() =>
        Math.round(performance.measure('open-search', 'search-start', 'search-ready').duration));
      const timings = await page.evaluate(() => {
        const input = document.querySelector('#search-input');
        const queries = ['p', 'pp', 'ppo', 'ppo clip', 'importance sampling', 'negative advantage', 'δ', 'no-such-word'];
        const times = [];
        for (let i = 0; i < 40; i++) {
          input.value = queries[i % queries.length];
          const start = performance.now();
          input.dispatchEvent(new Event('input', {bubbles:true}));
          times.push(performance.now() - start);
        }
        return times;
      });
      metrics.searchMs = Number(median(timings).toFixed(2));
    }
    assert.deepEqual(errors, []);
    return metrics;
  } finally {
    await context.close();
  }
}

const browser = await chromium.launch();
try {
  console.log(JSON.stringify({chromium:browser.version(), runs, viewport:'390x844', cpuSlowdown:4, latencyMs:70, mbps:10}));
  for (const [route, selector] of routes) {
    const records = new Map(bases.map(base => [base, []]));
    for (let i = 0; i < runs; i++) {
      for (const base of i % 2 ? bases.toReversed() : bases) {
        records.get(base).push(await sample(browser, base, route, selector));
      }
    }
    for (const [base, samples] of records) {
      const summary = {};
      for (const key of Object.keys(samples[0])) summary[key] = median(samples.map(row => row[key]));
      console.log(JSON.stringify({base, route, median:summary, samples}));
    }
  }
} finally {
  await browser.close();
}
