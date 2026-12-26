import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {gzipSync} from 'node:zlib';
import {parseHTML} from 'linkedom';

const vendor = path.resolve(import.meta.dirname, '../dist/vendor');

test('the page embeds the same catalog that older tabs can fetch separately', () => {
  const read = name => fs.readFileSync(path.join(vendor, '..', name), 'utf8');
  const {document} = parseHTML(read('index.html'));
  const catalog = document.querySelector('script#course-catalog[type="application/json"]');
  assert.ok(catalog);
  assert.ok(!catalog.textContent.includes('<'));
  assert.deepEqual(JSON.parse(catalog.textContent), JSON.parse(read('catalog.json')));
});

test('the release ships one local Mermaid runtime and styles, fonts and licences for the reader', () => {
  for (const name of ['mermaid/mermaid.esm.min.mjs', 'katex/katex.min.css', 'katex/fonts/KaTeX_Main-Regular.woff2',
    'mermaid/LICENSE', 'katex/LICENSE', 'echarts/LICENSE', 'echarts/NOTICE']) {
    assert.ok(fs.statSync(path.join(vendor, name)).size > 0, name);
  }
  let bytes = 0;
  for (const entry of fs.readdirSync(vendor, {recursive:true, withFileTypes:true})) {
    if (entry.isFile()) bytes += fs.statSync(path.join(entry.parentPath, entry.name)).size;
  }
  assert.ok(bytes < 10 * 1024 * 1024, 'Vendor directory grew to ' + bytes + ' bytes');
});

test('compressed styles and the optional plotting library stay within their transfer budgets', () => {
  for (const [file, limit] of [['astryx/companion.css', 20_000], ['echarts/echarts.min.js', 260_000]]) {
    const size = gzipSync(fs.readFileSync(path.join(vendor, file))).length;
    assert.ok(size <= limit, file + ' uses ' + size + ' compressed bytes');
  }
});

test('the downloadable dependency lock matches the one used for the build', () => {
  const read = file => fs.readFileSync(new URL(file, import.meta.url));
  assert.ok(read('../dist/assets/portal/package-lock.json').equals(read('../package-lock.json')),
    'Published dependency versions differ from the build. Prepare fresh content.');
});
