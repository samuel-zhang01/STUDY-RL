import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import {parseHTML} from 'linkedom';

test('the browser and touch icons use the published workbook mark at their declared sizes', () => {
  const asset = name => fs.readFileSync(new URL('../dist/' + name, import.meta.url));
  const document = parseHTML(asset('index.html').toString()).document;
  const icons = [...document.querySelectorAll('link[rel="icon"],link[rel="apple-touch-icon"]')];
  assert.equal(icons.length, 3);
  for (const link of icons) assert.ok(asset(link.getAttribute('href').split('?')[0]).length > 0);
  assert.equal(document.querySelector('.brand img').getAttribute('src'), icons.find(i=>i.type==='image/svg+xml').getAttribute('href'));

  const file = asset('favicon.ico');
  const count = file.readUInt16LE(4);
  assert.equal(file.readUInt16LE(2), 1);
  assert.equal(count, 3);
  for (const [index, size] of [16,32,48].entries()) {
    const entry = 6 + 16 * index;
    assert.equal(file[entry], size);
    assert.equal(file[entry+1], size);
    const offset = file.readUInt32LE(entry+12);
    const frame = file.subarray(offset, offset+file.readUInt32LE(entry+8));
    assert.equal(frame.subarray(1,4).toString(), 'PNG');
    assert.deepEqual([frame.readUInt32BE(16),frame.readUInt32BE(20)], [size,size]);
  }
  const touch = asset('apple-touch-icon.png');
  assert.deepEqual([touch.readUInt32BE(16),touch.readUInt32BE(20)], [180,180]);
});
