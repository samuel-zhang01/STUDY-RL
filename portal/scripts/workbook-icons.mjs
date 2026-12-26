import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {Resvg} from '@resvg/resvg-js';

// ICO permits a PNG image for each directory entry. Supply native resolutions
// so the browser can choose a pixel-sized image for its chrome.
function iconDirectory(frames) {
  const header = Buffer.alloc(6 + frames.length * 16);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(frames.length, 4);
  let offset = header.length;
  frames.forEach(({size, png}, index) => {
    const entry = 6 + index * 16;
    header[entry] = size;
    header[entry + 1] = size;
    header.writeUInt16LE(1, entry + 4);
    header.writeUInt16LE(32, entry + 6);
    header.writeUInt32LE(png.length, entry + 8);
    header.writeUInt32LE(offset, entry + 12);
    offset += png.length;
  });
  return Buffer.concat([header, ...frames.map(frame => frame.png)]);
}

export function buildWorkbookIcons(root, out) {
  const svg = fs.readFileSync(path.join(root, 'src/icon.svg'));
  fs.writeFileSync(path.join(out, 'icon.svg'), svg);
  const version = createHash('sha256').update(svg).digest('hex').slice(0, 12);
  const raster = size => new Resvg(svg, {fitTo:{mode:'width', value:size}}).render().asPng();
  fs.writeFileSync(path.join(out, 'favicon.ico'), iconDirectory(
    [16, 32, 48].map(size => ({size, png:raster(size)}))
  ));
  fs.writeFileSync(path.join(out, 'apple-touch-icon.png'), raster(180));
  const url = 'icon.svg?v=' + version;
  return {
    'brand-icon':`<img src="${url}" width="32" height="32" alt="">`,
    icons:[
      `<link rel="icon" type="image/x-icon" sizes="16x16 32x32 48x48" href="favicon.ico?v=${version}">`,
      `<link rel="icon" type="image/svg+xml" sizes="any" href="${url}">`,
      `<link rel="apple-touch-icon" sizes="180x180" href="apple-touch-icon.png?v=${version}">`,
    ].join('\n'),
  };
}
