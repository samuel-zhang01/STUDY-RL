import path from 'node:path';
import {chromium} from 'playwright';
import {diagramOptions} from '../src/diagrams.js';

// Use an isolated, offline renderer. Only the local, pinned Mermaid runtime
// executes. Course text is always passed to the page as data.
export async function withDiagramRenderer(root, writeDocuments) {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({serviceWorkers:'block'});
    await page.route('**/*', route => route.abort());
    await page.addScriptTag({path:path.join(root, 'node_modules/mermaid/dist/mermaid.min.js')});
    await page.evaluate(options => mermaid.initialize(options), diagramOptions);
    let count = 0;
    async function renderDiagram(source) {
      const id = 'mermaid-' + (++count);
      return page.evaluate(async ({id, source}) => {
        const {svg} = await mermaid.render(id, source);
        const drawing = new DOMParser().parseFromString(svg, 'image/svg+xml');
        if (drawing.documentElement.localName !== 'svg' ||
            drawing.querySelector('parsererror,script,iframe,object,embed,image')) {
          throw new Error('Invalid or unsupported diagram: ' + id);
        }
        for (const node of drawing.querySelectorAll('*')) {
          for (const attribute of node.attributes) {
            if (/^on/i.test(attribute.name) ||
                (attribute.localName === 'href' && !attribute.value.startsWith('#'))) {
              throw new Error('Unsupported diagram attribute: ' + attribute.name);
            }
          }
        }
        return svg;
      }, {id, source});
    }
    await writeDocuments(renderDiagram);
    console.log('Pre-rendered ' + count + ' course diagrams.');
  } finally {
    await browser.close();
  }
}
