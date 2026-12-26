import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {build} from 'esbuild';
import {shellStyles} from './browser-assets.mjs';
import {buildWorkbookIcons} from './workbook-icons.mjs';

const require = createRequire(import.meta.url);

// Render navigation and the teaching figure at publication time. The browser
// gets semantic HTML and local CSS without downloading or hydrating React.
export async function buildWorkbookShell(root, out, catalog) {
  const stage = fs.mkdtempSync(path.join(root, 'generated/study-rl-shell-'));
  try {
    await renderShell(stage, root, out, catalog);
  } finally {
    fs.rmSync(stage, {recursive:true, force:true});
  }
}

async function renderShell(stage, root, out, catalog) {
  await build({
    entryPoints:[path.join(root, 'src/workbook-shell.jsx')], outdir:stage,
    entryNames:'workbook-shell', outExtension:{'.js':'.mjs'},
    bundle:true, platform:'node', format:'esm', packages:'external', minify:true,
    loader:{'.woff2':'file','.woff':'file'}, assetNames:'fonts/[name]-[hash]',
    plugins:[{name:'local-design-styles', setup(builder) {
      // The component reset belongs to the navigation island. Course prose,
      // mathematics, lists and dialogs keep their native browser semantics.
      const reset = require.resolve('@astryxdesign/core/reset.css');
      builder.onLoad({filter:/reset\.css$/}, args => {
        if (args.path !== reset) return;
        return {loader:'css', contents:'@scope ([data-astryx-theme]) {' + fs.readFileSync(reset, 'utf8') + '}'};
      });
      builder.onResolve({filter:/^@astryxdesign\/.*\.css$/}, args=>({path:require.resolve(args.path)}));
    }}],
  });
  const {shellMarkup} = await import(pathToFileURL(path.join(stage, 'workbook-shell.mjs')));
  let html = fs.readFileSync(path.join(root, 'src/index.html'), 'utf8');
  const trace = JSON.parse(fs.readFileSync(path.join(out, 'assets/llm-lab/results/rloo_training.json')));
  const group = trace.groups.find(g => g.round === 2 && g.id === 'add-05-11');
  const slots = {
    ...shellMarkup(group),
    ...buildWorkbookIcons(root, out),
    // Prevent course text from closing the non-executable JSON script.
    catalog:catalog.replaceAll('<', '\\u003c'),
  };
  for (const [key, markup] of Object.entries(slots)) {
    html = html.replaceAll('<!--workbook:'+key+'-->', () => markup);
  }
  // Keep the original cascade with the HTML, including during rollback.
  // Old HTML already in transit can still request the individual stylesheets.
  const sheets = ['style', 'plots', 'reader', 'review', 'workbook', 'companion', 'reader-companion', 'companion-labs'];
  const courseStyles = sheets.map(name => {
    const css = fs.readFileSync(path.join(root, 'src', name + '.css'), 'utf8');
    fs.writeFileSync(path.join(out, name + '.css'), css);
    return css;
  }).join('\n');
  html = html.replace('<!--workbook:course-styles-->', () => `<style>${courseStyles}</style>`);
  fs.writeFileSync(path.join(out, 'index.html'), html);
  const vendor = path.join(out, 'vendor/astryx');
  fs.mkdirSync(vendor, {recursive:true});
  const styles = fs.readFileSync(path.join(stage, 'workbook-shell.css'), 'utf8');
  fs.writeFileSync(path.join(vendor, 'companion.css'), shellStyles(styles, html));
  if (fs.existsSync(path.join(stage,'fonts'))) fs.cpSync(path.join(stage,'fonts'),path.join(vendor,'fonts'),{recursive:true});
  fs.copyFileSync(path.join(root,'node_modules/@astryxdesign/cli/LICENSE'),path.join(vendor,'LICENSE'));
  fs.copyFileSync(path.join(root,'node_modules/@astryxdesign/theme-neutral/fonts/figtree.LICENSE.txt'),path.join(vendor,'fonts/figtree-LICENSE.txt'));
  fs.copyFileSync(path.join(root,'node_modules/lucide-react/LICENSE'),path.join(vendor,'lucide-LICENSE'));
}
