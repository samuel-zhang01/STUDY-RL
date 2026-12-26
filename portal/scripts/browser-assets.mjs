import fs from 'node:fs';
import path from 'node:path';
import {build} from 'esbuild';
import postcss from 'postcss';

// Astryx renders only at build time. Include classes inside the HTML templates
// as well as the initial navigation. Keep resets, theme rules, keyframes and
// any selector that doesn't require an unused, generated StyleX class.
export function shellStyles(css, html) {
  const classes = new Set([...html.matchAll(/\bclass="([^"]+)"/g)]
    .flatMap(([, value]) => value.split(/\s+/)));
  const sheet = postcss.parse(css);
  sheet.walkAtRules('layer', layer => {
    if (layer.params !== 'astryx-base') return;
    layer.walkRules(rule => {
      const unused = rule.selectors.every(selector => {
        const match = selector.match(/^\.(x[a-z0-9]+)(?=[ .:#\[>+~]|$)/);
        return match && !classes.has(match[1]);
      });
      if (unused) rule.remove();
    });
  });
  return sheet.toString();
}

export async function buildBrowserAssets(root, out) {
  const options = {absWorkingDir:root, bundle:true, minify:true, charset:'utf8', target:'es2022'};
  const experiments = ['plots', 'statistics', 'animations'];
  await build({
    ...options,
    entryPoints:['app', ...experiments].map(name => 'src/' + name + '.js'),
    outdir:out, format:'esm',
    // Lazy modules keep stable URLs for readers who leave a tab open during a release.
    external:['./vendor/*', ...experiments.map(name => './' + name + '.js')],
  });
  // An earlier app.js can still be fetching its module graph when a release
  // switches. Keep those public entry points without importing them on startup.
  const legacyModules = [
    'llm-lab', 'notebooks', 'plot-model', 'progress-store', 'reader', 'review',
    'review-content', 'review-model', 'state', 'statistics-model',
  ];
  for (const name of legacyModules) {
    fs.copyFileSync(path.join(root, 'src', name + '.js'), path.join(out, name + '.js'));
  }
  await build({
    ...options, entryPoints:['src/chart-library.js'], format:'iife', globalName:'echarts',
    outfile:path.join(out, 'vendor/echarts/echarts.min.js'),
  });

  const modules = path.join(root, 'node_modules');
  function copy(name, file, filter) {
    fs.cpSync(path.join(modules, name, 'dist', file), path.join(out, 'vendor', name, file),
      {recursive:true, filter});
  }
  copy('katex', 'katex.min.css');
  copy('katex', 'fonts');
  copy('mermaid', 'mermaid.esm.min.mjs');
  copy('mermaid', 'chunks/mermaid.esm.min', file => !file.endsWith('.map'));

  const packages = ['mermaid', 'katex', 'echarts'].map(name => {
    for (const file of name === 'echarts' ? ['LICENSE', 'NOTICE'] : ['LICENSE']) {
      fs.copyFileSync(path.join(modules, name, file), path.join(out, 'vendor', name, file));
    }
    const {version, license, homepage} = JSON.parse(fs.readFileSync(path.join(modules, name, 'package.json')));
    return {name, version, license, homepage};
  });
  fs.writeFileSync(path.join(out, 'vendor/packages.json'), JSON.stringify(packages, null, 2));
}
