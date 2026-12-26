import {esc, intro, pad} from './view.js';

const categories = [
  ['resources','Guides & practical labs'], ['research','Research dossiers'],
  ['code','Source code'], ['maintenance','Course notes'],
];
const courseNotes = new Set([
  'docs/LEARNER_REVIEW.md', 'docs/RELEASE_REVIEW.md', 'docs/WEEK_BUNDLE_SPEC.md',
  'docs/INDEX.md', 'portal/README.md',
]);
const material = {lecture:'Full lesson', reading:'Further reading', workbook:'Workbook'};

export function documentTitle(doc, weeks) {
  const match = doc.path.match(/^week-(\d+)-/);
  const week = match && weeks.find(w => w.number === Number(match[1]));
  if (!week || doc.kind === 'code') return doc.title.replace(/^STUDY-RL\s*[—–-]?\s*/, '').replace(/^# /, '');
  const title = `Week ${pad(week.number)} · ${week.title}`;
  return doc.kind === 'guide' ? title : title + ' · ' + material[doc.kind];
}

function inCollection(doc, category, folder) {
  if (folder) return doc.path.startsWith(folder);
  if (category === 'research') return doc.path.startsWith('research/');
  if (category === 'code') return doc.kind === 'code';
  if (category === 'maintenance') return courseNotes.has(doc.path);
  return doc.kind === 'resource' && !courseNotes.has(doc.path)
    && doc.path !== 'docs/PROGRESS.md' && doc.path !== 'study-lab/README.md';
}

function label(doc) {
  if (doc.kind === 'code') return 'Source · Python';
  if (doc.path.startsWith('research/')) return 'Research dossier';
  if (doc.path.startsWith('llm-lab/')) return 'Practical LLM lab';
  return 'Course resource';
}

function card({doc, title}) {
  const detail = doc.kind === 'code' ? doc.path : `${Math.max(1, Math.round(doc.words/220))} min reading · Open resource →`;
  return `<a class="resource-card" href="${esc(doc.route)}"><p class="eyebrow">${label(doc)}</p><h3>${esc(title)}</h3><p>${esc(detail)}</p></a>`;
}

export function mountLibrary(host, catalog, params) {
  const category = params.get('category') || 'resources';
  const requested = params.get('folder');
  const folder = requested && requested.replace(/\/$/, '') + '/';
  const collection = catalog.documents
    .filter(doc => inCollection(doc, category, folder))
    .map(doc => {
      const title = documentTitle(doc, catalog.weeks);
      return {doc, title, search:(title + ' ' + doc.path).toLowerCase()};
    });

  const heading = intro(folder ? 'Inspect the project.' : 'One library. All the supporting material.',
    'Find notation, practical LLM lessons, primary-source dossiers and project code. The weekly lesson reader keeps the main learning sequence together.',
    'The resource library');
  const links = categories.map(([key, title]) =>
    `<a class="filter-chip" aria-current="${category===key && !folder}" href="#/library?category=${key}">${title}</a>`);
  host.innerHTML = heading + `<div class="filter-row">${links.join('')}</div>
    <label class="sr-only" for="library-query">Filter resources</label>
    <input class="library-search" id="library-query" placeholder="Filter this collection…">
    <div class="library-grid" id="resource-results"></div>`;
  const input = host.querySelector('#library-query');
  const results = host.querySelector('#resource-results');
  function filter() {
    const query = input.value.toLowerCase();
    results.innerHTML = collection.filter(row => row.search.includes(query)).map(card).join('')
      || '<div class="empty-state"><h2>No matching resources.</h2><p>Try a shorter term or search the whole course.</p></div>';
  }
  input.value = params.get('query') || '';
  input.addEventListener('input', filter);
  filter();
}
