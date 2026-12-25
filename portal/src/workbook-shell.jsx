import {createElement as h} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import {Theme} from '@astryxdesign/core/theme';
import {themes, defaultThemeSlug} from './astryx-themes.js';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {Text} from '@astryxdesign/core/Text';
import {SideNavItem} from '@astryxdesign/core/SideNav';
import {
  ArrowUpToLine, BookOpenCheck, ChartColumn, ChevronLeft, ChevronRight, Compass, Cpu, Download, FlaskConical, History,
  ListTree, Menu, NotebookPen, PanelLeftClose, Route, Search, SquareChartGantt, X,
} from 'lucide-react';

const destinations = [
  ['start', 'Getting started', Compass],
  ['home', 'Study desk', NotebookPen],
  ['curriculum', 'Course map', ListTree],
  ['statistics', 'Statistical foundations', ChartColumn],
  ['labs', 'Experiments', FlaskConical],
  ['read/llm-lab-readme', 'LLM training lab', Cpu],
  ['downloads', 'Notebooks & downloads', Download],
  ['atlas', 'Visual explanations', Route],
  ['review', 'Revision queue', History],
  ['progress', 'Your progress', BookOpenCheck],
];

function icon(component) {
  return h(component, {size:18, strokeWidth:1.6, 'aria-hidden':true, focusable:false});
}

function navigation() {
  const links = destinations.map(([route, label, symbol]) =>
    h(SideNavItem, {key:route, href:'#/'+route, label, icon:icon(symbol), size:'md'}));
  return h(Theme, {theme:themes[defaultThemeSlug], mode:'light'},
    h(VStack, {as:'nav', 'aria-label':'Workspace', className:'primary-nav', gap:0.5}, links));
}

function teachingFigure() {
  // Values in return units. The interval in the drawing is one standard error each side.
  const runs = [8, 10, 12, 14];
  const mean = runs.reduce((sum, n) => sum+n, 0) / runs.length;
  const sd = Math.sqrt(runs.reduce((sum, n) => sum+(n-mean)**2, 0) / (runs.length-1));
  const se = sd / Math.sqrt(runs.length);
  const critical95 = 3.182446; // Two-sided t interval, 3 degrees of freedom.
  const margin = critical95 * se;
  const x = value => 30 + (value-8)*40;
  return h('figure', {className:'run-figure'},
    h(HStack, {as:'figcaption', gap:2, vAlign:'center'}, icon(SquareChartGantt),
      h(Text, {as:'span', weight:'medium'}, 'Four runs of one policy')),
    h('p', {className:'figure-unit'}, 'Illustrative returns from independent runs'),
    h('svg', {viewBox:'0 0 300 112', role:'img', 'aria-label':'Run values 8, 10, 12 and 14. The mean is 11. The bar spans one standard error on either side of the mean.'},
      h('line', {x1:x(8), x2:x(14), y1:33, y2:33, className:'run-axis'}),
      runs.map(value=>h('g', {key:value}, h('text', {x:x(value), y:18, textAnchor:'middle'}, value),
        h('circle', {cx:x(value), cy:33, r:4.5}))),
      h('path', {d:'M150 40V68', className:'mean-guide'}),
      h('path', {d:`M${x(mean-se)} 60v16m0-8H${x(mean+se)}m0-8v16`, className:'error-bar'}),
      h('circle', {cx:x(mean), cy:68, r:4.5, className:'mean-dot'}),
      h('text', {x:150, y:97, textAnchor:'middle'}, 'Mean 11 ± 1 SE')),
    h('dl', {className:'figure-values'},
      h('dt', null, 'Spread of runs'), h('dd', null, 'SD '+sd.toFixed(2)),
      h('dt', null, 'Precision of the mean'), h('dd', null, 'SE '+se.toFixed(2))),
    h('p', {className:'figure-note'}, `For independent draws from a normal population, the 95% t interval is ${mean} ± ${critical95.toFixed(3)} × ${se.toFixed(2)}, about ${(mean-margin).toFixed(1)} to ${(mean+margin).toFixed(1)}.`));
}

function sectionNav() {
  const button = (name, symbol, action) =>
    h('button', {type:'button', 'aria-label':name, 'data-jump':action}, icon(symbol));
  return h(HStack, {as:'nav', className:'section-jump', 'aria-label':'Reading shortcuts', vAlign:'center', gap:1},
    button('Previous section', ChevronLeft, 'previous'),
    h('select', {'aria-label':'Jump to section'}),
    button('Next section', ChevronRight, 'next'),
    button('Back to lesson top', ArrowUpToLine, 'top'));
}

function rolloutFigure(group) {
  // Build from the published trace. Never turn model outputs into HTML.
  return h(VStack, {as:'figure', className:'rollout', gap:3, 'aria-labelledby':'rollout-prompt'},
    h('figcaption', {id:'rollout-prompt'}, group.prompt),
    h('p', null, 'Which answer earns a positive advantage? Choose a sample to see the calculation.'),
    h('ol', null, group.samples.map((s, i) =>
      h('li', {key:i}, h('button', {type:'button', 'aria-label':'Sample '+(i+1)+', '+s.text,
          'aria-pressed':false, 'data-exact':s.reward, 'data-format':Number(s.valid_format)},
        h('small', null, '0'+(i+1)), h('code', null, s.text),
        h('i', {'aria-hidden':true}), h('strong', null, ''))))),
    h('output', {'aria-live':'polite'}, 'All four answers reached the end token. Only an exact integer earns a point.'),
    h('label', null, h('input', {type:'checkbox'}), 'Reward format alone'),
    h('small', null, 'RTX 3080 · SmolLM2-135M · Round '+group.round));
}

export function shellMarkup(group) {
  const markup = {navigation:navigation(), figure:teachingFigure(), sectionNav:sectionNav(), rollout:rolloutFigure(group),
    menu:icon(Menu), close:icon(X), search:icon(Search), focus:icon(PanelLeftClose)};
  return Object.fromEntries(Object.entries(markup).map(([key, element]) =>
    [key, renderToStaticMarkup(element)]));
}
