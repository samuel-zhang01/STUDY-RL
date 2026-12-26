import teachingModel from '../../study-lab/model.js';
import {diagramOptions,needsDiagramLayout} from './diagrams.js';
import {openLabReading} from './llm-lab.js';
import {KEY,createSearch,mergeBackup,milestoneCount} from './state.js';
import {createProgressStore,FIELD_PREFIX,NOTE_PREFIX} from './progress-store.js';
import {readingToolbar,mountReader,mountFigureZoom,applyReading,issueURL} from './reader.js';
import {mountDiagnostics,mountReview} from './review.js';
import {reviewStats} from './review-model.js';
import {animations,PLOTS,STATISTICS_LABS} from './lab-catalog.js';
import {REPO,github,notebookLinks,startHTML,downloadsHTML} from './notebooks.js';
// Preserve the public calculation helpers formerly loaded by a separate script.
globalThis.RL = teachingModel;
const $=id=>document.getElementById(id), main=$('main');
const appleShortcuts=/Mac|iPhone|iPad/.test(navigator.platform);
$('search-button').querySelector('kbd').textContent=appleShortcuts?'⌘ K':'Ctrl K';
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pad=n=>String(n).padStart(2,'0');
let catalog,search,searchRequest,mermaid,routeVersion=0,cleanups=[],storageOK=true,saveTimer,scrollTimer,lastReadingIdentity='',pendingControlFocus=null;
let storage;try{storage=window.localStorage;}catch{storage=null;}
const progressStore=createProgressStore(storage);let state=progressStore.state;storageOK=progressStore.ok;
const cache=new Map();
function savedStatus(pending=false){
 const indicator=$('save-indicator');if(!indicator)return;
 indicator.dataset.status=!storageOK?'error':pending?'pending':'saved';
 const full=!storageOK?'Not saved · export now':pending?'Saving…':'Saved on this device';
 const short=!storageOK?'Export now':pending?'Saving…':'Saved';
 if(indicator.dataset.label!==full){
  const longLabel=document.createElement('span'),shortLabel=document.createElement('span');
  longLabel.className='save-full';longLabel.textContent=full;
  shortLabel.className='save-short';shortLabel.textContent=short;
  indicator.replaceChildren(longLabel,shortLabel);indicator.dataset.label=full;
  indicator.setAttribute('aria-label',full);
 }
 indicator.title=!storageOK?'Browser storage is unavailable. Export your progress before closing.':`Browser-local progress. ${state.updatedAt?'Last change: '+new Date(state.updatedAt).toLocaleString():''}`;
 document.querySelectorAll('[data-persistence]').forEach(n=>n.textContent=storageOK?'Saved on this device. Export a backup to move browsers or devices. No account or tracking cookies are used.':'Browser storage is unavailable. Export your progress before closing this page.');
}
function save(){clearTimeout(saveTimer);state=progressStore.save(state);storageOK=progressStore.ok;savedStatus();}
function flush(){clearTimeout(scrollTimer);save();}
function bookmark(route,title){
 const existing=Object.entries(state.bookmarks).find(([,b])=>b.route===route);
 if(existing){toast('Already saved in Your progress.');return;}
 state.bookmarks[crypto.randomUUID()]={route,title,createdAt:Date.now()};save();toast('Section saved in Your progress.');
}
function reader(doc){cleanups.push(mountReader(doc,{getState:()=>state,onChange:reading=>{state.reading=reading;save();},onBookmark:bookmark,toast}));}
function quizChange(id,record){state.quiz[id]=record;save();}
function revision(){main.innerHTML='<div id="review-host"></div>';cleanups.push(mountReview($('review-host'),{state,getState:()=>state,onChange:quizChange,catalog}));}
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,3500);}
function weekBy(n){return catalog.weeks.find(w=>w.number===Number(n));}
function weekRoute(n,view='guide'){return `#/lesson/${pad(n)}?view=${view}`;}
function documentTitle(d){const match=d.path.match(/^week-(\d+)-/),w=match?weekBy(match[1]):null;if(w&&d.kind!=='code')return `Week ${pad(w.number)} · ${w.title}${d.kind==='guide'?'':` · ${d.kind==='lecture'?'Full lesson':d.kind==='reading'?'Further reading':'Workbook'}`}`;return d.title.replace(/^STUDY-RL\s*[—–-]?\s*/,'').replace(/^# /,'');}
function appLink(section,id){const base=location.hash.split('&section=')[0].split('?section=')[0];return base+(base.includes('?')?'&':'?')+'section='+encodeURIComponent(id);}
async function fetchJSON(url, message) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(message);
  return response.json();
}

function getDoc(id) {
  if (!cache.has(id)) {
    const url = `content/${encodeURIComponent(id)}.json`;
    const request = fetchJSON(url, 'This lesson could not be loaded. Please retry.').catch(error => {
      cache.delete(id);
      throw error;
    });
    cache.set(id, request);
  }
  return cache.get(id);
}
const intro=(title,description,eyebrow='Your learning companion')=>`<div class="page-heading"><div><p class="eyebrow">${esc(eyebrow)}</p><h1>${esc(title)}</h1><p>${description}</p></div></div>`;
function sidebar(){
 $('week-nav').innerHTML=catalog.tracks.map((t,i)=>`<details ${i===0?'open':''}><summary><span class="track-no">${pad(i+1)}</span>${esc(t.title)}</summary>${t.weeks.map(n=>{const w=weekBy(n);return `<a class="week-link" href="${weekRoute(n)}" data-week="${pad(n)}"><span class="week-no">${pad(n)}</span><span>${esc(w.title)}</span></a>`}).join('')}</details>`).join('');
}
function activeNav(page,n){
 document.querySelectorAll('.primary-nav a').forEach(a=>{a.dataset.nav=a.hash.slice(2);if(a.dataset.nav===page||(a.dataset.nav==='read/llm-lab-readme'&&page==='read'&&n?.startsWith('llm-lab-')))a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
 document.querySelectorAll('[data-week]').forEach(a=>{if(a.dataset.week===pad(n)){a.setAttribute('aria-current','page');a.closest('details').open=true;}else a.removeAttribute('aria-current');});
}
function art(type){
 const common='viewBox="0 0 180 90" aria-hidden="true"';
 if(type==='return')return `<svg ${common}><path d="M25 45L90 20L155 45M25 45L90 70L155 45" fill="none" stroke="#719360" stroke-width="1.8"/><circle cx="25" cy="45" r="14" fill="#dce8a8" stroke="#719360"/><circle cx="90" cy="70" r="14" fill="#e9efdf" stroke="#719360"/><circle cx="155" cy="45" r="14" fill="#e9efdf" stroke="#719360"/><text x="80" y="16" font-size="11" fill="#486a39">+2</text><text x="116" y="78" font-size="11" fill="#486a39">+4</text></svg>`;
 if(type==='td')return `<svg ${common}><rect x="9" y="30" width="43" height="31" rx="5" fill="#ead8bd"/><rect x="69" y="30" width="43" height="31" rx="5" fill="#e6d1af"/><rect x="129" y="30" width="43" height="31" rx="5" fill="#e0c49a"/><path d="M52 45h17m43 0h17" stroke="#a37c4b" stroke-width="2"/><text x="23" y="50" fill="#68512f" font-size="12">r</text><text x="83" y="50" fill="#68512f" font-size="12">γV</text><text x="142" y="50" fill="#68512f" font-size="12">y</text></svg>`;
 if(type==='ppo')return `<svg ${common}><path d="M20 12v62h145" stroke="#8aa5a8" fill="none"/><path d="M20 67L99 29H165M20 49H73L165 76" fill="none" stroke="#3c7c77" stroke-width="2.5"/><path d="M74 10v64m25-64v64" stroke="#99b8b7" stroke-dasharray="3 4"/></svg>`;
 return `<svg ${common}>${[0,1,2,3].map((n)=>`<rect x="${25+n*36}" y="${n===3?15:50}" width="22" height="${n===3?60:25}" rx="3" fill="${n===3?'#9a70a0':'#d0bcd3'}"/>`).join('')}<path d="M14 78h151" stroke="#ad94b4"/></svg>`;
}
const LABS=[{id:'return',title:'Return & advantage',desc:'Separate a reward, a return and the policy’s average.',week:'01–02'}, {id:'td',title:'When the data stops',desc:'See why a cutoff is different from a terminal state.',week:'04'}, {id:'ppo',title:'What PPO clips',desc:'Follow the sign. Find the plateau. Check the gradient.',week:'09'}, {id:'support',title:'Evidence & overlap',desc:'Explore the limits of learning from logged actions.',week:'11'}];
function labCards(){return LABS.map(l=>`<a class="lab-card" href="#/labs?experiment=${l.id}"><div class="lab-picture">${art(l.id)}</div><div class="card-body"><h3>${l.title}</h3><p>${l.desc}</p><span class="tag">Week ${l.week} · Interactive ↗</span></div></a>`).join('');}
function home(){
 const lastWeek=state.last?.route.match(/^#\/lesson\/(\d{2})(?:\?|$)/);
 const n=lastWeek?Number(lastWeek[1]):1,w=weekBy(n),checked=state.weeks[pad(n)]||{},review=reviewStats(state.quiz);
 const resumeRoute=weekRoute(n, lastWeek?new URLSearchParams(state.last.route.split('?')[1]).get('view')||'guide':'guide')+'&resume=1';
 main.innerHTML=`<section class="companion-cover hero">
   <div class="cover-copy"><p class="course-meta">Study companion · 26 weeks</p>
   <h1>Reinforcement learning</h1>
   <p class="cover-intro">Work through the ideas, check the mathematics and explore the experiments here. Run the weekly notebooks in your own Jupyter environment.</p>
   <div class="cover-actions"><a class="button" href="${lastWeek?resumeRoute:'#/start'}">${lastWeek?'Resume week '+pad(n):'Start your first session'} <span aria-hidden="true">→</span></a>
   <a href="${lastWeek?'#/start':'#/curriculum'}">${lastWeek?'Getting started':'Browse the course map'}</a></div></div>
   ${$('home-figure').innerHTML}</section>
 <a class="lab-entry" href="#/read/llm-lab-lessons-06-online-rloo"><strong>Train an LLM with online rewards</strong><small>Try four answers here, then run RLOO on your GPU →</small></a>
 <div class="dashboard-grid"><section class="continue-card"><p class="eyebrow">${lastWeek?'Current lesson':'First lesson'}</p><h2>${pad(n)}. ${esc(w.title)}</h2><p>${esc(w.question)}</p><div class="step-row">${['explain','calculate','transfer','evaluate'].map(k=>`<span class="step-pill ${checked[k]?'complete':''}">${checked[k]?'✓ ':''}${k[0].toUpperCase()+k.slice(1)}</span>`).join('')}</div><a class="button" href="${lastWeek?resumeRoute:weekRoute(1)}">${lastWeek?'Continue this lesson':'Open the teaching companion'} →</a></section>
 <section class="first-card evidence-card"><p class="eyebrow">Statistics in practice</p><h2>Do more episodes mean more evidence?</h2><p>Eight episodes from one trained agent share a history. Find out why the unit you count can change your uncertainty.</p><a class="text-link" href="#/labs?experiment=clustered-bootstrap">Try the dependence experiment →</a><a href="#/statistics">Build your statistical foundations ↗</a></section></div>
 <div class="stats-row"><span><strong>26</strong> complete weekly lessons</span><span><strong>25</strong> interactive investigations</span><span><strong>${milestoneCount(state)}/104</strong> milestones recorded</span></div>
 <section class="learning-doorways"><a href="#/curriculum"><span class="doorway-number">Course map</span><h2>Weekly lessons</h2><p>A connected route from bandits and Bellman equations to modern policies, safety and causal questions.</p><span>Explore all 26 weeks →</span></a><a href="#/statistics"><span class="doorway-number">Statistics</span><h2>Statistical foundations</h2><p>Probability, uncertainty, comparisons and dependence. Build the statistical tools each experiment needs.</p><span>Open the statistics companion →</span></a><a href="#/downloads"><span class="doorway-number">Local practice</span><h2>Jupyter notebooks</h2><p>Take a complete notebook and project into Jupyter. Change an assumption and explain what follows.</p><span>Get notebooks & exercises →</span></a></section>
 <div class="section-line"><div><p class="eyebrow">The experiment studio</p><h2>Browser experiments</h2><p>Change one assumption. Follow the calculation.</p></div><a class="text-link" href="#/labs">All investigations →</a></div><div class="lab-grid">${labCards()}</div>
 <section class="revision-callout"><div><p class="eyebrow">Revision</p><h2>${review.priority?review.priority+' ideas ready to revisit':'What can you explain from memory?'}</h2><p>Try a diagnostic, inspect the feedback, and connect the explanation to a fresh example.</p></div><a class="button secondary" href="#/review">Open your revision queue →</a></section>`;
}
function curriculum(params){
 const selected=params.has('track')?Number(params.get('track')):null;
 main.innerHTML=intro('Course map','Follow the sequence, or choose a route that matches your question. Each week has a companion, a full lesson, exercises, reading and inspectable project code.','26 weeks · 12 tracks')+`<div class="filter-row"><a href="#/curriculum" class="filter-chip" aria-current="${selected===null}">All tracks</a><a href="#/routes" class="filter-chip">Help me choose a route ↗</a><a href="#/read/learning-path?section=one-delivery-decision-across-the-course" class="filter-chip">Follow one delivery decision across the course →</a></div>`+catalog.tracks.map((t,i)=>selected!==null&&selected!==i?'':`<section class="curriculum-track"><p class="eyebrow">Track ${pad(i+1)}</p><h2>${t.title}</h2>${t.weeks.map(n=>{const w=weekBy(n),row=state.weeks[pad(n)]||{},count=['explain','calculate','transfer','evaluate'].filter(k=>row[k]).length;return `<a class="lesson-row" href="${weekRoute(n)}"><span class="number">${pad(n)}</span><div><h3>${esc(w.title)}</h3><p>${esc(w.question)}</p></div><span class="row-state">${count}/4 <span aria-hidden="true">→</span></span></a>`}).join('')}</section>`).join('');
}
function resourceTools(doc){return `<div class="reader-tools"><a href="${esc(github(doc.path))}" target="_blank" rel="noopener">This reading on GitHub ↗</a><a href="${esc(issueURL(doc,doc.route))}" target="_blank" rel="noopener">Report a teaching error ↗</a><a href="#/read/glossary">Notation & glossary ↗</a><a href="#/labs">Experiment studio ↗</a>${doc.pdf?`<a href="#/asset/${encodeURIComponent(doc.pdf)}">Open typeset PDF ↗</a>`:''}${doc.download?`<a href="assets/${esc(doc.download)}" download>Download ${doc.kind==='workbook'?'notebook':'source'} ↓</a>`:''}<button class="button secondary small" data-print>Print this reading</button></div>`;}
function readingHTML(doc){return `<div class="reader-controls"><details class="mobile-toc"><summary>On this page <span>${doc.toc.length} sections</span></summary><nav aria-label="Reading sections">${doc.toc.map(h=>`<a href="${esc(appLink('',h.id))}">${esc(h.title)}</a>`).join('')}</nav>${resourceTools(doc)}</details>${readingToolbar()}</div><div class="reader-grid"><article class="article ${doc.kind==='workbook'?'notebook-article':''}" id="article">${doc.html}</article><aside class="reader-aside"><h2>On this page</h2><nav class="toc" aria-label="Table of contents">${doc.toc.map(h=>`<a class="level-${h.level}" href="${esc(appLink('',h.id))}">${esc(h.title)}</a>`).join('')}</nav>${resourceTools(doc)}</aside></div>`;}
const weeklyLabs={1:'bandits',2:'gridworld',3:'return',4:'td',5:'td',6:'paired-comparisons',7:'return',8:'gae',9:'ppo-geometry',10:'paired-comparisons',11:'importance-weights',12:'support',13:'paired-comparisons',14:'support',15:'clustered-bootstrap',16:'bellman',17:'sampling-distribution',18:'ppo',19:'paired-comparisons',20:'groups',21:'clustered-bootstrap',22:'sampling-distribution',23:'clustered-bootstrap',24:'paired-comparisons',25:'paired-comparisons',26:'clustered-bootstrap'};
function statistics(){
 const docs=catalog.documents.filter(d=>d.path.startsWith('docs/statistics/')&&!d.path.endsWith('/README.md'));
 const lessons=docs.filter(d=>/\/\d\d-/.test(d.path)).sort((a,b)=>a.path.localeCompare(b.path));
 const purposes=['Condition on what was observed','Separate expectation, spread and covariance','Name the independent observations','Compare an average or a difference','Resample the unit that actually varies','Keep fitting separate from evaluation','Check which target actions the log supports','Account for selection and adaptation','State what the evidence can establish'];
 main.innerHTML=`<section class="companion-surface companion-statistics">`+intro('Statistical foundations','Work through nine short lessons, then test the assumptions in a browser experiment. Keep the quantity, independent unit and uncertainty in view.','The evidence behind reinforcement learning')+`<section class="statistics-opening"><div><p class="eyebrow">Start with one question</p><h2>What counts as evidence?</h2><p>A return is an observation. A claim about a policy needs a defined population, a comparison and assumptions that connect them.</p><a class="button" href="${lessons[0]?.route||'#/read/statistics-readme'}">Start with probability →</a></div><figure class="statistics-worked-anchor"><figcaption>One normal model · population SD = 10</figcaption><h3>Four times the observations<br>Half the standard error</h3><div class="statistics-anchor-comparison"><div><span>n = 20</span><strong>2.24</strong><small>10 / √20</small></div><span aria-hidden="true">→</span><div><span>n = 80</span><strong>1.12</strong><small>10 / √80</small></div></div><p>The individual-return SD stays 10. The average becomes more precise under independent sampling.</p><a href="#/labs?experiment=sampling-distribution">Change the sample size yourself →</a></figure></section><div class="section-line"><div><h2>Build the reasoning in order</h2><p>Worked calculations, assumptions and changed-input checks</p></div></div><div class="statistics-chapters">${lessons.map((d,i)=>`<a href="${d.route}"><span>${pad(i+1)}</span><div><h3>${esc(d.title.replace(/^\d+[. ·:–—-]*\s*/,''))}</h3><p>${purposes[i]} · about ${Math.max(1,Math.round(d.words/200))} min</p></div><span aria-hidden="true">→</span></a>`).join('')}</div><div class="section-line"><div><p class="eyebrow">Try the model</p><h2>Choose a question to investigate</h2></div></div><div class="statistics-lab-cards">${Object.entries(STATISTICS_LABS).map(([id,x],i)=>`<a href="#/labs?experiment=${id}"><span class="eyebrow">Investigation ${pad(i+1)}</span><h3>${x.short}</h3><p>${x.question}</p><span>${x.firstStep||'Change one assumption'} →</span></a>`).join('')}</div><aside class="source-banner"><p>The two supplied textbooks ground the probability and statistics lessons. Modern RL and causal claims also use their own primary sources. ${docs.filter(d=>d.path.endsWith('/SOURCES.md')).map(d=>`<a href="${d.route}">Inspect the chapter map and references →</a>`).join('')}</p></aside></section>`;
}
function statisticalThread(w){
 const lessons=[
  ['01-probability-conditioning','Probability & conditioning',[1,2,12]],
  ['02-expectation-variance','Expectation & variation',[7,8,10,13,20]],
  ['03-sampling-uncertainty','Sampling & uncertainty',[3,4]],
  ['04-intervals-comparisons','Uncertainty in comparisons',[6,9,19]],
  ['05-resampling-dependence','Independent units & dependence',[21,23]],
  ['06-regression-validation','Prediction & validation',[5,15,16,18]],
  ['07-importance-weighting','Support & importance weights',[11,14]],
  ['08-adaptive-data','Learning from adaptive data',[17]],
  ['09-statistical-claims','Defensible statistical claims',[22,24,25,26]],
 ];
 const [key,label]=lessons.find(([, , weeks])=>weeks.includes(w.number));
 const doc=catalog.documents.find(d=>d.path===`docs/statistics/${key}.md`);
 return `<aside class="statistical-thread"><a href="${doc?.route||'#/statistics'}"><span aria-hidden="true">Σ</span> <span>Statistics: ${label}</span> <span aria-hidden="true">→</span></a></aside>`;
}
const lessonViews=[['guide','Teaching companion'],['lecture','Full lesson'],['workbook','Workbook'],['reading','Further reading'],['project','Project code']];
function lessonMaterials(w,view){return `<div class="lesson-materials"><nav class="tabbar" aria-label="Lesson materials">${lessonViews.map(([v,t])=>`<a href="${weekRoute(w.number,v)}" aria-current="${view===v?'page':'false'}">${t}</a>`).join('')}</nav><label class="lesson-material-select" for="lesson-material">Material<select id="lesson-material">${lessonViews.map(([v,t])=>`<option value="${v}" ${view===v?'selected':''}>${t}${v==='workbook'?' · local Jupyter':''}</option>`).join('')}</select></label></div>`;}
function labResource(n){
 if(![7,8,9,18,19,20,21].includes(n))return '';
 const target=n===21?'lessons-07-verifier-audit':n===18?'readme':'lessons-06-online-rloo';
 const label=n===21?'Audit a reward':n===18?'Train an adapter':'Online RLOO';
 return `<a href="#/read/llm-lab-${target}">LLM lab · ${label} →</a>`;
}
function lessonResources(w){return `<details class="lesson-meta-panel"><summary aria-label="Resources and prerequisites">Resources</summary><div class="lesson-meta">${w.prerequisites.length?w.prerequisites.map(n=>`<a href="${weekRoute(n)}">Recall week ${pad(n)}</a>`).join(''):'<a href="#/routes">Check the prerequisites</a>'}<a href="#/read/learning-path?section=one-delivery-decision-across-the-course">Trace the delivery example across weeks</a>${labResource(w.number)}<a href="#/asset/${encodeURIComponent(w.pdf)}">Lecture PDF ↗</a><a href="#/downloads?week=${w.number}">Notebook & weekly bundle ↓</a></div></details>`;}
function notebookBridge(w){const folder=w.notebook.split('/')[0];return `<section class="notebook-bridge" aria-label="Local Jupyter workflow"><div><strong>Read here. Run in local Jupyter.</strong><p>Read these cells here; edit and run them in Jupyter on your computer. The bundle includes the project files and shared helpers.</p></div><a class="button" href="assets/bundles/week-${pad(w.number)}.zip" download>Download week ${pad(w.number)} bundle ↓</a><details class="notebook-options"><summary>Setup & other downloads</summary><p>Extract the bundle, open the notebook in Jupyter, and run setup cells in order. Attempt each exercise before comparing with the supplied reference.</p><div class="download-actions"><a href="#/downloads?week=${w.number}">Installation & workbook instructions →</a><a href="assets/${w.notebook}" download>Notebook only (.ipynb) ↓</a><a href="${github(w.notebook)}" target="_blank" rel="noopener">Preview notebook on GitHub ↗</a><a href="${github(folder,true)}" target="_blank" rel="noopener">Project & exercises on GitHub ↗</a></div></details></section>`;}

function milestones(w){const row=state.weeks[pad(w.number)]||{};return `<section class="milestone-card" id="weekly-progress"><h2>Make the understanding yours.</h2><p>Check a milestone when you have evidence. Reading a solution and implementing it independently are different achievements.</p><div class="milestones">${['explain','calculate','transfer','evaluate'].map(k=>`<label><input type="checkbox" data-milestone="${k}" data-number="${pad(w.number)}" ${row[k]?'checked':''}> ${k[0].toUpperCase()+k.slice(1)}</label>`).join('')}</div><label for="week-note" class="note-label">Your prediction, your mistake, your next question</label><textarea id="week-note" class="note-input" maxlength="8000" data-note="${pad(w.number)}" placeholder="I expected… because… Changing… showed…">${esc(row.note||'')}</textarea><p class="storage-note" data-persistence>${storageOK?'Saved in this browser. Export your progress to keep a backup or move devices.':'Storage is unavailable. Export before closing this page.'}</p></section>`;}
async function lesson(number,params,version){
 const w=weekBy(number);if(!w)throw new Error('That week does not exist. Open the course map to choose a lesson.');
 const view=['guide','lecture','workbook','reading','project'].includes(params.get('view'))?params.get('view'):'guide';
 const doc=view==='project'?null:await getDoc(w.views[view]);if(version!==routeVersion)return;
 main.innerHTML=`<header class="page-heading lesson-heading"><div><p class="eyebrow">${esc(catalog.tracks[w.track].title)} / Week ${pad(w.number)} of 26</p><h1>${esc(w.title)}</h1><div class="lesson-question">${esc(w.question)}</div></div></header>${lessonMaterials(w,view)}<div class="lesson-secondary">${lessonResources(w)}${statisticalThread(w)}</div>${view==='guide'&&weeklyLabs[w.number]?`<details class="inline-experiment" data-inline-lab="${weeklyLabs[w.number]}"><summary>Explore this idea <small>Predict, change an assumption, trace the calculation</small></summary><div data-lab-host></div></details>`:''}${view==='workbook'?notebookBridge(w):''}${view==='project'?`<section class="lesson-project"><h2>Follow the equations into code</h2><p>Inspect the implementation, then try the workbook’s changed-input case in local Jupyter.</p><div class="source-grid">${w.project.map(p=>`<a href="${p.route}">${esc(p.name)} <span>Read source →</span></a>`).join('')}</div><div class="control-row"><a class="button" href="#/downloads?week=${w.number}">Get this project for Jupyter →</a><a class="button secondary" href="assets/${w.notebook}" download>Download the full workbook ↓</a></div></section>`:readingHTML(doc)}<nav class="lesson-journey" aria-label="Learning sequence"><a href="${weekRoute(w.number,'guide')}" ${view==='guide'?'aria-current="step"':''}><span>01</span> Build intuition</a><a href="${weekRoute(w.number,'lecture')}" ${view==='lecture'?'aria-current="step"':''}><span>02</span> Trace the mathematics</a><a href="${weekRoute(w.number,'workbook')}" ${view==='workbook'?'aria-current="step"':''}><span>03</span> Test it in code</a><a href="${weekRoute(w.number,['guide','lecture'].includes(view)?view:'guide')}&section=weekly-diagnostics"><span>04</span> Explain & transfer</a></nav>${['guide','lecture'].includes(view)?'<section id="weekly-diagnostics"></section>':''}${milestones(w)}<nav class="next-lesson" aria-label="Previous and next lesson">${w.number>1?`<a href="${weekRoute(w.number-1)}">← Week ${pad(w.number-1)}<br>${esc(weekBy(w.number-1).title)}</a>`:'<a href="#/routes">← Learning routes</a>'}${w.number<26?`<a href="${weekRoute(w.number+1)}">Week ${pad(w.number+1)} →<br>${esc(weekBy(w.number+1).title)}<small>${esc(weekBy(w.number+1).question)}</small></a>`:'<a href="#/progress">Review your progress →</a>'}</nav>`;
 $('lesson-material')?.addEventListener('change',e=>{pendingControlFocus='lesson-material';location.hash=weekRoute(w.number,e.target.value);});
 const resume=params.has('resume')?state.last?.y:0;
 state.last={route:weekRoute(w.number,view),y:resume||0};save();
 if(resume)requestAnimationFrame(()=>window.scrollTo(0,resume));
 if(doc){reader(doc);enhanceArticle(version);}
 if($('weekly-diagnostics'))cleanups.push(mountDiagnostics($('weekly-diagnostics'),{week:pad(w.number),state,getState:()=>state,onChange:quizChange}));
 const inline=main.querySelector('[data-inline-lab]');if(inline)inline.addEventListener('toggle',()=>{if(inline.open&&!inline.dataset.loaded){inline.dataset.loaded='true';mountLab(inline.querySelector('[data-lab-host]'),inline.dataset.inlineLab);}});
}
async function enhanceArticle(version){
 main.querySelectorAll('pre:not(.mermaid)').forEach(pre=>{const source=pre.querySelector('code')?.textContent||pre.textContent;const b=document.createElement('button');b.className='code-copy';b.textContent='Copy';b.type='button';b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(source);b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1800);}catch{toast('Select the code and copy it with your keyboard.');}});pre.appendChild(b);});
 const article = $('article');
 cleanups.push(mountFigureZoom(article));
 const diagrams = [...main.querySelectorAll('pre.mermaid')].filter(needsDiagramLayout);
 if (!diagrams.length) return;
 try {
   if (!mermaid) {
     const module = await import('./vendor/mermaid/mermaid.esm.min.mjs');
     mermaid = module.default;
     mermaid.initialize(diagramOptions);
   }
   for (const [index, diagram] of diagrams.entries()) {
     if (version !== routeVersion) return;
     // Render separately so a slow or unavailable runtime never removes a
     // published diagram. Explicit rendering ignores the legacy run marker.
     const source = diagram.dataset.source || diagram.textContent;
     const result = await mermaid.render(`reader-diagram-${version}-${index}`, source);
     if (version !== routeVersion) return;
     diagram.innerHTML = result.svg;
     result.bindFunctions?.(diagram);
   }
 } catch {
   if (version === routeVersion) toast('A diagram could not render. Its written explanation is included directly below.');
 } finally {
   if (version === routeVersion) cleanups.push(mountFigureZoom(article));
 }
}
const COURIER=[['bandit','1 · Try a route'],['bellman','2 · Send value backward'],['targets','3 · Learn before the ending'],['courier','4 · Teach a tiny game'],['policy','5 · Change the decision rule'],['ope','6 · Reuse old route logs'],['safety','7 · Price and prevent hazards'],['model','8 · Distrust a plan'],['preferences','9 · Reward the right behavior'],['causal','10 · Ask what logs hide']];
async function mountLab(host, id) {
  const embedded = LABS.find(lab => lab.id === id);
  if (id.startsWith('courier-') || embedded) {
    const iframe = document.createElement('iframe');
    iframe.className = 'lab-iframe';
    if (id.startsWith('courier-')) {
      const key = id.slice(8);
      iframe.title = COURIER.find(([name]) => name === key)?.[1] || 'Courier learning experiment';
      iframe.src = 'assets/interactive/index.html#' + key;
    } else {
      iframe.title = embedded.title;
      iframe.src = 'assets/study-lab/index.html?experiment=' + encodeURIComponent(id);
      iframe.loading = 'lazy';
    }
    host.append(iframe);
    return;
  }

  const version = routeVersion;
  try {
    let mount;
    if (STATISTICS_LABS[id]) mount = (await import('./statistics.js')).mountStatistics;
    else if (PLOTS[id]) mount = (await import('./plots.js')).mountPlot;
    else mount = (await import('./animations.js')).mountAnimation;
    if (version === routeVersion && host.isConnected) cleanups.push(mount(host, id));
  } catch {
    if (version !== routeVersion || !host.isConnected) return;
    host.textContent = 'The experiment could not load. Reload this page to try again.';
  }
}
function labs(params){
 const groups=[['Understand the evidence',Object.entries(STATISTICS_LABS).map(([id,x])=>({id,title:x.short}))],['Start with a decision',COURIER.map(([id,title])=>({id:'courier-'+id,title}))],['Explore the mathematical shape',Object.entries(PLOTS).map(([id,p])=>({id,title:p.title}))],['Trace one calculation',[...LABS,...Object.entries(animations).map(([id,p])=>({id,title:p.title}))]]];
 const ids=groups.flatMap(g=>g[1].map(l=>l.id)),id=ids.includes(params.get('experiment'))?params.get('experiment'):'courier-bandit';
 const courierWeeks={bandit:1,bellman:2,targets:4,courier:4,policy:7,ope:11,safety:22,model:16,preferences:19,causal:26};
 const week=Number(STATISTICS_LABS[id]?.week||PLOTS[id]?.week||animations[id]?.week||({return:1,td:4,ppo:9,support:11})[id]||courierWeeks[id.slice(8)]||1);
 main.innerHTML=`<section class="companion-surface companion-studio">`+intro('Browser experiments','Change a model here, then take the question into your weekly notebook.','25 investigations').replace('class="page-heading"','class="page-heading studio-page-heading"')+`<div class="lab-workbench-picker"><label class="lab-mobile-select" for="lab-select">Choose an investigation<select id="lab-select">${groups.map(([title,items])=>`<optgroup label="${esc(title)}">${items.map(l=>`<option value="${l.id}" ${id===l.id?'selected':''}>${esc(l.title)}</option>`).join('')}</optgroup>`).join('')}</select></label></div><div class="lab-layout"><nav class="lab-menu" aria-label="Experiment selector">${groups.map(([title,items])=>`<details ${items.some(l=>l.id===id)?'open':''}><summary>${title}</summary>${items.map(l=>`<a href="#/labs?experiment=${l.id}" aria-current="${id===l.id?'page':'false'}">${l.title}</a>`).join('')}</details>`).join('')}</nav><div id="lab-host"></div></div><nav class="lab-reading-path" aria-label="Continue this investigation"><a href="${weekRoute(week)}">Week ${pad(week)} explanation →</a><a href="#/downloads?week=${week}">Continue in local Jupyter →</a></nav></section>`;
 mountLab($('lab-host'),id);
 $('lab-select').addEventListener('change',e=>{pendingControlFocus='lab-select';location.hash='#/labs?experiment='+e.target.value;});
}
function notebooks(params){
 main.innerHTML=downloadsHTML(catalog,params);
 $('download-week').addEventListener('change',e=>{pendingControlFocus='download-week';location.hash='#/downloads?week='+e.target.value;});
 main.querySelector('[data-setup-platform]')?.addEventListener('change',event=>{main.querySelectorAll('[data-platform]').forEach(block=>block.hidden=block.dataset.platform!==event.target.value);});
 enhanceArticle(routeVersion);
}
function download(name,body,type='application/json'){const url=URL.createObjectURL(new Blob([body],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);}
function progress(){
 const count=milestoneCount(state),bookmarks=Object.entries(state.bookmarks),conflicts=Object.entries(state.conflicts),dueBackup=!state.backupAt||Date.now()-state.backupAt>7*86400000;
 main.innerHTML=intro('Keep evidence of your understanding.','Track explaining, calculating, transferring and evaluating separately. A completed run does not by itself demonstrate mastery.','Your progress')+`<div class="progress-summary"><strong>${count}<span style="font-size:18px"> /104</span></strong><div><h3 style="margin-bottom:6px">Learning milestones recorded</h3><p>Across 26 weeks. Saved locally in this browser.</p></div></div><div class="progress-strip"><span style="width:${count/104*100}%"></span></div><div class="settings-row"><button class="button secondary" id="export-progress">Export progress ↓</button><button class="button secondary" id="import-progress">Import a backup ↑</button><a class="button secondary" href="#/review">Open your revision queue →</a><input type="file" id="progress-file" accept="application/json,.json" hidden></div><p class="storage-note" data-persistence></p><p class="storage-note">Your milestones, notes, bookmarks, reading preferences and quiz attempts stay in this browser. Clearing site data or using another browser removes access to this local copy; export before moving. Import combines milestones and keeps differing notes below for you to review. A backup contains your personal notes: store it somewhere private.</p>${dueBackup?'<aside class="backup-reminder"><p><strong>Keep a copy of your learning.</strong> Download a progress backup now, and again after a study week.</p><button class="button secondary small" data-export>Export a backup ↓</button></aside>':`<p class="storage-note">Backup requested ${esc(new Date(state.backupAt).toLocaleDateString())}. Check that the file downloaded successfully.</p>`}<section class="saved-items"><h2>Your saved sections</h2>${bookmarks.length?bookmarks.sort((a,b)=>b[1].createdAt-a[1].createdAt).map(([id,b])=>`<div class="saved-item"><a href="${esc(b.route)}">${esc(b.title)}</a><button class="button secondary small" data-remove-bookmark="${esc(id)}" aria-label="Remove bookmark: ${esc(b.title)}">Remove</button></div>`).join(''):'<p>Use “Save” beside a lesson heading to return to a useful explanation.</p>'}</section>${conflicts.length?`<section class="note-conflicts"><h2>Preserved note versions</h2><p>Another tab or an imported backup contained a different note. Both versions are kept until you choose what to retain. Restoring a version preserves the current note here.</p>${conflicts.map(([id,row])=>`<details><summary>Week ${row.week} · ${esc(new Date(row.createdAt).toLocaleString())}</summary><pre>${esc(row.note)}</pre><div class="control-row"><button class="button secondary small" data-restore-note="${esc(id)}">Use this note</button><button class="button secondary small" data-dismiss-note="${esc(id)}">Discard this preserved version</button></div></details>`).join('')}</section>`:''}${catalog.weeks.map(w=>{const row=state.weeks[pad(w.number)]||{};return `<section class="milestone-card"><div class="section-line" style="margin:0"><h2 style="font-size:18px"><a href="${weekRoute(w.number)}">${pad(w.number)} · ${esc(w.title)}</a></h2></div><div class="milestones">${['explain','calculate','transfer','evaluate'].map(k=>`<label><input type="checkbox" data-number="${pad(w.number)}" data-milestone="${k}" ${row[k]?'checked':''}> ${k}</label>`).join('')}</div>${row.note?`<p class="note-preview">${esc(row.note)}</p>`:''}</section>`}).join('')}`;
 const exportProgress=()=>{flush();state.backupAt=Date.now();save();download('study-rl-progress.json',JSON.stringify(state,null,2));toast('Backup download requested. Check your downloads.');};
 $('export-progress').addEventListener('click',exportProgress);main.querySelector('[data-export]')?.addEventListener('click',exportProgress);
 $('import-progress').addEventListener('click',()=>$('progress-file').click());
 $('progress-file').addEventListener('change',async e=>{const file=e.target.files[0];if(!file)return;try{if(file.size>64000000)throw new Error('Choose a progress export smaller than 64 MB.');state=mergeBackup(state,JSON.parse(await file.text()));save();progress();toast('Progress imported.');}catch(error){toast(error.message||'This progress file could not be read.');}});
 main.querySelectorAll('[data-remove-bookmark]').forEach(b=>b.addEventListener('click',()=>{delete state.bookmarks[b.dataset.removeBookmark];save();progress();}));
 main.querySelectorAll('[data-dismiss-note]').forEach(b=>b.addEventListener('click',()=>{delete state.conflicts[b.dataset.dismissNote];save();progress();}));
 main.querySelectorAll('[data-restore-note]').forEach(b=>b.addEventListener('click',()=>{const id=b.dataset.restoreNote,row=state.conflicts[id],previous=state.weeks[row.week]?.note;if(previous&&previous!==row.note)state.conflicts[crypto.randomUUID()]={week:row.week,note:previous,createdAt:Date.now()};state.weeks[row.week]??={};state.weeks[row.week].note=row.note;delete state.conflicts[id];save();progress();}));
 savedStatus();
}
function library(params){
 const category=params.get('category')||'resources',folder=params.get('folder'),query=params.get('query')||'';
 const pool=catalog.documents.filter(d=>folder?d.path.startsWith(folder.replace(/\/$/,'')+'/'):category==='research'?d.path.startsWith('research/'):category==='code'?d.kind==='code':category==='maintenance'?['docs/LEARNER_REVIEW.md','docs/RELEASE_REVIEW.md','docs/INTERACTIVE_VALIDATION.md','docs/WEEK_BUNDLE_SPEC.md','docs/INDEX.md','portal/README.md'].includes(d.path):d.kind==='resource'&&!['docs/PROGRESS.md','docs/INDEX.md','study-lab/README.md','docs/WEEK_BUNDLE_SPEC.md','docs/LEARNER_REVIEW.md','docs/RELEASE_REVIEW.md','docs/INTERACTIVE_VALIDATION.md','portal/README.md'].includes(d.path));
 main.innerHTML=intro(folder?'Inspect the project.':'One library. All the supporting material.','Find notation, practical LLM lessons, primary-source dossiers and project code. The weekly lesson reader keeps the main learning sequence together.','The resource library')+`<div class="filter-row">${[['resources','Guides & practical labs'],['research','Research dossiers'],['code','Source code'],['maintenance','Course notes']].map(([k,t])=>`<a class="filter-chip" aria-current="${category===k&&!folder}" href="#/library?category=${k}">${t}</a>`).join('')}</div><label class="sr-only" for="library-query">Filter resources</label><input class="library-search" id="library-query" placeholder="Filter this collection…" value="${esc(query)}"><div class="library-grid" id="resource-results"></div>`;
 function filter(){const q=$('library-query').value.toLowerCase();const shown=pool.filter(d=>(documentTitle(d)+' '+d.path).toLowerCase().includes(q));$('resource-results').innerHTML=shown.map(d=>`<a class="resource-card" href="${d.route}"><p class="eyebrow">${d.kind==='code'?'Source · Python':d.path.startsWith('research/')?'Research dossier':d.path.startsWith('llm-lab/')?'Practical LLM lab':'Course resource'}</p><h3>${esc(documentTitle(d))}</h3><p>${d.kind==='code'?esc(d.path):`${Math.max(1,Math.round(d.words/220))} min reading · Open resource →`}</p></a>`).join('')||'<div class="empty-state"><h2>No matching resources.</h2><p>Try a shorter term or search the whole course.</p></div>';}
 $('library-query').addEventListener('input',filter);filter();
}
async function resource(id,version){
 const doc=await getDoc(id);
 if(version!==routeVersion)return;
 if(doc.path.startsWith('llm-lab/') && doc.kind!=='code'){
  $('breadcrumbs').textContent='LLM training lab';
  document.title=documentTitle(doc)+' · STUDY–RL';
  openLabReading(main,doc,catalog.documents,readingHTML(doc));
 }else{
  main.innerHTML=intro(documentTitle(doc),'Follow the explanation, then return to your week to try a changed-input case.',doc.kind==='code'?'Inspect the implementation':'Supporting your learning')+readingHTML(doc);
 }
 reader(doc);
 enhanceArticle(version);
}
function assetView(name){if(!catalog.assets.includes(name))throw new Error('That resource is not in the published course.');main.innerHTML=intro(name.split('/').at(-1)==='notes.pdf'?(weekBy(name.match(/week-(\d+)/)?.[1])?.title+' · Lecture PDF'):name.split('/').at(-1),'The original typeset resource, available here and as a download.','Course document')+`<div class="control-row" style="margin-bottom:20px"><a class="button" href="assets/${esc(name)}" target="_blank" rel="noopener">Open PDF in a new tab ↗</a><a class="button secondary" href="assets/${esc(name)}" download>Download PDF ↓</a></div><object class="pdf-frame" data="assets/${esc(name)}" type="application/pdf"><p>Your browser cannot display this PDF inline. Use the open or download button above.</p></object>`;}
async function render(){
 if($('search-dialog').open)$('search-dialog').close();
 const restoreControl=pendingControlFocus||(['lesson-material','lab-select','download-week'].includes(document.activeElement?.id)?document.activeElement.id:null);pendingControlFocus=null;
 flush();
 const version=++routeVersion;for(const cleanup of cleanups)cleanup();cleanups=[];
 closeMenu();const raw=(location.hash||'#/home').slice(1),[pathname,qs]=raw.split('?'),params=new URLSearchParams(qs),parts=pathname.split('/').filter(Boolean),page=parts[0]||'home';
 activeNav(page,parts[1]);$('breadcrumbs').textContent=page==='lesson'?`Week ${parts[1]} · ${weekBy(parts[1])?.title||''}`:({home:'Study desk',curriculum:'Course map',labs:'Experiment studio',practice:'Notebooks & downloads',downloads:'Notebooks & downloads',start:'How to use this course',atlas:'Visual explanations',routes:'Choose your learning route',progress:'Your progress',review:'Your revision queue',statistics:'Statistical foundations',library:'Resource library'})[page]||'Course / Reading';
 document.title=(page==='lesson'?weekBy(parts[1])?.title:$('breadcrumbs').textContent)+' · STUDY–RL';
 if(!params.has('resume'))window.scrollTo(0,0);
 main.innerHTML='<div class="loading"><span class="loading-dot"></span>Opening the explanation…</div>';
 try{
  if(page==='statistics')statistics();else if(page==='home')home();else if(page==='curriculum')curriculum(params);else if(page==='lesson')await lesson(parts[1],params,version);else if(page==='labs')labs(params);else if(page==='practice'||page==='downloads'||page==='notebooks')notebooks(params);else if(page==='start')main.innerHTML=startHTML();else if(page==='progress')progress();else if(page==='review')revision();else if(page==='library')library(params);else if(page==='asset')assetView(decodeURIComponent(parts.slice(1).join('/')));else if(page==='routes')await resource('learning-map',version);else if(page==='atlas')await resource('concept-atlas',version);else if(page==='read')await resource(decodeURIComponent(parts[1]),version);else throw new Error('That page is not part of the course.');
  if(version!==routeVersion)return;
  savedStatus();applyReading(state);
  const identityParams=new URLSearchParams(params);identityParams.delete('section');identityParams.delete('resume');const identity=pathname+'?'+identityParams.toString();
  if(lastReadingIdentity!==identity&&!params.has('section')&&!params.has('resume')){const control=restoreControl?$(restoreControl):null,heading=main.querySelector('h1');if(control)control.focus({preventScroll:true});else if(heading){heading.tabIndex=-1;heading.focus({preventScroll:true});}const live=$('route-announcement');if(live)live.textContent=control?.selectedOptions?.[0]?control.selectedOptions[0].textContent+' opened.':document.title;}
  lastReadingIdentity=identity;
  main.classList.remove('stagger');void main.offsetWidth;main.classList.add('stagger');
  const section=params.get('section')||(page==='lesson'&&params.get('view')==='workbook'&&/^\d+$/.test(params.get('cell')||'')?'cell-'+params.get('cell'):null);if(section)setTimeout(()=>{const target=document.getElementById(section);if(target){for(let parent=target.parentElement;parent;parent=parent.parentElement)if(parent.tagName==='DETAILS')parent.open=true;target.scrollIntoView({block:'start'});target.tabIndex=-1;target.focus({preventScroll:true});}},80);
 }catch(error){if(version===routeVersion)main.innerHTML=`<div class="error-panel"><h1>Let’s get you back to learning.</h1><p>${esc(error.message)}</p><a class="button" href="#/curriculum">Open the course map →</a></div>`;}
}
function syncSidebar(){$('sidebar').inert=state.focus||(matchMedia('(max-width:850px)').matches&&!document.body.classList.contains('menu-open'));}
window.addEventListener('resize',()=>{if(!matchMedia('(max-width:850px)').matches&&document.body.classList.contains('menu-open'))closeMenu();else syncSidebar();});
function closeMenu(){document.body.classList.remove('menu-open');$('menu-button').setAttribute('aria-expanded','false');$('menu-backdrop').hidden=true;document.querySelector('.workspace').inert=false;syncSidebar();}
$('sidebar').addEventListener('click',e=>{
 const link=e.target.closest('a');
 if(link?.href===location.href && document.body.classList.contains('menu-open')){
  closeMenu();
  $('menu-button').focus();
 }
});
document.querySelector('.skip-link').addEventListener('click',e=>{e.preventDefault();main.focus();main.scrollIntoView();});
$('menu-button').addEventListener('click',()=>{state.focus=false;document.body.classList.remove('focused');$('focus-button').setAttribute('aria-pressed','false');save();document.body.classList.add('menu-open');$('menu-button').setAttribute('aria-expanded','true');$('menu-backdrop').hidden=false;document.querySelector('.workspace').inert=true;syncSidebar();$('close-menu').focus();});$('close-menu').addEventListener('click',()=>{closeMenu();$('menu-button').focus();});$('menu-backdrop').addEventListener('click',closeMenu);
$('focus-button').addEventListener('click',()=>{state.focus=!state.focus;document.body.classList.toggle('focused',state.focus);$('focus-button').setAttribute('aria-pressed',String(state.focus));syncSidebar();save();});
main.addEventListener('change',e=>{if(e.target.dataset.milestone){const n=e.target.dataset.number;state.weeks[n]??={};state.weeks[n][e.target.dataset.milestone]=e.target.checked;save();if(location.hash.startsWith('#/progress')){const count=milestoneCount(state);main.querySelector('.progress-summary strong').innerHTML=`${count}<span style="font-size:18px"> /104</span>`;main.querySelector('.progress-strip span').style.width=count/104*100+'%';}}});
main.addEventListener('input',e=>{if(e.target.dataset.note){state.weeks[e.target.dataset.note]??={};state.weeks[e.target.dataset.note].note=e.target.value;clearTimeout(saveTimer);savedStatus(true);saveTimer=setTimeout(save,400);}});
main.addEventListener('click',e=>{if(e.target.closest('[data-print]'))window.print();});
window.addEventListener('scroll',()=>{if(!state.last||!location.hash.startsWith(state.last.route))return;state.last.y=window.scrollY;clearTimeout(scrollTimer);scrollTimer=setTimeout(save,250);});
window.addEventListener('message',e=>{if(e.origin!==location.origin||e.data?.type!=='study-lab-height')return;const height=Number(e.data.height);if(!Number.isFinite(height))return;for(const frame of document.querySelectorAll('iframe'))if(frame.contentWindow===e.source)frame.style.height=Math.max(400,Math.min(10000,height+20))+'px';});
async function openSearch() {
  if (!$('search-dialog').open) $('search-dialog').showModal();
  $('search-input').focus();
  if (search) return showSearch();
  if (searchRequest) return;
  const results = $('search-results');
  results.innerHTML = '<p class="search-help">Loading the complete course index…</p>';
  try {
    searchRequest = fetchJSON('search.json', 'Search unavailable');
    const documents = await searchRequest;
    search = createSearch(documents.map(doc => ({...doc, title:documentTitle(doc)})));
    showSearch();
  } catch {
    results.innerHTML = '<p class="search-help">Search could not load. Try reopening it.</p>';
  } finally {
    searchRequest = null;
  }
}

function showSearch() {
  if (!search) return;
  const query = $('search-input').value.trim();
  const results = $('search-results');
  if (!query) {
    results.innerHTML = '<p class="search-help">Search across the 26 companions, full lessons, workbook explanations, research and code.</p>';
    return;
  }
  results.innerHTML = search(query).map(r =>
    `<a class="search-result" href="${esc(r.route)}"><small>${esc(r.kind)}</small><h3>${esc(r.title)}</h3><p>${esc(r.snippet)}…</p></a>`
  ).join('') || '<p class="search-help">No matches. Try a shorter term, an acronym, or a related concept.</p>';
}
$('search-button').addEventListener('click',openSearch);$('search-input').addEventListener('input',showSearch);$('search-results').addEventListener('click',e=>{if(e.target.closest('a'))$('search-dialog').close();});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('search-dialog').open){e.preventDefault();$('search-dialog').close();return;}if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();openSearch();}if(e.key==='Escape'&&document.body.classList.contains('menu-open')){closeMenu();$('menu-button').focus();}if(e.key==='Tab'&&document.body.classList.contains('menu-open')){const nodes=[...$('sidebar').querySelectorAll('a,button,summary')].filter(n=>n.getClientRects().length);const first=nodes[0],last=nodes.at(-1);if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}});
window.addEventListener('hashchange',render);
window.addEventListener('pagehide',flush);window.addEventListener('beforeunload',flush);
document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='hidden')flush();});
let syncTimer;window.addEventListener('storage',event=>{if(event.key!==KEY&&!event.key?.startsWith(FIELD_PREFIX)&&!event.key?.startsWith(NOTE_PREFIX))return;clearTimeout(syncTimer);syncTimer=setTimeout(()=>{
 const focused=document.activeElement?.dataset.note,protectedPaths=focused?[`weeks/${focused}/note`]:[];
 state=progressStore.sync(state,protectedPaths);storageOK=progressStore.ok;applyReading(state);document.body.classList.toggle('focused',state.focus);$('focus-button').setAttribute('aria-pressed',String(state.focus));syncSidebar();savedStatus();
 document.querySelectorAll('[data-milestone]').forEach(input=>input.checked=!!state.weeks[input.dataset.number]?.[input.dataset.milestone]);
 document.querySelectorAll('[data-note]').forEach(input=>{if(input!==document.activeElement)input.value=state.weeks[input.dataset.note]?.note||'';});
 if(location.hash==='#/progress')progress();
 if(Object.keys(state.conflicts).length)toast('A different note version is preserved in Your progress.');
 },60);});
try {
  // Older HTML already in transit may still need the standalone catalog.
  const embedded = $('course-catalog');
  catalog = embedded ? JSON.parse(embedded.textContent) : await fetchJSON('catalog.json', 'Course index unavailable.');
  sidebar();
  document.body.classList.toggle('focused', state.focus);
  $('focus-button').setAttribute('aria-pressed', String(state.focus));
  await render();
} catch {
  main.innerHTML='<div class="error-panel"><h1>The course could not load.</h1><p>Reload this page. For a local copy, open it through the supplied HTTP server rather than file://.</p></div>';
}
