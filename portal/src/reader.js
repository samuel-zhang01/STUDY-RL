import {REPO,github} from './notebooks.js';
export const sectionRoute=(route,id)=>{const [base,query='']=route.split('?'),params=new URLSearchParams(query);params.delete('resume');params.set('section',id);return base+'?'+params.toString();};
export const issueURL=(doc,route)=>{const params=new URLSearchParams({title:`Teaching correction: ${doc.path}`,body:`Source: ${github(doc.path)}\nReading: https://study-rl.samuelzhang.co.uk/${route}\n\nWhat seems incorrect or unclear?\n\nSuggested correction and evidence:\n`});return `${REPO}/issues/new?${params}`;};
export function readingToolbar(){return '<details class="reader-settings"><summary>Reading settings</summary><div class="reading-toolbar" aria-label="Reading preferences"><label>Text size <select data-reading-size><option value="90">90%</option><option value="100">100%</option><option value="110">110%</option><option value="120">120%</option><option value="130">130%</option></select></label><label>Line width <select data-reading-width><option value="comfortable">Comfortable</option><option value="wide">Wide</option></select></label><span>Settings stay in this browser.</span></div></details>';}
export function applyReading(state){document.documentElement.style.setProperty('--reading-scale',state.reading.size/100);document.body.classList.toggle('reading-wide',state.reading.width==='wide');document.querySelectorAll('[data-reading-size]').forEach(n=>n.value=state.reading.size);document.querySelectorAll('[data-reading-width]').forEach(n=>n.value=state.reading.width);}
// Keep the article mounted when moving between sections. This preserves
// in-progress experiments, disclosure state and the learner's working context.
function mountSectionNav(doc, article) {
 const headings = doc.toc.map(h => document.getElementById(h.id));
 if (!headings.length || headings.some(h => !h || !article.contains(h))) return () => {};
 const nav = document.getElementById('section-nav').content.firstElementChild.cloneNode(true);
 const select = nav.querySelector('select');
 const previous = nav.querySelector('[data-jump="previous"]');
 const next = nav.querySelector('[data-jump="next"]');
 const mobile = matchMedia('(max-width:850px)');
 select.add(new Option('Introduction', ''));
 doc.toc.forEach(({title,id},i) => select.add(new Option(`${i+1}/${headings.length} · ${title}`, id)));
 nav.hidden = true;
 article.after(nav);
 let frame, landing;
 function sync() {
   frame = null;
   const bounds = article.getBoundingClientRect();
   nav.hidden = !mobile.matches || bounds.top > 96 || bounds.bottom < 120;
   if (nav.hidden) return;
   // A short last section may hit the end of the document before reaching
   // the sticky header. Honour an explicit jump until the reader moves.
   if (landing && Math.abs(scrollY - landing.y) > 1) landing = null;
   const index = landing?.index ?? (headings.findLastIndex(h =>
     h.getClientRects().length && h.getBoundingClientRect().top <= 112) + 1);
   if (select.selectedIndex !== index) select.selectedIndex = index;
   previous.disabled = index === 0;
   next.disabled = index === headings.length;
 }
 function schedule() {
   if (!frame && mobile.matches) frame = requestAnimationFrame(sync);
 }
 function jump(index) {
   const target = index ? headings[index-1] : article;
   for (let p=target.parentElement; p && p!==article.parentElement; p=p.parentElement) {
     if (p.tagName === 'DETAILS') p.open = true;
   }
   history.replaceState(null,'',index ? sectionRoute(doc.route,target.id) : doc.route);
   target.tabIndex = -1;
   target.focus({preventScroll:true});
   target.scrollIntoView({block:'start',behavior:'instant'});
   landing = {index,y:scrollY};
   sync();
 }
 select.addEventListener('change', () => jump(select.selectedIndex));
 previous.addEventListener('click', () => jump(select.selectedIndex-1));
 next.addEventListener('click', () => jump(select.selectedIndex+1));
 nav.querySelector('[data-jump="top"]').addEventListener('click', () => {
   history.replaceState(null,'',doc.route);
   document.getElementById('main').focus({preventScroll:true});
   window.scrollTo({top:0,behavior:'instant'});
 });
 const observer = new ResizeObserver(schedule);
 observer.observe(article);
 mobile.addEventListener('change',sync);
 window.addEventListener('scroll',schedule,{passive:true});
 sync();
 return () => {
   observer.disconnect();
   cancelAnimationFrame(frame);
   window.removeEventListener('scroll',schedule);
   mobile.removeEventListener('change',sync);
   nav.remove();
 };
}


export function mountReader(doc,{getState,onChange,onBookmark,toast}){
 const article=document.getElementById('article');if(!article)return()=>{};
 applyReading(getState());const controls=document.querySelector('.reading-toolbar'),route=doc.route;
 const change=e=>{const reading={...getState().reading};if(e.target.matches('[data-reading-size]'))reading.size=Number(e.target.value);else if(e.target.matches('[data-reading-width]'))reading.width=e.target.value;else return;onChange(reading);applyReading(getState());};controls?.addEventListener('change',change);
 const link=async id=>{const value=new URL(sectionRoute(route,id),location.href).href;try{await navigator.clipboard.writeText(value);toast('Section link copied.');}catch{toast('Copy the link from the address bar.');location.hash=sectionRoute(route,id);}};
 for(const heading of article.querySelectorAll('h2[id],h3[id]')){
  const label=heading.cloneNode(true);for(const hidden of label.querySelectorAll('annotation,.katex-html,.section-actions'))hidden.remove();
  const title=label.textContent.replace(/\s+/g,' ').trim(),wrapper=document.createElement('div');wrapper.className='section-heading';
  const actions=document.createElement('details');actions.className='section-actions';
  const summary=document.createElement('summary');summary.textContent='⋯';summary.title='Section tools';summary.setAttribute('aria-label','Section tools for '+title);
  const menu=document.createElement('div');menu.className='section-action-menu';menu.setAttribute('role','group');menu.setAttribute('aria-label','Actions for '+title);
  const copy=document.createElement('button');copy.type='button';copy.textContent='Copy section link';copy.setAttribute('aria-label','Copy link to '+title);copy.addEventListener('click',()=>{link(heading.id);actions.open=false;summary.focus({preventScroll:true});});
  const bookmark=document.createElement('button');bookmark.type='button';bookmark.textContent='Save section';bookmark.setAttribute('aria-label','Bookmark '+title);bookmark.addEventListener('click',()=>{onBookmark(sectionRoute(route,heading.id),title);actions.open=false;summary.focus({preventScroll:true});});
  menu.append(copy,bookmark);actions.append(summary,menu);heading.before(wrapper);wrapper.append(heading,actions);
  actions.addEventListener('toggle',()=>{if(actions.open)for(const other of article.querySelectorAll('.section-actions[open]'))if(other!==actions)other.open=false;});
  actions.addEventListener('keydown',e=>{if(e.key==='Escape'){actions.open=false;summary.focus();e.stopPropagation();}});
 }
 const equations=[];let count=0;
 for(const equation of article.querySelectorAll('.katex-display')){
  count++;equation.dataset.equationNumber=count;let anchor=equation.previousElementSibling;
  if(!anchor?.classList.contains('equation-anchor')){anchor=document.createElement('span');anchor.id='display-equation-'+count;anchor.className='equation-anchor';equation.before(anchor);}
  const block=document.createElement('div');block.className='equation-block';equation.before(block);block.append(equation);
  const tools=document.createElement('div');tools.className='equation-tools';
  const hint=document.createElement('span');hint.className='math-overflow-hint';hint.id='math-scroll-hint-'+count;hint.textContent='Scroll equation →';
  const copy=document.createElement('button');copy.type='button';copy.className='equation-link';copy.textContent='Copy equation link';copy.setAttribute('aria-label','Copy link to equation '+count);copy.addEventListener('click',()=>link(anchor.id));tools.append(hint,copy);block.append(tools);
  equation.addEventListener('scroll',()=>{const left=equation.scrollLeft>2,right=equation.scrollLeft+equation.clientWidth<equation.scrollWidth-2;hint.textContent=(left?'← ':'')+'Scroll equation'+(right?' →':'');});
  equations.push({equation,block,hint});
 }
 for(const p of article.querySelectorAll('p')){const start=p.querySelector(':scope > strong:first-child')?.textContent?.toLowerCase()||'';for(const kind of ['assumption','worked example','common mistake','check yourself'])if(start.startsWith(kind))p.classList.add('teaching-callout');}
 if(document.querySelector('.notebook-bridge')){
  article.querySelector('.workbook-notice')?.remove();
  const status=article.querySelector('.execution-status');if(status){const receipt=document.createElement('details');receipt.className=status.className+' execution-receipt';const summary=document.createElement('summary');summary.textContent=status.classList.contains('execution-missing')?'Reference outputs unavailable · run the notebook locally':'Recorded reference output · check your own implementation independently';const body=document.createElement('div');while(status.firstChild)body.append(status.firstChild);receipt.append(summary,body);status.replaceWith(receipt);}
 }
 for (const equation of article.querySelectorAll('.math.inline')) equations.push({equation});
 function scrollFocus() {
   // Measure the whole article before changing any styles. Each hint can
   // change the line wrapping and otherwise force layout for the next read.
   const overflows = equations.map(({equation}) => equation.scrollWidth > equation.clientWidth + 1);
   equations.forEach((item, index) => {
     const overflow = overflows[index];
     if (item.overflow === overflow) return;
     item.overflow = overflow;
     const {equation, block, hint} = item;
     if (block) {
       block.dataset.overflow = String(overflow);
       hint.hidden = !overflow;
     }
     if (!overflow) {
       equation.removeAttribute('tabindex');
       equation.removeAttribute('role');
       equation.removeAttribute('aria-label');
       if (block) equation.removeAttribute('aria-describedby');
       else {
         equation.removeAttribute('title');
         delete equation.dataset.overflow;
       }
       return;
     }
     equation.tabIndex = 0;
     equation.setAttribute('role', 'region');
     if (block) {
       equation.setAttribute('aria-label', 'Equation ' + equation.dataset.equationNumber + '; scroll horizontally with arrow keys or swipe');
       equation.setAttribute('aria-describedby', hint.id);
     } else {
       equation.setAttribute('aria-label', 'Mathematical expression; scroll horizontally to read');
       equation.title = 'Scroll horizontally to read the full expression';
       equation.dataset.overflow = 'true';
     }
   });
 }
 const removeNav=mountSectionNav(doc,article);
 // Showing a horizontal-scroll hint can itself change the article's height.
 // Apply that layout change outside WebKit's resize notification cycle.
 let mathFrame;
 const observer=new ResizeObserver(()=>{
   cancelAnimationFrame(mathFrame);
   mathFrame=requestAnimationFrame(scrollFocus);
 });
 observer.observe(article);
 scrollFocus();
 document.fonts.ready.then(()=>{if(article.isConnected)scrollFocus();});
 return()=>{removeNav();observer.disconnect();cancelAnimationFrame(mathFrame);controls?.removeEventListener('change',change);};
}
export function mountFigureZoom(article){
 if(!article)return()=>{};let modal=null,opener=null;
 function open(target,title,button){
  opener=button;modal=document.createElement('dialog');modal.className='figure-dialog';modal.setAttribute('aria-label','Enlarged diagram');
  const bar=document.createElement('div');bar.className='figure-dialog-bar';const heading=document.createElement('h2');heading.textContent=title;
  const close=document.createElement('button');close.type='button';close.className='button secondary small';close.textContent='Close diagram';close.addEventListener('click',()=>modal.close());
  const label=document.createElement('label');label.textContent='Zoom ';const zoom=document.createElement('input');zoom.type='range';zoom.min='100';zoom.max='300';zoom.step='25';zoom.value='100';label.append(zoom);
  const value=document.createElement('output');value.textContent='100%';label.append(value);bar.append(heading,label,close);
  const canvas=document.createElement('div');canvas.className='figure-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Diagram; scroll to explore at higher zoom');
  const img=document.createElement('img');img.alt=title;
  if(target.tagName.toLowerCase()==='svg'){
   const svg=target.cloneNode(true);svg.setAttribute('xmlns','http://www.w3.org/2000/svg');svg.style.maxWidth='none';svg.removeAttribute('height');svg.setAttribute('width','1400');img.src=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}));
  }else img.src=target.src;
  img.style.width='100%';img.style.maxWidth='none';canvas.append(img);zoom.addEventListener('input',()=>{img.style.width=zoom.value+'%';value.textContent=zoom.value+'%';});
  modal.append(bar,canvas);modal.addEventListener('close',()=>{if(img.src.startsWith('blob:'))URL.revokeObjectURL(img.src);modal.remove();modal=null;opener?.focus();},{once:true});document.body.append(modal);modal.showModal();close.focus();
 }
 for(const target of article.querySelectorAll('img,.mermaid svg')){
  const wrapper = target.closest('.mermaid') || target;
  if (wrapper.dataset.zoomReady) continue;
  wrapper.dataset.zoomReady = 'true';
  const title=target.closest('figure')?.querySelector('figcaption')?.textContent||target.getAttribute('alt')||target.querySelector('title')?.textContent||'Lesson diagram';
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'figure-zoom button secondary small';
  button.textContent = 'Enlarge diagram ↗';
  button.setAttribute('aria-label', 'Enlarge ' + title);
  // A font fallback may replace the SVG while leaving the zoom control in place.
  button.addEventListener('click', () => open(wrapper.querySelector('svg') || target, title, button));
  wrapper.after(button);
 }
 return()=>{if(modal)modal.close();};
}
