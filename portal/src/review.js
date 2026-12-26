import {QUESTION_BY_ID,questionsForWeek} from './review-content.js';
import {normalizeQuizRecord,recordAnswer,markUncertain,reviewQueue,reviewStats,reviewStatus} from './review-model.js';

const escape = value => String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const kinds = {concept:'Spot the misconception',calculate:'Calculate or test an assumption',transfer:'Transfer the idea'};
let mounts = 0;
const dateLabel = value => new Date(value).toLocaleString(undefined,{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
const scheduling = 'Missed answers return in 10 minutes; correct but unsure answers in 1 day; confident correct answers in 3 days, then 6, 12, 24 and at most 30 days after successful due reviews. You can practise earlier. These are simple practice intervals, not a mastery estimate.';

function card(question,prefix,record) {
  const id = `${prefix}-${question.id}`, status = reviewStatus(record);
  const previous = record ? `${status.attempted?`Latest answer: ${record.correct?'correct':'needs another look'} · ${record.attempts} ${record.attempts===1?'attempt':'attempts'}`:'Not answered yet'} · ${record.confidence==='unsure'?'marked unsure':'confident'} · ${status.due?'review due now':`next review ${dateLabel(record.nextReview)}`}` : 'No attempt recorded yet.';
  return `<section class="review-question" data-review-question="${question.id}" aria-labelledby="${id}-title">
    <p class="eyebrow">Week ${question.week} · ${kinds[question.kind]}</p>
    <h3 id="${id}-title">${escape(question.prompt)}</h3>
    <p class="review-previous" data-review-previous>${escape(previous)}</p>
    <form data-review-form="${question.id}">
      <fieldset class="review-choices"><legend>Choose your answer</legend>${question.choices.map((choice,index)=>`<label class="review-choice"><input type="radio" name="answer-${id}" value="${index}" required><span>${escape(choice)}</span></label>`).join('')}</fieldset>
      <fieldset class="review-confidence"><legend>How confident are you?</legend><label><input type="radio" name="confidence-${id}" value="unsure" required> Unsure / working it out</label><label><input type="radio" name="confidence-${id}" value="confident" required> Confident in my reasoning</label></fieldset>
      <div class="review-actions"><button class="button small" type="submit">Check answer</button><button class="button secondary small" type="button" data-review-unsure="${question.id}">Save for review without answering</button></div>
    </form>
    <div class="review-feedback" data-review-feedback role="status" aria-live="polite" aria-atomic="true"></div>
  </section>`;
}

function connect(host,{state,onChange,getState},prefix,onRecord=()=>{}) {
  const controller = new AbortController(), quiz = {...(state?.quiz||{})};
  let disposed = false;
  function refreshRecords(){
    const fresh=getState?.();
    if(fresh&&typeof fresh.quiz==='object'){
      for(const id of Object.keys(quiz))delete quiz[id];
      Object.assign(quiz,fresh.quiz);
    }
  }
  const on = (type,callback) => host.addEventListener(type,callback,{signal:controller.signal});
  function save(id,record) {
    quiz[id]=record;
    onChange?.(id,record);
    if (!disposed) onRecord(quiz);
  }
  function showPrior(element,record) {
    const status=reviewStatus(record);
    element.querySelector('[data-review-previous]').textContent=`${status.attempted?`Latest answer: ${record.correct?'correct':'needs another look'} · ${record.attempts} ${record.attempts===1?'attempt':'attempts'}`:'Not answered yet'} · ${record.confidence==='unsure'?'marked unsure':'confident'} · ${status.due?'review due now':`next review ${dateLabel(record.nextReview)}`}`;
  }
  on('submit',event=>{
    if(disposed)return;
    const form=event.target.closest('[data-review-form]');
    if (!form || !host.contains(form)) return;
    event.preventDefault();
    // Also guard synthetic submissions: native required fields alone do not
    // protect programmatic submit events.
    const answer=form.querySelector('.review-choices input:checked');
    const confidence=form.querySelector('.review-confidence input:checked');
    if (!answer || !confidence) { form.reportValidity(); return; }
    const id=form.dataset.reviewForm, question=QUESTION_BY_ID[id], element=form.closest('[data-review-question]');
    if (form.dataset.submitted) return;
    refreshRecords();
    const record=recordAnswer(id,Number(answer.value),confidence.value,quiz[id]);
    form.dataset.submitted='true';
    for(const fieldset of form.querySelectorAll('fieldset'))fieldset.disabled=true;
    form.querySelector('[type="submit"]').disabled=true;
    const result=element.querySelector('[data-review-feedback]');
    result.className=`review-feedback ${record.correct?'review-correct':'review-repair'}`;
    result.innerHTML=`<p><strong>${record.correct?'Correct — now explain why.':'Not quite — inspect the reasoning.'}</strong> ${escape(question.feedback[record.answer])}</p>${record.correct?'':`<p><strong>Answer:</strong> ${escape(question.choices[question.correctIndex])} ${escape(question.feedback[question.correctIndex])}</p>`}<div class="review-repair-links"><a href="${question.repair.route}">${escape(question.repair.label)} →</a><a href="${question.handoff.route}">${escape(question.handoff.label)} →</a><a href="${question.handoff.source}" target="_blank" rel="noopener noreferrer">Inspect the matching code on GitHub ↗</a></div><p class="review-code-task"><strong>Take it into Jupyter:</strong> ${escape(question.handoff.task)}</p><p class="review-schedule">Next review: ${escape(dateLabel(record.nextReview))}. ${record.correct&&record.confidence==='unsure'?'Correct and unsure are recorded separately. ':''}Your manual lesson milestones are unchanged.</p><button type="button" class="button secondary small" data-review-retry="${id}">Try again with answers hidden</button>`;
    showPrior(element,record);save(id,record);
  });
  on('click',event=>{
    if(disposed)return;
    const retry=event.target.closest('[data-review-retry]');
    if(retry&&host.contains(retry)) {
      const id=retry.dataset.reviewRetry,element=retry.closest('[data-review-question]');
      refreshRecords();
      element.outerHTML=card(QUESTION_BY_ID[id],prefix,normalizeQuizRecord(id,quiz[id]));
      host.querySelector(`[data-review-question="${id}"] .review-choices input`)?.focus();
      return;
    }
    const unsure=event.target.closest('[data-review-unsure]');
    if(unsure&&host.contains(unsure)) {
      const id=unsure.dataset.reviewUnsure,element=unsure.closest('[data-review-question]');
      refreshRecords();
      const record=markUncertain(id,quiz[id]);
      showPrior(element,record);
      const feedback=element.querySelector('[data-review-feedback]');
      if(element.querySelector('form').dataset.submitted){
        const schedule=feedback.querySelector('.review-schedule');
        if(schedule)schedule.textContent='Review due now because you marked this idea unsure. Your manual lesson milestones are unchanged.';
        let message=feedback.querySelector('[data-review-unsure-note]');
        if(!message){message=document.createElement('p');message.dataset.reviewUnsureNote='true';feedback.append(message);}
        message.textContent='Marked unsure and added to your review queue now. The recorded answer and attempt count are unchanged.';
      }else{
        feedback.className='review-feedback';
        feedback.innerHTML='<p><strong>Saved to your review queue as unsure.</strong> This did not submit an answer or change your manual milestones. You can answer when ready.</p>';
      }
      save(id,record);
    }
  });
  return {quiz,refreshRecords,dispose(){disposed=true;controller.abort();}};
}

export function mountDiagnostics(host,{week,state,onChange,getState}) {
  const questions=questionsForWeek(week);
  if(!questions.length)throw new RangeError('No diagnostics for that week.');
  const prefix=`diagnostics-${++mounts}`;
  host.innerHTML=`<section class="review-diagnostics" aria-labelledby="${prefix}-heading"><div class="review-heading"><div><p class="eyebrow">Retrieve before rereading</p><h2 id="${prefix}-heading">Can you use the idea?</h2><p>Three short checks: a misconception, a calculation or assumption, and a new situation. Choose your answer and confidence before revealing feedback.</p></div><a class="text-link" href="#/review">Your revision queue →</a></div><p class="review-separation">Answers and confidence are saved separately from your self-reported lesson milestones. A correct click is a prompt to explain your reasoning, not proof of mastery.</p>${questions.map(q=>card(q,prefix,normalizeQuizRecord(q.id,state?.quiz?.[q.id]))).join('')}<details class="review-method"><summary>How the practice schedule works</summary><p>${scheduling}</p><p>Progress stays on this device unless you export and import a backup. This question bank and your workbook attempts are complementary evidence.</p></details></section>`;
  return connect(host,{state,onChange,getState},prefix).dispose;
}

function reviewControls(prefix, weeks, firstVisit) {
  const counts = `<div class="review-stats" data-review-stats aria-live="polite"></div>
    <p class="review-separation">Counts describe your latest answer to each question. They are separate from manual milestones and are not a course grade. Nothing here requires an account or cookies.</p>`;
  const filters = `<div class="review-filters">
    <label for="${prefix}-filter">Choose a queue
      <select id="${prefix}-filter" data-review-filter>
        <option value="priority" selected>Needs attention: missed, unsure or due</option>
        <option value="due">Scheduled reviews due now</option>
        <option value="missed">Latest answer was missed</option>
        <option value="unsure">Marked unsure</option>
        <option value="all">All 78 questions, including new ones</option>
      </select>
    </label>
    <label for="${prefix}-week">Weeks to mix
      <select id="${prefix}-week" data-review-week>
        <option value="" selected>All weeks</option>
        ${weeks.map(w=>`<option value="${String(w.number).padStart(2,'0')}">Week ${String(w.number).padStart(2,'0')} · ${escape(w.title)}</option>`).join('')}
      </select>
    </label>
    <button type="button" class="button secondary small" data-review-refresh>Refresh queue</button>
  </div>`;
  if (!firstVisit) return counts + filters;
  return `<section class="review-empty" data-review-welcome>
      <h2>Start with Week 1</h2>
      <p>Try three questions about bandits, or choose a question from another week.</p>
      <section class="review-actions" aria-label="Practice options">
        <button type="button" class="button small" data-review-start>Practise Week 1</button>
        <button type="button" class="button secondary small" data-review-all>Browse all 78 questions</button>
      </section>
      <a href="#/lesson/01?view=guide">Read the Week 1 guide →</a>
    </section>
    <details class="review-method" data-review-options><summary>Filter by week or review status</summary>${filters}</details>
    <details class="review-method"><summary>Your practice counts</summary>${counts}</details>`;
}

function emptyQueue(filtered) {
  const title = filtered ? 'No questions match these filters' : 'You’re caught up';
  const message = filtered
    ? 'Choose another week or queue to see more questions.'
    : 'You can practise early or return when a scheduled review is due.';
  return `<section class="review-empty"><h2>${title}</h2><p>${message}</p>
    <button type="button" class="button small" data-review-all>Browse all questions</button>
    <a href="#/lesson/01?view=guide">Begin with week 01 →</a></section>`;
}

export function mountReview(host,{state,onChange,catalog,getState}) {
  const prefix = `review-${++mounts}`;
  const weeks = catalog?.weeks || Array.from({length:26},(_,index)=>({number:index+1,title:`Week ${String(index+1).padStart(2,'0')}`}));
  const connected = connect(host,{state,onChange,getState},prefix,stats);
  connected.refreshRecords();
  const firstVisit = Object.keys(connected.quiz).length === 0;
  host.innerHTML = `<section class="review-page" aria-labelledby="${prefix}-heading">
    <p class="eyebrow">${firstVisit ? 'Practice across 26 weeks' : 'A little retrieval, across the course'}</p>
    <h1 id="${prefix}-heading">Your revision queue</h1>
    <p class="review-intro">${firstVisit
      ? 'Practise a few questions now. Any you miss or mark as unsure will appear here for review.'
      : 'Practise missed or uncertain ideas across weeks. Check your reasoning, then open the exact explanation or related notebook exercise.'}</p>
    ${reviewControls(prefix, weeks, firstVisit)}
    <p class="review-queue-note" data-review-queue-note></p>
    <div data-review-cards></div>
    <div class="review-pagination" data-review-pagination></div>
    <details class="review-method"><summary>What changes your schedule?</summary>
      <p>${scheduling}</p>
      <p>Answers stay visible until you try again, refresh the queue or leave this page. Revisiting a question hides the previous answer so you can retrieve it again. Marking unsure without answering records no quiz attempt.</p>
      <p>Use the progress page to export a backup or move your notes and answers to another device.</p>
    </details><a class="text-link" href="#/progress">Progress, notes and backup →</a>
  </section>`;
  const cards = host.querySelector('[data-review-cards]');
  const filter = host.querySelector('[data-review-filter]');
  const week = host.querySelector('[data-review-week]');
  const note = host.querySelector('[data-review-queue-note]');
  const welcome = host.querySelector('[data-review-welcome]');
  const options = host.querySelector('[data-review-options]');
  const controller = new AbortController();
  let page = 0, queue = [];
  function stats(quiz) {
    const data = reviewStats(quiz);
    const counts = [['answered',data.attempted],['latest correct',data.correct],['missed',data.missed],['unsure',data.unsure],['due now',data.due]];
    host.querySelector('[data-review-stats]').innerHTML = counts.map(([label,value])=>`<div><strong>${value}</strong><span>${label}</span></div>`).join('');
  }
  function draw({focus=false}={}) {
    stats(connected.quiz);
    const start = page * 6;
    const slice = queue.slice(start, start + 6);
    const filtered = filter.value !== 'priority' || Boolean(week.value);
    note.hidden = Boolean(welcome && !filtered && !Object.keys(connected.quiz).length);
    if (note.hidden) options.before(welcome);
    else welcome?.remove();
    note.textContent = queue.length
      ? `Showing ${start+1}–${start+slice.length} of ${queue.length} questions. ${week.value ? '' : 'Different weeks are interleaved. '}Refresh after answering to update this selection.`
      : 'No questions in this queue right now.';
    cards.innerHTML = slice.map(({question}) => card(question,prefix,normalizeQuizRecord(question.id,connected.quiz[question.id]))).join('');
    if (!slice.length && !note.hidden) cards.innerHTML = emptyQueue(filtered);
    host.querySelector('[data-review-pagination]').innerHTML = queue.length > 6
      ? `<button type="button" class="button secondary small" data-review-page="previous" ${page===0?'disabled':''}>← Previous six</button><span>Set ${page+1} of ${Math.ceil(queue.length/6)}</span><button type="button" class="button secondary small" data-review-page="next" ${start+6>=queue.length?'disabled':''}>Next six →</button>` : '';
    if (focus) {
      const title = cards.querySelector('h2,h3');
      title.tabIndex = -1;
      title.focus();
    }
  }
  function refresh(focus=false) {
    connected.refreshRecords();
    queue = reviewQueue(connected.quiz,{filter:filter.value,week:week.value});
    page = 0;
    draw({focus});
  }
  function startPractice(selectedWeek) {
    filter.querySelector('[value="all"]').selected = true;
    week.querySelector(`[value="${selectedWeek}"]`).selected = true;
    if (options) options.open = true;
    refresh(true);
  }
  host.addEventListener('change',event=>{
    if (event.target !== filter && event.target !== week) return;
    refresh();
  },{signal:controller.signal});
  host.addEventListener('click',event=>{
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    if (button.hasAttribute('data-review-refresh')) refresh();
    if (button.hasAttribute('data-review-start')) startPractice('01');
    if (button.hasAttribute('data-review-all')) startPractice('');
    if (button.dataset.reviewPage) {
      page += button.dataset.reviewPage === 'next' ? 1 : -1;
      draw({focus:true});
    }
  },{signal:controller.signal});
  refresh();
  return ()=>{controller.abort();connected.dispose();};
}
