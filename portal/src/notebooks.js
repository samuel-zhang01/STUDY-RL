export const REPO='https://github.com/samuel-zhang01/STUDY-RL';
const pad=n=>String(n).padStart(2,'0');
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const github=(file,folder=false)=>`${REPO}/${folder?'tree':'blob'}/main/${file}`;
export function notebookLinks(w,{preview=false}={}){
 const folder=w.notebook.split('/')[0];
 return `<div class="download-actions"><div class="download-primary-actions"><a class="button" href="assets/bundles/week-${pad(w.number)}.zip" download>Download week ${pad(w.number)} bundle ↓</a>${preview?`<a class="button secondary" href="#/lesson/${pad(w.number)}?view=workbook">Preview this workbook →</a>`:''}</div><details class="download-other-formats"><summary>Notebook only & source files</summary><p>The notebook-only file needs the matching project and shared helpers.</p><a href="assets/${w.notebook}" download>Notebook only (.ipynb) ↓</a><a href="${github(w.notebook)}" target="_blank" rel="noopener">Preview notebook on GitHub ↗</a><a href="${github(folder,true)}" target="_blank" rel="noopener">Project & exercises on GitHub ↗</a></details></div>`;
}
export function startHTML(){
 return `<div class="page-heading"><div><p class="eyebrow">Start here · your first 30 minutes</p><h1>Read an idea. Make a prediction.<br>Test it for yourself.</h1><p>This website is the entrance to the entire course: 26 teaching companions, full lessons, visual experiments and downloadable Jupyter workbooks. Begin with a browser; add Python when you are ready to code.</p></div></div>
 <div class="journey-steps">
 <section><span class="journey-number">01</span><h2>Understand the decision</h2><p>Open <a href="#/lesson/01?view=guide">Week 1’s teaching companion</a>. Read the question and worked example. Pause before revealing an answer: write down your prediction and the assumption behind it.</p><p><strong>About 10 minutes.</strong> You need averages and basic probability. The <a href="#/routes">learning routes</a> include a prerequisite check and paths for returning students.</p></section>
 <section><span class="journey-number">02</span><h2>Make the mechanism visible</h2><p>Try <a href="#/labs?experiment=courier-bandit">one route choice</a>, then compare <a href="#/labs?experiment=bandits">exploration strategies</a>. Change one control at a time. Read the axes, units and assumptions; inspect the values behind the plot.</p><p><strong>About 10 minutes.</strong> Explain a result before changing the next input. Compare independent runs before drawing a conclusion.</p></section>
 <section><span class="journey-number">03</span><h2>Connect the explanation to code</h2><p>Read the <a href="#/lesson/01?view=workbook">workbook here</a>, then <a href="#/downloads?week=1">download the weekly bundle</a> for Jupyter. Its project and shared helpers are included. Predict a changed-input result before executing it.</p><p><strong>About 10 minutes to inspect.</strong> Installation and a full implementation take longer. Reference cells show an example working; attempt an exercise in a new cell before looking at its solution.</p></section>
 <section><span class="journey-number">04</span><h2>Leave evidence for your next session</h2><p>At the bottom of a lesson, record what changed your mind. Check <strong>Explain, Calculate, Transfer or Evaluate</strong> only when you have evidence. Reproduce one calculation from memory next time.</p><p>Try the three diagnostic questions and record how confident you feel. Use your <a href="#/review">revision queue</a> to revisit missed or uncertain ideas across weeks. <a href="#/progress">Progress and notes</a> stay on this device; export a backup to move browsers or keep a copy.</p></section></div>
 <section class="milestone-card"><h2>Which tab should I use?</h2><dl class="material-guide"><dt>Teaching companion</dt><dd>The question, intuition, worked numbers, pitfalls and a notebook investigation.</dd><dt>Full lesson</dt><dd>The complete lecture in HTML: definitions, derivations, algorithms and figures. The typeset PDF is also available.</dd><dt>Workbook</dt><dd>Every notebook cell, readable here. Download it to edit and run in Jupyter.</dd><dt>Further reading</dt><dd>Extensions, assumptions and connections to primary sources.</dd><dt>Project code</dt><dd>The actual implementation behind the workbook, with direct source and download links.</dd></dl></section>
 <section class="milestone-card"><h2>Make the reader work for you</h2><p>Adjust text size and line width above a reading. Open the section tools beside a heading to save or share it. Use <strong>Enlarge diagram</strong> to inspect a figure. Equations have their own copyable links. Focus mode hides the navigation while you read.</p><p>The save indicator shows whether your changes reached this browser’s storage. No account or tracking cookies are required. Different note versions from two tabs or an imported backup are preserved on the progress page until you decide what to keep.</p></section>
 <section class="source-banner"><h2>The course lives on GitHub</h2><p><a href="${REPO}" target="_blank" rel="noopener"><strong>samuel-zhang01 / STUDY-RL ↗</strong></a> contains the notebooks, exercises, Python projects, tests, PDFs and editable teaching sources. The website is built from those same materials. You do not need a GitHub account to read or download them.</p><a class="button secondary" href="#/downloads">Get notebooks & installation help →</a></section>`;
}
export function setupCommands(week,platform='unix'){
 const foundation=Number(week)<=4;
 return [platform==='windows'?'py -3.12 -m venv .venv':'python3.12 -m venv .venv',
 platform==='windows'?'.venv\\Scripts\\Activate.ps1':'source .venv/bin/activate',
 'python -m pip install --upgrade pip',
 ...foundation?[]:["python -m pip install 'swig==4.*'"],
 `python -m pip install -r ${foundation?'requirements-foundations.txt':'requirements.txt'}`,
 'python -m ipykernel install --user --name study-rl --display-name "STUDY-RL"',
 'python -m jupyter lab'].join('\n');
}
export function downloadsHTML(catalog,params){
 const requested=Number(params.get('week'));
 const w=catalog.weeks.find(x=>Number.isInteger(requested)&&x.number===requested)||catalog.weeks[0];
 const number=w.number,folder=w.notebook.split('/')[0],foundation=number<=4;
 return `<section class="companion-surface companion-downloads">
 <div class="page-heading companion-heading"><div><p class="eyebrow">Notebook companion</p><h1>Jupyter notebooks</h1><p>Preview the workbook and its recorded results here. Download a complete week to edit and run Python on your computer.</p></div></div>
 <section class="download-picker companion-download-picker" aria-labelledby="selected-workbook-title">
 <div class="workbook-picker-row"><label for="download-week">Choose your week</label><select id="download-week">${catalog.weeks.map(x=>`<option value="${x.number}" ${number===x.number?'selected':''}>${pad(x.number)} · ${esc(x.title)}</option>`).join('')}</select><span>${catalog.weeks.length} complete weekly bundles</span></div>
 <div class="workbook-selection"><div><p class="eyebrow">Selected workbook</p><h2 id="selected-workbook-title">${pad(number)}. ${esc(w.title)}</h2><p>${esc(w.question)}</p></div><div class="workbook-file" aria-label="Included notebook"><span>Python notebook</span><code>workbook.ipynb</code><small>Project, shared helpers and tests included</small></div></div>
 ${notebookLinks(w,{preview:true})}
 <p class="workbook-completeness">The ZIP keeps the notebook beside its project and <code>common/</code> helpers. Extract the full bundle before opening Jupyter.</p>
 <div class="workbook-source-links"><a href="${REPO}" target="_blank" rel="noopener">Complete source repository ↗</a><a href="assets/${folder}/notes.pdf" download>Lecture PDF ↓</a><a href="assets/${folder}/extended_reading.pdf" download>Further-reading PDF ↓</a></div>
 </section>
 <section class="workbook-next-steps" aria-labelledby="workbook-next-title"><h2 id="workbook-next-title">From download to your first check</h2><ol><li><strong>Extract the ZIP</strong><span>Keep the weekly folder and <code>common/</code> together.</span></li><li><strong>Open the notebook</strong><span>Choose <code>${esc(folder)}/workbook.ipynb</code> in JupyterLab.</span></li><li><strong>Predict, then run</strong><span>Start with setup and one small known-answer check.</span></li></ol></section>
 <details class="milestone-card workbook-setup" id="jupyter-setup"><summary><span>Set up Python and Jupyter once</span><small>Python 3.12 · ${foundation?'lightweight foundations':'full course environment'}</small></summary>
 <p>In a terminal, enter the extracted bundle’s top-level folder. Select your platform, run these commands, then choose the <strong>STUDY-RL</strong> kernel in JupyterLab.</p>
 <label class="setup-platform">Your platform<select data-setup-platform aria-label="Installation platform"><option value="unix">macOS / Linux</option><option value="windows">Windows · PowerShell</option></select></label>
 <pre data-platform="unix"><code>${esc(setupCommands(number,'unix'))}</code></pre>
 <pre data-platform="windows" hidden><code>${esc(setupCommands(number,'windows'))}</code></pre>
 <p>${foundation?'Weeks 1–4 use the smaller foundations requirements.':'Weeks 5–26 use the full requirements and SWIG. Some Box2D builds also need a C++ compiler.'} See the <a href="${REPO}#install-the-course-environment" target="_blank" rel="noopener">course environment instructions ↗</a> if installation needs another step.</p>
 <p>Keep the extracted folder structure intact. Jupyter opens a local browser tab; your notebook’s Python runs on your computer. The optional <a href="#/read/llm-lab-readme">pretrained LLM lab</a> has separate environment and hardware guidance.</p>
 <p><a href="https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html" target="_blank" rel="noopener">Official JupyterLab installation help ↗</a></p></details>
 <section class="milestone-card workbook-learner-mode"><h2>Check your implementation</h2><ol><li>Find the guide’s <strong>Notebook investigation</strong>. Write your prediction before running it.</li><li>Run the supplied reference first if you want to inspect the calculation. Reference results show an example; they do not grade your code.</li><li>Where setup defines <code>REFERENCE_MODE</code>, complete the scaffold and choose <code>False</code>. Restart and run all cells. Its checks now call your functions; an unfinished scaffold stops with <code>NotImplementedError</code> and has no reference fallback.</li><li>Test one small known-answer case, one changed input and one boundary. Explain what the result supports before marking a milestone.</li></ol><p>Other demonstration cells remain references. For additional unfinished exercises with independent feedback, get the full repository and run <code>python -m learning_projects.check_exercises --exercise 1</code>. See the <a href="#/read/interactive-learning">coding walkthrough and hint ladders</a>.</p></section>
 <details class="milestone-card workbook-troubleshooting"><summary>Imports, kernels and repeatability</summary><dl class="material-guide"><dt>“No module named common” or “project”</dt><dd>Use the full bundle, extract it, and keep the weekly folder next to <code>common/</code>. A notebook-only file needs those matching folders.</dd><dt>Installed a package but cannot import it?</dt><dd>Choose the STUDY-RL kernel from the environment you installed into. Restart that kernel after installing packages.</dd><dt>Checks pass before you wrote anything?</dt><dd>Check <code>REFERENCE_MODE</code> and the function being called. Choose learner mode where offered and complete its scaffold; passing a reference demonstrates the example.</dd><dt>Results changed after rerunning?</dt><dd>Restart and run all cells in order. Hold the seed fixed while isolating one change, then compare independent runs when assessing variability.</dd></dl></details>
 </section>`;
}

export function notebookBridge(week) {
  const folder = week.notebook.split('/')[0];
  const number = pad(week.number);
  return `<section class="notebook-bridge" aria-label="Local Jupyter workflow">
    <strong>Read here. Run in local Jupyter.</strong>
    <a class="button" href="assets/bundles/week-${number}.zip" download>Download week ${number} bundle ↓</a>
    <details class="notebook-options">
      <summary>Setup and other downloads</summary>
      <p>Preview cells here, then edit and run them in Jupyter on your computer. The bundle includes the project files and shared helpers.</p>
      <p>Extract the bundle, open the notebook in Jupyter, and run setup cells in order. Attempt each exercise before comparing with the supplied reference.</p>
      <nav class="download-actions" aria-label="Workbook resources">
        <a href="#/downloads?week=${week.number}">Installation & workbook instructions →</a>
        <a href="assets/${week.notebook}" download>Notebook only (.ipynb) ↓</a>
        <a href="${github(week.notebook)}" target="_blank" rel="noopener">Preview notebook on GitHub ↗</a>
        <a href="${github(folder,true)}" target="_blank" rel="noopener">Project & exercises on GitHub ↗</a>
      </nav>
    </details>
  </section>`;
}

export function mountDownloads(host, catalog, params, selectWeek) {
  host.innerHTML = downloadsHTML(catalog, params);
  host.querySelector('#download-week').addEventListener('change', event => selectWeek(event.target.value));
  host.querySelector('[data-setup-platform]').addEventListener('change', event => {
    for (const block of host.querySelectorAll('[data-platform]')) {
      block.hidden = block.dataset.platform !== event.target.value;
    }
  });
}
