// The reading routes come from the same catalogue as search and the library.
const titles = [
  'LLMs as policies', 'LoRA training', 'Quantisation and QLoRA',
  'Preferences and rewards', 'Running a training project', 'Online RLOO', 'Verifier audit',
];

export function openLabReading(main, doc, documents, reading) {
  const byPath = path => documents.find(d => d.path === 'llm-lab/' + path);
  const lessons = documents.filter(d => d.path.startsWith('llm-lab/lessons/'))
    .sort((a,b) => a.path.localeCompare(b.path));
  const paths = [
    [byPath('README.md'), 'Lab overview'],
    [byPath('NVIDIA.md'), 'RTX 5090 setup'],
    ...lessons.map((d,i) => [d, `${i+1} · ${titles[i]}`]),
    [byPath('workbook.ipynb'), 'Numerical workbook'],
    [byPath('VALIDATION.md'), 'Recorded results'],
  ];
  const index = lessons.findIndex(d => d.id === doc.id);
  const number = index < 0 ? 'Weeks 18–21' : `Lesson ${index+1} of ${lessons.length}`;
  main.innerHTML = `<header class="lab-heading"><p class="eyebrow">Practical LLM lab · ${number}</p><h1></h1></header>
    <nav aria-label="LLM lab materials" class="lab-path">
      <select aria-label="Choose lab material"></select>
      <a href="assets/bundles/week-20.zip" download>Week 20 + lab ZIP ↓</a>
    </nav>${reading}`;
  main.querySelector('h1').textContent = doc.kind === 'workbook'
    ? 'Numerical workbook' : doc.title.replace(/^Lesson \d+ — /,'');
  const nav = main.querySelector('.lab-path');
  const picker = nav.querySelector('select');
  for (const [entry,label] of paths) {
    picker.add(new Option(label,entry.route,false,entry.id === doc.id));
  }
  picker.addEventListener('change', () => { location.hash = picker.value; });
  const online = doc.path === 'llm-lab/lessons/06-online-rloo.md';
  const action = document.createElement('a');
  action.href = byPath(online ? 'NVIDIA.md' : 'lessons/06-online-rloo.md').route;
  action.textContent = online ? 'RTX 5090 setup →' : 'Try online RLOO →';
  nav.prepend(action);
  if (online) {
    const figure = document.getElementById('rollout-figure').content.firstElementChild.cloneNode(true);
    nav.after(figure);
    mountRollout(figure);
  }
  if (index >= 0) {
    const links = document.createElement('nav');
    links.className = 'lab-sequence';
    links.setAttribute('aria-label','Continue the LLM lab');
    for (const [entry,label] of [
      [lessons[index-1] || paths[0][0], '← '+(titles[index-1] || 'Lab overview')],
      [lessons[index+1] || byPath('VALIDATION.md'), (titles[index+1] || 'Recorded results')+' →'],
    ]) {
      const link = document.createElement('a');
      link.href = entry.route;
      link.textContent = label;
      links.append(link);
    }
    main.append(links);
  }
}

function mountRollout(figure) {
  const choices = [...figure.querySelectorAll('button')];
  const weak = figure.querySelector('input');
  const output = figure.querySelector('output');
  let selected = -1;
  function draw() {
    const rewards = choices.map(b => Number(weak.checked ? b.dataset.format : b.dataset.exact));
    const sum = rewards.reduce((a,b) => a+b, 0);
    const peers = rewards.length - 1;
    const fraction = n => Math.abs(n) % peers === 0 ? String(Math.abs(n)/peers) : Math.abs(n)+'/'+peers;
    choices.forEach((button,i) => {
      const reward = rewards[i];
      const other = sum - reward;
      const numerator = peers * reward - other;
      const weight = (numerator < 0 ? '−' : numerator > 0 ? '+' : '') + fraction(numerator);
      button.setAttribute('aria-pressed', String(i === selected));
      button.querySelector('strong').textContent = weight;
      button.querySelector('i').style.setProperty('--extent', Math.abs(numerator)*50/peers+'%');
      button.dataset.sign = numerator < 0 ? 'negative' : 'positive';
      if (i !== selected) return;
      const note = !Number(button.dataset.format) ? 'The full stop breaks the integer format.'
        : Number(button.dataset.exact) ? 'The answer is correct and complete.'
        : weak.checked ? 'This wrong integer earns a point for its format.' : 'The format passes, but the sum is wrong.';
      output.textContent = `Sample ${i+1} · ${reward} − ${fraction(other)} = ${weight}. ${note}`;
    });
  }
  choices.forEach((button,i) => button.addEventListener('click', () => {selected=i; draw();}));
  weak.addEventListener('change', () => {
    if (selected < 0) selected = 2;
    draw();
  });
}
