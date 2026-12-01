'use strict';

const player = document.querySelector('[data-player]');
const candidates = [...document.querySelectorAll('[data-candidate]')];
const dots = [...document.querySelectorAll('[data-player-dot]')];
const note = document.querySelector('[data-player-note]');
const label = document.querySelector('[data-step-label]');
const newPage = document.querySelector('[data-new-page]');
const states = [
  {focus: 0, label: 'Candidate comparison', note: 'Every candidate is scored against the evidence already selected.', page: 'Missing', found: false},
  {focus: 2, label: 'Largest residual gain', note: 'Candidate C contributes the most uncovered textual evidence.', page: 'Page C', found: true},
  {focus: -1, label: 'Evidence state updated', note: 'The new page enters the set; all remaining utilities are recomputed.', page: 'Text detail', found: true},
];
let step = 0;

function renderPlayer(index) {
  step = index;
  const state = states[index];
  candidates.forEach((candidate, candidateIndex) => candidate.classList.toggle('is-focus', candidateIndex === state.focus));
  dots.forEach((dot, dotIndex) => dot.classList.toggle('active', dotIndex === index));
  label.textContent = state.label;
  note.textContent = state.note;
  newPage.textContent = state.page;
  newPage.classList.toggle('is-found', state.found);
}

dots.forEach((dot, index) => dot.addEventListener('click', () => renderPlayer(index)));
setInterval(() => renderPlayer((step + 1) % states.length), 5000);

const tabs = [...document.querySelectorAll('[data-result-tab]')];
const panels = [...document.querySelectorAll('[data-result-panel]')];
tabs.forEach(tab => tab.addEventListener('click', () => {
  const target = tab.dataset.resultTab;
  tabs.forEach(item => {
    const active = item === tab;
    item.classList.toggle('active', active);
    item.setAttribute('aria-selected', String(active));
  });
  panels.forEach(panel => {
    const active = panel.dataset.resultPanel === target;
    panel.classList.toggle('active', active);
    panel.hidden = !active;
  });
}));
