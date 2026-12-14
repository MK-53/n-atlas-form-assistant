/* Form Assistant page: a welcome (the language comes first), then three steps over the local
   JSON API (ui/app.py): the form, the questions, fill and download. No libraries. */
'use strict';

const $ = (id) => document.getElementById(id);
const state = {
  status: null,      // /api/status
  s: null,           // the session summary from the server
  lang: null,        // the language chosen on the welcome screen, before there is a session
  step: 0,           // 0 welcome, 1 the form, 2 the questions, 3 fill
  q: 0,              // index of the current question
  voice: {},         // field id -> spoken or written answer waiting for "Use this answer", "Edit" or "Record again"
  listening: {},     // field id -> {message, recording, stopping, written} from pressing the mic (or Put into English) to the answer
  drafts: {},        // field id -> what is typed in the user's language, kept while the panel is redrawn
  problems: {},      // field id -> why fill_form may refuse the saved answer
  letters: {},       // field id -> letters the flat fill cannot draw
  warned: {},        // field id -> value the user chose to keep despite a problem
  page: 1,
  newMark: false,
  explaining: null,  // the running explanation job: the rest of the questions are explained meanwhile
  watch: 0,          // the current watchExplaining loop (an older one stops)
};
const GENERIC = 'Something went wrong. Try again; if it happens again, restart the app.';
const HEARD = 'Heard by the model: please check';
const WRITTEN = 'Put into English by the model: please check';
const KINDS = {
  fillable: 'Fillable PDF: it has its own answer boxes',
  flat_text: 'Flat PDF with printed text',
  flat_scanned: 'Scanned PDF: the words were read from the picture (OCR)',
  mixed: 'Mixed: some pages have answer boxes, some do not',
};
const INFO = '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 7v4.2M8 4.6v.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';
const TICK = '<svg viewBox="0 0 16 16" aria-label="answered" role="img"><path d="M3 8.5l3.2 3.2L13 4.8" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const STOP = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6.5" y="6.5" width="11" height="11" rx="2" fill="currentColor"/></svg>';
const MIC = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3" fill="none" stroke="currentColor" stroke-width="2"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';

/* ---------- helpers ---------- */
function esc(text) {
  return String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function store(key, value) {
  try { value ? sessionStorage.setItem(key, value) : sessionStorage.removeItem(key); } catch (e) { /* private window */ }
}
function stored(key) {
  try { return sessionStorage.getItem(key); } catch (e) { return null; }
}
function remember(id) { store('session', id); }
function remembered() { return stored('session'); }
async function api(method, url, body, isForm) {
  let response;
  try {
    response = await fetch(url, {
      method,
      headers: body && !isForm ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? (isForm ? body : JSON.stringify(body)) : undefined,
    });
  } catch (e) {
    throw new Error('The app is not answering. Check that it is still running (python -m ui), then reload the page.');
  }
  let data = null;
  try { data = await response.json(); } catch (e) { /* not JSON */ }
  if (!response.ok) {
    const error = new Error((data && data.error) || GENERIC);
    error.status = response.status;
    throw error;
  }
  return data;
}
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function follow(job, onUpdate) {
  while (job.state === 'running') {
    onUpdate(job);
    await wait(700);
    job = await api('GET', `/api/jobs/${job.id}`);
  }
  if (job.state === 'failed') throw new Error(job.error || GENERIC);
  return job.result;
}
function showError(error) {
  if (error && error.status === 404 && /no longer here/.test(error.message)) {
    remember(null);
  }
  $('error').textContent = error ? (error.message || GENERIC) : '';
  $('error').hidden = !error;
}
function progressHtml(job, sub) {
  const known = job.steps > 0;
  const width = known ? Math.round((100 * job.step) / job.steps) : 0;
  return `<div class="progress" role="status">
    <p class="progress-msg">${esc(job.message)}</p>
    <div class="progress-bar${known ? '' : ' is-busy'}"><span style="width:${width}%"></span></div>
    ${sub ? `<p class="progress-sub">${esc(sub)}</p>` : ''}
  </div>`;
}

/* ---------- languages ---------- */
// The languages with a speech model and an N-ATLaS explanation; lang is the BCP 47 code.
const LOCAL = {
  hausa: { name: 'Hausa', own: 'Harshen Hausa', lang: 'ha', greet: 'Sannu' },
  yoruba: { name: 'Yoruba', own: 'Èdè Yorùbá', lang: 'yo', greet: 'Ẹ kú àbọ̀' },
  igbo: { name: 'Igbo', own: 'Asụsụ Igbo', lang: 'ig', greet: 'Nnọọ' },
};
// Button words in each language. The English stays under every one of them.
const WORDS = {
  begin: { en: 'Begin', hausa: 'Fara', yoruba: 'Bẹ̀rẹ̀', igbo: 'Malite' },
  choose_file: { en: 'Choose a PDF or photo', hausa: 'Zaɓi fayil', yoruba: 'Yan fáìlì', igbo: 'Họrọ faịlụ' },
  start_questions: { en: 'Start the questions', hausa: 'Fara tambayoyi', yoruba: 'Bẹ̀rẹ̀ ìbéèrè', igbo: 'Malite ajụjụ' },
  save_next: { en: 'Save and next', hausa: 'Ajiye ka ci gaba', yoruba: 'Fi pamọ́, tẹ̀síwájú', igbo: 'Chekwaa, gaa n’ihu' },
  save_last: { en: 'Save and go to fill', hausa: 'Ajiye ka gama', yoruba: 'Fi pamọ́, parí', igbo: 'Chekwaa, mechie' },
  back: { en: 'Back', hausa: 'Koma baya', yoruba: 'Padà sẹ́yìn', igbo: 'Laghachi azụ' },
  skip: { en: 'Skip', hausa: 'Tsallake', yoruba: 'Fò ó', igbo: 'Wụfee' },
  speak: { en: 'Speak the answer', hausa: 'Faɗi amsar', yoruba: 'Sọ ìdáhùn', igbo: 'Kwuo azịza' },
  use: { en: 'Use this answer', hausa: 'Yi amfani da wannan', yoruba: 'Lo èyí', igbo: 'Jiri nke a' },
  edit: { en: 'Edit', hausa: 'Gyara', yoruba: 'Ṣàtúnṣe', igbo: 'Dezie' },
  stop: { en: 'Stop', hausa: 'Tsaya', yoruba: 'Dúró', igbo: 'Kwụsị' },
  again: { en: 'Record again', hausa: 'Sake faɗa', yoruba: 'Tún sọ', igbo: 'Kwuo ọzọ' },
  write: { en: 'Put it into English', hausa: 'Mayar da shi Turanci', yoruba: 'Yí i sí Gẹ̀ẹ́sì', igbo: 'Tụgharịa ya n’asụsụ Bekee' },
  write_again: { en: 'Write again', hausa: 'Sake rubutawa', yoruba: 'Tún kọ', igbo: 'Dee ọzọ' },
  fill: { en: 'Fill the form', hausa: 'Cike fom ɗin', yoruba: 'Kún fọ́ọ̀mù náà', igbo: 'Dejupụta fọm ahụ' },
  fill_without: { en: 'Fill without them', hausa: 'Cike ba tare da su ba', yoruba: 'Kún un láìsí wọn', igbo: 'Dejupụta na-enweghị ha' },
  back_questions: { en: 'Back to the questions', hausa: 'Koma ga tambayoyi', yoruba: 'Padà sí ìbéèrè', igbo: 'Laghachi na ajụjụ' },
  download: { en: 'Download', hausa: 'Sauke', yoruba: 'Gbà á sílẹ̀', igbo: 'Budata' },
  tab_form: { en: 'The form', hausa: 'Fom ɗin', yoruba: 'Fọ́ọ̀mù náà', igbo: 'Fọm ahụ' },
  tab_questions: { en: 'The questions', hausa: 'Tambayoyi', yoruba: 'Àwọn ìbéèrè', igbo: 'Ajụjụ' },
  tab_fill: { en: 'Fill and download', hausa: 'Cike ka sauke', yoruba: 'Kún kí o gbà á', igbo: 'Dejupụta, budata' },
};
function language() { return (state.s && state.s.analysed && state.s.language !== 'english' && state.s.language) || state.lang || 'english'; }
function local() { return LOCAL[language()]; }
function localName() { return local() ? local().name : 'the chosen language'; }
function localLang() { return local() ? local().lang : ''; }
// a label in the chosen language with the English under it; English only when English was chosen
function words(key, extra = '') {
  const w = WORDS[key];
  const english = esc(w.en + extra);
  if (!local()) return `<span class="bl" data-l="${key}">${english}</span>`;
  return `<span class="bl" data-l="${key}"><span class="bl-local" lang="${local().lang}">${esc(w[language()])}</span><span class="bl-en">${english}</span></span>`;
}
function renderWords() {
  document.querySelectorAll('[data-l]').forEach((el) => {
    const w = WORDS[el.dataset.l];
    if (el.classList.contains('bl')) el.outerHTML = words(el.dataset.l);
    else el.textContent = local() ? `${w[language()]} · ${w.en}` : w.en;
  });
  const chip = $('lang-chip');
  chip.hidden = state.step === 0;
  chip.innerHTML = local()
    ? `<b lang="${local().lang}">${esc(local().greet)}</b><span lang="${local().lang}">${esc(local().own)}</span><span class="chip-change">Change</span>`
    : '<b>English</b><span class="chip-change">Change</span>';
  chip.setAttribute('aria-label', `Language: ${local() ? local().name : 'English'}. Change the language`);
}
function answered(fid) { return state.s && Object.prototype.hasOwnProperty.call(state.s.answers, fid); }

/* ---------- models in the masthead ---------- */
const MODEL_WORDS = { missing: 'not installed', not_loaded: 'loads when first used', loading: 'loading', ready: 'ready', failed: 'could not load' };
async function refreshStatus() {
  try {
    state.status = await api('GET', '/api/status');
  } catch (e) { return; }
  const m = state.status.models;
  const chip = (dot, text) => `<span class="model"><i class="dot" data-state="${dot}"></i>${text}</span>`;
  let speech;
  if (local()) {
    const asr = m.asr[language()];
    speech = chip(asr, `${local().name} speech <b>${MODEL_WORDS[asr]}</b>`);
  } else {
    const installed = Object.keys(LOCAL).filter((k) => m.asr[k] && m.asr[k] !== 'missing').map((k) => LOCAL[k].name);
    speech = chip(installed.length ? 'ready' : 'missing', `Speech <b>${installed.length ? installed.join(', ') : 'not installed'}</b>`);
  }
  $('models').innerHTML = `${speech}${chip(m.natlas, `N-ATLaS <b>${MODEL_WORDS[m.natlas]}</b>`)}`;
  if (Object.values(m.asr).includes('loading') || m.natlas === 'loading') setTimeout(refreshStatus, 4000);
  if (state.step === 2) renderSpeak();
}

/* ---------- steps ---------- */
function allowed(step) {
  if (step === 0) return true;
  if (step === 1) return !!state.lang;
  if (!state.s || !state.s.analysed) return false;
  if (step === 3) return state.s.asked_count > 0;
  return true;
}
function setStep(step, focus = true) {
  if (!allowed(step)) return;
  if (step !== 2) stopAllListening();
  state.step = step;
  document.body.dataset.step = step;
  document.querySelectorAll('.pane').forEach((p) => { p.hidden = Number(p.dataset.pane) !== step; });
  $('tabs').hidden = step === 0;
  $('stubs').hidden = step !== 2;
  document.querySelector('.desk').classList.toggle('has-stubs', step === 2);
  document.querySelectorAll('.step').forEach((b) => {
    const n = Number(b.dataset.step);
    b.disabled = !allowed(n);
    if (n === step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    b.classList.toggle('is-done', n < step && allowed(n));
  });
  showError(null);
  renderWords();
  if (step === 0) renderLanguage();
  if (step === 2) { state.newMark = true; renderQuestion(); tellLooking(); }
  if (step === 3) renderFillStart();
  renderSheet();
  if (focus) {
    // the first title that is shown (step 1 has one before and one after the upload)
    const title = [...document.querySelectorAll(`.pane[data-pane="${step}"] .pane-title`)]
      .find((t) => !t.closest('[hidden]'));
    if (title) title.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }
}
document.querySelectorAll('.step').forEach((b) => b.addEventListener('click', () => setStep(Number(b.dataset.step))));
document.querySelectorAll('[data-go]').forEach((b) => b.addEventListener('click', () => setStep(Number(b.dataset.go))));
$('lang-chip').addEventListener('click', () => setStep(0));

/* ---------- welcome: the language comes first ---------- */
function chosenLanguage() {
  const input = document.querySelector('input[name="language"]:checked');
  return input ? input.value : null;
}
function renderLanguage() {
  const input = document.querySelector(`input[name="language"][value="${language()}"]`);
  if (input && (state.lang || state.s)) input.checked = true;
  updateLanguageButton();
}
function updateLanguageButton() {
  const value = chosenLanguage();
  const chosen = LOCAL[value];
  const button = $('language-go');
  button.disabled = !value;
  $('local-note').hidden = !chosen;
  if (chosen) $('local-note-name').textContent = chosen.name;
  if (!value) { button.innerHTML = '<span class="bl">Choose a language</span>'; return; }
  button.innerHTML = chosen
    ? `<span class="bl"><span class="bl-local" lang="${chosen.lang}">${esc(WORDS.begin[value])}</span><span class="bl-en">Begin</span></span>`
    : '<span class="bl">Begin</span>';
}
document.querySelectorAll('input[name="language"]').forEach((i) => i.addEventListener('change', updateLanguageButton));
$('language-go').addEventListener('click', async () => {
  const value = chosenLanguage();
  if (!value) return;
  state.lang = value;
  store('lang', value);
  refreshStatus();
  if (!state.s || !state.s.analysed) { setStep(1); return; }
  // a form is already read: explain it in the new language, then back to the questions
  const button = $('language-go');
  button.disabled = true;
  try {
    $('language-progress').hidden = false;
    await applyLanguage((html) => { $('language-progress').innerHTML = html; });
    state.q = Math.min(state.q, Math.max(0, fields().length - 1));
    setStep(2);
  } catch (error) {
    showError(error);
  } finally {
    $('language-progress').hidden = true;
    button.disabled = false;
  }
});
// ask the server for the chosen language. N-ATLaS explains the questions the first time: the page
// waits only for the first (the one on screen); the rest are explained while the user answers.
async function applyLanguage(show) {
  if (state.s.language === state.lang && (state.lang === 'english' || state.s.explained)) return;
  if (state.s.language === state.lang && state.s.explaining) { watchExplaining(state.s.explaining); return; }
  const f = current();
  const answer = await api('POST', `/api/sessions/${state.s.session}/language`, { language: state.lang, field: f ? f.id : null });
  if (answer.job) {
    const job = await followFirst(answer.job, (j) => show(progressHtml(j, 'Keep this page open. The first question takes about 20 seconds; the others are explained while you answer.')));
    state.s = await api('GET', `/api/sessions/${state.s.session}`);
    if (job.state === 'running') watchExplaining(job);
  } else {
    state.s = answer.summary;
  }
  if (answer.notice) { state.lang = 'english'; store('lang', 'english'); }
  refreshStatus();      // the chosen language's speech model is loading now
}
// follow a job until it has explained one more question (or ended)
async function followFirst(job, onUpdate) {
  const start = job.step;
  while (job.state === 'running' && job.step <= start) {
    onUpdate(job);
    await wait(700);
    job = await api('GET', `/api/jobs/${job.id}`);
  }
  if (job.state === 'failed') throw new Error(job.error || GENERIC);
  return job;
}
// while the rest are explained: pick up each new translation, and say when it stops
async function watchExplaining(job) {
  const mine = ++state.watch;
  const session = state.s.session;
  state.explaining = job;
  let seen = job.step;
  while (job.state === 'running') {
    await wait(2000);
    if (state.watch !== mine || !state.s || state.s.session !== session) return;
    try { job = await api('GET', `/api/jobs/${job.id}`); } catch (error) { break; }
    state.explaining = job;
    if (job.step !== seen) { seen = job.step; await refreshTranslations(); }
  }
  if (state.watch !== mine) return;
  state.explaining = null;
  await refreshTranslations();
  if (job.state === 'failed') showError(new Error(job.error || GENERIC));
}
// a stopped run (the app was restarted): go on from the saved questions
async function resumeExplaining() {
  const f = current();
  const answer = await api('POST', `/api/sessions/${state.s.session}/language`, { language: state.s.language, field: f ? f.id : null });
  if (answer.job) watchExplaining(answer.job);
}
function tellLooking() {
  const f = current();
  if (state.explaining && f && !f.translation) {
    api('POST', `/api/sessions/${state.s.session}/looking-at`, { field: f.id }).catch(() => {});
  }
}
async function refreshTranslations() {
  if (!state.s) return;
  let s;
  try { s = await api('GET', `/api/sessions/${state.s.session}`); } catch (error) { return; }
  if (!state.s || s.session !== state.s.session || s.language !== state.s.language) return;
  const f = current();
  const before = f ? JSON.stringify(f.translation || null) : null;
  const fresh = new Map(s.fields.map((g) => [g.id, g.translation]));
  state.s.fields.forEach((g) => { if (fresh.get(g.id)) g.translation = fresh.get(g.id); });
  state.s.explained = s.explained;
  state.s.explained_count = s.explained_count;
  if (state.step !== 2) return;
  if (f && JSON.stringify(f.translation || null) !== before) refreshQuestion();
  else { renderOverview(); renderPending(); }
}
// the current question got its translation: draw it again, keeping what was typed
function refreshQuestion() {
  const f = current();
  const input = $('answer-input');
  const typed = input ? readValue(f) : '';
  const focused = !!(input && input.contains(document.activeElement));
  renderQuestion();
  if (typed && typed.length) {
    setValue(f, typed);
    if (!focused && document.activeElement) document.activeElement.blur();
  }
}
function pendingText() {
  const j = state.explaining;
  const ready = j && j.steps ? ` (${j.step} of ${j.steps} ready)` : '';
  return `The ${localName()} text for this question is being written${ready}. You can answer now; it appears here when it is ready.`;
}
function renderPending() {
  const note = $('pending-note');
  if (note) note.lastChild.textContent = pendingText();
}

/* ---------- step 1: the form ---------- */
function resetUpload() {
  $('upload-start').hidden = false;
  $('upload-progress').hidden = true;
  $('upload-done').hidden = true;
  $('file').value = '';
}
async function upload(file) {
  showError(null);
  if (!file) return;
  if (!/\.(pdf|jpe?g|png)$/i.test(file.name)) {
    showError(new Error('This file is not a PDF or a photo. Choose a form saved as a PDF file, or a JPEG or PNG photo of it.'));
    return;
  }
  $('upload-start').hidden = true;
  $('upload-progress').hidden = false;
  $('upload-progress').innerHTML = progressHtml({ message: 'Sending the file', step: 0, steps: 0 });
  const form = new FormData();
  form.append('file', file);
  try {
    const started = await api('POST', '/api/sessions', form, true);
    remember(started.session);
    state.s = await follow(started.job, (job) => {
      $('upload-progress').innerHTML = progressHtml(job, 'You can leave this page open; nothing is sent anywhere.');
    });
    state.voice = {}; state.problems = {}; state.letters = {}; state.warned = {}; state.q = 0;
    if (state.s.asked_count) await applyLanguage((html) => { $('upload-progress').innerHTML = html; });
    showAnalysed();
  } catch (error) {
    if (state.s && state.s.analysed) { showAnalysed(); showError(error); return; }
    resetUpload();
    showError(error);
  }
}
function showAnalysed() {
  const s = state.s;
  $('upload-start').hidden = true;
  $('upload-progress').hidden = true;
  $('upload-done').hidden = false;
  $('delete-data').hidden = false;
  const notAsked = s.field_count - s.asked_count;
  $('facts').innerHTML = `
    <div class="is-wide"><dt>File</dt><dd>${esc(s.name)}</dd></div>
    <div><dt>Questions for you</dt><dd class="figure">${s.asked_count}</dd></div>
    <div><dt>Pages</dt><dd class="figure">${s.pages.length}</dd></div>
    <div class="is-wide"><dt>Kind of PDF</dt><dd>${esc(KINDS[s.pdf_kind] || s.pdf_kind || 'Unknown')}</dd></div>
    ${notAsked ? `<div class="is-wide"><dt>Not asked</dt><dd>${notAsked} ${notAsked === 1 ? 'field is a signature or for office use' : 'fields are signatures or for office use'}; they stay empty.</dd></div>` : ''}`;
  const unsure = s.fields.filter((f) => f.needs_review).length;
  $('analysis-note').hidden = !unsure && s.asked_count > 0;
  $('analysis-note').textContent = s.asked_count === 0
    ? 'No questions were found on this form, so there is nothing to fill in.'
    : `${unsure} of the ${s.asked_count} questions ${unsure === 1 ? 'is' : 'are'} marked for checking: the app was not sure it read ${unsure === 1 ? 'it' : 'them'} correctly. ${unsure === 1 ? 'It says' : 'Each one says'} so when you reach it.`;
  const notices = s.notices || [];
  $('language-notice').hidden = !notices.length;
  $('language-notice').textContent = notices.join(' ');
  setStep(1, false);
}
$('file').addEventListener('change', () => upload($('file').files[0]));
const drop = $('drop');
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('is-over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('is-over'); }));
drop.addEventListener('drop', (e) => upload(e.dataTransfer.files[0]));
// another form: the server stops explaining this one (N-ATLaS answers one call at a time, so it
// would slow the next form down), and nothing of this form stays on the page
$('another').addEventListener('click', () => {
  if (state.s) api('POST', `/api/sessions/${state.s.session}/leave`).catch(() => {});
  state.watch += 1;
  Object.assign(state, { s: null, q: 0, explaining: null, voice: {}, listening: {}, drafts: {}, problems: {}, letters: {}, warned: {}, page: 1 });
  remember(null);
  resetUpload();
  renderSheet();
  setStep(1);
});

/* ---------- step 3: questions ---------- */
function fields() { return state.s ? state.s.fields : []; }
function current() { return fields()[state.q]; }
function groups() {
  const out = [];
  fields().forEach((f, index) => {
    const id = f.section_id || null;
    let group = out[out.length - 1];
    if (!group || group.id !== id) { group = { title: f.section || 'Other questions', id, items: [] }; out.push(group); }
    group.items.push({ f, index });
  });
  return out;
}
function prettySection(title) {
  const text = String(title).replace(/^\((.*)\)$/, '$1');
  // forms print headings in capitals; shown as a sentence they read more calmly
  return /[a-z]/.test(text) ? text : text.charAt(0) + text.slice(1).toLowerCase();
}
function renderOverview() {
  const list = fields();
  const done = list.filter((f) => answered(f.id)).length;
  $('overview-summary').textContent = `All questions: ${done} of ${list.length} answered`;
  $('overview-list').innerHTML = groups().map((g) => `
    <div class="overview-section"><h3>${esc(prettySection(g.title))}</h3><ul>
      ${g.items.map(({ f, index }) => `<li><button type="button" class="overview-item" data-q="${index}" ${index === state.q ? 'aria-current="true"' : ''}>
        <span class="overview-mark">${answered(f.id) ? TICK : ''}</span><span>${esc(f.label)}</span></button></li>`).join('')}
    </ul></div>`).join('');
  $('stub-list').innerHTML = $('overview-list').innerHTML;
  $('stubs-title').textContent = `Questions: ${done} of ${list.length} answered`;
  document.querySelectorAll('#overview-list [data-q], #stub-list [data-q]').forEach((b) => b.addEventListener('click', () => {
    goTo(Number(b.dataset.q));
    $('overview').open = false;
  }));
}
function toInputDate(value) {
  const m = /^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$/.exec(String(value || '').trim());
  return m ? `${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}` : '';
}
function fromInputDate(value) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value || '');
  return m ? `${m[3]}/${m[2]}/${m[1]}` : value;
}
function inputHtml(f, value) {
  const translation = f.translation || {};
  const sub = (option) => (translation.options && translation.options[option]) ? `<span class="choice-sub" lang="${localLang()}">${esc(translation.options[option])}</span>` : '';
  if (f.options.length) {
    const many = f.multiple;
    const chosen = Array.isArray(value) ? value : (value ? [value] : []);
    if (!many && f.options.length > 6) {
      return `<label class="answer-label" for="answer-input">Choose one</label>
        <select class="input" id="answer-input"><option value="">Choose…</option>
        ${f.options.map((o) => `<option value="${esc(o)}" ${chosen.includes(o) ? 'selected' : ''}>${esc(o)}${translation.options && translation.options[o] ? ' / ' + esc(translation.options[o]) : ''}</option>`).join('')}
        </select>`;
    }
    return `<fieldset class="choices" id="answer-input"><legend class="answer-label">${many ? 'Choose all that apply' : 'Choose one'}</legend>
      ${f.options.map((o) => `<label class="choice" data-option="${esc(o)}"><input type="${many ? 'checkbox' : 'radio'}" name="answer" value="${esc(o)}" ${chosen.includes(o) ? 'checked' : ''}>
        <span class="choice-main">${esc(o)}</span>${sub(o)}</label>`).join('')}
    </fieldset>`;
  }
  const max = f.max_length ? ` maxlength="${f.max_length}"` : '';
  const label = '<label class="answer-label" for="answer-input">Your answer, in English</label>';
  if (f.type === 'date') {
    const iso = toInputDate(value);
    if (value && !iso) return `${label}<input class="input" id="answer-input" type="text" value="${esc(value)}"${max}><p class="hint">Write the day, month and year.</p>`;
    return `${label}<input class="input" id="answer-input" type="date" value="${esc(iso)}"><p class="hint">Pick the day, month and year. It is written on the form as day/month/year.</p>`;
  }
  const kinds = { number: ['text', 'decimal', 'Write it in digits.'], phone: ['tel', 'tel', 'Write the phone number in digits.'], email: ['email', 'email', ''] };
  const [type, mode, hint] = kinds[f.type] || ['text', 'text', ''];
  if (f.long || /address/i.test(f.label)) {
    return `${label}<textarea class="input" id="answer-input" autocomplete="off"${max}>${esc(value || '')}</textarea>`;
  }
  return `${label}<input class="input" id="answer-input" type="${type}" inputmode="${mode}" autocomplete="off" value="${esc(value || '')}"${max}>${hint ? `<p class="hint">${hint}</p>` : ''}`;
}
function readValue(f) {
  if (f.options.length) {
    const select = document.querySelector('select#answer-input');
    if (select) return select.value;
    const checked = [...document.querySelectorAll('#answer-input input:checked')].map((i) => i.value);
    return f.multiple ? checked : (checked[0] || '');
  }
  const input = $('answer-input');
  return input.type === 'date' ? fromInputDate(input.value) : input.value.trim();
}
function setValue(f, value) {
  if (f.options.length) {
    const select = document.querySelector('select#answer-input');
    if (select) { select.value = value || ''; select.focus(); return; }
    document.querySelectorAll('#answer-input input').forEach((i) => { i.checked = i.value === value; });
    const first = document.querySelector('#answer-input input:checked') || document.querySelector('#answer-input input');
    if (first) first.focus();
    return;
  }
  const input = $('answer-input');
  if (input.type === 'date') {
    const iso = toInputDate(value);
    if (iso) input.value = iso;
    else { input.type = 'text'; input.value = value; }
  } else {
    input.value = value;
  }
  input.focus();
}
function renderQuestion() {
  const list = fields();
  const box = $('question');
  renderOverview();
  if (!list.length) {
    box.innerHTML = '<p class="lead">This form has no questions to answer.</p>';
    return;
  }
  state.q = Math.max(0, Math.min(state.q, list.length - 1));
  const f = current();
  const t = f.translation;
  // the heading carries the same highlighter as the answer's place on the form
  const local = t && t.label ? `<h2 class="q-local" lang="${localLang()}"><span class="marked">${esc(t.label)}</span></h2>` : '';
  const english = local ? esc(f.label) : `<span class="marked">${esc(f.label)}</span>`;
  const value = state.s.answers[f.id];
  const ticks = list.map((g, i) => `<i class="${i === state.q ? 'is-current' : answered(g.id) ? 'is-done' : ''}"></i>`).join('');
  box.innerHTML = `
    <header class="slip-head"><span class="slip-title">${f.section ? esc(prettySection(f.section)) : esc(WORDS.tab_questions.en)}</span><span class="serial q-count">Question <b>${state.q + 1}</b> of ${list.length}</span></header>
    <div class="slip-body-in">
    <div class="q-progress${list.length > 40 ? ' is-dense' : ''}" aria-hidden="true">${ticks}</div>
    ${local}
    <${local ? 'p' : 'h2'} class="q-english" ${local ? '' : 'lang="en"'}>${english}</${local ? 'p' : 'h2'}>
    ${t && t.explanation ? `<p class="q-explain" lang="${localLang()}">${esc(t.explanation)}</p>` : ''}
    ${!t && state.explaining && LOCAL[language()] ? `<p class="machine is-pending" id="pending-note" role="status">${INFO}<span>${esc(pendingText())}</span></p>` : ''}
    ${t && t.failed ? `<p class="note">There is no ${localName()} text for this question: the model gave no usable answer.</p>` : ''}
    ${t && t.flagged && !t.failed ? `<p class="note">The automatic checks found a possible problem in this ${localName()} text. Read it with care.</p>` : ''}
    ${f.needs_review ? '<p class="q-check">The app was not sure it read this question correctly. Check it against the form page.</p>' : ''}
    <div class="answer">
      ${inputHtml(f, value)}
      <div id="answer-status"></div>
      <div class="speak" id="speak"></div>
    </div>
    <div class="q-nav">
      <div class="actions">
        <button type="button" class="btn btn-quiet" id="q-back" ${state.q === 0 ? 'disabled' : ''}>${words('back')}</button>
        <button type="button" class="btn btn-link" id="q-skip">${words('skip')}</button>
      </div>
      <button type="button" class="btn btn-primary btn-big" id="q-save">${words(state.q === list.length - 1 ? 'save_last' : 'save_next')}</button>
    </div>
    </div>`;
  renderAnswerStatus();
  renderSpeak();
  $('q-back').addEventListener('click', () => goTo(state.q - 1));
  $('q-skip').addEventListener('click', () => next());
  $('q-save').addEventListener('click', save);
  const input = $('answer-input');
  if (input && input.tagName !== 'FIELDSET') {
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && input.tagName === 'INPUT') { e.preventDefault(); save(); } });
  }
}
function renderAnswerStatus() {
  const f = current();
  const box = $('answer-status');
  if (!box) return;
  const parts = [];
  if (state.problems[f.id]) parts.push(`<p class="problem">This answer may be refused when the form is filled: ${esc(state.problems[f.id])}. Change it, or press the button again to keep it.</p>`);
  if ((state.letters[f.id] || []).length) parts.push(`<p class="problem">The form's font cannot draw ${state.letters[f.id].map(esc).join(' ')}, so this answer will be left out of the form. Write it with plain letters (for example k for ƙ, d for ɗ, e for ẹ, o for ọ).</p>`);
  if (answered(f.id) && !state.problems[f.id]) parts.push(`<p class="saved">Saved: <span lang="en">${esc([].concat(state.s.answers[f.id]).join(', '))}</span></p>`);
  box.innerHTML = parts.join('');
}
function speakDisabledReason() {
  if (!local()) return 'Speaking an answer works in Hausa, Yoruba or Igbo. Choose one of them with the language button at the top to use it, or type the answer.';
  const asr = state.status && state.status.models.asr[state.s.language];
  if (asr === 'missing') return `The ${localName()} speech model is not installed on this computer. Type the answer instead.`;
  if (asr === 'failed') return `The ${localName()} speech model could not load. Type the answer instead.`;
  return '';
}
function renderSpeak() {
  const f = current();
  const box = $('speak');
  if (!f || !box) return;
  const reason = speakDisabledReason();
  const listening = state.listening[f.id];
  const heard = state.voice[f.id];
  const active = document.activeElement && box.contains(document.activeElement) ? document.activeElement : null;
  const focused = active ? active.id : null;
  const caret = focused === 'write-input' ? [active.selectionStart, active.selectionEnd] : null;
  const writing = listening && listening.written;
  let html;
  if (listening && listening.recording && !listening.stopping) {
    html = `<button type="button" class="btn mic is-recording" id="mic-stop">${STOP}${words('stop')}</button>`;
  } else {
    html = `<button type="button" class="btn mic" id="mic" ${reason || listening ? 'disabled' : ''} ${listening && !writing ? 'aria-busy="true"' : ''}>${MIC}${listening && !writing ? '<span class="bl">Listening</span>' : words('speak', local() ? ` in ${localName()}` : '')}</button>`;
  }
  if (reason) html += `<p class="hint">${esc(reason)}</p>`;
  else if (!listening && !heard) html += '<p class="hint">Press, speak your answer, then press Stop.</p>';
  if (listening && !writing) html += `<p class="hint" role="status">${esc(listening.message)}</p>`;
  // or write the answer in the user's language: N-ATLaS puts it into English as it does a spoken one
  if (local() && !heard && !(listening && !writing)) {
    html += `<div class="write">
      <label class="answer-label" for="write-input">Or write it in ${esc(localName())}</label>
      <textarea class="input" id="write-input" lang="${localLang()}" autocomplete="off" maxlength="500" ${writing ? 'disabled' : ''}>${esc(state.drafts[f.id] || '')}</textarea>
      <div class="actions"><button type="button" class="btn" id="write-go" ${listening ? 'disabled' : ''} ${writing ? 'aria-busy="true"' : ''}>${words('write')}</button></div>
      ${writing ? `<p class="hint" role="status">${esc(listening.message)}</p>` : ''}
    </div>`;
  }
  if (heard) {
    const hasOptions = f.options.length > 0;
    html += `<div class="heard">
      <p class="heard-title">${heard.written ? WRITTEN : HEARD}</p>
      <dl>
        <dt>${heard.written ? 'You wrote' : `${localName()} heard`}</dt><dd lang="${localLang()}">${heard.transcript ? esc(heard.transcript) : '(nothing)'}</dd>
        <dt>English answer</dt><dd class="heard-english">${heard.english ? esc(heard.english) : 'None found'}</dd>
        ${hasOptions ? `<dt>Option</dt><dd>${heard.matched_option ? esc(heard.matched_option) : 'No option matched. Pick one above.'}</dd>` : ''}
      </dl>
      ${heard.reasons && heard.reasons.length ? `<ul>${heard.reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
      <div class="actions">
        ${heard.english ? `<button type="button" class="btn btn-primary" id="voice-use">${words('use')}</button><button type="button" class="btn" id="voice-edit">${words('edit')}</button>` : ''}
        <button type="button" class="btn btn-quiet" id="voice-again">${words(heard.written ? 'write_again' : 'again')}</button>
      </div>
    </div>`;
  }
  box.innerHTML = html;
  document.querySelectorAll('.choice').forEach((c) => c.classList.toggle('is-heard', !!(heard && heard.matched_option === c.dataset.option)));
  const mic = $('mic');
  if (mic) mic.addEventListener('click', () => listen(f));
  const stop = $('mic-stop');
  if (stop) stop.addEventListener('click', () => stopListening(f.id));
  // the page is redrawn while listening: keep the keyboard on the button (mic -> Stop -> mic)
  if (focused === 'mic' || focused === 'mic-stop') { const again = stop || mic; if (again && !again.disabled) again.focus(); }
  const draft = $('write-input');
  if (draft) {
    draft.addEventListener('input', () => { state.drafts[f.id] = draft.value; });
    draft.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); write(f); } });
    if (caret && !draft.disabled) { draft.focus(); draft.setSelectionRange(caret[0], caret[1]); }
  }
  if ($('write-go')) $('write-go').addEventListener('click', () => write(f));
  if ($('voice-again')) $('voice-again').addEventListener('click', () => (heard.written ? writeAgain(f) : listen(f)));
  if ($('voice-use')) $('voice-use').addEventListener('click', () => useVoice(f));
  if ($('voice-edit')) $('voice-edit').addEventListener('click', () => editVoice(f));
}
async function listen(f) {
  showError(null);
  delete state.voice[f.id];
  state.listening[f.id] = { message: 'Starting the microphone', recording: false, stopping: false };
  renderSpeak();
  if ($('mic')) $('mic').focus();
  try {
    const started = await api('POST', `/api/sessions/${state.s.session}/voice/${encodeURIComponent(f.id)}`);
    const result = await follow(started.job, (job) => {
      const now = state.listening[f.id] || {};
      const recording = (job.step || 0) <= 1;      // step 1 is listening; 2 and 3 write it down
      state.listening[f.id] = { recording, stopping: !!now.stopping,
        message: now.stopping && recording ? 'Stopped. Writing down what you said' : job.message };
      if (current() && current().id === f.id) renderSpeak();
    });
    state.voice[f.id] = result;
  } catch (error) {
    showError(error);
  } finally {
    delete state.listening[f.id];
    if (current() && current().id === f.id) renderSpeak();
    const use = $('voice-use') || $('voice-again');
    if (use) use.focus();
  }
}
// an answer written in the user's language: put into English by the server, then shown like a spoken one
async function write(f) {
  const text = (state.drafts[f.id] || '').trim();
  if (!text || state.listening[f.id]) { if (!text && $('write-input')) $('write-input').focus(); return; }
  showError(null);
  state.listening[f.id] = { message: 'Turning it into English', written: true };
  renderSpeak();
  try {
    const started = await api('POST', `/api/sessions/${state.s.session}/written/${encodeURIComponent(f.id)}`, { text });
    state.voice[f.id] = await follow(started.job, (job) => {
      if (state.listening[f.id]) state.listening[f.id].message = job.message;
      if (current() && current().id === f.id) renderSpeak();
    });
  } catch (error) {
    showError(error);
  } finally {
    delete state.listening[f.id];
    if (current() && current().id === f.id) renderSpeak();
    const use = $('voice-use') || $('voice-again') || $('write-input');
    if (use) use.focus();
  }
}
function writeAgain(f) {
  delete state.voice[f.id];
  api('DELETE', `/api/sessions/${state.s.session}/voice/${encodeURIComponent(f.id)}`).catch(() => {});
  renderSpeak();
  if ($('write-input')) $('write-input').focus();
}
// Stop: the server ends the recording and goes on to write the answer down (the voice job above)
function stopListening(id) {
  const listening = state.listening[id];
  if (!listening || listening.stopping || listening.written || !state.s) return;
  Object.assign(listening, { stopping: true, message: 'Stopped. Writing down what you said' });
  if (current() && current().id === id) renderSpeak();
  api('POST', `/api/sessions/${state.s.session}/voice/${encodeURIComponent(id)}/stop`).catch(showError);
}
function stopAllListening() { Object.keys(state.listening).forEach(stopListening); }
async function useVoice(f) {
  try {
    const saved = await api('POST', `/api/sessions/${state.s.session}/voice/${encodeURIComponent(f.id)}/use`);
    state.s.answers[f.id] = saved.value;
    state.problems[f.id] = saved.problem || null;
    delete state.voice[f.id];
    renderQuestion();
    renderSheet();
  } catch (error) { showError(error); }
}
function editVoice(f) {
  const heard = state.voice[f.id];
  delete state.voice[f.id];
  api('DELETE', `/api/sessions/${state.s.session}/voice/${encodeURIComponent(f.id)}`).catch(() => {});
  renderSpeak();
  setValue(f, heard.matched_option || heard.english || '');
}
async function save() {
  const f = current();
  const value = readValue(f);
  showError(null);
  try {
    const saved = await api('PUT', `/api/sessions/${state.s.session}/answers/${encodeURIComponent(f.id)}`, { value });
    if (saved.saved) state.s.answers[f.id] = saved.value; else delete state.s.answers[f.id];
    delete state.voice[f.id];
    state.letters[f.id] = saved.letters || [];
    const key = JSON.stringify(value);
    if (saved.problem && state.warned[f.id] !== key) {
      state.problems[f.id] = saved.problem;
      state.warned[f.id] = key;
      renderAnswerStatus();
      renderOverview();
      renderSheet();
      return;
    }
    state.problems[f.id] = saved.problem || null;
    next();
  } catch (error) { showError(error); }
}
function next() {
  if (state.q >= fields().length - 1) { setStep(3); return; }
  goTo(state.q + 1);
}
function goTo(index) {
  if (index < 0 || index >= fields().length) return;
  if (index !== state.q) stopAllListening();      // the answer is kept for when the user comes back
  state.q = index;
  state.newMark = true;
  renderQuestion();
  tellLooking();
  renderSheet();
  const card = $('question');
  if (card.getBoundingClientRect().top < 0) card.scrollIntoView({ block: 'start' });
  const input = document.querySelector('#answer-input input, #answer-input');
  if (input && input.tagName !== 'FIELDSET') input.focus({ preventScroll: true });
}

/* ---------- the form page with boxes ---------- */
function rect(box, cls) {
  const [x1, y1, x2, y2] = box;
  return `<rect class="${cls}" x="${x1}" y="${y1}" width="${Math.max(1, x2 - x1)}" height="${Math.max(1, y2 - y1)}" rx="4"/>`;
}
function pageHtml(page, focusField) {
  const shapes = [];
  fields().forEach((f) => {
    f.boxes.answer.filter((b) => b.page === page.page).forEach((b) => {
      shapes.push(rect(b.box, answered(f.id) ? 'box-answer box-done' : 'box-answer'));
    });
    if (f.boxes.label && f.page === page.page && !focusField) shapes.push(rect(f.boxes.label, 'box-label'));
  });
  if (focusField) {
    if (focusField.boxes.label && focusField.page === page.page) {
      const [x1, , x2, y2] = focusField.boxes.label;
      shapes.push(`<line class="mark-label" x1="${x1}" y1="${y2 + 3}" x2="${x2}" y2="${y2 + 3}"/>`);
    }
    focusField.boxes.answer.filter((b) => b.page === page.page).forEach((b) => {
      shapes.push(rect(b.box, `mark${state.newMark ? ' is-new' : ''}`));
    });
  }
  return `<div class="page"><img src="${esc(page.url)}" alt="Page ${page.page} of the form" width="${page.width}" height="${page.height}">
    <svg viewBox="0 0 ${page.width} ${page.height}" preserveAspectRatio="none" aria-hidden="true">${shapes.join('')}</svg></div>`;
}
function focusPage(f) {
  if (!f) return state.page;
  return f.boxes.answer.length ? f.boxes.answer[0].page : f.page;
}
function renderSheet() {
  const desk = document.querySelector('.desk');
  const s = state.s;
  const show = !!(s && s.analysed && s.pages.length && (state.step === 1 || state.step === 2));
  desk.classList.toggle('has-sheet', show);
  $('sheet').hidden = !show;
  const slot = document.querySelector('.where-slot');
  if (!show) { $('sheet-page').innerHTML = ''; slot.innerHTML = ''; return; }
  const f = state.step === 2 ? current() : null;
  if (f) state.page = focusPage(f);
  state.page = Math.min(Math.max(1, state.page), s.pages.length);
  const page = s.pages[state.page - 1];
  $('sheet-title').textContent = f ? `Where "${f.label}" goes` : s.name;
  $('pager').innerHTML = s.pages.length > 1 ? s.pages.map((p) => `<button type="button" data-page="${p.page}" ${p.page === state.page ? 'aria-current="page"' : ''} aria-label="Page ${p.page}">${p.page}</button>`).join('') : '';
  $('pager').querySelectorAll('[data-page]').forEach((b) => b.addEventListener('click', () => { state.page = Number(b.dataset.page); state.newMark = false; renderPageOnly(null); }));
  renderPageOnly(f);
  state.newMark = false;
}
function renderPageOnly(f) {
  const s = state.s;
  const page = s.pages[state.page - 1];
  const html = pageHtml(page, f && focusPage(f) === page.page ? f : null);
  $('sheet-page').innerHTML = html;
  const slot = document.querySelector('.where-slot');
  slot.innerHTML = f ? html : '';
  $('pager').querySelectorAll('[data-page]').forEach((b) => { if (Number(b.dataset.page) === state.page) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
  if (f && f.boxes.answer.length) {
    const box = f.boxes.answer[0].box;
    const scroller = $('sheet-page');
    const scale = scroller.clientWidth / page.width;
    scroller.scrollTop = Math.max(0, ((box[1] + box[3]) / 2) * scale - scroller.clientHeight / 2);
  }
}

/* ---------- step 4: fill ---------- */
async function renderFillStart() {
  $('fill-start').hidden = false;
  $('fill-progress').hidden = true;
  $('fill-done').hidden = true;
  $('fill-warning').hidden = true;
  const total = state.s.asked_count;
  const count = Object.keys(state.s.answers).length;
  $('fill-count').textContent = count
    ? `You answered ${count} of ${total} questions. Questions you skipped stay empty on the form.`
    : 'There are no answers yet. Go back and answer at least one question.';
  $('fill-go').disabled = !count;
  $('fill-go').innerHTML = words('fill');
  // what will be written, question by question, before anything is written
  $('fill-review').innerHTML = fields().map((f) => {
    const answer = answered(f.id) ? [].concat(state.s.answers[f.id]).join(', ') : '';
    return `<li><span class="review-label">${esc(f.label)}</span>${answer
      ? `<span class="review-value" lang="en">${esc(answer)}</span>`
      : '<span class="review-skipped">Skipped</span>'}</li>`;
  }).join('');
  $('fill-review').hidden = !fields().length;
  if (!count) return;
  try {
    const check = await api('GET', `/api/sessions/${state.s.session}/fill/check`);
    if (check.warnings.length) {
      $('fill-warning').hidden = false;
      $('fill-warning').innerHTML = `<p><b>${check.warnings.length === 1 ? 'One answer' : check.warnings.length + ' answers'} will be left out.</b> The form's font cannot draw these letters:</p>
        <ul>${check.warnings.map((w) => `<li>${esc(w.label)}: ${w.letters.map(esc).join(' ')}</li>`).join('')}</ul>
        <p>Go back and write them with plain letters (k for ƙ, d for ɗ, b for ɓ, e for ẹ, o for ọ, s for ṣ), or fill the form without them.</p>`;
      $('fill-go').innerHTML = words('fill_without');
    }
  } catch (error) { showError(error); }
}
$('fill-go').addEventListener('click', async () => {
  showError(null);
  $('fill-start').hidden = true;
  $('fill-progress').hidden = false;
  try {
    const started = await api('POST', `/api/sessions/${state.s.session}/fill`);
    const result = await follow(started.job, (job) => { $('fill-progress').innerHTML = progressHtml(job); });
    showFilled(result);
  } catch (error) {
    $('fill-progress').hidden = true;
    $('fill-start').hidden = false;
    showError(error);
  }
});
function showFilled(result) {
  state.s.filled = true;
  $('fill-progress').hidden = true;
  $('fill-done').hidden = false;
  const base = `/api/sessions/${state.s.session}/filled.pdf`;
  $('download').href = `${base}?download=1`;
  $('download').innerHTML = words('download', ` ${result.filename}`);
  $('open-filled').href = base;
  $('filled-view').src = `${base}?t=${Date.now()}`;
  const written = result.written.map((w) => `<li><span class="stamp stamp-ok" aria-hidden="true">Written</span><span class="report-label">${esc(w.label)}</span><span class="report-value">${esc(w.value)}</span>
      ${w.needs_review ? '<span class="report-label">Check this one on the form: the app was not sure it read this field correctly.</span>' : ''}
      ${w.warning ? `<span class="report-reason">${esc(w.warning)}</span>` : ''}</li>`).join('');
  const refused = result.refused.map((r) => `<li class="is-refused"><span class="stamp stamp-void" aria-hidden="true">Not written</span><span class="report-label">${esc(r.label)}</span>
      ${r.value ? `<span class="report-value">${esc([].concat(r.value).join(', '))}</span>` : ''}<span class="report-reason">${esc(r.reason)}</span></li>`).join('');
  $('fill-report').innerHTML = `<div class="report">
    ${result.refused.length ? `<h2>Not written: ${result.refused.length}</h2><p>Go back to these questions to change the answer.</p><ul>${refused}</ul>` : ''}
    <h2>Written into the form: ${result.written.length}</h2>${written ? `<ul>${written}</ul>` : '<p>None.</p>'}
    ${result.empty ? `<p class="note">${result.empty} fields were left empty (skipped, signatures, or for office use).</p>` : ''}
  </div>`;
  $('download').focus();
}
$('fill-again').addEventListener('click', () => renderFillStart());

/* ---------- delete my data ---------- */
$('delete-data').addEventListener('click', () => {
  const dialog = $('confirm');
  if (typeof dialog.showModal !== 'function') { if (window.confirm('Delete your data? This cannot be undone.')) deleteData(); return; }
  dialog.returnValue = '';
  dialog.showModal();
});
$('confirm').addEventListener('close', () => { if ($('confirm').returnValue === 'yes') deleteData(); });
async function deleteData() {
  try {
    if (state.s) await api('DELETE', `/api/sessions/${state.s.session}`);
  } catch (error) { showError(error); return; }
  remember(null);
  state.watch += 1;
  Object.assign(state, { s: null, q: 0, explaining: null, voice: {}, listening: {}, drafts: {}, problems: {}, letters: {}, warned: {}, page: 1 });
  $('delete-data').hidden = true;
  resetUpload();
  setStep(1);
  $('upload-start').insertAdjacentHTML('afterbegin', '<p class="notice" id="deleted-note">Your data was deleted from this computer.</p>');
  setTimeout(() => { const n = $('deleted-note'); if (n) n.remove(); }, 8000);
}

/* ---------- start ---------- */
(async function start() {
  state.lang = stored('lang');
  const id = remembered();
  if (id) {
    try {
      state.s = await api('GET', `/api/sessions/${id}`);
      if (state.s.analysed) {
        state.lang = state.lang || state.s.language;
        await refreshStatus();
        showAnalysed();
        if (state.s.explaining) watchExplaining(state.s.explaining);
        else if (state.s.language !== 'english' && !state.s.explained && state.s.asked_count) resumeExplaining().catch(() => {});
        return;
      }
    } catch (error) { remember(null); }
  }
  await refreshStatus();
  setStep(state.lang ? 1 : 0, false);
})();
