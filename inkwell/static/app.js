/* inkwell — client behavior: dials, moods, streaming SSE, continuation */
'use strict';

const $ = (sel) => document.querySelector(sel);

/* ───────────────────────── auth ───────────────────────── */

// When the server sets INKWELL_API_TOKEN, every /api call needs a bearer
// token. The studio accepts it once as ?token=..., keeps it in sessionStorage,
// and strips it from the URL.
const inkToken = (() => {
  try {
    const url = new URL(window.location.href);
    const fromUrl = url.searchParams.get('token');
    if (fromUrl) {
      sessionStorage.setItem('inkwell_token', fromUrl);
      url.searchParams.delete('token');
      window.history.replaceState(null, '', url);
      return fromUrl;
    }
    return sessionStorage.getItem('inkwell_token') || '';
  } catch (_) {
    return '';
  }
})();
const authHeaders = (extra) => {
  const h = Object.assign({}, extra || {});
  if (inkToken) h.Authorization = `Bearer ${inkToken}`;
  return h;
};
const isAuthError = (res) => res && res.status === 401;
const AUTH_HINT = 'the studio door is locked — open it with ?token=… (the server admin has the key)';

/* ───────────────────────── constants ───────────────────────── */

const PRESETS = [
  { id: 'focused',  label: 'Focused',  t: 0.6, k: 20,  p: 0.90, rp: 1.15, note: 'Steady hand, on-topic telling' },
  { id: 'balanced', label: 'Balanced', t: 0.8, k: 40,  p: 0.95, rp: 1.10, note: 'The recommended temper' },
  { id: 'dreamy',   label: 'Dreamy',   t: 1.0, k: 60,  p: 0.97, rp: 1.05, note: 'Soft, hazy, a little strange' },
  { id: 'chaotic',  label: 'Chaotic',  t: 1.3, k: 100, p: 0.99, rp: 1.00, note: 'Wild weather ahead' },
  { id: 'greedy',   label: 'Greedy',   t: 0.0, k: 0,   p: 1.00, rp: 1.00, note: 'Always the likeliest next word' },
];

const SPARKS = [
  'A fox who stole the moon’s shadow',
  'The lighthouse keeper’s cat',
  'A bakery that only opens at midnight',
  'A girl who could hear what trees remember',
  'The whale who swallowed a library',
  'A clockmaker whose clocks tell stories',
  'The last dragon in a town of gardeners',
  'A boy who traded his shadow for a map',
  'The librarian of the sunken ship',
  'A hedgehog postman delivering rainclouds',
  'The night train nobody remembers boarding',
  'A witch who repairs broken umbrellas',
  'The boy who befriended the north wind',
  'A lantern-lighter who grants one wish per flame',
];

const state = {
  checkpoint: 'best',
  presetId: 'balanced',
  generating: false,
  story: '',            // full current text (prompt + everything woven so far)
  liveText: '',         // text on the page right now (mid-stream)
  lastMode: 'fresh',    // 'fresh' | 'continue'
  lastSeed: 42,
  pollTimer: null,
};

/* ───────────────────────── element handles ───────────────────────── */

const statusPill = $('#statusPill'), statusText = $('#statusText'), statusRetry = $('#statusRetry');
const storyTitle = $('#storyTitle'), wordCount = $('#wordCount');
const storyScroll = $('#storyScroll'), storyText = $('#storyText'), emptyState = $('#emptyState');
const promptEl = $('#prompt'), charCount = $('#charCount'), diceBtn = $('#diceBtn');
const presetRow = $('#presetRow'), inkCards = $('#inkCards');
const temperatureEl = $('#temperature'), topKEl = $('#topK'), topPEl = $('#topP');
const repetitionPenaltyEl = $('#repetitionPenalty'), maxTokensEl = $('#maxTokens'), seedEl = $('#seed');
const tidyEl = $('#tidyEnding'), haltPhraseEl = $('#haltPhrase');
const weaveBtn = $('#weaveBtn'), weaveLabel = $('#weaveLabel'), weaveStatus = $('#weaveStatus');
const continueBtn = $('#continueBtn'), anotherTakeBtn = $('#anotherTakeBtn');
const statTokens = $('#statTokens'), statTps = $('#statTps'), statElapsed = $('#statElapsed');
const toastEl = $('#toast'), mascotMini = $('#mascotMini');
const sparkChips = $('#sparkChips');

/* ───────────────────────── small utilities ───────────────────────── */

function toast(msg, ms = 4800) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  requestAnimationFrame(() => toastEl.classList.add('show'));
  window.clearTimeout(toast._t);
  toast._t = window.setTimeout(() => {
    toastEl.classList.remove('show');
    window.setTimeout(() => (toastEl.hidden = true), 240);
  }, ms);
}

function paintRange(el) {
  const min = +el.min, max = +el.max, v = +el.value;
  el.style.setProperty('--fill', `${((v - min) / (max - min)) * 100}%`);
}

function updateBubbles() {
  $('#temperatureValue').textContent = +temperatureEl.value === 0 ? 'greedy' : (+temperatureEl.value).toFixed(2);
  $('#topKValue').textContent = +topKEl.value === 0 ? 'off' : String(+topKEl.value);
  $('#topPValue').textContent = (+topPEl.value).toFixed(2);
  $('#repetitionPenaltyValue').textContent = (+repetitionPenaltyEl.value).toFixed(2);
  $('#maxTokensValue').textContent = `${+maxTokensEl.value} tokens`;
}

function clearActivePreset() {
  state.presetId = null;
  presetRow.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', 'false'));
}

function applyPreset(id) {
  const preset = PRESETS.find((p) => p.id === id);
  if (!preset) return;
  state.presetId = id;
  temperatureEl.value = preset.t;
  topKEl.value = preset.k;
  topPEl.value = preset.p;
  repetitionPenaltyEl.value = preset.rp;
  [temperatureEl, topKEl, topPEl, repetitionPenaltyEl, maxTokensEl].forEach(paintRange);
  updateBubbles();
  presetRow.querySelectorAll('.chip').forEach((c) =>
    c.setAttribute('aria-pressed', String(c.dataset.preset === id)));
}

function updateWordCount(text) {
  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean).length : 0;
  wordCount.textContent = `${words} word${words === 1 ? '' : 's'}`;
}

function updateCharCount() {
  charCount.textContent = `${promptEl.value.length} / 8000`;
}

function resetStats() {
  statTokens.textContent = '0';
  statTps.textContent = '0.0';
  statElapsed.textContent = '0s';
}

function setWeaveMode(generating) {
  state.generating = generating;
  weaveBtn.classList.toggle('is-stop', generating);
  weaveBtn.querySelector('.weave-icon-feather').hidden = generating;
  weaveBtn.querySelector('.weave-icon-stop').hidden = !generating;
  weaveLabel.textContent = generating ? 'Stop the Tale' : 'Weave the Tale';
  mascotMini.classList.toggle('scribbling', generating);
  continueBtn.disabled = generating || !state.story.trim();
  anotherTakeBtn.disabled = generating || !state.story.trim() || state.lastMode !== 'fresh';
}

function setWeaveStatus(msg, isError = false) {
  weaveStatus.textContent = msg;
  weaveStatus.classList.toggle('is-error', isError);
}

/* ───────────────────────── story rendering ───────────────────────── */

function isNearBottom() {
  return storyScroll.scrollHeight - storyScroll.scrollTop - storyScroll.clientHeight < 140;
}

function renderStory(text, withNib) {
  const pin = isNearBottom();
  emptyState.hidden = true;
  storyText.hidden = false;
  storyText.textContent = text;
  if (withNib) {
    const nib = document.createElement('span');
    nib.className = 'nib';
    nib.setAttribute('aria-hidden', 'true');
    storyText.appendChild(nib);
  }
  storyText.classList.toggle('has-content', /\S/.test(text));
  updateWordCount(text);
  if (pin) storyScroll.scrollTop = storyScroll.scrollHeight;
}

/* ───────────────────────── presets & ink cards ───────────────────────── */

function buildPresets() {
  PRESETS.forEach((preset) => {
    const chip = document.createElement('button');
    chip.className = 'chip';
    chip.type = 'button';
    chip.dataset.preset = preset.id;
    chip.textContent = preset.label;
    chip.title = preset.note;
    chip.setAttribute('aria-pressed', String(preset.id === state.presetId));
    chip.addEventListener('click', () => applyPreset(preset.id));
    presetRow.appendChild(chip);
  });
}

const INK_ORDER = ['best', 'latest'];

function inkMetaLine(info) {
  if (!info || !info.exists) return 'missing from checkpoints_bpe/';
  const bits = [];
  if (info.step != null) bits.push(`step ${Number(info.step).toLocaleString()}`);
  if (info.val_loss != null) bits.push(`val ${Number(info.val_loss).toFixed(2)}`);
  if (info.params) bits.push(`${Math.round(info.params / 1e6)}M params`);
  if (info.size_mb) bits.push(`${info.size_mb} MB`);
  return bits.join(' · ') || 'unmeasured';
}

function buildInkCards(status) {
  inkCards.innerHTML = '';
  INK_ORDER.forEach((key) => {
    const info = status?.checkpoints?.[key] ?? {};
    const id = `ink-${key}`;
    const label = document.createElement('label');
    label.className = 'ink-card' + (state.checkpoint === key ? ' selected' : '');
    label.setAttribute('for', id);
    label.innerHTML = `
      <input type="radio" name="checkpoint" id="${id}" value="${key}" ${state.checkpoint === key ? 'checked' : ''}>
      <span class="ink-body">
        <span class="ink-name">${info.label ?? key}<span class="ink-tag">${info.ink ?? ''}</span></span>
        <span class="ink-meta">${inkMetaLine(info)}</span>
        <span class="ink-blurb">${info.blurb ?? ''}</span>
      </span>
      <span class="ink-badge" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="14" height="14"><path fill="none" stroke="#2F2A26" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.5l5 5L19.5 6"/></svg>
      </span>`;
    label.querySelector('input').addEventListener('change', () => {
      state.checkpoint = key;
      inkCards.querySelectorAll('.ink-card').forEach((c) => {
        c.classList.toggle('selected', c.querySelector('input').checked);
      });
    });
    inkCards.appendChild(label);
  });
}

/* ───────────────────────── status polling ───────────────────────── */

function paintStatus(s) {
  window.clearInterval(state.pollTimer);
  state.pollTimer = null;
  const resident = s.resident ? s.checkpoints?.[s.resident] : null;
  if (s.error) {
    statusPill.dataset.state = 'error';
    statusText.textContent = `couldn't wake the ink — ${String(s.error).slice(0, 90)}`;
    statusText.title = String(s.error);
    statusRetry.hidden = false;
    setWeaveStatus('the engine stumbled while waking — try the other ink', true);
    buildInkCards(s);
    return;
  }
  if (!s.ready) {
    statusPill.dataset.state = 'waking';
    const which = s.loading_which ? (s.checkpoints?.[s.loading_which]?.label ?? s.loading_which) : 'the tale-engine';
    statusText.textContent = `waking ${which}…`;
    statusRetry.hidden = !s.error && !!s.loading_which;
    if (!s.error && !s.loading_which) {
      // Idle but not awake (e.g. preload ran while checkpoints were missing).
      statusText.textContent = 'the ink is still sealed';
      statusRetry.hidden = false;
      statusRetry.textContent = 'wake it';
      setWeaveStatus('press “wake it” — the engine needs one warm moment', false);
    } else {
      setWeaveStatus('waking up — the first page takes a little kettle-time…');
    }
    state.pollTimer = window.setInterval(refreshStatus, 1500);
    buildInkCards(s);
    return;
  }
  statusPill.dataset.state = 'ready';
  statusRetry.hidden = true;
  const bits = [];
  if (resident?.label) bits.push(resident.label);
  if (resident?.step != null) bits.push(`step ${Number(resident.step).toLocaleString()}`);
  if (resident?.val_loss != null) bits.push(`val ${Number(resident.val_loss).toFixed(2)}`);
  bits.push('awake');
  statusText.textContent = bits.join(' · ');
  statusPill.title = resident ? `${resident.label} · ${Math.round((resident.params ?? 0) / 1e6)}M params · CPU · ${s.threads} threads · fully offline` : '';
  setWeaveStatus('the engine is by the door, warm and waiting…');
  buildInkCards(s);
}

async function refreshStatus() {
  try {
    const res = await fetch('/api/status', { cache: 'no-store', headers: authHeaders() });
    if (isAuthError(res)) {
      statusPill.dataset.state = 'error';
      statusText.textContent = AUTH_HINT;
      return;
    }
    paintStatus(await res.json());
  } catch (err) {
    statusPill.dataset.state = 'error';
    statusText.textContent = 'no answer from the engine — is the server still up?';
    statusRetry.hidden = false;
    window.clearInterval(state.pollTimer);
    state.pollTimer = window.setInterval(refreshStatus, 2500);
  }
}

statusRetry.addEventListener('click', async () => {
  statusRetry.hidden = true;
  statusPill.dataset.state = 'waking';
  statusText.textContent = 'waking the tale-engine…';
  try { await fetch('/api/wake', { method: 'POST', headers: authHeaders() }); } catch (_) { /* poll will recover */ }
  window.clearInterval(state.pollTimer);
  state.pollTimer = window.setInterval(refreshStatus, 1200);
});

/* ───────────────────────── sparks ───────────────────────── */

function fillSpark(text) {
  promptEl.value = text;
  updateCharCount();
  promptEl.focus();
}

function randomSpark() {
  const current = promptEl.value.trim();
  const pool = SPARKS.filter((s) => s !== current);
  return pool[Math.floor(Math.random() * pool.length)];
}

SPARKS.slice(0, 4).forEach((spark) => {
  const b = document.createElement('button');
  b.className = 'spark-chip';
  b.type = 'button';
  b.textContent = spark;
  b.addEventListener('click', () => fillSpark(spark));
  sparkChips.appendChild(b);
});

diceBtn.addEventListener('click', () => fillSpark(randomSpark()));

/* ───────────────────────── dials wiring ───────────────────────── */

[temperatureEl, topKEl, topPEl, repetitionPenaltyEl, maxTokensEl].forEach((el) => {
  el.addEventListener('input', () => {
    paintRange(el);
    updateBubbles();
    clearActivePreset();
  });
  paintRange(el);
});
updateBubbles();
promptEl.addEventListener('input', updateCharCount);
updateCharCount();

$('#shuffleSeedBtn').addEventListener('click', () => {
  seedEl.value = String(Math.floor(Math.random() * 4294967295));
});

/* ⌘/Ctrl + Enter weaves (or stops) */
function maybeWeaveShortcut(ev) {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
    ev.preventDefault();
    weaveBtn.click();
  }
}
promptEl.addEventListener('keydown', maybeWeaveShortcut);
haltPhraseEl.addEventListener('keydown', maybeWeaveShortcut);
document.addEventListener('keydown', (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
    const tag = document.activeElement?.tagName;
    if (tag !== 'TEXTAREA' && tag !== 'INPUT') { ev.preventDefault(); weaveBtn.click(); }
  }
});

/* ───────────────────────── streaming generation ───────────────────────── */

function parseSSEBlock(block) {
  let event = 'message';
  const dataLines = [];
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
  }
  if (!dataLines.length) return null;
  try { return { event, data: JSON.parse(dataLines.join('\n')) }; }
  catch { return null; }
}

function currentSettings() {
  return {
    checkpoint: state.checkpoint,
    temperature: +temperatureEl.value,
    top_k: +topKEl.value,
    top_p: +topPEl.value,
    repetition_penalty: +repetitionPenaltyEl.value,
    max_new_tokens: +maxTokensEl.value,
    seed: Math.max(0, Math.floor(+seedEl.value || 0)) % 4294967296,
    tidy_ending: tidyEl.checked,
    halt_phrase: haltPhraseEl.value.trim(),
  };
}

const FINISH_LINES = {
  eos: 'the tale found its own ending.',
  length: 'the quill reached the tale’s edge — continue it?',
  cancelled: 'stopped at your hand.',
  halt: 'halted right before your phrase.',
};

async function weave({ continueDraft = false, newSeed = null } = {}) {
  if (state.generating) {
    setWeaveStatus('stopping the quill…');
    try { await fetch('/api/cancel', { method: 'POST', headers: authHeaders() }); } catch (_) { /* poll/toast will cope */ }
    return;
  }
  const promptText = continueDraft ? state.story : promptEl.value.trim();
  if (!promptText.trim()) {
    toast('Give the tale a spark first — even three words will do.');
    promptEl.focus();
    return;
  }
  if (newSeed !== null) seedEl.value = String(newSeed);

  const settings = currentSettings();
  state.lastMode = continueDraft ? 'continue' : 'fresh';
  state.lastSeed = settings.seed;

  if (!continueDraft) {
    state.story = promptText;
    state.liveText = promptText;
    renderStory(promptText, true);
  } else {
    state.liveText = state.story;
    renderStory(state.story, true);
  }

  setWeaveMode(true);
  resetStats();
  setWeaveStatus(continueDraft ? 'the quill dips back in…' : 'the quill scratches to life…');

  let streamFinished = false;
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json', 'Accept': 'text/event-stream' }),
      body: JSON.stringify({ ...settings, prompt: promptText, continue_draft: continueDraft }),
    });
    if (isAuthError(res)) {
      toast(AUTH_HINT);
      setWeaveStatus('the door is locked…', true);
      return;
    }
    if (res.status === 409) {
      const detail = await res.json().catch(() => ({}));
      toast(detail.detail ?? 'inkwell is still weaving the current tale.');
      setWeaveStatus('still weaving — one at a time, like all good tales.', true);
      return;
    }
    if (!res.ok || !res.body) {
      toast(`The engine stumbled (HTTP ${res.status}).`);
      setWeaveStatus('something came loose in the engine.', true);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split('\n\n');
      buffer = blocks.pop() ?? '';
      for (const block of blocks) {
        const parsed = parseSSEBlock(block);
        if (!parsed) continue;
        streamFinished = handleEngineEvent(parsed.event, parsed.data, continueDraft) || streamFinished;
      }
    }
    const tail = parseSSEBlock(buffer);
    if (tail) streamFinished = handleEngineEvent(tail.event, tail.data, continueDraft) || streamFinished;
  } catch (err) {
    console.error(err);
    toast('The line to the engine went quiet. Is the server still running?');
    setWeaveStatus('lost the thread…', true);
  } finally {
    setWeaveMode(false);
    if (!streamFinished) {
      // Stream closed without a done frame — keep what we have, say so honestly.
      renderStory(state.liveText, false);
      setWeaveStatus('the page tore mid-sentence — continue it?', true);
    }
  }
}

function handleEngineEvent(event, data, continueDraft) {
  switch (event) {
    case 'loading':
      setWeaveStatus(`waking ${data.checkpoint === 'best' ? 'best.pt' : 'model.pt'} from its slumber…`);
      break;
    case 'begin':
      statTokens.textContent = '0';
      setWeaveStatus(`the quill scratches to life — seed ${data.seed}`);
      break;
    case 'token':
      state.liveText += data.delta;
      renderStory(state.liveText, true);
      statTokens.textContent = String(data.tokens);
      break;
    case 'stats':
      statTps.textContent = Number(data.tps).toFixed(1);
      statElapsed.textContent = `${Math.round(data.elapsed)}s`;
      setWeaveStatus(`weaving… ${Number(data.tps).toFixed(1)} tokens a second`);
      break;
    case 'done': {
      state.story = data.story;
      state.liveText = data.story;
      renderStory(data.story, false);
      statTokens.textContent = String(data.tokens);
      statTps.textContent = Number(data.tps).toFixed(1);
      statElapsed.textContent = `${Math.round(data.elapsed)}s`;
      const line = FINISH_LINES[data.finish] ?? 'the tale rests for now.';
      setWeaveStatus(line);
      continueBtn.disabled = false;
      anotherTakeBtn.disabled = state.lastMode !== 'fresh';
      return true;
    }
    case 'error':
      toast(data.message ?? 'The engine whispered something unintelligible.');
      setWeaveStatus('something came loose in the engine.', true);
      return true;
    default:
      break;
  }
  return false;
}

weaveBtn.addEventListener('click', () => weave({ continueDraft: false }));

continueBtn.addEventListener('click', () => {
  if (!state.story.trim()) return;
  weave({ continueDraft: true });
});

anotherTakeBtn.addEventListener('click', () => {
  const nextSeed = (Math.floor(Math.random() * 100000) + 1) % 4294967296;
  weave({ continueDraft: false, newSeed: nextSeed });
});

/* ───────────────────────── boot ───────────────────────── */

buildPresets();
buildInkCards(null);
applyPreset('balanced');
refreshStatus();
