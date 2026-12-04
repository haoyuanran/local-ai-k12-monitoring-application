// K-12 Filter control panel: the server's address, its models, the LLM review and the check settings.
// The models are switched on the server (POST /models); the other settings are stored in the extension.
const DEFAULTS = {
  enabled: true, serverUrl: 'http://127.0.0.1:8765', clientKey: '',
  checkDomain: true, domainMode: 'main', lookalikeCheck: true, checkText: true, normalizeText: true,
  minBlocked: 1, chunkSize: 1000, maxChunks: 50, reviewMode: 'flags', reviewLow: 0.12, reviewHigh: 0.95, allowlist: [],
  watchLateText: true, checkTyped: false,
};
const CHECKS = ['enabled', 'checkDomain', 'lookalikeCheck', 'checkText', 'normalizeText', 'watchLateText', 'checkTyped'];
const $ = (id) => document.getElementById(id);
let SERVER = DEFAULTS.serverUrl;
let KEY = '';
let models = null;   // the server's GET /models answer
const headers = (json) => ({ ...(json ? { 'Content-Type': 'application/json' } : {}), ...(KEY ? { 'X-Filter-Key': KEY } : {}) });

function setStatus(state, text) {
  $('dot').className = 'dot ' + state;
  $('serverText').textContent = text;
  $('serverHelp').hidden = state !== 'bad';
}

function typeName(type) {
  return { transformer: 'fine-tuned transformer', llm: 'zero-shot LLM, not trained on this data',
    ensemble: 'ensemble (DeBERTa-v3 + Logistic Regression)', classical: 'classical model' }[type] || type;
}

// One <select>: the models of the chosen group, one <optgroup> per run (newest first)
function fillSelect(select, options, currentId) {
  const group = $('group').value;
  const shown = options.filter((o) => group === '*' || o.group === group || o.id === currentId);
  select.textContent = '';
  for (const run of [...new Set(shown.map((o) => o.run))]) {
    const og = document.createElement('optgroup');
    og.label = run.split('/').pop() + (run.includes('/') ? `  (${run.split('/')[0]})` : '');
    for (const o of shown.filter((x) => x.run === run)) {
      og.append(new Option(o.name + (o.id === currentId ? '  (loaded)' : ''), o.id));
    }
    select.append(og);
  }
  select.value = currentId;
}

function describe(kind) {
  const o = models[kind].find((x) => x.id === $(kind + 'Model').value);
  $(kind + 'Info').textContent = o ? `${typeName(o.type)} · run ${o.run}` : '';
}

function updateButtons() {
  if (!models) return;
  const changed = $('domainModel').value !== models.current.domain.id || $('textModel').value !== models.current.text.id;
  $('apply').disabled = !changed || Boolean(models.loading);
  const types = ['domain', 'text'].map((k) => (models[k].find((o) => o.id === $(k + 'Model').value) || {}).type);
  $('mixNote').hidden = !(types.includes('llm') && types.some((t) => t !== 'llm'));
  describe('domain');
  describe('text');
}

function render() {
  const groups = models.groups;
  const sel = $('group');
  const keep = sel.value;
  sel.textContent = '';
  for (const g of groups) sel.append(new Option(g, g));
  sel.append(new Option('All runs', '*'));
  sel.value = keep && [...sel.options].some((o) => o.value === keep) ? keep : (groups[0] || '*');
  fillSelect($('domainModel'), models.domain, models.current.domain.id);
  fillSelect($('textModel'), models.text, models.current.text.id);
  $('reviewMissing').hidden = Boolean(models.reviewer);
  updateButtons();
}

async function refresh() {
  setStatus('', 'Checking the server...');
  try {
    const response = await fetch(SERVER + '/models', { headers: headers(false) });
    if (!response.ok) throw new Error(response.status === 401 ? 'wrong or missing device key' : response.statusText);
    models = await response.json();
    if (models.loading) {
      setStatus('busy', `Loading ${models.loading}...`);
      setTimeout(refresh, 3000);
    } else {
      setStatus('ok', `Server running · domain: ${models.current.domain.label} · text: ${models.current.text.label}`
        + ` · reviewer: ${models.reviewer || 'none'}`);
    }
    $('modelsCard').hidden = false;
    render();
  } catch (err) {
    models = null;
    setStatus('bad', `Can't reach the filter server at ${SERVER} (${err.message}).`);
    $('modelsCard').hidden = true;
  }
}

async function apply() {
  const body = { domain: $('domainModel').value, text: $('textModel').value };
  $('apply').disabled = true;
  $('best').disabled = true;
  $('applyMsg').className = 'msg muted';
  $('applyMsg').textContent = 'Loading the models...';
  setStatus('busy', 'Loading the models...');
  try {
    const response = await fetch(SERVER + '/models', { method: 'POST', headers: headers(true), body: JSON.stringify(body) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.statusText);
    $('applyMsg').className = 'msg ok';
    $('applyMsg').textContent = 'Loaded. Reload a page to check it with the new models.';
  } catch (err) {
    $('applyMsg').className = 'msg bad';
    $('applyMsg').textContent = 'Could not load them (the old models are still in use): ' + err.message;
  }
  $('best').disabled = false;
  await refresh();
}

// The models the server picks by default: DeBERTa-v3 (fits next to the LLM reviewer), then the others
function best() {
  const order = ['DeBERTa-v3', 'DeBERTa-v3-large', 'ModernBERT', 'Logistic Regression'];
  $('group').value = '*';
  render();
  for (const kind of ['domain', 'text']) {
    const pick = order.map((n) => models[kind].find((o) => o.name === n)).find(Boolean);
    if (pick) $(kind + 'Model').value = pick.id;
  }
  updateButtons();
}

// The review range: two number boxes and two sliders on one track, kept in step; low is never above high
const clamp01 = (x) => Math.min(1, Math.max(0, Math.round(x * 100) / 100));

function showBand(low, high) {
  $('reviewLow').value = low.toFixed(2);
  $('reviewHigh').value = high.toFixed(2);
  $('reviewLowRange').value = low;
  $('reviewHighRange').value = high;
  $('bandFill').style.left = `${low * 100}%`;
  $('bandFill').style.width = `${(high - low) * 100}%`;
  $('reviewHint').textContent = `The LLM reviews pieces whose P(blocked) is from ${low.toFixed(2)} to ${high.toFixed(2)}.`
    + (high < 1 ? ` Pieces above ${high.toFixed(2)} stay blocked without a review.` : '');
}

function setBand(low, high, moved) {
  low = clamp01(Number.isFinite(low) ? low : DEFAULTS.reviewLow);
  high = clamp01(Number.isFinite(high) ? high : DEFAULTS.reviewHigh);
  if (low > high) { if (moved === 'low') high = low; else low = high; }   // push the other bound along
  showBand(low, high);
  chrome.storage.local.set({ reviewLow: low, reviewHigh: high });
}

function showMode(mode) { $('bandBox').hidden = mode !== 'band'; }

function renderAllowList(list) {
  $('allowList').textContent = '';
  $('allowEmpty').hidden = list.length > 0;
  $('clearAllow').disabled = list.length === 0;
  for (const host of list) {
    const li = document.createElement('li');
    const name = document.createElement('span');
    name.textContent = host;
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.addEventListener('click', async () => {
      const { allowlist = [] } = await chrome.storage.local.get('allowlist');
      const next = allowlist.filter((h) => h !== host);
      await chrome.storage.local.set({ allowlist: next });
      renderAllowList(next);
    });
    li.append(name, remove);
    $('allowList').append(li);
  }
}

function showPower(on) {
  document.body.classList.toggle('off', !on);
  $('powerText').textContent = on ? 'Filter is on' : 'Filter is off';
  $('powerHint').textContent = (on ? 'Pages are checked as they open.' : 'Nothing is checked or blocked.')
    + ' Shortcut: Alt+Shift+F.';
}

async function loadSettings() {
  const settings = { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
  for (const key of CHECKS) $(key).checked = settings[key];
  showPower(settings.enabled);
  for (const key of ['minBlocked', 'chunkSize', 'maxChunks', 'domainMode', 'reviewMode', 'serverUrl', 'clientKey']) {
    $(key).value = settings[key];
  }
  SERVER = settings.serverUrl.replace(/\/+$/, '');
  KEY = settings.clientKey;
  $('adminLink').href = SERVER + '/admin';
  const { deviceId = '' } = await chrome.storage.local.get('deviceId');
  $('deviceId').textContent = deviceId || '(set when the first page is checked)';
  showBand(settings.reviewLow, settings.reviewHigh);
  showMode(settings.reviewMode);
  renderAllowList(settings.allowlist);
}

function watchSettings() {
  for (const key of CHECKS) {
    $(key).addEventListener('change', () => chrome.storage.local.set({ [key]: $(key).checked }));
  }
  // the popup or the shortcut can switch the filter while this tab is open
  chrome.storage.onChanged.addListener((changes) => {
    if (changes.enabled) { $('enabled').checked = changes.enabled.newValue; showPower(changes.enabled.newValue); }
  });
  $('enabled').addEventListener('change', () => showPower($('enabled').checked));
  $('domainMode').addEventListener('change', () => chrome.storage.local.set({ domainMode: $('domainMode').value }));
  $('reviewMode').addEventListener('change', () => {
    chrome.storage.local.set({ reviewMode: $('reviewMode').value });
    showMode($('reviewMode').value);
  });
  for (const key of ['serverUrl', 'clientKey']) {
    $(key).addEventListener('change', async () => {
      await chrome.storage.local.set({ [key]: $(key).value.trim() || DEFAULTS[key] });
      await loadSettings();
      refresh();
    });
  }
  for (const key of ['minBlocked', 'chunkSize', 'maxChunks']) {
    $(key).addEventListener('change', () => {
      const el = $(key);
      const value = Math.min(Number(el.max), Math.max(Number(el.min), Number(el.value) || DEFAULTS[key]));
      el.value = value;
      chrome.storage.local.set({ [key]: value });
    });
  }
  const band = () => [Number($('reviewLow').value), Number($('reviewHigh').value)];
  $('reviewLow').addEventListener('change', () => setBand(...band(), 'low'));
  $('reviewHigh').addEventListener('change', () => setBand(...band(), 'high'));
  $('reviewLowRange').addEventListener('input', () => setBand(Number($('reviewLowRange').value), band()[1], 'low'));
  $('reviewHighRange').addEventListener('input', () => setBand(band()[0], Number($('reviewHighRange').value), 'high'));
  for (const b of document.querySelectorAll('[data-band]')) {
    b.addEventListener('click', () => { const [lo, hi] = b.dataset.band.split(',').map(Number); setBand(lo, hi); });
  }
  $('resetSettings').addEventListener('click', async () => {
    const { allowlist, serverUrl, clientKey, ...rest } = DEFAULTS;
    await chrome.storage.local.set(rest);
    loadSettings();
  });
  $('clearAllow').addEventListener('click', async () => {
    await chrome.storage.local.set({ allowlist: [] });
    renderAllowList([]);
  });
}

$('refresh').addEventListener('click', refresh);
$('apply').addEventListener('click', apply);
$('best').addEventListener('click', best);
$('group').addEventListener('change', () => { render(); });
$('domainModel').addEventListener('change', updateButtons);
$('textModel').addEventListener('change', updateButtons);
watchSettings();
loadSettings().then(refresh);
