// K-12 Filter popup: server status, the current tab's result and the settings.
const DEFAULTS = { enabled: true, domainMode: 'main', checkDomain: true, checkText: true, minBlocked: 1, chunkSize: 1000, maxChunks: 50,
  allowlist: [] };
const $ = (id) => document.getElementById(id);
const fmt = (x, digits) => (x === null || x === undefined ? 'n/a' : x.toFixed(digits));

function line(cls, text) {
  const div = document.createElement('div');
  if (cls) div.className = cls;
  div.textContent = text;
  return div;
}

function showResult(result) {
  const box = $('result');
  box.className = '';
  box.textContent = '';
  if (!result) { box.className = 'muted'; box.textContent = 'No result yet. Reload the page to check it.'; return; }
  if (result.error) { box.append(line('blocked', result.error)); return; }
  if (result.skipped) { box.append(line('muted', result.skipped)); return; }
  box.append(line('verdict ' + (result.blocked ? 'blocked' : 'allowed'), result.blocked ? 'BLOCKED' : 'Allowed'));
  if (result.policy && result.policy.rule === 'allow') box.append(line('muted', `${result.policy.entry} is on the school's allowlist (domain check skipped).`));
  if (result.danger) box.append(line('blocked', `Danger report: ${result.danger.types.join(', ')}`));
  if (result.reasons.length) box.append(line('', 'Because ' + result.reasons.join(' and ') + '.'));
  if (result.domain) {
    const judged = result.domain.judged && result.domain.judged !== result.host ? ` (judged as ${result.domain.judged})` : '';
    box.append(line('', `Domain ${result.host}${judged}: ${fmt(result.domain.score, 3)} (blocks at ${fmt(result.domain.threshold, 2)})`));
  }
  if (result.text) {
    const t = result.text;
    box.append(line('', `Text: ${t.blocked} of ${t.checked} pieces blocked` + (t.total > t.checked ? ` (${t.total} pieces, first ${t.checked} checked)` : '')));
    if (t.reviewed) box.append(line('muted', `${t.reviewer} reviewed ${t.reviewed} flagged piece(s)`));
    const top = [...t.pieces].sort((a, b) => (b.blocked - a.blocked) || ((b.score ?? 0) - (a.score ?? 0))).slice(0, 3);
    for (const p of top) {
      box.append(line('piece' + (p.blocked ? ' hit' : ''), `${fmt(p.score, 3)}${p.review ? ` -> reviewer ${fmt(p.review.p_block, 3)}` : ''}: ${p.text.slice(0, 120)}`));
    }
  }
  box.append(line('muted', `Checked in ${result.seconds}s`));
}

async function init() {
  $('openPanel').addEventListener('click', () => chrome.runtime.openOptionsPage());
  chrome.runtime.sendMessage({ type: 'status' }, (status) => {
    $('server').textContent = status && status.ok
      ? `Server running - domain: ${status.domain_model}; text: ${status.text_model}; reviewer: ${status.reviewer || 'none'}`
      : 'Server not reachable: start "K-12 Filter Server.exe" or check the address in the control panel.';
  });

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab) showResult((await chrome.storage.session.get('tab_' + tab.id))['tab_' + tab.id]);

  const settings = { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
  const showPower = (on) => {
    document.body.classList.toggle('off', !on);
    $('power').classList.toggle('off', !on);
    $('powerText').textContent = on ? 'Filter is on' : 'Filter is off';
    $('powerHint').textContent = on ? 'Pages are checked as they open.' : 'Nothing is checked or blocked.';
  };
  $('enabled').checked = settings.enabled;
  showPower(settings.enabled);
  $('enabled').addEventListener('change', () => {
    showPower($('enabled').checked);
    chrome.storage.local.set({ enabled: $('enabled').checked });
  });
  for (const key of ['checkDomain', 'checkText']) {
    $(key).checked = settings[key];
    $(key).addEventListener('change', () => chrome.storage.local.set({ [key]: $(key).checked }));
  }
  for (const key of ['minBlocked', 'chunkSize', 'maxChunks']) {
    $(key).value = settings[key];
    $(key).addEventListener('change', () => {
      const value = Math.min(Number($(key).max), Math.max(Number($(key).min), Number($(key).value) || DEFAULTS[key]));
      $(key).value = value;
      chrome.storage.local.set({ [key]: value });
    });
  }
  $('allowCount').textContent = `${settings.allowlist.length} site(s) allowed on this device`;
  $('clearAllow').addEventListener('click', async () => {
    await chrome.storage.local.set({ allowlist: [] });
    $('allowCount').textContent = '0 site(s) allowed on this device';
  });
}

init();
