// K-12 Filter (research prototype): sends each page to the filter server and remembers the result per tab.
// The server runs on this PC (http://127.0.0.1:8765) or on the school's network; only this background worker talks
// to it, so pages themselves never can.

const DEFAULTS = {
  enabled: true,          // check pages at all
  serverUrl: 'http://127.0.0.1:8765',
  clientKey: '',          // sent as X-Filter-Key when the server requires one (--client-key)
  checkDomain: true,      // run the domain model on the page's host name
  domainMode: 'main',     // 'main': judge a subdomain of a well-known site by its main domain; 'full': the whole host
  lookalikeCheck: true,   // block look-alikes of well-known sites (g00gle.com, paypal-login.com)
  checkText: true,        // run the text model on the page's visible text
  normalizeText: true,    // undo spelling tricks (g4mbl1ng, s.e.x, mIxEd CaSe) before the text model
  minBlocked: 1,          // pieces of text that must be blocked to block the page
  chunkSize: 1000,        // characters per piece of page text
  maxChunks: 50,          // most pieces checked per page
  reviewMode: 'flags',    // LLM review: 'flags' = every flagged piece, 'band' = pieces in [reviewLow, reviewHigh], 'off'
  reviewLow: 0.12,
  reviewHigh: 0.95,
  allowlist: [],          // hosts allowed on this device only (testing)
  watchLateText: true,    // check text that appears after the page loaded (new emails, chat messages): new lines only
  checkTyped: false,      // check what the student types, for danger reports only (never blocks); off by default
};

async function getSettings() {
  return { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
}

// A random id for this browser, so staff can tell reports and requests from different devices apart
async function deviceId() {
  let { deviceId: id } = await chrome.storage.local.get('deviceId');
  if (!id) {
    id = 'device-' + crypto.randomUUID().slice(0, 8);
    await chrome.storage.local.set({ deviceId: id });
  }
  return id;
}

// What the server needs to know about the settings
function serverSettings(s) {
  const out = {
    checkDomain: s.checkDomain, domainMode: s.domainMode, lookalikeCheck: s.lookalikeCheck, checkText: s.checkText,
    normalizeText: s.normalizeText, minBlocked: s.minBlocked, chunkSize: s.chunkSize, maxChunks: s.maxChunks,
    review: s.reviewMode !== 'off',
  };
  if (s.reviewMode === 'band') { out.reviewLow = s.reviewLow; out.reviewHigh = s.reviewHigh; }
  return out;
}

async function post(settings, path, body) {
  const response = await fetch(settings.serverUrl.replace(/\/+$/, '') + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(settings.clientKey ? { 'X-Filter-Key': settings.clientKey } : {}) },
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

function setBadge(tabId, text, color) {
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setBadgeBackgroundColor({ tabId, color });
}

async function saveTabResult(tabId, result) {
  await chrome.storage.session.set({ ['tab_' + tabId]: result });
}

// The last few pages checked in each tab (kept in this browser's memory only). They are sent with a danger report
// as context for staff, like the activity before an alert that existing products show.
async function rememberPage(tabId, page) {
  const name = 'recent_' + tabId;
  const list = (await chrome.storage.session.get(name))[name] || [];
  if (!list.length || list[list.length - 1].url !== page.url) {
    list.push({ url: page.url, title: (page.title || '').slice(0, 200), time: new Date().toISOString() });
  }
  await chrome.storage.session.set({ [name]: list.slice(-6) });
}

// A screenshot of the visible part of the tab, only if that tab is the one showing in its window (otherwise the
// picture would be of a different page). JPEG, so it stays small.
async function screenshotOf(tab) {
  try {
    const [active] = await chrome.tabs.query({ active: true, windowId: tab.windowId });
    if (!active || active.id !== tab.id) return '';
    return await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 70 });
  } catch (err) {
    return '';   // e.g. the window is minimized: the report is sent without a screenshot
  }
}

// kind: 'page' (whole page), 'late' (new lines of an open page) or 'typed' (text the student typed). A late check
// only changes the tab's badge and saved result when it blocks or finds danger, so a harmless new line does not
// replace the page's result in the popup; a typed check never does (it only leads to a danger report).
async function checkPage(page, tabId, kind = 'page') {
  const settings = await getSettings();
  const host = new URL(page.url).hostname.replace(/^www\./, '');
  if (!settings.enabled) {
    setBadge(tabId, 'OFF', '#777');
    return { skipped: 'The filter is turned off.' };
  }
  let serverHost = '';
  try { serverHost = new URL(settings.serverUrl).hostname; } catch (e) { /* bad address: the fetch reports it */ }
  if (host === serverHost) return { skipped: 'This is the filter server.' };   // never block the server's dashboard
  if (settings.allowlist.includes(host)) {
    setBadge(tabId, 'skip', '#777');
    const result = { skipped: `${host} is allowed on this device.`, url: page.url };
    await saveTabResult(tabId, result);
    return result;
  }
  const whole = kind === 'page';
  if (whole) {
    setBadge(tabId, '...', '#777');
    await rememberPage(tabId, page);
  }
  try {
    const result = await post(settings, '/check', { page, settings: serverSettings(settings), device: await deviceId() });
    result.kind = kind;
    const notable = kind === 'late' && (result.blocked || Boolean(result.danger));
    if (whole || notable) {
      setBadge(tabId, result.blocked ? 'BLK' : 'OK', result.blocked ? '#c0392b' : '#2e8b57');
      await saveTabResult(tabId, result);
    }
    return result;
  } catch (err) {
    if (!whole) return { error: err.message, url: page.url };   // keep the page's own result
    setBadge(tabId, '?', '#777');
    const result = { error: `Can't reach the filter server at ${settings.serverUrl}. ` + err.message, url: page.url };
    await saveTabResult(tabId, result);
    return result;
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'check' && sender.tab) {
    checkPage(message.page, sender.tab.id, message.kind || 'page').then(sendResponse);
    return true;   // the answer is sent asynchronously
  }
  if (message.type === 'report' && sender.tab) {
    // The server found signs that someone may be in danger and asked for the page (only when it runs with --reports)
    (async () => {
      const settings = await getSettings();
      try {
        const screenshot = await screenshotOf(sender.tab);
        const name = 'recent_' + sender.tab.id;
        const recent = (await chrome.storage.session.get(name))[name] || [];
        const r = await post(settings, '/report', { result: message.result, page: message.page, html: message.html,
          screenshot, recent, device: await deviceId() });
        sendResponse({ ok: true, id: r.id });
      } catch (err) { sendResponse({ ok: false, error: err.message }); }
    })();
    return true;
  }
  if (message.type === 'unblockRequest') {
    (async () => {
      const settings = await getSettings();
      try {
        await post(settings, '/unblock-request', { url: message.url, host: message.host, reason: message.reason,
          reasons: message.reasons || [], device: await deviceId() });
        sendResponse({ ok: true });
      } catch (err) { sendResponse({ ok: false, error: err.message }); }
    })();
    return true;
  }
  if (message.type === 'allow') {
    getSettings().then(async (settings) => {
      if (!settings.allowlist.includes(message.host)) settings.allowlist.push(message.host);
      await chrome.storage.local.set({ allowlist: settings.allowlist });
      sendResponse({ ok: true });
    });
    return true;
  }
  if (message.type === 'status') {
    getSettings().then((s) => fetch(s.serverUrl.replace(/\/+$/, '') + '/status'))
      .then((r) => r.json()).then(sendResponse)
      .catch(() => sendResponse({ ok: false }));
    return true;
  }
  return false;
});

// The on/off switch (popup, control panel or Alt+Shift+F) applies at once to every open tab:
// off removes block notices and shows OFF on the badge; on checks the open pages again.
async function applySwitch(on) {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    if (on) setBadge(tab.id, '', '#777');
    else {
      setBadge(tab.id, 'OFF', '#777');
      await chrome.storage.session.remove('tab_' + tab.id);
    }
    chrome.tabs.sendMessage(tab.id, { type: on ? 'filterOn' : 'filterOff' }).catch(() => {});   // tabs without the content script
  }
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && changes.enabled) applySwitch(changes.enabled.newValue !== false);
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command === 'toggle-filter') {
    const { enabled = true } = await chrome.storage.local.get('enabled');
    await chrome.storage.local.set({ enabled: !enabled });
  }
});

// Show OFF again after Brave restarts with the filter switched off
chrome.runtime.onStartup.addListener(async () => {
  const { enabled = true } = await chrome.storage.local.get('enabled');
  if (!enabled) applySwitch(false);
});

chrome.tabs.onRemoved.addListener((tabId) => chrome.storage.session.remove(['tab_' + tabId, 'recent_' + tabId]));
