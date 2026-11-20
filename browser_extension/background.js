// K-12 Filter (research prototype): sends each page to the local filter server and remembers the result per tab.
// Only the background worker talks to the server (127.0.0.1:8765), so pages themselves never can.

const SERVER = 'http://127.0.0.1:8765';
const DEFAULTS = {
  enabled: true,      // check pages at all
  checkDomain: true,  // run the domain model on the page's host name
  checkText: true,    // run the text model on the page's visible text
  domainMode: 'main', // 'main': judge the site's main domain (docs.google.com -> google.com); 'full': the whole host
  minBlocked: 1,      // pieces of text that must be blocked to block the page
  chunkSize: 1000,    // characters per piece of page text
  maxChunks: 50,      // most pieces checked per page
  qwenText: false,    // ask Qwen 2.5 7B about pieces of text the main model is unsure of
  qwenDomain: false,  // the same for the domain (Qwen is weak on bare domains: 59% in testing)
  qwenLow: 0.2,       // "unsure" = the main model's P(blocked) is from qwenLow to qwenHigh
  qwenHigh: 0.8,
  allowlist: [],      // hosts the tester chose to show anyway
};

async function getSettings() {
  return { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
}

function setBadge(tabId, text, color) {
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setBadgeBackgroundColor({ tabId, color });
}

async function saveTabResult(tabId, result) {
  await chrome.storage.session.set({ ['tab_' + tabId]: result });
}

async function checkPage(page, tabId) {
  const settings = await getSettings();
  const host = new URL(page.url).hostname.replace(/^www\./, '');
  if (!settings.enabled) {
    setBadge(tabId, 'OFF', '#777');
    return { skipped: 'The filter is turned off.' };
  }
  if (settings.allowlist.includes(host)) {
    setBadge(tabId, 'skip', '#777');
    const result = { skipped: `${host} is on the allow list.`, url: page.url };
    await saveTabResult(tabId, result);
    return result;
  }
  setBadge(tabId, '...', '#777');
  try {
    const response = await fetch(SERVER + '/check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ page, settings }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.statusText);
    setBadge(tabId, result.blocked ? 'BLK' : 'OK', result.blocked ? '#c0392b' : '#2e8b57');
    await saveTabResult(tabId, result);
    return result;
  } catch (err) {
    setBadge(tabId, '?', '#777');
    const result = { error: 'The filter server is not running (start "K-12 Filter Server.exe"). ' + err.message, url: page.url };
    await saveTabResult(tabId, result);
    return result;
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'check' && sender.tab) {
    checkPage(message.page, sender.tab.id).then(sendResponse);
    return true;   // the answer is sent asynchronously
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
    fetch(SERVER + '/status').then((r) => r.json()).then(sendResponse)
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

chrome.tabs.onRemoved.addListener((tabId) => chrome.storage.session.remove('tab_' + tabId));
