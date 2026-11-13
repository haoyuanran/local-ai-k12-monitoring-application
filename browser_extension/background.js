// K-12 Filter (research prototype): sends each page to the local filter server and remembers the result per tab.
// Only the background worker talks to the server (127.0.0.1:8765), so pages themselves never can.

const SERVER = 'http://127.0.0.1:8765';
const DEFAULTS = {
  enabled: true,      // check pages at all
  checkDomain: true,  // run the domain model on the page's host name
  checkText: true,    // run the text model on the page's visible text
  minBlocked: 1,      // pieces of text that must be blocked to block the page
  chunkSize: 1000,    // characters per piece of page text
  maxChunks: 50,      // most pieces checked per page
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
    setBadge(tabId, '', '#777');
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

chrome.tabs.onRemoved.addListener((tabId) => chrome.storage.session.remove('tab_' + tabId));
