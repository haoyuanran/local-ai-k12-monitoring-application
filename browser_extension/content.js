// K-12 Filter (research prototype): reads what the student can see on the page (address, title, description,
// visible text) and covers the page if the local models block it.
(() => {
  if (window !== window.top) return;   // whole pages only, not embedded frames
  const host = location.hostname.replace(/^www\./, '');
  // The filter server's own pages (its consoles) are skipped by the background worker, which knows the server's address

  const fmt = (x, digits) => (x === null || x === undefined ? 'n/a' : x.toFixed(digits));
  const MAX_CHARS = 200000;
  const LATE_MIN_CHARS = 20;      // new page text shorter than this in total (clocks, "2 minutes ago") waits
  const LATE_EVERY_MS = 10000;    // at most one check of new page text every 10 s
  const TYPED_MIN_CHARS = 8;      // typed text shorter than this is not checked
  const TYPED_PAUSE_MS = 3000;    // typed text is checked after a 3 s pause in typing, or when the box loses focus
  const REPORT_GAP_MS = 60000;    // at most one danger report a minute from one page
  let lastLength = 0;
  let rechecks = 0;
  let overlayShown = false;
  let overlay = null;   // the block notice, while it is shown
  const lastReport = { page: 0, typed: 0 };   // time of the last danger report from what is shown / what is typed
  const sent = new Set();   // lines of page text already sent to the server (late text sends only new lines)
  // Settings read here (the rest are applied by the server): watch the page for text that appears later, and check
  // what the student types (off by default: a school turns it on in the control panel)
  const opts = { watchLateText: true, checkTyped: false };

  function readPage() {
    // innerText only contains rendered text: scripts, styles and hidden elements are left out
    const text = (document.body ? document.body.innerText : '').slice(0, MAX_CHARS);
    const meta = document.querySelector('meta[name="description"], meta[property="og:description"]');
    return {
      url: location.href,
      title: document.title || '',
      description: meta ? (meta.getAttribute('content') || '').trim() : '',
      blocks: text.split('\n').map((line) => line.trim()).filter(Boolean),
      length: text.length,
    };
  }

  // kind: 'page' (the whole page), 'late' (only lines that appeared since the last check) or 'typed' (text the
  // student typed; never covers the page, only danger reports)
  function check(page = readPage(), kind = 'page') {
    if (kind === 'page') lastLength = page.length;
    if (kind !== 'typed') for (const line of page.blocks) sent.add(line);
    chrome.runtime.sendMessage({ type: 'check', page, kind }, (result) => {
      if (chrome.runtime.lastError || !result) return;
      const block = () => { if (kind !== 'typed' && result.blocked && !overlayShown) showOverlay(result); };
      const source = kind === 'typed' ? 'typed' : 'page';
      if (result.danger && result.danger.report_requested && Date.now() - lastReport[source] > REPORT_GAP_MS) {
        // The screenshot is taken before the block notice covers the page; at most 2 s later the notice is shown
        let done = false;
        const once = () => { if (!done) { done = true; block(); } };
        sendReport(result, page, once, source);
        setTimeout(once, 2000);
      } else {
        block();
      }
    });
  }

  // The server found signs that someone may be in danger: send it this page's HTML for the school's staff.
  // Only happens when the school's server runs with --reports; the server keeps reports for a few days.
  function sendReport(result, page, then, source = 'page') {
    lastReport[source] = Date.now();
    const html = '<!doctype html>\n' + document.documentElement.outerHTML.slice(0, 5000000);
    const { blocks, ...meta } = page;
    chrome.runtime.sendMessage({ type: 'report', result, page: meta, html }, () => {
      void chrome.runtime.lastError;
      if (then) then();
    });
  }

  function el(tag, style, text) {
    const node = document.createElement(tag);
    if (style) node.style.cssText = style;
    if (text !== undefined) node.textContent = text;   // textContent: page text is never treated as HTML
    return node;
  }

  function showOverlay(result) {
    overlayShown = true;
    const holder = document.createElement('div');
    overlay = holder;
    holder.style.cssText = 'all: initial; position: fixed; inset: 0; z-index: 2147483647;';
    const root = holder.attachShadow({ mode: 'closed' });
    const page = el('div', 'position:fixed;inset:0;background:#f4f1ea;color:#1f2933;font:16px/1.5 system-ui,sans-serif;'
      + 'display:flex;align-items:center;justify-content:center;overflow:auto;padding:24px;box-sizing:border-box;');
    const card = el('div', 'max-width:640px;width:100%;background:#fff;border-radius:12px;padding:32px;'
      + 'box-shadow:0 8px 30px rgba(0,0,0,.12);border-top:6px solid #c0392b;');
    card.append(el('div', 'font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:#c0392b;font-weight:700;',
      'K-12 Filter - research prototype'));
    card.append(el('h1', 'font-size:28px;margin:8px 0 4px;', 'This page is blocked'));
    card.append(el('div', 'color:#52606d;word-break:break-all;margin-bottom:16px;', result.host || location.hostname));
    card.append(el('p', 'margin:0 0 12px;', 'Because ' + result.reasons.join(' and ') + '.'));

    const details = el('div', 'font-size:14px;color:#3e4c59;background:#f5f7fa;border-radius:8px;padding:12px 14px;');
    if (result.domain) {
      details.append(el('div', '', `Domain${result.domain.judged && result.domain.judged !== result.host ? ` (judged as ${result.domain.judged})` : ''}: P(blocked) ${fmt(result.domain.score, 3)} `
        + `(blocks at ${fmt(result.domain.threshold, 2)}) - ${result.domain.model}`));
    }
    if (result.text) {
      details.append(el('div', '', `Page text: ${result.text.blocked} of ${result.text.checked} pieces blocked - ${result.text.model}`
        + (result.text.reviewed ? `; ${result.text.reviewed} reviewed by ${result.text.reviewer}` : '')));
      const worst = result.text.pieces.filter((p) => p.blocked).sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).slice(0, 3);
      for (const piece of worst) {
        details.append(el('div', 'margin-top:8px;padding-left:10px;border-left:3px solid #c0392b;color:#52606d;',
          `${fmt(piece.score, 3)}${piece.review ? ` -> reviewer ${fmt(piece.review.p_block, 3)} (${piece.review.category})` : ''}: "${piece.text.slice(0, 160)}${piece.text.length > 160 ? '...' : ''}"`));
      }
    }
    card.append(details);

    const buttons = el('div', 'display:flex;gap:10px;flex-wrap:wrap;margin-top:20px;');
    const button = (label, primary, onClick) => {
      const b = el('button', 'font:inherit;padding:8px 16px;border-radius:8px;cursor:pointer;border:1px solid #9aa5b1;'
        + (primary ? 'background:#1f2933;color:#fff;border-color:#1f2933;' : 'background:#fff;color:#1f2933;'), label);
      b.addEventListener('click', onClick);
      buttons.append(b);
    };
    button('Go back', true, () => (history.length > 1 ? history.back() : window.close()));
    button('Request unblock', false, () => { requestBox.style.display = 'block'; reasonBox.focus(); });
    button('Show page anyway (testing)', false, () => { holder.remove(); document.documentElement.style.overflow = ''; });
    button('Allow on this device (testing)', false, () => {
      chrome.runtime.sendMessage({ type: 'allow', host: result.host || host }, () => {
        holder.remove();
        document.documentElement.style.overflow = '';
      });
    });
    card.append(buttons);

    // Request unblock: the reason goes to the school's dashboard, where an admin approves or declines it
    const requestBox = el('div', 'display:none;margin-top:16px;');
    requestBox.append(el('label', 'display:block;font-size:14px;margin-bottom:6px;', "Why do you need this page? (for your school's staff)"));
    const reasonBox = el('textarea', 'width:100%;box-sizing:border-box;min-height:70px;font:inherit;padding:8px;border-radius:8px;border:1px solid #9aa5b1;');
    reasonBox.maxLength = 1000;
    const sendRow = el('div', 'display:flex;gap:10px;align-items:center;margin-top:8px;');
    const sendButton = el('button', 'font:inherit;padding:8px 16px;border-radius:8px;cursor:pointer;background:#1f2933;color:#fff;border:1px solid #1f2933;', 'Send request');
    const sendNote = el('span', 'font-size:14px;color:#52606d;');
    sendButton.addEventListener('click', () => {
      sendButton.disabled = true;
      sendNote.textContent = 'Sending...';
      chrome.runtime.sendMessage({ type: 'unblockRequest', url: location.href, host: result.host || host,
        reason: reasonBox.value.trim(), reasons: result.reasons }, (r) => {
        if (chrome.runtime.lastError || !r || !r.ok) {
          sendButton.disabled = false;
          sendNote.textContent = 'Could not send the request' + (r && r.error ? ': ' + r.error : '.');
        } else {
          sendNote.textContent = "Sent. Your school's staff will look at it.";
          reasonBox.disabled = true;
        }
      });
    });
    sendRow.append(sendButton, sendNote);
    requestBox.append(reasonBox, sendRow);
    card.append(requestBox);
    card.append(el('p', 'font-size:12px;color:#7b8794;margin:16px 0 0;',
      'Decided by the locally trained models for an MA research project. It can be wrong in both directions.'));
    page.append(card);
    root.append(page);
    document.documentElement.append(holder);
    document.documentElement.style.overflow = 'hidden';
  }

  // The on/off switch: off removes the block notice at once, on checks this page again
  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === 'filterOff' && overlay) {
      overlay.remove();
      overlay = null;
      overlayShown = false;
      document.documentElement.style.overflow = '';
    } else if (message.type === 'filterOn' && !overlayShown) {
      check();
    }
  });

  // Lines inside editable boxes (an email being written): left to the typed-text check, so a page is never covered
  // while the student is typing
  // (counted, so the same sentence elsewhere on the page, e.g. in an email being replied to, is still checked)
  function editableLines() {
    const out = new Map();
    for (const node of document.querySelectorAll('[contenteditable]:not([contenteditable="false"])')) {
      if (node.parentElement && node.parentElement.isContentEditable) continue;   // counted with its editable parent
      for (const raw of (node.innerText || '').split('\n')) {
        const line = raw.trim();
        if (line) out.set(line, (out.get(line) || 0) + 1);
      }
    }
    return out;
  }

  // Text that appears after loading (a new email or chat message minutes later): only the new lines are sent, at
  // most every 10 s, once there are at least 20 new characters
  let lateTimer = null;
  let lastLate = 0;
  function lateCheck() {
    if (overlayShown) return;
    const page = readPage();
    const counts = new Map();
    for (const line of page.blocks) counts.set(line, (counts.get(line) || 0) + 1);
    const inBoxes = editableLines();
    const fresh = [...counts].filter(([line, n]) => !sent.has(line) && n > (inBoxes.get(line) || 0)).map(([line]) => line);
    if (fresh.join('').length < LATE_MIN_CHARS) return;   // kept unsent: they count again with the next change
    lastLate = Date.now();
    check({ ...page, blocks: fresh, late: true }, 'late');
  }
  function scheduleLate() {
    if (overlayShown || lateTimer) return;
    const wait = Math.max(1500, lastLate + LATE_EVERY_MS - Date.now());
    lateTimer = setTimeout(() => { lateTimer = null; lateCheck(); }, wait);
  }

  // Text the student types (text boxes, text areas, editors such as an email draft); never passwords or other input
  // types. Only danger reports come from it: the page is not covered.
  const typedSent = new WeakMap();   // box -> text last checked
  const typedTimers = new WeakMap();   // box -> its pause timer (one per box, so switching boxes loses nothing)
  function typedBox(node) {
    if (!node || !node.tagName) return null;
    if (node.tagName === 'TEXTAREA') return node;
    if (node.tagName === 'INPUT' && ['', 'text', 'search'].includes((node.getAttribute('type') || '').toLowerCase())) return node;
    if (node.isContentEditable) {
      let root = node;
      while (root.parentElement && root.parentElement.isContentEditable) root = root.parentElement;
      return root;
    }
    return null;
  }
  function checkTyped(box) {
    if (!opts.checkTyped || !box) return;
    const text = (box.isContentEditable ? box.innerText : box.value || '').trim().slice(0, 20000);
    const before = typedSent.get(box) || '';
    if (text.length < TYPED_MIN_CHARS || text === before) return;
    typedSent.set(box, text);
    const old = new Set(before.split('\n').map((line) => line.trim()));
    const blocks = text.split('\n').map((line) => line.trim()).filter((line) => line && !old.has(line));
    if (!blocks.length) return;
    check({ url: location.href, title: document.title || '', description: '', blocks, length: text.length, typed: true },
      'typed');
  }
  document.addEventListener('input', (event) => {
    const box = typedBox(event.target);
    if (!opts.checkTyped || !box) return;
    clearTimeout(typedTimers.get(box));
    typedTimers.set(box, setTimeout(() => checkTyped(box), TYPED_PAUSE_MS));
  }, true);
  document.addEventListener('focusout', (event) => {
    const box = typedBox(event.target);
    if (!opts.checkTyped || !box) return;
    clearTimeout(typedTimers.get(box));
    checkTyped(box);
  }, true);

  check();
  const observer = new MutationObserver(() => {
    if (opts.watchLateText) { scheduleLate(); return; }
    // Watching turned off: as before, check the whole page again (at most twice in the first 30 s) when a lot of
    // text appears (search results, social feeds)
    clearTimeout(observer.timer);
    observer.timer = setTimeout(() => {
      const length = document.body ? document.body.innerText.length : 0;
      if (!overlayShown && rechecks < 2 && length > lastLength + 2000) {
        rechecks += 1;
        check();
      }
    }, 1500);
  });
  if (document.body) observer.observe(document.body, { childList: true, subtree: true, characterData: true });
  chrome.storage.local.get(Object.keys(opts), (stored) => {
    Object.assign(opts, stored || {});
    if (!opts.watchLateText) setTimeout(() => observer.disconnect(), 30000);
  });
})();
