// K-12 Filter (research prototype): reads what the student can see on the page (address, title, description,
// visible text) and covers the page if the local models block it.
(() => {
  if (window !== window.top) return;   // whole pages only, not embedded frames
  const host = location.hostname.replace(/^www\./, '');
  // The filter server's own pages (its consoles) are skipped by the background worker, which knows the server's address

  const fmt = (x, digits) => (x === null || x === undefined ? 'n/a' : x.toFixed(digits));
  const MAX_CHARS = 200000;
  let lastLength = 0;
  let rechecks = 0;
  let overlayShown = false;
  let overlay = null;   // the block notice, while it is shown
  let reported = false;  // a danger report is sent at most once per page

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

  function check() {
    const page = readPage();
    lastLength = page.length;
    chrome.runtime.sendMessage({ type: 'check', page }, (result) => {
      if (chrome.runtime.lastError || !result) return;
      const block = () => { if (result.blocked && !overlayShown) showOverlay(result); };
      if (result.danger && result.danger.report_requested && !reported) {
        // The screenshot is taken before the block notice covers the page; at most 2 s later the notice is shown
        let done = false;
        const once = () => { if (!done) { done = true; block(); } };
        sendReport(result, page, once);
        setTimeout(once, 2000);
      } else {
        block();
      }
    });
  }

  // The server found signs that someone may be in danger: send it this page's HTML for the school's staff.
  // Only happens when the school's server runs with --reports; the server keeps reports for a few days.
  function sendReport(result, page, then) {
    reported = true;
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

  check();
  // Pages that load their text later (search results, social feeds): check again when a lot of text appears
  const observer = new MutationObserver(() => {
    clearTimeout(observer.timer);
    observer.timer = setTimeout(() => {
      const length = document.body ? document.body.innerText.length : 0;
      if (!overlayShown && rechecks < 2 && length > lastLength + 2000) {
        rechecks += 1;
        check();
      }
    }, 1500);
  });
  if (document.body) observer.observe(document.body, { childList: true, subtree: true });
  setTimeout(() => observer.disconnect(), 30000);
})();
