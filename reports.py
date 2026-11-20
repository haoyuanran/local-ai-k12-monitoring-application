"""Danger reports and unblock requests for the filter server (stored on the school server only, in reports/).

Danger reports (off unless the server runs with --reports): when blocked page text suggests that someone may be in
danger (self-harm, threats, drugs or weapons, sexual content involving minors), the server asks the extension for
the page and stores, for a counselor or admin to look at on the dashboard (as existing products do, e.g. GoGuardian
Beacon's screenshots and "words on the page", Securly Aware's blurred copies of flagged images):
  - the words on the page: the full text the server itself judged, with the flagged pieces marked (most reliable);
  - one screenshot of the visible part of the tab, re-encoded here; for child-safety reports only a pixelated copy
    is kept, so the school server never stores a readable sexual image involving a minor;
  - the page's HTML (shown without scripts and without loading anything from outside the school server);
  - the last few addresses visited in that tab (context, as the device reported them).
Staff mark each report new, seen, verified (a real concern) or dismissed (a false alarm).
Reports are deleted automatically after --report-days days (default 7). Nothing is sent anywhere else.

Unblock requests: a student can ask for a blocked page to be unblocked; the admin approves (the site is added to
the school's allowlist) or declines it on the dashboard. Requests are also deleted after --report-days days.
"""
import json
import os
import re
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(HERE, 'reports')
MAX_HTML = 5_000_000
MAX_SCREENSHOT_WIDTH = 1600
STATUSES = ('new', 'seen', 'verified', 'dismissed')
BLUR_TYPES = {'child_safety'}
_lock = threading.Lock()
retention_days = 7


def _dir(kind):
    path = os.path.join(REPORTS_DIR, kind)
    os.makedirs(path, exist_ok=True)
    return path


def _safe_id(value):
    if not re.fullmatch(r'[0-9a-f]{32}', value or ''):
        raise ValueError('bad id')
    return value


def purge():
    """Delete reports and requests older than the retention period."""
    cutoff = time.time() - retention_days * 86400
    removed = 0
    for kind in ('danger', 'requests'):
        folder = _dir(kind)
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
    return removed


def _clean_screenshot(data_url, types):
    """Decode the device's screenshot, check it is an image and re-encode it as JPEG (nothing else in the file
    survives). Child-safety reports keep only a pixelated copy. Returns (jpeg bytes, 'full'/'pixelated') or (None, '')."""
    import base64
    import io
    if not isinstance(data_url, str) or not data_url.startswith('data:image/') or ',' not in data_url:
        return None, ''
    try:
        from PIL import Image, ImageFilter
        raw = base64.b64decode(data_url.split(',', 1)[1], validate=True)
        image = Image.open(io.BytesIO(raw))
        if image.format not in ('JPEG', 'PNG') or image.width * image.height > 40_000_000:
            return None, ''
        image = image.convert('RGB')
        if image.width > MAX_SCREENSHOT_WIDTH:
            image = image.resize((MAX_SCREENSHOT_WIDTH, round(image.height * MAX_SCREENSHOT_WIDTH / image.width)))
        mode = 'full'
        if BLUR_TYPES & set(types):
            small = image.resize((max(1, image.width // 40), max(1, image.height // 40)), Image.BILINEAR)
            image = small.resize(image.size, Image.NEAREST).filter(ImageFilter.GaussianBlur(6))
            mode = 'pixelated'
        out = io.BytesIO()
        image.save(out, 'JPEG', quality=70)
        return out.getvalue(), mode
    except Exception:   # not an image, or Pillow is not installed: keep the report without a screenshot
        return None, ''


def _clean_recent(recent):
    out = []
    for item in recent if isinstance(recent, list) else []:
        if isinstance(item, dict):
            out.append(dict(url=str(item.get('url', ''))[:1000], title=str(item.get('title', ''))[:200],
                            time=str(item.get('time', ''))[:40]))
    return out[-10:]


def save_report(result, page, html, device, screenshot='', recent=()):
    """Store one danger report: the server's own check result (flagged pieces, danger types, the words on the page),
    the page address, and what the device sent (HTML, screenshot, recent addresses)."""
    rid = uuid.uuid4().hex
    types = result.get('danger', {}).get('types', [])
    image, image_mode = _clean_screenshot(screenshot, types)
    record = dict(id=rid, time=time.strftime('%Y-%m-%d %H:%M:%S'), device=str(device)[:64],
                  url=page.get('url', ''), title=page.get('title', '')[:300], types=types,
                  pieces=[p for p in result.get('text', {}).get('pieces', []) if p.get('danger')][:20],
                  words=result.get('_words', [])[:60], recent=_clean_recent(recent),
                  has_html=bool(html), screenshot=image_mode, status='new')
    with _lock:
        folder = _dir('danger')
        if html:
            with open(os.path.join(folder, rid + '.html'), 'w', encoding='utf-8') as fh:
                fh.write(html[:MAX_HTML])
        if image:
            with open(os.path.join(folder, rid + '.jpg'), 'wb') as fh:
                fh.write(image)
        with open(os.path.join(folder, rid + '.json'), 'w', encoding='utf-8') as fh:
            json.dump(record, fh, indent=1)
    return rid


def report_screenshot(rid):
    path = os.path.join(_dir('danger'), _safe_id(rid) + '.jpg')
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as fh:
        return fh.read()


def list_reports():
    folder = _dir('danger')
    out = []
    for name in os.listdir(folder):
        if name.endswith('.json'):
            with open(os.path.join(folder, name), encoding='utf-8') as fh:
                out.append(json.load(fh))
    return sorted(out, key=lambda r: r['time'], reverse=True)


def report_html(rid):
    path = os.path.join(_dir('danger'), _safe_id(rid) + '.html')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def update_report(rid, status):
    if status not in STATUSES:
        raise ValueError('unknown status')
    path = os.path.join(_dir('danger'), _safe_id(rid) + '.json')
    with _lock, open(path, encoding='utf-8') as fh:
        record = json.load(fh)
    record['status'] = status
    record['status_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with _lock, open(path, 'w', encoding='utf-8') as fh:
        json.dump(record, fh, indent=1)
    return record


def delete_report(rid):
    for ext in ('.json', '.html', '.jpg'):
        path = os.path.join(_dir('danger'), _safe_id(rid) + ext)
        if os.path.exists(path):
            os.remove(path)


def save_request(url, host, reason, device, reasons):
    rid = uuid.uuid4().hex
    record = dict(id=rid, time=time.strftime('%Y-%m-%d %H:%M:%S'), url=str(url)[:2000], host=str(host)[:300],
                  reason=str(reason)[:1000], device=str(device)[:64], blocked_because=list(reasons)[:5], status='open')
    with _lock, open(os.path.join(_dir('requests'), rid + '.json'), 'w', encoding='utf-8') as fh:
        json.dump(record, fh, indent=1)
    return rid


def list_requests():
    folder = _dir('requests')
    out = []
    for name in os.listdir(folder):
        if name.endswith('.json'):
            with open(os.path.join(folder, name), encoding='utf-8') as fh:
                out.append(json.load(fh))
    return sorted(out, key=lambda r: r['time'], reverse=True)


def decide_request(rid, decision):
    path = os.path.join(_dir('requests'), _safe_id(rid) + '.json')
    with _lock, open(path, encoding='utf-8') as fh:
        record = json.load(fh)
    record['status'] = decision
    record['decided'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with _lock, open(path, 'w', encoding='utf-8') as fh:
        json.dump(record, fh, indent=1)
    return record
