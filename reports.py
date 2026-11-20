"""Danger reports and unblock requests for the filter server (stored on the school server only, in reports/).

Danger reports (off unless the server runs with --reports): when blocked page text suggests that someone may be in
danger (self-harm, threats, drugs or weapons, sexual content involving minors), the server asks the extension for
the page's HTML and stores it with the flagged pieces, so a counselor or admin can look at it on the dashboard.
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


def save_report(result, page, html, device):
    """Store one danger report: the check result (flagged pieces, danger types), the page address and its HTML."""
    rid = uuid.uuid4().hex
    record = dict(id=rid, time=time.strftime('%Y-%m-%d %H:%M:%S'), device=str(device)[:64],
                  url=page.get('url', ''), title=page.get('title', '')[:300],
                  types=result.get('danger', {}).get('types', []),
                  pieces=[p for p in result.get('text', {}).get('pieces', []) if p.get('danger')][:20],
                  has_html=bool(html), status='new')
    with _lock:
        folder = _dir('danger')
        if html:
            with open(os.path.join(folder, rid + '.html'), 'w', encoding='utf-8') as fh:
                fh.write(html[:MAX_HTML])
        with open(os.path.join(folder, rid + '.json'), 'w', encoding='utf-8') as fh:
            json.dump(record, fh, indent=1)
    return rid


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
    path = os.path.join(_dir('danger'), _safe_id(rid) + '.json')
    with _lock, open(path, encoding='utf-8') as fh:
        record = json.load(fh)
    record['status'] = status
    with _lock, open(path, 'w', encoding='utf-8') as fh:
        json.dump(record, fh, indent=1)
    return record


def delete_report(rid):
    for ext in ('.json', '.html'):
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
