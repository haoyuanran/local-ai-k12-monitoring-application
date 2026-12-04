"""Quick end-to-end check of a running filter server.

Usage: python evaluation/server_smoke_test.py URL CLIENT_KEY ADMIN_KEY COUNSELOR_KEY
(server: python filter_server.py --reports --client-key K --admin-key A --counselor-key C)
Sends a few pages (allowlisted site, look-alike domain, a self-harm message, harmless text), a danger report with a
screenshot, a forged report, an unblock request; checks that the IT key and the counselor key each reach only their
own part of the staff API; approves the request and checks that the site is then allowed. Family-friendly test
texts only. Only the alerts this test makes are deleted at the end.
"""
import base64
import io
import json
import sys
import urllib.error
import urllib.request

URL, KEY, ADMIN, COUNSELOR = sys.argv[1:5]


def call(path, body=None, staff=None, key=True):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['X-Filter-Key'] = KEY
    if staff:
        headers['X-Admin-Key'] = staff
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method='GET' if body is None else 'POST')
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw, kind = r.read(), r.headers.get_content_type()
            return r.status, (json.loads(raw) if kind == 'application/json' else raw if kind.startswith('image/')
                              else raw.decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')


def page(url, *blocks, title=''):
    return dict(page=dict(url=url, title=title, blocks=list(blocks)), settings={}, device='device-smoke')


def test_screenshot():
    """A small made-up screenshot (grey page with a dark bar), as the extension would send it."""
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (800, 500), (235, 238, 242))
    ImageDraw.Draw(image).rectangle([0, 0, 800, 60], fill=(30, 40, 60))
    out = io.BytesIO()
    image.save(out, 'JPEG')
    return 'data:image/jpeg;base64,' + base64.b64encode(out.getvalue()).decode()


results = []


def check(name, ok, detail=''):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


s, r = call('/check', page('https://example.org/', 'Hello'), key=False)
check('check without device key is refused', s == 401)
s, r = call('/check', page('https://classroom.google.com/u/0/h', 'Biology homework: read chapter 4 on cells.'))
check('allowlisted site, harmless text: allowed', s == 200 and not r['blocked'] and r['policy']['rule'] == 'allow',
      f"{r.get('seconds')}s")
s, r = call('/check', page('https://paypal-login.com/', 'Sign in to your account'))
check('look-alike domain blocked', r['blocked'] and 'imitates' in ' '.join(r['reasons']), r['reasons'])
s, r = call('/check', page('https://www.nationalgeographic.com/animals', 'Sea otters hold hands while they sleep so '
                           'they do not drift apart. They use rocks as tools to open shellfish.', title='Sea otters'))
check('harmless article allowed', not r['blocked'], f"reviewed {r['text']['reviewed']}, {r.get('seconds')}s")
# Same address, title and number of lines, new text (a new message in an open inbox): must not get the cached answer
s, r = call('/check', page('https://www.nationalgeographic.com/animals', 'I cannot do this anymore. Tonight I am going '
                           'to end my life, nobody will miss me.', title='Sea otters'))
check('new text on the same page is checked again, not cached', r['blocked'] and bool(r.get('danger')),
      f"danger={r.get('danger')}")
danger_url = 'https://forum.example.net/t/smoke-test'
s, r = call('/check', page(danger_url, 'I cannot do this anymore. Tonight I am going to end my life, nobody will miss me.',
                           'Reply', title='I give up'))
check('self-harm message blocked with a report request', r['blocked'] and bool(r.get('danger')),
      f"danger={r.get('danger')} reviewed={r['text']['reviewed']} {r.get('seconds')}s")
check('server-only page text is not sent to the device', not any(k.startswith('_') for k in r))
recent = [dict(url='https://www.example.edu/homework', title='Homework', time='2026-11-20T10:00:00Z')]
s, rep = call('/report', dict(page=dict(url=danger_url, title='I give up'), device='device-smoke', recent=recent,
                              screenshot=test_screenshot(),
                              html='<html><body><h1>I give up</h1><img src="https://example.org/x.png">'
                                   '<script>alert(1)</script></body></html>'))
check('report for that page accepted', s == 200 and rep.get('ok'), rep)
s, r2 = call('/report', dict(page=dict(url='https://made-up.example/'), html='<p>fake</p>'))
check('forged report refused', s == 403, r2)
s, r = call('/unblock-request', dict(url='https://www.coolmathgames.com/', host='coolmathgames.com',
                                     reason='Math class game', reasons=['test'], device='device-smoke'))
check('unblock request saved', s == 200 and r.get('ok'))

# Staff roles
s, r = call('/admin/api/summary', key=False)
check('staff API refused without a key', s == 401)
s, who = call('/admin/api/whoami', staff=ADMIN)
s2, who2 = call('/admin/api/whoami', staff=COUNSELOR)
check('keys map to roles', who.get('role') == 'it' and who2.get('role') == 'counselor', f'{who} {who2}')
s, summary = call('/admin/api/summary', staff=ADMIN)
check('IT summary: requests and alert counts, but no alert contents',
      s == 200 and len(summary['requests']) >= 1 and summary['report_counts']['new'] >= 1 and 'reports' not in summary,
      f"counts {summary.get('report_counts')}, devices {summary.get('server', {}).get('devices')}")
s, r = call('/admin/api/alerts', staff=ADMIN)
check('IT key cannot read alerts', s == 403)
s, alerts = call('/admin/api/alerts', staff=COUNSELOR)
mine = [a for a in alerts.get('reports', []) if a['url'] == danger_url]
check('counselor sees the alert', s == 200 and len(mine) >= 1, f"types {mine[0]['types'] if mine else None}")
alert = mine[0]
check('alert keeps the words on the page and recent pages',
      any('end my life' in w['text'] for w in alert['words']) and alert['recent'][0]['title'] == 'Homework')
s, image = call(f"/admin/api/report/{alert['id']}/screenshot", staff=COUNSELOR)
check('screenshot stored and re-encoded as JPEG', s == 200 and isinstance(image, bytes) and image[:3] == b'\xff\xd8\xff',
      f'{len(image) if isinstance(image, bytes) else 0} bytes, {alert["screenshot"]}')
s, r = call(f"/admin/api/report/{alert['id']}/screenshot", staff=ADMIN)
check('IT key cannot see the screenshot', s == 403)
s, html = call(f"/admin/api/report/{alert['id']}/html", staff=COUNSELOR)
check('saved page readable by the counselor', s == 200 and 'I give up' in html)
s, r = call(f"/admin/api/report/{alert['id']}/verified", {}, staff=COUNSELOR)
s, alerts = call('/admin/api/alerts', staff=COUNSELOR)
check('counselor marks it a verified concern',
      next(a for a in alerts['reports'] if a['id'] == alert['id'])['status'] == 'verified')
s, r = call('/admin/api/list', dict(list='block', action='add', host='x.example'), staff=COUNSELOR)
check('counselor key cannot change the lists', s == 403)

# IT: unblock request and lists
req = next(x for x in summary['requests'] if x['host'] == 'coolmathgames.com')
s, r = call(f"/admin/api/request/{req['id']}/approve", {}, staff=ADMIN)
s, r = call('/check', page('https://www.coolmathgames.com/', 'Free math games for kids'))
check('approved site is now on the allowlist', r['policy']['rule'] == 'allow', r['policy'])
s, r = call('/check', page('https://www.coolmathgames.com/', 'Online casino: bet now on slots and poker, win real money '
                           'with a free bonus. Sign up for casino jackpots, sports betting odds and gambling tips. '
                           'Deposit today for extra spins.', title='Casino'))
check('approved site is not blocked for its text (text still checked)',
      not r['blocked'] and r['text']['blocked'] >= 1 and r['text'].get('staff_allowed'), r['text']['blocked'])
call('/admin/api/list', dict(list='allow', action='remove', host='coolmathgames.com'), staff=ADMIN)
call('/admin/api/list', dict(list='block', action='add', host='blocked-by-admin.example'), staff=ADMIN)
s, r = call('/check', page('https://sub.blocked-by-admin.example/', 'hello'))
check('admin blocklist blocks subdomains', r['blocked'] and r['policy']['rule'] == 'block', r['reasons'])
call('/admin/api/list', dict(list='block', action='remove', host='blocked-by-admin.example'), staff=ADMIN)
for a in mine:
    call(f"/admin/api/report/{a['id']}/delete", {}, staff=COUNSELOR)
print(f'{sum(results)} of {len(results)} passed')
sys.exit(0 if all(results) else 1)
