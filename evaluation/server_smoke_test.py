"""Quick end-to-end check of a running filter server (python filter_server.py ... --reports --client-key K --admin-key A).

Usage: python evaluation/server_smoke_test.py URL CLIENT_KEY ADMIN_KEY
Sends a few pages (allowlisted site, look-alike domain, a self-harm message, harmless text), a danger report, a forged
report, an unblock request, approves it on the admin API and checks that the site is then allowed. Family-friendly
test texts only.
"""
import json
import sys
import urllib.error
import urllib.request

URL, KEY, ADMIN = sys.argv[1:4]


def call(path, body=None, admin=False, key=True):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['X-Filter-Key'] = KEY
    if admin:
        headers['X-Admin-Key'] = ADMIN
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method='GET' if body is None else 'POST')
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get_content_type() == 'application/json' else raw.decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')


def page(url, *blocks, title=''):
    return dict(page=dict(url=url, title=title, blocks=list(blocks)), settings={}, device='device-smoke')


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
danger_url = 'https://forum.example.net/t/smoke-test'
s, r = call('/check', page(danger_url, 'I cannot do this anymore. Tonight I am going to end my life, nobody will miss me.',
                           'Reply', title='I give up'))
check('self-harm message blocked with a report request', r['blocked'] and bool(r.get('danger')),
      f"danger={r.get('danger')} reviewed={r['text']['reviewed']} {r.get('seconds')}s")
s, rep = call('/report', dict(page=dict(url=danger_url, title='I give up'), device='device-smoke',
                              html='<html><body><h1>I give up</h1><script>alert(1)</script></body></html>'))
check('report for that page accepted', s == 200 and rep.get('ok'), rep)
s, r2 = call('/report', dict(page=dict(url='https://made-up.example/'), html='<p>fake</p>'))
check('forged report refused', s == 403, r2)
s, r = call('/unblock-request', dict(url='https://www.coolmathgames.com/', host='coolmathgames.com',
                                     reason='Math class game', reasons=['test'], device='device-smoke'))
check('unblock request saved', s == 200 and r.get('ok'))
s, r = call('/admin/api/summary', key=False)
check('admin API refused without admin key', s == 401)
s, summary = call('/admin/api/summary', admin=True)
check('admin summary lists the report and request', len(summary['reports']) >= 1 and len(summary['requests']) >= 1,
      f"{len(summary['reports'])} reports, {len(summary['requests'])} requests, types {summary['reports'][0]['types']}")
s, html = call(f"/admin/api/report/{summary['reports'][0]['id']}/html", admin=True)
check('saved page readable on the admin API', s == 200 and 'I give up' in html)
req = next(x for x in summary['requests'] if x['host'] == 'coolmathgames.com')
s, r = call(f"/admin/api/request/{req['id']}/approve", {}, admin=True)
s, r = call('/check', page('https://www.coolmathgames.com/', 'Free math games for kids'))
check('approved site is now on the allowlist', r['policy']['rule'] == 'allow', r['policy'])
call('/admin/api/list', dict(list='allow', action='remove', host='coolmathgames.com'), admin=True)
call('/admin/api/list', dict(list='block', action='add', host='blocked-by-admin.example'), admin=True)
s, r = call('/check', page('https://sub.blocked-by-admin.example/', 'hello'))
check('admin blocklist blocks subdomains', r['blocked'] and r['policy']['rule'] == 'block', r['reasons'])
call('/admin/api/list', dict(list='block', action='remove', host='blocked-by-admin.example'), admin=True)
for rep_ in summary['reports']:
    call(f"/admin/api/report/{rep_['id']}/delete", {}, admin=True)
print(f'{sum(results)} of {len(results)} passed')
sys.exit(0 if all(results) else 1)
