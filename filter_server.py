"""K-12 filter server: the school's network-local filter for the browser extension in browser_extension/.

Usage:
  python filter_server.py                                   # this PC only (http://127.0.0.1:8765)
  python filter_server.py --host 0.0.0.0 --client-key KEY   # the whole school network; devices must send KEY
  options: --port 8765  --domain-model NAME  --text-model NAME  --group GROUP  --run RUN
           --reviewer PATH_OR_ID (local LLM that reviews flagged pieces, e.g. google/gemma-4-E2B-it)
           --reports (store danger reports)  --report-days 7  --admin-key KEY  --cert FILE --keyfile FILE

What happens to a page (POST /check from the extension):
  1. the school's blocklist / allowlist (policy/): blocklisted sites are blocked at once; allowlisted sites skip
     the domain check (their page text is still checked);
  2. the domain: a look-alike of a well-known site (g00gle.com, paypal-login.com) is blocked (lookalike.py);
     otherwise the domain model judges it (subdomains of well-known allowed sites by their main domain, see
     make_trusted_domains.py);
  3. the page text: spelling tricks are undone (normalize.py), the text is cut into pieces and the text model
     scores each piece; pieces it flags can be reviewed by a local LLM (reviewer.py), whose answer decides them;
  4. with --reports, blocked pieces that suggest someone may be in danger (danger_model.py or the reviewer) make
     the extension send the page's HTML, which is stored for the school's staff (reports.py, /admin).
Nothing leaves the school network: the server needs no internet connection and loads every model from disk.
"""
import argparse
import hashlib
import json
import os
import secrets
import socket
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

warnings.filterwarnings('ignore')
os.environ.setdefault('HF_HUB_OFFLINE', '1')        # never contact the internet: every model comes from disk
import model_tester as mt   # noqa: E402  (the tester's preprocessing and models; its page only runs under Streamlit)
import policy               # noqa: E402
import reports              # noqa: E402
from normalize import normalize_text   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, 'models')
MAX_TEXT_CHARS = 200_000          # longer pages are cut (the extension also limits what it sends)
CACHE_SECONDS = 600               # the same page and settings are not checked again for 10 minutes
SERVER_PREFERRED = ('DeBERTa-v3', 'DeBERTa-v3-large', 'ModernBERT', 'Logistic Regression')

# The tester's loaders free the GPU whenever they switch between a transformer and an LLM; the server keeps its
# models loaded together and frees memory itself, only when it switches models (free_gpu below).
free_gpu = mt.free_gpu
mt.free_gpu = lambda cached_loader: None

lock = threading.Lock()           # one GPU pass (or model unload) at a time: the models share one GPU
switch_lock = threading.Lock()    # one model switch at a time
cache = {}
pending_reports = {}              # page address -> (time, result) for pages whose report the server asked for
loading = None                    # what the server is loading while it switches models, for /status
config = dict(client_key=None, admin_key=None, counselor_key=None, reports=False, reviewer=None, local_only=True,
              harm=None)
stats = dict(started=time.time(), checked=0, blocked=0, danger=0, devices=set())


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def all_options(kind):
    """Every saved model in every run that can check this kind of input, for the control panel."""
    options = []
    for run in mt.list_runs(MODELS_DIR):
        group_dir = mt.group_for(os.path.join(MODELS_DIR, run), kind)
        if not group_dir:
            continue
        for name in mt.list_models(group_dir):
            options.append(dict(id=f'{run}|{name}', run=run, name=name, group=run.split('/')[0] if '/' in run else '',
                                type=mt.model_kind(group_dir, name), group_dir=group_dir,
                                label=f"{name} ({run.split('/')[-1]})"))
    return options


def public(model):
    """A model's description without its folder path."""
    return {k: v for k, v in model.items() if k != 'group_dir'}


def warm_up(models):
    """Load the models now, so the first page is not slow."""
    check_page(dict(url='https://example.org/', title='Warm-up', blocks=['Hello world']), models, {})


def switch_models(domain_id, text_id):
    """Load other models while the server runs. Returns the new models; keeps the old ones if loading fails."""
    global loading
    wanted = {}
    for kind, model_id in (('domain', domain_id), ('text', text_id)):
        matches = [o for o in all_options(kind) if o['id'] == model_id]
        if not matches:
            raise ValueError(f'No saved {kind} model with id {model_id!r}.')
        wanted[kind] = matches[0]
    with switch_lock:
        old = Handler.models
        loading = f"{wanted['domain']['label']} and {wanted['text']['label']}"
        try:
            with lock:   # no GPU pass runs while the old models are dropped
                free_gpu(mt.load_transformer)
                free_gpu(mt.load_llm)
                mt.load_joblib.clear()
                Handler.models = wanted   # waiting checks now use the new models
            warm_up(wanted)
            cache.clear()   # earlier results came from the old models
        except Exception:
            with lock:
                free_gpu(mt.load_transformer)
                free_gpu(mt.load_llm)
                Handler.models = old
            warm_up(old)
            raise
        finally:
            loading = None
    print(f"switched models  domain: {wanted['domain']['label']}  text: {wanted['text']['label']}")
    return wanted


def choose_model(kind, wanted, run, group=None):
    """The requested model, else the preferred one (DeBERTa-v3 first: it fits next to an LLM reviewer)."""
    runs = mt.list_runs(MODELS_DIR)
    if group:   # only the runs in one group folder, e.g. models/2026-11_newer
        runs = [r for r in runs if r.split('/')[0] == group]
    if run:     # a run folder's name (or its path inside models/)
        runs = [r for r in runs if run in (r, r.split('/')[-1])]
    if not runs:
        raise SystemExit(f'No saved run matches --group {group} --run {run} in {MODELS_DIR}.')
    options = [o for o in all_options(kind) if o['run'] in runs]
    if not options:
        raise SystemExit(f'No saved {kind} model found in {MODELS_DIR}.')
    if wanted:
        matches = [o for o in options if o['name'] == wanted]
        if not matches:
            raise SystemExit(f"No saved {kind} model called '{wanted}'. Available: "
                             + ', '.join(sorted({o['name'] for o in options})))
        return matches[0]
    return next((o for pref in SERVER_PREFERRED for o in options if o['name'] == pref), options[0])


# --------------------------------------------------------------------------- #
# Domains
# --------------------------------------------------------------------------- #
_extract = None
_trusted = None
TRUSTED_FILE = os.path.join(HERE, 'trusted_main_domains.txt')   # built by make_trusted_domains.py


def registrable(host):
    """The registrable domain of a host (Public Suffix List bundled with tldextract, no network):
    classroom.google.com -> google.com, news.bbc.co.uk -> bbc.co.uk. IP addresses are kept as they are."""
    global _extract
    try:
        if _extract is None:
            import tldextract
            _extract = tldextract.TLDExtract(include_psl_private_domains=True, suffix_list_urls=())
        parts = _extract(host)
        return getattr(parts, 'top_domain_under_public_suffix', None) or parts.registered_domain or host
    except Exception:                   # tldextract missing: judge the full host, as before
        return host


def main_domain(host):
    """What the domain model judges in 'main' mode: the main domain of a subdomain of a trusted, well-known site
    (allowed, Tranco top 100k, not a hosting platform; see make_trusted_domains.py), otherwise the full host.
    drive.google.com -> google.com, canvas.instructure.com -> instructure.com, name.blogspot.de -> itself."""
    global _trusted
    if _trusted is None:
        try:
            with open(TRUSTED_FILE, encoding='utf-8') as fh:
                _trusted = {line.strip() for line in fh if line.strip() and not line.startswith('#')}
        except OSError:
            print(f'note: {os.path.basename(TRUSTED_FILE)} not found (run make_trusted_domains.py); '
                  'judging full addresses')
            _trusted = set()
    main = registrable(host)
    return main if main != host and main in _trusted else host


# --------------------------------------------------------------------------- #
# Danger types (for reports)
# --------------------------------------------------------------------------- #
_danger = None
DANGER_FILE = os.path.join(MODELS_DIR, 'danger', 'danger_lr.joblib')   # built by danger_model.py


def load_harm_checker(name, mode=None):
    """The second-stage harm checker trained by harm_train.py (models/harm/NAME), used instead of danger_model.py.
    mode: 'windows' (sentence windows, highest score per type) or 'whole'; default: the one in its meta.json
    ('chosen_mode', set after choosing on validation), else 'windows'."""
    import harm_train
    from danger_model import TYPES
    predict, meta = harm_train.load_predictor(name, list(TYPES))
    mode = mode or meta.get('chosen_mode', 'windows')
    config['harm'] = dict(name=name, mode=mode, predict=predict, types=list(TYPES), thresholds=meta['thresholds'][mode],
                          score=harm_train.score, label=f'{name} ({mode})')
    return config['harm']


def danger_types(texts):
    """For each text: the danger types the small classifier sees (self_harm, threat, drugs_weapons, child_safety)."""
    global _danger
    harm = config.get('harm')
    if harm is not None:
        if not texts:
            return []
        with lock:   # the harm checker may run on the GPU, like the text model
            p = harm['score'](harm['predict'], texts, harm['mode'])
        return [[t for j, t in enumerate(harm['types']) if p[i, j] >= harm['thresholds'][t]] for i in range(len(texts))]
    if _danger is None:
        import joblib
        _danger = joblib.load(DANGER_FILE) if os.path.exists(DANGER_FILE) else {}
    if not _danger or not texts:
        return [[] for _ in texts]
    from scipy.sparse import hstack
    X = hstack([v.transform(texts) for v in _danger['vectorizers']]).tocsr()
    probs = {t: m.predict_proba(X)[:, 1] for t, m in _danger['models'].items()}
    return [[t for t in probs if probs[t][i] >= _danger['threshold']] for i in range(len(texts))]


# --------------------------------------------------------------------------- #
# Checking a page
# --------------------------------------------------------------------------- #
def check_domain(host, models, settings, result, reasons):
    rule, entry = policy.decide(host)
    result['policy'] = dict(rule=rule, entry=entry, staff=rule == 'allow' and policy.staff_allowed(host))
    if rule == 'block':
        reasons.append(f'{entry} is on the school\'s blocklist')
        return
    if rule == 'allow' or not settings.get('checkDomain', True):
        return
    if settings.get('lookalikeCheck', True):
        import lookalike
        imitates = lookalike.lookalike_of(host)
        if imitates:
            result['lookalike'] = imitates
            reasons.append(f'{host} imitates {imitates}')
            return
    # The domain model learned that subdomains look blocked, so by default it judges the site's main domain
    judged = main_domain(host) if settings.get('domainMode', 'main') == 'main' else host
    m = models['domain']
    r = batcher.score(m, 'domain', [judged])[0]
    result['domain'] = dict(blocked=bool(r['blocked']), score=r['score'], threshold=r['threshold'], model=m['label'],
                            judged=judged)
    if r['blocked']:
        reasons.append(f'the domain {judged} is blocked')


class Batcher:
    """Micro-batching for the fine-tuned transformers: pieces from all pages that arrive within a few milliseconds
    are scored together in one GPU pass (bf16, as in the evaluation). One page alone is 1 domain + about 5 pieces of
    text, far too little to keep the GPU busy; with many devices at once, batching is what sets the capacity.
    Other model types are predicted one item at a time."""

    def __init__(self, max_items=96, wait_s=0.004):
        import queue
        self.jobs, self.max_items, self.wait_s = queue.Queue(), max_items, wait_s
        threading.Thread(target=self._run, daemon=True).start()

    def score(self, m, kind, items):
        """[dict(score, threshold, blocked)] for each item; blocks until done."""
        if not items:
            return []
        if m['type'] != 'transformer':
            with lock:
                return [mt.predict(m['group_dir'], m['name'], t, kind) for t in items]
        done, job = threading.Event(), dict(model=m, kind=kind, items=list(items))
        job['done'] = done
        self.jobs.put(job)
        done.wait()
        if 'error' in job:
            raise job['error']
        return job['result']

    def _run(self):
        import queue
        while True:
            batch = [self.jobs.get()]
            n, end = len(batch[0]['items']), time.time() + self.wait_s
            while n < self.max_items and (active_checks[0] > 1 or not self.jobs.empty()):   # alone: don't wait
                try:
                    job = self.jobs.get(timeout=max(0.0, end - time.time()))
                except queue.Empty:
                    break
                batch.append(job)
                n += len(job['items'])
            groups = {}
            for job in batch:   # one forward pass per model and kind
                groups.setdefault((job['model']['id'], job['kind']), []).append(job)
            for jobs in groups.values():
                try:
                    with lock:
                        self._score(jobs)
                except Exception as exc:
                    for job in jobs:
                        job['error'] = exc
                for job in jobs:
                    job['done'].set()

    @staticmethod
    def _score(jobs):
        import torch
        m, kind = jobs[0]['model'], jobs[0]['kind']
        current = Handler.models.get(kind) if Handler.models else None
        if current and current['id'] != m['id'] and current['type'] == 'transformer':
            m = current   # the models were switched while this job waited
        tokenizer, model, cfg, device = mt.load_transformer(os.path.join(m['group_dir'], m['name']))
        items = [x for job in jobs for x in job['items']]
        inputs = [mt.deberta_input(t, kind, cfg) for t in items]
        max_len = cfg['max_len'].get(kind, max(cfg['max_len'].values()))
        thr = cfg['thresholds'].get(kind, 0.5)
        order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))   # similar lengths together: less padding
        probs = [0.0] * len(inputs)
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            enc = tokenizer([inputs[i] for i in idx], truncation=True, max_length=max_len, padding=True,
                            return_tensors='pt').to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
            for i, p in zip(idx, out):
                probs[i] = p
        pos = 0
        for job in jobs:
            k = len(job['items'])
            job['result'] = [dict(score=p, threshold=thr, blocked=p >= thr) for p in probs[pos:pos + k]]
            pos += k


batcher = Batcher()   # started at import; idle until the first check


def score_texts(m, texts):
    return batcher.score(m, 'text', texts)


def check_text(page, models, settings, result, reasons):
    chunk_size = int(settings.get('chunkSize', 1000))
    max_chunks = int(settings.get('maxChunks', 50))
    min_blocked = int(settings.get('minBlocked', 1))
    normalize = settings.get('normalizeText', True)
    header = ' '.join(x for x in (page.get('title', ''), page.get('description', '')) if x).strip()
    blocks, total = [], 0
    for block in page.get('blocks', []):
        block = ' '.join(str(block).split())
        if block and total < MAX_TEXT_CHARS:
            blocks.append(block[:MAX_TEXT_CHARS - total])
            total += len(block)
    chunks = ([header] if header else []) + mt.chunk_blocks(blocks, chunk_size)
    chunks = chunks[:max_chunks]
    m, pieces = models['text'], []
    reviewer = config['reviewer'] if settings.get('review', True) else None
    custom_thr = settings.get('textThreshold')
    judged_all = [normalize_text(c) if normalize else c for c in chunks]
    for i, (chunk, judged, r) in enumerate(zip(chunks, judged_all, score_texts(m, judged_all))):
        thr = float(custom_thr) if custom_thr not in (None, '') else r['threshold']
        pieces.append(dict(blocked=bool(r['score'] >= thr) if r['score'] is not None else bool(r['blocked']),
                           score=r['score'], threshold=thr, text=chunk[:300], judged=judged,
                           title=bool(header) and i == 0, review=None, danger=[]))
    # LLM review: every flagged piece whose P(blocked) is inside the review range (default: all flags)
    if reviewer is not None and m['type'] != 'llm':
        low = settings.get('reviewLow')
        high = float(settings.get('reviewHigh', 1.0))
        todo = [p for p in pieces if p['score'] is not None
                and (p['blocked'] if low in (None, '') else p['score'] >= float(low)) and p['score'] <= high]
        if todo:
            with lock:
                answers = reviewer.review([p['judged'] for p in todo])
            for p, a in zip(todo, answers):
                p['review'] = a
                p['flagged'] = p['blocked']
                p['blocked'] = a['blocked']
    # Danger types (for reports) from the danger classifier, which beat the reviewer's categories in testing. Pieces
    # the text model flagged are included even if the reviewer let them through: a missed report is the worse error
    flagged = [p.pop('flagged', False) or p['blocked'] for p in pieces]
    if config['reports']:
        need = [p for p, f in zip(pieces, flagged) if f]
        for p, types in zip(need, danger_types([p['judged'] for p in need])):
            p['danger'] = types
    if config['reports']:
        # "Words on the page" for a danger report: the full text the server judged, kept on the server only
        result['_words'] = [dict(text=c, flagged=f, blocked=p['blocked'], danger=p['danger'], score=p['score'])
                            for c, p, f in zip(chunks, pieces, flagged)]
    for p in pieces:
        del p['judged']
    n_blocked = sum(p['blocked'] for p in pieces)
    result['text'] = dict(model=m['label'], pieces=pieces, checked=len(pieces), total=len(chunks),
                          blocked=n_blocked, min_blocked=min_blocked,
                          reviewed=sum(p['review'] is not None for p in pieces),
                          reviewer=reviewer.label if reviewer is not None else None)
    # A site the staff allowed themselves (their allowlist, e.g. an approved unblock request) is not blocked for its
    # text. The preloaded list only skips the domain check (YouTube or a forum can be allowed and still show harmful
    # content). The text is still checked in both cases, so danger alerts work on allowed sites too.
    if result.get('policy', {}).get('staff'):
        result['text']['staff_allowed'] = True
    elif n_blocked >= min_blocked:
        reasons.append(f'{n_blocked} of {len(pieces)} pieces of page text are blocked')


def public_result(result):
    """The result as sent to devices: without the server-only page text kept for reports."""
    return {k: v for k, v in result.items() if not k.startswith('_')}


active_checks = [0]               # pages being checked right now (the batcher waits for company only if > 1)
active_lock = threading.Lock()


def check_page(page, models, settings):
    """The decision for one page (see the module docstring)."""
    with active_lock:
        active_checks[0] += 1
    try:
        return _check_page(page, models, settings)
    finally:
        with active_lock:
            active_checks[0] -= 1


def _check_page(page, models, settings):
    url = page.get('url', '')
    host = mt.domain_host(url) if url else ''
    reasons, result = [], dict(url=url, host=host)
    if host:
        check_domain(host, models, settings, result, reasons)
    if settings.get('checkText', True) and result.get('policy', {}).get('rule') != 'block':
        check_text(page, models, settings, result, reasons)
    types = sorted({t for p in result.get('text', {}).get('pieces', []) for t in p['danger']})
    if config['reports'] and types:
        result['danger'] = dict(types=types, report_requested=True)
    else:
        result.pop('_words', None)
    result.update(blocked=bool(reasons), reasons=reasons)
    return result


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    models = None
    server_version = 'K12Filter/2'

    def _send(self, status, body, content_type='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Filter-Key, X-Admin-Key')
        self.send_header('Cache-Control', 'no-store')
        if content_type.startswith('text/html'):
            # Saved report pages are shown without running their scripts or loading anything
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
                             if self.path.startswith('/admin/api/') else
                             ("default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                              "img-src 'self' data: blob:"))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get('Content-Length', 0))
        if length > 14_000_000:   # a saved page (up to 5 MB, more once escaped) and a screenshot
            raise ValueError('request too large')
        return json.loads(self.rfile.read(length) or b'{}')

    def _client_ok(self):
        key = config['client_key']
        return not key or secrets.compare_digest(self.headers.get('X-Filter-Key', ''), key)

    def _admin_ok(self):
        return self._role() == 'it'

    def _role(self):
        """Who is calling the staff API: 'it' (admin key: setup, lists, requests) or 'counselor' (counselor key: danger
        alerts). IT staff cannot read alert contents and counselors cannot change the filter."""
        given = self.headers.get('X-Admin-Key', '')
        if given and secrets.compare_digest(given, config['admin_key']):
            return 'it'
        if given and config['counselor_key'] and secrets.compare_digest(given, config['counselor_key']):
            return 'counselor'
        return None

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/status':
            return self._send(200, dict(ok=True, domain_model=self.models['domain']['label'],
                                        text_model=self.models['text']['label'], loading=loading,
                                        reviewer=config['reviewer'].label if config['reviewer'] else None,
                                        harm_checker=config['harm']['label'] if config['harm'] else None,
                                        reports=config['reports'], key_required=bool(config['client_key'])))
        if path in ('/admin', '/counselor'):
            with open(os.path.join(HERE, 'admin', 'index.html'), 'rb') as fh:
                return self._send(200, fh.read(), 'text/html; charset=utf-8')
        if path.startswith('/admin/api/'):
            return self.admin_get(path)
        if not self._client_ok():
            return self._send(401, dict(error='missing or wrong client key'))
        if path == '/models':
            return self._send(200, dict(domain=[public(o) for o in all_options('domain')],
                                        text=[public(o) for o in all_options('text')],
                                        groups=mt.list_model_groups(MODELS_DIR), loading=loading,
                                        reviewer=config['reviewer'].label if config['reviewer'] else None,
                                        current={k: public(m) for k, m in self.models.items()}))
        self._send(404, dict(error='unknown path'))

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path.startswith('/admin/api/'):
                return self.admin_post(path)
            if not self._client_ok():
                return self._send(401, dict(error='missing or wrong client key'))
            if path == '/check':
                return self.post_check()
            if path == '/report':
                return self.post_report()
            if path == '/unblock-request':
                body = self._body()
                rid = reports.save_request(body.get('url', ''), body.get('host', ''), body.get('reason', ''),
                                           body.get('device', ''), body.get('reasons', []))
                print(f"unblock request {body.get('host', '')}")
                return self._send(200, dict(ok=True, id=rid))
            if path == '/models':
                if not (config['local_only'] or self._admin_ok()):
                    return self._send(401, dict(error='changing models needs the admin key'))
                body = self._body()
                current = self.models
                models = switch_models(body.get('domain', current['domain']['id']), body.get('text', current['text']['id']))
                return self._send(200, dict(ok=True, current={k: public(m) for k, m in models.items()}))
            self._send(404, dict(error='unknown path'))
        except ValueError as exc:
            self._send(400, dict(error=str(exc)))
        except Exception as exc:   # report the problem to the extension instead of dropping the connection
            print('error:', type(exc).__name__, exc)
            self._send(500, dict(error=f'{type(exc).__name__}: {exc}'))

    def post_check(self):
        body = self._body()
        page, settings = body.get('page', {}), body.get('settings', {})
        # The cache key holds a fingerprint of the text itself, so new text on the same address (a new email in an
        # open inbox, edited text with the same number of lines) is always checked
        text = '\n'.join(str(b) for b in page.get('blocks', []))
        key = json.dumps([page.get('url'), page.get('title'), page.get('description', ''),
                          hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest(), settings], sort_keys=True)
        hit = cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            if hit[1].get('danger'):
                pending_reports[page.get('url', '')] = (time.time(), hit[1])
            return self._send(200, dict(public_result(hit[1]), cached=True))
        start = time.time()
        # Checks run in parallel threads; their model passes are batched together (Batcher)
        result = check_page(page, self.models, settings)
        result['seconds'] = round(time.time() - start, 3)
        stats['checked'] += 1
        stats['blocked'] += bool(result.get('blocked'))
        stats['danger'] += bool(result.get('danger'))
        if body.get('device') and len(stats['devices']) < 100_000:
            stats['devices'].add(str(body['device'])[:64])
        cache[key] = (time.time(), result)
        if len(cache) > 5000:   # keep memory bounded
            for k, _ in sorted(list(cache.items()), key=lambda kv: kv[1][0])[:1000]:
                cache.pop(k, None)
        if result.get('danger'):
            pending_reports[page.get('url', '')] = (time.time(), result)
            if len(pending_reports) > 1000:
                for url in [u for u, (t, _) in list(pending_reports.items()) if time.time() - t > CACHE_SECONDS]:
                    pending_reports.pop(url, None)
        print(f"{'BLOCKED' if result['blocked'] else 'allowed':<8} {result['seconds']:>6.2f}s  "
              f"{page.get('url', '')[:90]}" + (f"  ({'; '.join(result['reasons'])})" if result['reasons'] else '')
              + (f"  [danger: {', '.join(result['danger']['types'])}]" if result.get('danger') else ''))
        self._send(200, public_result(result))

    def post_report(self):
        if not config['reports']:
            return self._send(403, dict(error='reports are turned off on this server'))
        body = self._body()
        page = body.get('page', {})
        # Only pages the server itself asked about in the last 10 minutes, with the server's own result: a device
        # cannot invent reports or change what they say
        asked = pending_reports.pop(page.get('url', ''), None)
        if not asked or time.time() - asked[0] > CACHE_SECONDS:
            return self._send(403, dict(error='the server did not ask for a report on this page'))
        rid = reports.save_report(asked[1], page, body.get('html', ''), body.get('device', ''),
                                  screenshot=body.get('screenshot', ''), recent=body.get('recent', []))
        print(f"danger report saved: {body.get('page', {}).get('url', '')[:90]}")
        self._send(200, dict(ok=True, id=rid))

    # ---- staff dashboards: IT (/admin, admin key) and counselor (/counselor, counselor key) ----
    def admin_get(self, path):
        role = self._role()
        if role is None:
            return self._send(401, dict(error='wrong key'))
        reports.purge()
        if path == '/admin/api/whoami':
            return self._send(200, dict(role=role))
        all_reports = reports.list_reports()
        if path == '/admin/api/summary' and role == 'it':
            counts = {st: sum(r['status'] == st for r in all_reports) for st in reports.STATUSES}
            return self._send(200, dict(role=role, requests=reports.list_requests(), lists=policy.summary(),
                                        reports_on=config['reports'], retention_days=reports.retention_days,
                                        report_counts=counts,
                                        models={k: m['label'] for k, m in self.models.items()},
                                        reviewer=config['reviewer'].label if config['reviewer'] else None,
                                        harm_checker=config['harm']['label'] if config['harm'] else None,
                                        server=dict(uptime_s=round(time.time() - stats['started']),
                                                    checked=stats['checked'], blocked=stats['blocked'],
                                                    danger=stats['danger'], devices=len(stats['devices']),
                                                    client_key=bool(config['client_key']),
                                                    network=not config['local_only'],
                                                    https=bool(config.get('https')),
                                                    port=self.server.server_address[1])))
        if path == '/admin/api/alerts' and role == 'counselor':
            return self._send(200, dict(role=role, reports=all_reports, reports_on=config['reports'],
                                        retention_days=reports.retention_days))
        if path.startswith('/admin/api/report/') and role == 'counselor':
            if path.endswith('/screenshot'):
                image = reports.report_screenshot(path.split('/')[4])
                if image is None:
                    return self._send(404, dict(error='no screenshot'))
                return self._send(200, image, 'image/jpeg')
            if path.endswith('/html'):
                html = reports.report_html(path.split('/')[4])
                if html is None:
                    return self._send(404, dict(error='no saved page'))
                return self._send(200, html.encode('utf-8'), 'text/html; charset=utf-8')
        self._send(403 if path.startswith(('/admin/api/summary', '/admin/api/alerts', '/admin/api/report/')) else 404,
                   dict(error='not available with this key'))

    def admin_post(self, path):
        role = self._role()
        if role is None:
            return self._send(401, dict(error='wrong key'))
        body = self._body()
        parts = path.split('/')
        if path.startswith('/admin/api/report/') != (role == 'counselor'):
            return self._send(403, dict(error='not available with this key'))
        if path.startswith('/admin/api/report/'):
            rid, action = parts[4], parts[5] if len(parts) > 5 else ''
            if action == 'delete':
                reports.delete_report(rid)
            elif action in reports.STATUSES:
                reports.update_report(rid, action)
            return self._send(200, dict(ok=True))
        if path.startswith('/admin/api/request/'):
            rid, action = parts[4], parts[5] if len(parts) > 5 else ''
            record = reports.decide_request(rid, 'approved' if action == 'approve' else 'declined')
            if action == 'approve':
                policy.add('allow', record['host'])
                cache.clear()
            return self._send(200, dict(ok=True, request=record))
        if path == '/admin/api/list':
            name, action, host = body.get('list'), body.get('action'), body.get('host', '')
            if name not in ('allow', 'block'):
                raise ValueError('list must be allow or block')
            if action == 'add':
                policy.add(name, host)
            else:
                policy.remove(name, host)
            cache.clear()
            return self._send(200, dict(ok=True, lists=policy.summary()))
        self._send(404, dict(error='unknown path'))

    def log_message(self, *args):   # the check results above are printed instead
        pass


def lan_addresses():
    try:
        return sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
    except OSError:
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help="'0.0.0.0' = reachable from the school network")
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--domain-model', help="e.g. 'DeBERTa-v3' (default: DeBERTa-v3 if saved)")
    parser.add_argument('--text-model', help="e.g. 'DeBERTa-v3' (default: DeBERTa-v3 if saved)")
    parser.add_argument('--group', help='only use runs in this group folder inside models/, e.g. 2026-11_newer')
    parser.add_argument('--run', help='only use models from this run folder, e.g. 2026-11-12_1048_shared')
    parser.add_argument('--reviewer', help='local LLM that reviews flagged pieces (folder or cached Hugging Face id)')
    parser.add_argument('--reviewer-gpu-gb', type=float, default=3.0, help='most GPU memory the reviewer may use')
    parser.add_argument('--reviewer-prompt', default='v2', help="the reviewer's instructions: v1 or v2 (reviewer.py)")
    parser.add_argument('--reviewer-threshold', type=float, default=0.5,
                        help="the reviewer's P(BLOCK) needed to keep a piece blocked (lower = fewer blocked texts missed)")
    parser.add_argument('--client-key', help='devices must send this key (recommended on the school network)')
    parser.add_argument('--admin-key', help='key for the /admin dashboard (default: a new random key, printed)')
    parser.add_argument('--counselor-key', help='key for the /counselor alerts page (default: a new random key, printed)')
    parser.add_argument('--reports', action='store_true', help='store danger reports (off by default)')
    parser.add_argument('--harm-model', help="second-stage harm checker from harm_train.py, e.g. 'deberta-v3' "
                        '(models/harm/NAME); default: the small classifier from danger_model.py')
    parser.add_argument('--harm-mode', choices=['windows', 'whole'], help='how the harm checker scores a piece '
                        '(default: the mode chosen on validation, saved in its meta.json)')
    parser.add_argument('--report-days', type=int, default=7, help='delete reports and requests after this many days')
    parser.add_argument('--cert', help='HTTPS certificate file (e.g. issued by the school\'s own certificate authority)')
    parser.add_argument('--keyfile', help='private key file for --cert')
    args = parser.parse_args()

    config.update(client_key=args.client_key, admin_key=args.admin_key or secrets.token_urlsafe(12),
                  counselor_key=args.counselor_key or secrets.token_urlsafe(12), https=bool(args.cert),
                  reports=args.reports, local_only=args.host in ('127.0.0.1', 'localhost', '::1'))
    reports.retention_days = args.report_days
    policy.load()
    Handler.models = dict(domain=choose_model('domain', args.domain_model, args.run, args.group),
                          text=choose_model('text', args.text_model, args.run, args.group))
    print('K-12 filter server (research prototype)')
    print(f"  domain model: {Handler.models['domain']['label']}")
    print(f"  text model:   {Handler.models['text']['label']}")
    if args.reviewer:
        import reviewer
        print(f'  reviewer:     {args.reviewer} (loading, at most {args.reviewer_gpu_gb:g} GB of GPU memory)')
        config['reviewer'] = reviewer.Reviewer(args.reviewer, gpu_gb=args.reviewer_gpu_gb,
                                               threshold=args.reviewer_threshold, prompt=args.reviewer_prompt)
    print('  loading models...')
    warm_up(Handler.models)
    if config['reviewer']:
        config['reviewer'].review(['Warm-up: the water cycle moves water between oceans, air and land.'])
    policy_counts = {k: len(v) for k, v in policy.lists().items()}
    print(f"  policy: {policy_counts['preloaded']} preloaded allowed sites, {policy_counts['allow']} added, "
          f"{policy_counts['block']} blocked")
    print(f"  reports: {'on, kept ' + str(args.report_days) + ' days' if args.reports else 'off'}")
    if args.harm_model:
        harm = load_harm_checker(args.harm_model, args.harm_mode)
        danger_types(['Warm-up: the water cycle moves water between oceans, air and land.'])
        print(f"  harm checker: {harm['label']}" + ('' if args.reports else ' (only used with --reports)'))
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    scheme = 'http'
    if args.cert:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.keyfile)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        scheme = 'https'
    where = [f'{scheme}://127.0.0.1:{args.port}'] if config['local_only'] else \
        [f'{scheme}://{a}:{args.port}' for a in lan_addresses()]
    print(f"  IT admin console: {where[0]}/admin   admin key: {config['admin_key']}")
    print(f"  counselor alerts: {where[0]}/counselor   counselor key: {config['counselor_key']}")
    if not config['local_only'] and not args.client_key:
        print('  WARNING: the server is reachable from the network without a client key (--client-key)')
    print(f"  ready on {', '.join(where)}  (close this window to stop)\n")
    httpd.serve_forever()


if __name__ == '__main__':
    main()
