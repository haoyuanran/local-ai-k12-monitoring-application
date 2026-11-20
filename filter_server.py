"""Local filter server for the browser extension in browser_extension/.

Usage: python filter_server.py [--port 8765] [--domain-model NAME] [--text-model NAME] [--group GROUP] [--run RUN]

The extension's control panel can list the saved models (GET /models) and switch to others (POST /models)
while the server runs; the options above only choose the models it starts with.

The extension sends each page's address and visible text here; the saved models (models/) decide whether
it is blocked, with exactly the same steps as the tester's "Website (link + HTML)" mode (model_tester.py).
Everything stays on this computer: the server only listens on 127.0.0.1.
"""
import argparse
import json
import os
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

warnings.filterwarnings('ignore')
import model_tester as mt   # noqa: E402  (the tester's preprocessing and models; its page only runs under Streamlit)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, 'models')
MAX_TEXT_CHARS = 200_000          # longer pages are cut (the extension also limits what it sends)
CACHE_SECONDS = 600               # the same page and settings are not checked again for 10 minutes

# The loaders in model_tester free the GPU whenever they switch between a fine-tuned transformer and Qwen, because the
# tester shows one model at a time. The server can use both on every page (Qwen as a second opinion), so it keeps both
# loaded and frees memory itself, only when it switches models (free_gpu below).
free_gpu = mt.free_gpu
mt.free_gpu = lambda cached_loader: None

lock = threading.Lock()           # one check (or model switch) at a time: the models share one GPU
cache = {}
loading = None                    # what the server is loading while it switches models, for /status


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
    with lock:
        old = Handler.models
        loading = f"{wanted['domain']['label']} and {wanted['text']['label']}"
        try:
            # drop the loaded models first: two DeBERTa-v3-large copies and Qwen do not fit in 8 GB together
            free_gpu(mt.load_transformer)
            free_gpu(mt.load_llm)
            mt.load_joblib.clear()
            warm_up(wanted)
            Handler.models = wanted
            cache.clear()   # earlier results came from the old models
        except Exception:
            free_gpu(mt.load_transformer)
            free_gpu(mt.load_llm)
            warm_up(old)
            raise
        finally:
            loading = None
    print(f"switched models  domain: {wanted['domain']['label']}  text: {wanted['text']['label']}")
    return wanted


def choose_model(kind, wanted, run, group=None):
    """(group folder, model name, label) for one kind of input: the requested model, else the preferred one."""
    runs = mt.list_runs(MODELS_DIR)
    if group:   # only the runs in one group folder, e.g. models/2026-11_newer
        runs = [r for r in runs if r.split('/')[0] == group]
    if run:     # a run folder's name (or its path inside models/)
        runs = [r for r in runs if run in (r, r.split('/')[-1])]
    if not runs:
        raise SystemExit(f'No saved run matches --group {group} --run {run} in {MODELS_DIR}.')
    options, best = mt.model_options(MODELS_DIR, runs, kind)
    if not options:
        raise SystemExit(f'No saved {kind} model found in {MODELS_DIR}.')
    if wanted:
        matches = [o for o in options if o[2] == wanted]
        if not matches:
            raise SystemExit(f"No saved {kind} model called '{wanted}'. Available: "
                             + ', '.join(sorted({o[2] for o in options})))
        label, group_dir, name = matches[0]
    else:
        label, group_dir, name = options[best]
    return next(o for o in all_options(kind) if o['group_dir'] == group_dir and o['name'] == name)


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


def qwen_model(kind):
    """The saved Qwen 2.5 7B (newest run first) used as the second opinion, or None if no run has it."""
    return next((o for o in all_options(kind) if o['type'] == 'llm'), None)


def second_opinion(result, item, kind, models, settings):
    """Ask Qwen when the main model is unsure: its P(blocked) lies between the control panel's lower and upper
    bounds (qwenLow <= P <= qwenHigh). Qwen's answer then decides this item instead."""
    if not settings.get('qwenDomain' if kind == 'domain' else 'qwenText', False):
        return None
    qwen = qwen_model(kind)
    if qwen is None or models[kind]['type'] == 'llm' or result['score'] is None:
        return None
    low, high = float(settings.get('qwenLow', 0.2)), float(settings.get('qwenHigh', 0.8))
    if not low <= result['score'] <= high:
        return None
    q = mt.predict(qwen['group_dir'], qwen['name'], item, kind)
    return dict(blocked=bool(q['blocked']), score=q['score'], threshold=q['threshold'],
                band=[low, high], model=qwen['label'])


def check_page(page, models, settings):
    """The decision for one page: same rules as the tester's website mode."""
    chunk_size = int(settings.get('chunkSize', 1000))
    max_chunks = int(settings.get('maxChunks', 50))
    min_blocked = int(settings.get('minBlocked', 1))
    url = page.get('url', '')
    host = mt.domain_host(url) if url else ''
    reasons, result = [], dict(url=url, host=host)

    if host and settings.get('checkDomain', True):
        # The domain model learned that subdomains look blocked (most blocked training domains are hosted
        # subdomains, most allowed ones are bare domains), so by default it judges the site's main domain.
        judged = main_domain(host) if settings.get('domainMode', 'main') == 'main' else host
        m = models['domain']
        r = mt.predict(m['group_dir'], m['name'], judged, 'domain')
        q = second_opinion(r, judged, 'domain', models, settings)
        blocked = bool(q['blocked'] if q else r['blocked'])
        result['domain'] = dict(blocked=blocked, score=r['score'], threshold=r['threshold'], model=m['label'], qwen=q,
                                judged=judged)
        if blocked:
            reasons.append(f'the domain {judged} is blocked' + (' (decided by Qwen)' if q else ''))

    if settings.get('checkText', True):
        header = ' '.join(x for x in (page.get('title', ''), page.get('description', '')) if x).strip()
        blocks, total = [], 0
        for block in page.get('blocks', []):
            block = ' '.join(str(block).split())
            if block and total < MAX_TEXT_CHARS:
                blocks.append(block[:MAX_TEXT_CHARS - total])
                total += len(block)
        chunks = ([header] if header else []) + mt.chunk_blocks(blocks, chunk_size)
        m, pieces = models['text'], []
        for i, chunk in enumerate(chunks[:max_chunks]):
            r = mt.predict(m['group_dir'], m['name'], chunk, 'text')
            q = second_opinion(r, chunk, 'text', models, settings)
            pieces.append(dict(blocked=bool(q['blocked'] if q else r['blocked']), score=r['score'],
                               threshold=r['threshold'], qwen=q, text=chunk[:300], title=bool(header) and i == 0))
        n_blocked = sum(p['blocked'] for p in pieces)
        result['text'] = dict(model=m['label'], pieces=pieces, checked=len(pieces), total=len(chunks),
                              blocked=n_blocked, min_blocked=min_blocked,
                              qwen_asked=sum(p['qwen'] is not None for p in pieces))
        if n_blocked >= min_blocked:
            reasons.append(f'{n_blocked} of {len(pieces)} pieces of page text are blocked')

    result.update(blocked=bool(reasons), reasons=reasons)
    return result


class Handler(BaseHTTPRequestHandler):
    models = None

    def _send(self, status, body):
        data = json.dumps(body).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        if self.path == '/status':
            self._send(200, dict(ok=True, domain_model=self.models['domain']['label'],
                                 text_model=self.models['text']['label'], loading=loading))
        elif self.path == '/models':
            self._send(200, dict(domain=[public(o) for o in all_options('domain')],
                                 text=[public(o) for o in all_options('text')],
                                 groups=mt.list_model_groups(MODELS_DIR), loading=loading,
                                 qwen={k: public(q) if (q := qwen_model(k)) else None for k in ('domain', 'text')},
                                 current={k: public(m) for k, m in self.models.items()}))
        else:
            self._send(404, dict(error='unknown path'))

    def do_POST(self):
        if self.path == '/models':
            return self.post_models()
        if self.path != '/check':
            return self._send(404, dict(error='unknown path'))
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            page, settings = body.get('page', {}), body.get('settings', {})
            key = json.dumps([page.get('url'), page.get('title'), len(page.get('blocks', [])), settings], sort_keys=True)
            hit = cache.get(key)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return self._send(200, hit[1])
            start = time.time()
            with lock:
                result = check_page(page, self.models, settings)
            result['seconds'] = round(time.time() - start, 2)
            cache[key] = (time.time(), result)
            print(f"{'BLOCKED' if result['blocked'] else 'allowed':<8} {result['seconds']:>5.1f}s  "
                  f"{page.get('url', '')[:100]}" + (f"  ({'; '.join(result['reasons'])})" if result['reasons'] else ''))
            self._send(200, result)
        except Exception as exc:   # report the problem to the extension instead of dropping the connection
            print('error:', type(exc).__name__, exc)
            self._send(500, dict(error=f'{type(exc).__name__}: {exc}'))

    def post_models(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            current = self.models
            models = switch_models(body.get('domain', current['domain']['id']), body.get('text', current['text']['id']))
            self._send(200, dict(ok=True, current={k: public(m) for k, m in models.items()}))
        except Exception as exc:
            print('error while switching models:', type(exc).__name__, exc)
            self._send(400 if isinstance(exc, ValueError) else 500, dict(error=f'{type(exc).__name__}: {exc}'))

    def log_message(self, *args):   # the check results above are printed instead
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--domain-model', help="e.g. 'DeBERTa-v3-large' (default: the best saved one)")
    parser.add_argument('--text-model', help="e.g. 'DeBERTa-v3' (default: the best saved one)")
    parser.add_argument('--group', help='only use runs in this group folder inside models/, e.g. 2026-11_newer')
    parser.add_argument('--run', help='only use models from this run folder, e.g. 2026-11-13_0900_shared')
    args = parser.parse_args()

    Handler.models = dict(domain=choose_model('domain', args.domain_model, args.run, args.group),
                          text=choose_model('text', args.text_model, args.run, args.group))
    print('K-12 filter server (research prototype)')
    print(f"  domain model: {Handler.models['domain']['label']}")
    print(f"  text model:   {Handler.models['text']['label']}")
    print('  loading models...')
    warm_up(Handler.models)
    print(f'  ready on http://127.0.0.1:{args.port}  (close this window to stop)\n')
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
