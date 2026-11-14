"""Local filter server for the browser extension in browser_extension/.

Usage: python filter_server.py [--port 8765] [--domain-model NAME] [--text-model NAME] [--group GROUP] [--run RUN]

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

lock = threading.Lock()           # one check at a time: the models share one GPU
cache = {}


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
    return dict(group_dir=group_dir, name=name, label=label.replace('  ', ' '))


def check_page(page, models, settings):
    """The decision for one page: same rules as the tester's website mode."""
    chunk_size = int(settings.get('chunkSize', 1000))
    max_chunks = int(settings.get('maxChunks', 50))
    min_blocked = int(settings.get('minBlocked', 1))
    url = page.get('url', '')
    host = mt.domain_host(url) if url else ''
    reasons, result = [], dict(url=url, host=host)

    if host and settings.get('checkDomain', True):
        m = models['domain']
        r = mt.predict(m['group_dir'], m['name'], host, 'domain')
        result['domain'] = dict(blocked=bool(r['blocked']), score=r['score'], threshold=r['threshold'], model=m['label'])
        if r['blocked']:
            reasons.append(f'the domain {host} is blocked')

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
            pieces.append(dict(blocked=bool(r['blocked']), score=r['score'], text=chunk[:300],
                               title=bool(header) and i == 0))
        n_blocked = sum(p['blocked'] for p in pieces)
        result['text'] = dict(model=m['label'], pieces=pieces, checked=len(pieces), total=len(chunks),
                              blocked=n_blocked, min_blocked=min_blocked)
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
                                 text_model=self.models['text']['label']))
        else:
            self._send(404, dict(error='unknown path'))

    def do_POST(self):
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
    # Load both models now, so the first page is not slow
    check_page(dict(url='https://example.org/', title='Warm-up', blocks=['Hello world']), Handler.models, {})
    print(f'  ready on http://127.0.0.1:{args.port}  (close this window to stop)\n')
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
