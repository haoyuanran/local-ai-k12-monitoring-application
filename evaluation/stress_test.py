"""Stress test for the filter server: how many page checks per second can one GPU serve?

Run it only with the filter server already running (python filter_server.py ...), on an otherwise idle PC:
  python evaluation/stress_test.py SPLIT.pkl OUT_DIR [--server http://127.0.0.1:8765] [--key KEY]
         [--levels 1,2,4,8,16,32] [--seconds 60] [--pieces 5] [--review flags|off] [--blocked-share 0.1]

For each concurrency level (that many simulated devices sending pages at once, each sending its next page as soon as
the previous answer arrives) it runs for --seconds and records:
  - pages per second, answer time (median, 95th and 99th percentile), errors
  - GPU utilisation, GPU memory, power and clocks (nvidia-smi, once per second), CPU and RAM use (psutil, if installed)
Pages are built from test-set texts (the run's test rows, never seen in training): --pieces pieces of about 1,000
characters each, half from blocked and half from allowed texts (or --blocked-share of them from blocked texts),
with a unique address so the server's cache never answers. The GPU's full clock and power settings are saved first
(nvidia-smi -q), because the results depend on them (the RTX 3070 used in the paper is undervolted with a +200 MHz memory clock).
Writes OUT_DIR/stress_levels.csv, OUT_DIR/stress_requests.csv, OUT_DIR/stress_gpu.csv and OUT_DIR/gpu_settings.txt.
The cost model (evaluation/cost_model.py) turns pages per second into devices per server.
"""
import argparse
import json
import os
import pickle
import random
import subprocess
import threading
import time
import urllib.request

import numpy as np
import pandas as pd


def gpu_sampler(stop, rows):
    query = 'utilization.gpu,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu'
    while not stop.is_set():
        try:
            out = subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=5).stdout.strip().split('\n')[0]
            util, mem, power, sm, memclk, temp = [float(x) for x in out.split(',')]
            row = dict(time=time.time(), gpu_util=util, gpu_mem_mb=mem, power_w=power, sm_mhz=sm, mem_mhz=memclk,
                       temp_c=temp)
            try:
                import psutil
                row.update(cpu_percent=psutil.cpu_percent(), ram_gb=psutil.virtual_memory().used / 2**30)
            except ImportError:
                pass
            rows.append(row)
        except Exception:
            pass
        stop.wait(1.0)


def make_pages(split_path, pieces, n_pages, seed=0, blocked_share=None):
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    df = split['df']
    test = next(iter(split['groups'].values()))['test']
    t = df.iloc[test]
    t = t[t['kind'] == 'text']
    texts = {lab: t[t['Category'] == lab]['item_raw'].tolist() for lab in (0, 1)}
    rng = random.Random(seed)
    pages = []
    for i in range(n_pages):
        if blocked_share is None:   # default: alternate allowed and blocked texts (half blocked)
            blocks = [rng.choice(texts[j % 2])[:1000] for j in range(pieces)]
        else:                       # each piece is a blocked text with this probability
            blocks = [rng.choice(texts[int(rng.random() < blocked_share)])[:1000] for _ in range(pieces)]
        pages.append(dict(url=f'https://stress-test.example/{i}-{rng.random():.12f}', title=f'Stress test page {i}',
                          description='', blocks=blocks))
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('split')
    ap.add_argument('out_dir')
    ap.add_argument('--server', default='http://127.0.0.1:8765')
    ap.add_argument('--key', default='')
    ap.add_argument('--levels', default='1,2,4,8,16,32')
    ap.add_argument('--seconds', type=int, default=60)
    ap.add_argument('--pieces', type=int, default=5)
    ap.add_argument('--review', default='flags', choices=['flags', 'off'])
    ap.add_argument('--blocked-share', type=float,
                    help='share of pieces taken from blocked texts (default: half, alternating)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.out_dir, 'gpu_settings.txt'), 'w', encoding='utf-8') as fh:
        fh.write(subprocess.run(['nvidia-smi', '-q'], capture_output=True, text=True).stdout)
    status = json.load(urllib.request.urlopen(args.server + '/status', timeout=10))
    print('server:', status)
    pages = make_pages(args.split, args.pieces, 20000, blocked_share=args.blocked_share)
    settings = dict(review=args.review != 'off', chunkSize=1000, maxChunks=50)
    headers = {'Content-Type': 'application/json', **({'X-Filter-Key': args.key} if args.key else {})}
    counter = iter(range(10**9))
    lock = threading.Lock()

    def send(page):
        body = json.dumps(dict(page=page, settings=settings, device='stress-test')).encode()
        req = urllib.request.Request(args.server + '/check', data=body, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    requests, levels = [], []
    stop_gpu = threading.Event()
    gpu_rows = []
    sampler = threading.Thread(target=gpu_sampler, args=(stop_gpu, gpu_rows), daemon=True)
    sampler.start()
    for level in [int(x) for x in args.levels.split(',')]:
        end = time.time() + args.seconds
        start = time.time()
        done = []

        def worker(wid):
            while time.time() < end:
                with lock:
                    page = pages[next(counter) % len(pages)]
                t0 = time.time()
                try:
                    res = send(page)
                    ok, err = True, ''
                    server_s = res.get('seconds')
                    reviewed = res.get('text', {}).get('reviewed', 0)
                except Exception as exc:
                    ok, err, server_s, reviewed = False, f'{type(exc).__name__}: {exc}', None, 0
                done.append(dict(level=level, worker=wid, start=t0, seconds=time.time() - t0, server_seconds=server_s,
                                 reviewed=reviewed, ok=ok, error=err))

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(level)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.time() - start
        d = pd.DataFrame(done)
        okd = d[d['ok']]
        g = pd.DataFrame([r for r in gpu_rows if start <= r['time'] <= start + wall])
        row = dict(level=level, pages=len(okd), errors=int((~d['ok']).sum()), pages_per_s=len(okd) / wall,
                   pieces_per_s=len(okd) * args.pieces / wall,
                   p50_s=okd['seconds'].median(), p95_s=okd['seconds'].quantile(0.95),
                   p99_s=okd['seconds'].quantile(0.99), reviewed_per_page=okd['reviewed'].mean(),
                   gpu_util=g['gpu_util'].mean() if len(g) else np.nan,
                   gpu_mem_mb=g['gpu_mem_mb'].max() if len(g) else np.nan,
                   power_w=g['power_w'].mean() if len(g) else np.nan)
        levels.append(row)
        requests += done
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    stop_gpu.set()
    pd.DataFrame(levels).to_csv(os.path.join(args.out_dir, 'stress_levels.csv'), index=False)
    pd.DataFrame(requests).to_csv(os.path.join(args.out_dir, 'stress_requests.csv'), index=False)
    pd.DataFrame(gpu_rows).to_csv(os.path.join(args.out_dir, 'stress_gpu.csv'), index=False)
    print('saved', args.out_dir)


if __name__ == '__main__':
    main()
