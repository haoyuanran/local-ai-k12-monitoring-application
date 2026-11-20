"""Score saved models on a run's validation and test rows (see export_split.py) and save the blocked probabilities.

Usage: python evaluation/score_models.py SPLIT.pkl RUN_DIR OUT.npz [MODEL ...]
Also scores the test domains by their trusted main domain (filter_server.main_domain), to measure that fix.
Transformers run in batches on the GPU with the same inputs as in training (prefix, split domain names, max length).
"""
import os
import pickle
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)


def model_inputs(items, kinds, cfg):
    out = []
    for item, kind in zip(items, kinds):
        if kind == 'domain' and cfg['split_domains']:
            item = item.replace('-', ' ').replace('_', ' ').replace('.', ' . ')
        out.append(f'{kind}: {item}' if cfg['kind_prefix'] else item)
    return out


def transformer_scores(path, items, kinds, cfg, batch=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
    texts = model_inputs(items, kinds, cfg)
    probs = np.zeros(len(texts), dtype=np.float32)
    start = time.time()
    for kind in ('domain', 'text'):
        pos = np.flatnonzero(np.asarray(kinds) == kind)
        pos = pos[np.argsort([len(texts[i]) for i in pos])]           # similar lengths together: less padding
        for b in range(0, len(pos), batch):
            ids = pos[b:b + batch]
            enc = tok([texts[i] for i in ids], truncation=True, max_length=cfg['max_len'][kind], padding=True,
                      return_tensors='pt').to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(**enc).logits
            probs[ids] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    seconds = time.time() - start
    del model
    torch.cuda.empty_cache()
    return probs, seconds


def classical_scores(group_dir, name, items, kinds):
    import model_tester as mt
    out = np.zeros(len(items), dtype=np.float32)
    for i, (item, kind) in enumerate(zip(items, kinds)):
        out[i] = mt.predict(group_dir, name, item, kind)['score']
    return out


def main():
    split_path, run_dir, out = sys.argv[1:4]
    names = sys.argv[4:] or ['DeBERTa-v3', 'ModernBERT']
    import filter_server as fs
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    df, cfg = split['df'], split['deberta_inputs']
    group = next(iter(split['groups'].values()))
    rows = {'val': group['val'], 'test': group['test']}
    items = {k: df['item_raw'].to_numpy()[r] for k, r in rows.items()}
    kinds = {k: df['kind'].to_numpy()[r] for k, r in rows.items()}
    # Test domains judged by their trusted main domain (unchanged for texts and untrusted domains)
    items['test_main'] = np.array([fs.main_domain(i) if k == 'domain' else i for i, k in zip(items['test'], kinds['test'])])
    kinds['test_main'] = kinds['test']
    print('test domains changed by the main-domain rule:',
          int((items['test_main'] != items['test']).sum()), 'of', int((kinds['test'] == 'domain').sum()))

    saved = dict(np.load(out)) if os.path.exists(out) else {}
    for k, r in rows.items():
        saved[f'rows_{k}'] = r
    group_dir = os.path.join(run_dir, 'both')
    for name in names:
        for part in ('val', 'test', 'test_main'):
            key = f'{name}|{part}'
            if key in saved:
                continue
            if os.path.isdir(os.path.join(group_dir, name)):
                p, sec = transformer_scores(os.path.join(group_dir, name), items[part], kinds[part], cfg)
            else:
                start = time.time()
                p, sec = classical_scores(group_dir, name, items[part], kinds[part]), time.time() - start
            saved[key], saved[key + '|seconds'] = p, np.array(sec)
            y = df['Category'].to_numpy()[rows['test' if part != 'val' else 'val']]
            for kind in ('domain', 'text'):
                m = kinds[part] == kind
                print(f'{name:22} {part:9} {kind:6} AUC-free accuracy@0.5 {((p[m] >= 0.5) == y[m]).mean():.4f}  ({sec:.0f}s)')
            np.savez(out, **saved)
    print('saved', out)


if __name__ == '__main__':
    main()
