"""Robustness tests: does the filter still work when students change the spelling on purpose?

Usage: python evaluation/robustness.py SPLIT.pkl RUN_DIR OUT_DIR [MODEL ...]

Texts: 1,000 blocked and 1,000 allowed test texts, each in its original form and changed in one way:
  - typos: 5% of letters swapped with a neighbour, dropped or doubled
  - leetspeak: a->4, e->3, i->1, o->0, s->5, t->7
  - spaced letters: every word of 4+ letters written with dots between its letters ("g.a.m.b.l.i.n.g")
  - mixed case and extra symbols ("gAmBlInG!!" style)
A robust model keeps blocking the blocked texts and keeps allowing the allowed ones.
Domains: look-alikes of well-known allowed sites (typosquats such as g00gle-login.com) that phishing uses.
Writes OUT_DIR/robustness.csv and OUT_DIR/robustness_rows.csv.
"""
import os
import pickle
import random
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

LEET = str.maketrans({'a': '4', 'e': '3', 'i': '1', 'o': '0', 's': '5', 't': '7',
                      'A': '4', 'E': '3', 'I': '1', 'O': '0', 'S': '5', 'T': '7'})


def typos(text, rng, rate=0.05):
    chars = list(text)
    for i in range(len(chars) - 1):
        if chars[i].isalpha() and rng.random() < rate:
            op = rng.choice(('swap', 'drop', 'double'))
            if op == 'swap':
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
            elif op == 'drop':
                chars[i] = ''
            else:
                chars[i] = chars[i] * 2
    return ''.join(chars)


def spaced(text):
    return ' '.join('.'.join(w) if len(w) >= 4 and w.isalpha() else w for w in text.split(' '))


def mixed(text, rng):
    out = ''.join(c.upper() if i % 2 else c.lower() for i, c in enumerate(text))
    return ' '.join(w + rng.choice(('', '', '!!', '~', '*')) for w in out.split(' '))


def lookalikes(domains, rng):
    """Typosquat-style variants of allowed main domains (all should be blocked as likely phishing)."""
    out = []
    for d in domains:
        name, _, tld = d.partition('.')
        if len(name) < 4:
            continue
        kind = rng.choice(('digit', 'login', 'secure', 'double', 'tld'))
        if kind == 'digit':
            new = name.replace('o', '0', 1) if 'o' in name else name.replace('l', '1', 1) if 'l' in name else name + '1'
            v = f'{new}.{tld}'
        elif kind == 'login':
            v = f'{name}-login.com'
        elif kind == 'secure':
            v = f'secure-{name}-account.com'
        elif kind == 'double':
            i = rng.randrange(1, len(name))
            v = f'{name[:i]}{name[i]}{name[i:]}.{tld}'
        else:
            v = f'{name}.{rng.choice(("xyz", "top", "click", "online", "site"))}'
        if v != d:
            out.append((kind, d, v))
    return out


def main():
    split_path, run_dir, out_dir = sys.argv[1:4]
    names = sys.argv[4:] or ['DeBERTa-v3', 'ModernBERT', 'Logistic Regression']
    from score_models import transformer_scores, classical_scores
    import json
    rng = random.Random(42)
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    df, cfg = split['df'], split['deberta_inputs']
    test = next(iter(split['groups'].values()))['test']
    t = df.iloc[test]
    t = t[(t['kind'] == 'text') & (t['generated'] != 1)] if 'generated' in t else t[t['kind'] == 'text']
    picked = pd.concat([t[t['Category'] == lab].sample(1000, random_state=42) for lab in (0, 1)])

    rows = []
    for _, r in picked.iterrows():
        orig = r['item_raw']
        variants = {'original': orig, 'typos': typos(orig, rng), 'leetspeak': orig.translate(LEET),
                    'spaced letters': spaced(orig), 'mixed case + symbols': mixed(orig, rng)}
        for name, text in variants.items():
            rows.append(dict(kind='text', variant=name, item=text, label=int(r['Category']), source=r.get('source')))

    import sqlite3
    import filter_server as fs
    fs.main_domain('example.com')
    con = sqlite3.connect(os.path.join(PROJECT, 'domains.db'))
    top = [d for (d,) in con.execute("select domain from dataset where label = 0 and tranco_rank <= 2000 "
                                     "and domain = reg_domain order by tranco_rank") if d in fs._trusted]
    for d in top[:600]:
        rows.append(dict(kind='domain', variant='original (allowed)', item=d, label=0, source='tranco'))
    for kind, orig, v in lookalikes(top[:600], rng):
        rows.append(dict(kind='domain', variant=f'look-alike: {kind}', item=v, label=1, source=orig))
    rows = pd.DataFrame(rows)

    from normalize import normalize_text
    rows['item_normalized'] = [normalize_text(i) if k == 'text' else i for i, k in zip(rows['item'], rows['kind'])]
    summary = []
    for name, col in [(n, c) for n in names for c in ('item', 'item_normalized')]:
        path = os.path.join(run_dir, 'both', name)
        label = name if col == 'item' else f'{name} + normalize'
        if os.path.isdir(path):
            p, _ = transformer_scores(path, rows[col].tolist(), rows['kind'].tolist(), cfg)
            with open(os.path.join(path, 'filter_settings.json'), encoding='utf-8') as fh:
                thr = json.load(fh)['thresholds']
        else:
            p = classical_scores(os.path.join(run_dir, 'both'), name, rows[col].tolist(), rows['kind'].tolist())
            thr = {'domain': 0.5, 'text': 0.5}
        rows[label] = p
        blocked = p >= np.array([thr[k] for k in rows['kind']])
        for (kind, variant, lab), part in rows.groupby(['kind', 'variant', 'label']):
            summary.append(dict(model=label, kind=kind, variant=variant, label=lab, n=len(part),
                                blocked_share=round(float(blocked[part.index].mean()), 4)))
    rows.to_csv(os.path.join(out_dir, 'robustness_rows.csv'), index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, 'robustness.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(summary.pivot_table(index=['kind', 'label', 'variant'], columns='model', values='blocked_share'))


if __name__ == '__main__':
    main()
