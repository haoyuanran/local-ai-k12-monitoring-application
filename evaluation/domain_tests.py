"""Domain tests beyond the original test split, for each domain model and both domain modes.

Usage: python evaluation/domain_tests.py SPLIT.pkl RUN_DIR OUT_DIR [MODEL ...]

1. Subdomain test: unseen allowed domains (not in the run's train/validation rows, Tranco top 100k, not a hosting
   platform) and unseen blocked domains, each judged bare and with common subdomains added (docs., support., ...).
   A subdomain of an ordinary site belongs to the same owner, so the correct answer does not change.
2. School hosts (data/school_hosts.csv): real hosts students use for school; all should be allowed.
3. Depth-balanced unseen blocked domains (data/depth_balanced.csv): recall at depth 0, 1 and 2+.

Writes OUT_DIR/domain_tests.csv (one row per model, mode and test) and domain_tests_rows.csv (every prediction).
"""
import os
import pickle
import random
import sqlite3
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

SUBDOMAINS = ['docs', 'support', 'help', 'login', 'accounts', 'learn', 'mail', 'app', 'blog', 'news', 'en', 'm']


def subdomain_rows(split, n=600):
    import filter_server as fs
    fs.main_domain('example.com')          # loads the trusted list
    df = split['df']
    seen = set(df['item_raw'].to_numpy()[np.concatenate([g[p] for g in split['groups'].values() for p in ('train', 'val')])])
    con = sqlite3.connect(os.path.join(PROJECT, 'domains.db'))
    rng = random.Random(42)
    rows = []
    for label, where in ((0, "label = 0 and action != 'restrict' and tranco_rank <= 100000 and domain = reg_domain"),
                         (1, "label = 1 and domain = reg_domain")):
        pool = [d for (d,) in con.execute(f"select domain from dataset where {where} and coalesce(conflict, 0) = 0 "
                                          f"order by random() limit {n * 6}") if d not in seen]
        if label == 0:
            pool = [d for d in pool if d in fs._trusted]
        for d in pool[:n]:
            rows.append(dict(test='subdomain', variant='bare', domain=d, label=label))
            rows.append(dict(test='subdomain', variant='with subdomain', domain=f'{rng.choice(SUBDOMAINS)}.{d}', label=label))
    return pd.DataFrame(rows)


def main():
    split_path, run_dir, out_dir = sys.argv[1:4]
    names = sys.argv[4:] or ['DeBERTa-v3', 'ModernBERT', 'Logistic Regression']
    import filter_server as fs
    from score_models import transformer_scores, classical_scores
    os.makedirs(out_dir, exist_ok=True)
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    cfg = split['deberta_inputs']

    tests = [subdomain_rows(split)]
    school = pd.read_csv(os.path.join(HERE, 'data', 'school_hosts.csv'))
    tests.append(school.assign(test='school hosts', variant='depth ' + school['depth'].astype(str))[['test', 'variant', 'domain', 'label']])
    depth = pd.read_csv(os.path.join(HERE, 'data', 'depth_balanced.csv'))
    depth = depth[depth['label'] == 1]
    tests.append(depth.assign(test='unseen blocked by depth', variant='depth ' + depth['depth'].astype(str))[['test', 'variant', 'domain', 'label']])
    rows = pd.concat(tests, ignore_index=True)
    rows['main'] = [fs.main_domain(d) for d in rows['domain']]
    print(rows.groupby(['test', 'variant', 'label']).size())

    thresholds = {}
    for name in names:
        path = os.path.join(run_dir, 'both', name)
        for mode, col in (('full address', 'domain'), ('main domain', 'main')):
            items = rows[col].tolist()
            kinds = ['domain'] * len(items)
            if os.path.isdir(path):
                p, _ = transformer_scores(path, items, kinds, cfg)
                import json
                with open(os.path.join(path, 'filter_settings.json'), encoding='utf-8') as fh:
                    t = json.load(fh)['thresholds']['domain']
            else:
                p, t = classical_scores(os.path.join(run_dir, 'both'), name, items, kinds), 0.5
            thresholds[name] = t
            rows[f'{name}|{mode}'] = p
    rows.to_csv(os.path.join(out_dir, 'domain_tests_rows.csv'), index=False)

    summary = []
    for name in names:
        for mode in ('full address', 'main domain'):
            blocked = rows[f'{name}|{mode}'] >= thresholds[name]
            for (test, variant, label), part in rows.groupby(['test', 'variant', 'label']):
                summary.append(dict(model=name, mode=mode, test=test, variant=variant, label=label, n=len(part),
                                    blocked_share=round(float(blocked[part.index].mean()), 4)))
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, 'domain_tests.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(summary.pivot_table(index=['test', 'variant', 'label'], columns=['model', 'mode'], values='blocked_share'))


if __name__ == '__main__':
    main()
