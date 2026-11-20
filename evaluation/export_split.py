"""Re-create a training run's exact data split and save it, so models can be tuned and tested without retraining.

Usage: python evaluation/export_split.py RUN_NOTEBOOK.ipynb OUT.pkl
RUN_NOTEBOOK is the executed notebook of the run (its settings cell is used, e.g.
archive/notebooks/2026-11-12_shared_65k.ipynb). The current main notebook's data cells are executed up to the
training cell, then the rows are saved with the same validation split the transformers used for choosing their
epoch and threshold (10% of the training rows, after the same seeded shuffle).
"""
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def main():
    run_nb, out = sys.argv[1:3]
    os.chdir(PROJECT)
    text = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    main_nb = json.load(open('ml-for-k12-content-filtering.ipynb', encoding='utf-8'))
    run = json.load(open(run_nb, encoding='utf-8'))
    settings = next(text(c) for c in run['cells'] if c['cell_type'] == 'code' and text(c).startswith('TRAINING_MODE = '))

    ns = {'display': lambda *a, **k: None, '__name__': '__export__'}
    for cell in main_nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        src = text(cell)
        if src.startswith('# Install any missing packages'):
            continue
        if src.startswith('TRAINING_MODE = '):
            src = settings
        if "# Folder for this run's saved models" in src:   # the training cell: keep only its definitions
            exec(src[:src.index("# Folder for this run's saved models")], ns)
            break
        src = '\n'.join(line for line in src.splitlines() if not line.strip().startswith(('%', '!')))
        exec(src, ns)

    df, groups, seed = ns['df'], ns['groups'], ns['SEED']
    np = ns['np']
    saved = dict(settings=settings, groups={})
    for name, group in groups.items():
        train_idx = group['train_idx']
        order = np.random.default_rng(seed).permutation(len(train_idx))   # as in train_models()
        tr_rows, val_rows = ns['split_validation'](train_idx[order])
        saved['groups'][name] = dict(kinds=group['kinds'], train=tr_rows, val=val_rows, test=group['test_idx'])
        print(f"{name}: {len(tr_rows):,} train, {len(val_rows):,} validation, {len(group['test_idx']):,} test")
    keep = [c for c in ('kind', 'item', 'item_raw', 'Category', 'source', 'categories', 'group', 'tranco_rank',
                        'generated', 'split') if c in df.columns]
    saved['df'] = df[keep].copy()
    saved['deberta_inputs'] = {'split_domains': ns.get('DEBERTA_SPLIT_DOMAINS'), 'kind_prefix': ns.get('DEBERTA_KIND_PREFIX'),
                               'max_len': ns.get('DEBERTA_MAX_LEN')}
    with open(out, 'wb') as fh:
        pickle.dump(saved, fh)
    print('saved', out, 'columns', keep)


if __name__ == '__main__':
    main()
