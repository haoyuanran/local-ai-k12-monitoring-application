"""Tune the saved models without retraining: thresholds, ensembles and calibration.

Usage: python evaluation/tune_thresholds.py SCORES.npz SPLIT.pkl OUT_DIR

Everything is chosen on the validation rows and reported on the test rows. For each model and each ensemble
(average of blocked probabilities), per dataset:
  - ROC AUC, and accuracy/precision/recall at the threshold saved with the model (or 0.5)
  - operating points chosen on validation: best accuracy, and the lowest threshold reaching 90% / 95% blocked
    precision; plus "high recall" points (95% and 98% recall) for use in front of an LLM review step
  - expected calibration error (ECE) before and after temperature scaling fitted on validation
Writes OUT_DIR/tuning.csv and OUT_DIR/tuning_log.md.
"""
import itertools
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import md_table  # noqa: E402


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def fit_temperature(y, p):
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    best = min(np.exp(np.linspace(np.log(0.2), np.log(5), 200)),
               key=lambda t: -np.mean(y * np.log(1 / (1 + np.exp(-logit / t)) + 1e-9)
                                      + (1 - y) * np.log(1 - 1 / (1 + np.exp(-logit / t)) + 1e-9)))
    return best


def scaled(p, t):
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return 1 / (1 + np.exp(-logit / t))


def operating_points(y, p):
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    acc = np.array([accuracy_score(y, p >= c) for c in grid])
    prec = np.array([precision_score(y, p >= c, zero_division=0) for c in grid])
    rec = np.array([recall_score(y, p >= c, zero_division=0) for c in grid])
    points = {'best accuracy': grid[int(np.argmax(acc))]}
    for target in (0.90, 0.95):
        ok = np.flatnonzero(prec >= target)
        points[f'precision {target:.0%}'] = grid[ok[0]] if len(ok) else np.nan
    for target in (0.95, 0.98):
        ok = np.flatnonzero(rec >= target)
        points[f'recall {target:.0%}'] = grid[ok[-1]] if len(ok) else np.nan
    return points


def main():
    scores_path, split_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    s = np.load(scores_path)
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    df = split['df']
    y = {part: df['Category'].to_numpy()[s[f'rows_{part}']] for part in ('val', 'test')}
    kinds = {part: df['kind'].to_numpy()[s[f'rows_{part}']] for part in ('val', 'test')}
    models = sorted({k.split('|')[0] for k in s.files if '|' in k and not k.endswith('seconds')})
    saved_thr = {'DeBERTa-v3': {'domain': 0.84, 'text': 0.78}, 'ModernBERT': {'domain': 0.58, 'text': 0.58}}

    scores = {m: {part: s[f'{m}|{part}'] for part in ('val', 'test')} for m in models}
    for r in range(2, len(models) + 1):            # ensembles: average of blocked probabilities
        for combo in itertools.combinations(models, r):
            scores[' + '.join(combo)] = {part: np.mean([s[f'{m}|{part}'] for m in combo], axis=0) for part in ('val', 'test')}

    rows, log = [], ['# Tuning without retraining (chosen on validation, reported on test)\n']
    for name, sc in scores.items():
        for kind in ('domain', 'text'):
            mv, mt_ = kinds['val'] == kind, kinds['test'] == kind
            yv, pv, yt, pt = y['val'][mv], sc['val'][mv], y['test'][mt_], sc['test'][mt_]
            temp = fit_temperature(yv, pv)
            base = dict(model=name, dataset=kind, test_auc=roc_auc_score(yt, pt),
                        ece_before=ece(yt, pt), ece_after=ece(yt, scaled(pt, temp)), temperature=temp)
            points = {'saved': saved_thr.get(name, {}).get(kind, 0.5), **operating_points(yv, pv)}
            for point, thr in points.items():
                if np.isnan(thr):
                    continue
                pred = pt >= thr
                rows.append(dict(base, operating_point=point, threshold=thr,
                                 accuracy=accuracy_score(yt, pred), precision=precision_score(yt, pred, zero_division=0),
                                 recall=recall_score(yt, pred, zero_division=0),
                                 flagged_share=float(pred.mean())))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(out_dir, 'tuning.csv'), index=False)

    for kind in ('domain', 'text'):
        part = out[(out['dataset'] == kind) & (out['operating_point'] == 'best accuracy')].sort_values('accuracy', ascending=False)
        log.append(f'\n## {kind}: best accuracy point per model/ensemble\n')
        log.append(md_table(part[['model', 'threshold', 'accuracy', 'precision', 'recall', 'test_auc', 'ece_before', 'ece_after']]))
    with open(os.path.join(out_dir, 'tuning_log.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
