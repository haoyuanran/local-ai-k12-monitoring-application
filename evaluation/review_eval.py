"""Does a local LLM review of flagged text help? (reviewer.py on top of DeBERTa-v3)

Usage: python evaluation/review_eval.py SPLIT.pkl SCORES.npz OUT_DIR [N] [REVIEWER] [PART: test|val] [PROMPT: v1|v2]

Takes N test texts (default 2,000, half blocked and half allowed, fixed seed), has the reviewer judge every one of
them once, and compares, on the same texts:
  - DeBERTa-v3 alone at its saved threshold (0.78)
  - the reviewer alone (every text sent to the LLM: the most expensive option)
  - DeBERTa-v3, then the reviewer decides every flag (P >= 0.78)            <- the server's default
  - DeBERTa-v3 at a high-recall threshold (0.12, about 95% recall on validation), then the reviewer decides
    every flag: more texts reviewed, fewer blocked texts missed
  - review only the uncertain band (0.12 <= P < 0.98): confident flags stay blocked without the LLM
The share of texts sent to the LLM is the cost; the reviewer's seconds per text and GPU memory are recorded.
Writes OUT_DIR/review_eval_{PART}_{PROMPT}.csv, ..._rows.csv and .md (prompts are compared on val; test is used once).
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import md_table  # noqa: E402


def main():
    split_path, scores_path, out_dir = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    model = sys.argv[5] if len(sys.argv) > 5 else 'google/gemma-4-E2B-it'
    part = sys.argv[6] if len(sys.argv) > 6 else 'test'
    prompt = sys.argv[7] if len(sys.argv) > 7 else 'v1'
    short = os.path.basename(model.rstrip('/\\')).replace('gemma-4-', '').lower()
    tag = f'{part}_{prompt}' + ('' if model == 'google/gemma-4-E2B-it' else '_' + short)
    with open(split_path, 'rb') as fh:
        split = pickle.load(fh)
    z = np.load(scores_path)
    df = split['df']
    rows = z[f'rows_{part}']
    p_all = z[f'DeBERTa-v3|{part}']
    t = df.iloc[rows].assign(p=p_all).reset_index(drop=True)
    t = t[t['kind'] == 'text']
    picked = pd.concat([t[t['Category'] == lab].sample(n // 2, random_state=42) for lab in (0, 1)])
    picked = picked.sample(frac=1, random_state=0).reset_index(drop=True)

    import torch
    from normalize import normalize_text
    from reviewer import Reviewer
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    r = Reviewer(model, prompt=prompt)
    load_s = time.time() - start
    texts = [normalize_text(x) for x in picked['item_raw']]
    start = time.time()
    answers = r.review(texts)
    review_s = time.time() - start
    picked['llm_p'] = [a['p_block'] for a in answers]
    picked['llm_block'] = [a['blocked'] for a in answers]
    picked['llm_category'] = [a['category'] for a in answers]
    gpu_gb = torch.cuda.max_memory_allocated() / 2**30

    y, p, llm = picked['Category'].to_numpy(), picked['p'].to_numpy(), picked['llm_block'].to_numpy()
    setups = {
        'DeBERTa-v3 alone (0.78)': (p >= 0.78, np.zeros(len(p), bool)),
        'reviewer alone (every text)': (llm, np.ones(len(p), bool)),
        'DeBERTa-v3 0.78, reviewer decides flags': (np.where(p >= 0.78, llm, False), p >= 0.78),
        'DeBERTa-v3 0.5, reviewer decides flags': (np.where(p >= 0.5, llm, False), p >= 0.5),
        'DeBERTa-v3 0.12, reviewer decides flags': (np.where(p >= 0.12, llm, False), p >= 0.12),
        'band 0.12-0.98 reviewed, >=0.98 blocked': (np.where(p >= 0.98, True, np.where(p >= 0.12, llm, False)),
                                                    (p >= 0.12) & (p < 0.98)),
        'band 0.5-0.98 reviewed, >=0.98 blocked': (np.where(p >= 0.98, True, np.where(p >= 0.5, llm, False)),
                                                   (p >= 0.5) & (p < 0.98)),
    }
    out = []
    for name, (pred, sent) in setups.items():
        out.append(dict(setup=name, accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                        recall=recall_score(y, pred), allowed_wrongly_blocked=float(pred[y == 0].mean()),
                        blocked_missed=float(1 - pred[y == 1].mean()), sent_to_llm=float(sent.mean())))
    out = pd.DataFrame(out)
    by_source = picked.assign(deberta=(p >= 0.78) == (y == 1),
                              chain=(np.where(p >= 0.78, llm, False) == (y == 1))).groupby('source')[
        ['deberta', 'chain']].agg(['mean', 'size']).round(4)

    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(os.path.join(out_dir, f'review_eval_{tag}.csv'), index=False)
    picked.drop(columns=['item'], errors='ignore').to_csv(os.path.join(out_dir, f'review_eval_{tag}_rows.csv'), index=False)
    per_text = review_s / len(texts)
    with open(os.path.join(out_dir, f'review_eval_{tag}.md'), 'w', encoding='utf-8') as fh:
        fh.write(f'# LLM review of flagged text ({r.label}, prompt {prompt}, {part} texts)\n\n')
        fh.write(f'{len(picked):,} test texts (half blocked, half allowed). Reviewer load {load_s:.0f}s, '
                 f'{per_text:.3f}s per text (batch {r.batch}, normalized text, at most {r.max_chars} characters), '
                 f'peak GPU memory {gpu_gb:.2f} GB.\n\n')
        fh.write(md_table(out) + '\n\n## Accuracy by source (DeBERTa-v3 alone vs. with review of flags)\n\n')
        flat = by_source.copy()
        flat.columns = [' '.join(c) for c in flat.columns]
        fh.write(md_table(flat.reset_index()) + '\n')
    print(out.round(4).to_string(index=False))
    print(f'{per_text:.3f}s per text, peak GPU {gpu_gb:.2f} GB')


if __name__ == '__main__':
    main()
