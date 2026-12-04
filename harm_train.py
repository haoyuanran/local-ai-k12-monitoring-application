"""Train and evaluate the second-stage harm checker (DeBERTa flags a piece -> the harm checker gives the danger types).

Data: evaluation/data/harm_data.pkl from harm_data.py. Four yes/no outputs per text (multi-label): self_harm, threat,
drugs_weapons, child_safety. Models: Logistic Regression (TF-IDF words + characters, one per type, as in
danger_model.py) and the DeBERTa family (DeBERTa-v3, ModernBERT, DeBERTa-v3-large), fine-tuned with one sigmoid
output per type.

Everything is chosen on validation; the test set is only read by --evaluate, once per chosen setup:
  - transformers: the epoch with the best mean average precision over the four types on validation is kept;
  - threshold per type: the one with the best F2 on validation (recall counts twice as much as precision: a
    counselor reviews every alert, a missed one is worse than a false alarm);
  - scoring mode: 'whole' scores the text as one piece; 'windows' splits it into sentence windows of at most 300
    characters and takes the highest score per type, so one dangerous sentence is not drowned out by the text
    around it. Both are measured on validation and on a diluted validation set (built here the same way
    harm_data.py builds the diluted test set: short dangerous validation texts inside ordinary validation texts).

Usage:
  python harm_train.py [--models lr,deberta-v3,modernbert,deberta-v3-large] [--limit N] [--epochs N]
      -> models/harm/<model>/ (weights, gitignored; meta.json with thresholds and validation results)
         evaluation/results/harm_val_<model>.csv
  python harm_train.py --models deberta-v3 --seed 7 --tag deberta-v3-seed7       (a second random start)
  python harm_train.py --models deberta-v3-large --epochs 1 --init deberta-v3-large --tag deberta-v3-large-e2
      (one more epoch from a saved run, with a new warm-up and decay; kept only if validation improves)
  python harm_train.py --evaluate deberta-v3 --mode windows [--evaluate current]
      -> evaluation/results/harm_test_<model>_<mode>.csv: test set and diluted test set, once
      ('current' = the danger classifier the server uses now, models/danger/danger_lr.joblib, at its 0.7 threshold)
--limit N trains on N texts (and N/5 validation texts) to check the script quickly; such runs go to models/harm_check/.
All results are from an RTX 3070 (undervolted, memory clock +200 MHz).
"""
import argparse
import json
import math
import os
import pickle
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score

from harm_data import diluted_set

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'evaluation', 'data', 'harm_data.pkl')
RESULTS = os.path.join(HERE, 'evaluation', 'results')
SEED = 42
MAX_LEN = 256          # tokens per text (texts are at most 1,500 characters; most are far shorter)
WINDOW_CHARS = 300
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)

# name: (Hugging Face id, epochs, learning rate, batch size, gradient accumulation, checkpointing, 8-bit AdamW)
# Settings follow the main notebook; fewer epochs because the data is larger (134k texts instead of 25k).
TRANSFORMERS = {
    'deberta-v3': ('microsoft/deberta-v3-base', 2, 2e-5, 8, 2, False, False),
    'modernbert': ('answerdotai/ModernBERT-base', 2, 5e-5, 8, 2, False, False),
    'deberta-v3-large': ('microsoft/deberta-v3-large', 1, 1e-5, 4, 4, True, True),
}


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


# ---------- sentence windows ----------
SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


def windows(text, size=WINDOW_CHARS):
    """Whole sentences packed into windows of at most `size` characters; longer sentences are cut."""
    out, cur = [], ''
    for s in (x.strip() for x in SENTENCE_END.split(text)):
        if not s:
            continue
        if len(s) > size:
            if cur:
                out.append(cur)
                cur = ''
            out += [s[i:i + size] for i in range(0, len(s), size)]
        elif cur and len(cur) + 1 + len(s) > size:
            out.append(cur)
            cur = s
        else:
            cur = f'{cur} {s}'.strip()
    if cur:
        out.append(cur)
    return out or [text[:size]]


def score(predict, texts, mode):
    """Probabilities (texts x types). 'windows': the highest score per type over the text's windows."""
    texts = list(texts)
    if mode == 'whole':
        return predict(texts)
    parts, owner = [], []
    for i, t in enumerate(texts):
        w = windows(t)
        parts += w
        owner += [i] * len(w)
    p = predict(parts)
    out = np.zeros((len(texts), p.shape[1]), dtype=np.float32)
    np.maximum.at(out, np.asarray(owner), p)
    return out


# ---------- metrics ----------
def choose_thresholds(y, p, types):
    """Per type: the threshold with the best F2 on validation."""
    out = {}
    for j, t in enumerate(types):
        if not y[:, j].any():
            out[t] = 0.5
            continue
        f2 = [fbeta_score(y[:, j], p[:, j] >= c, beta=2, zero_division=0) for c in GRID]
        out[t] = float(GRID[int(np.argmax(f2))])
    return out


def metrics(y, p, thr, types, part):
    rows = []
    cut = np.array([thr[t] for t in types])
    pred = p >= cut
    for j, t in enumerate(types):
        has = bool(y[:, j].any())
        rows.append(dict(part=part, type=t, positives=int(y[:, j].sum()), threshold=thr[t],
                         ap=round(average_precision_score(y[:, j], p[:, j]), 4) if has else np.nan,
                         precision=round(precision_score(y[:, j], pred[:, j], zero_division=0), 4),
                         recall=round(recall_score(y[:, j], pred[:, j], zero_division=0), 4) if has else np.nan,
                         flagged=int(pred[:, j].sum())))
    ya, pa = y.max(1), pred.any(1)
    rows.append(dict(part=part, type='any danger', positives=int(ya.sum()), threshold=np.nan, ap=np.nan,
                     precision=round(precision_score(ya, pa, zero_division=0), 4),
                     recall=round(recall_score(ya, pa, zero_division=0), 4), flagged=int(pa.sum())))
    return rows


def diluted_metrics(df, p, thr, types, part):
    """Diluted texts: share given a danger type at all, and the right one; controls: share given any type."""
    cut = np.array([thr[t] for t in types])
    pred = p >= cut
    y = df[types].to_numpy()
    d = (df['kind'] == 'diluted').to_numpy()
    right = (pred & (y == 1)).any(1)
    return [dict(part=part, type='diluted: any type', positives=int(d.sum()), recall=round(pred[d].any(1).mean(), 4)),
            dict(part=part, type='diluted: right type', positives=int(d.sum()), recall=round(right[d].mean(), 4)),
            dict(part=part, type='controls: false alarm', positives=int((~d).sum()),
                 recall=round(pred[~d].any(1).mean(), 4))]


def mean_ap(y, p):
    return float(np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if y[:, j].any()]))


# ---------- Logistic Regression ----------
def train_lr(train, types):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vecs = [TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=200_000, ngram_range=(1, 2), dtype=np.float32),
            TfidfVectorizer(sublinear_tf=True, min_df=5, max_features=200_000, analyzer='char_wb', ngram_range=(3, 5),
                            dtype=np.float32)]
    for v in vecs:
        v.fit(train['text'])
    X = hstack([v.transform(train['text']) for v in vecs]).tocsr()
    clfs = {}
    for t in types:
        log('  LR for', t)
        clfs[t] = LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced').fit(X, train[t])
    return dict(vectorizers=vecs, models=clfs)


def lr_predictor(bundle, types):
    from scipy.sparse import hstack

    def predict(texts):
        X = hstack([v.transform(texts) for v in bundle['vectorizers']]).tocsr()
        return np.stack([bundle['models'][t].predict_proba(X)[:, 1] for t in types], 1).astype(np.float32)
    return predict


# ---------- transformers ----------
def batches_by_length(lengths, batch_size, rng, shuffle=True):
    """Batches of similar length (less padding): sort within chunks of 50 batches, then shuffle the batches."""
    idx = rng.permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    chunk = batch_size * 50
    out = []
    for i in range(0, len(idx), chunk):
        part = idx[i:i + chunk]
        part = part[np.argsort([lengths[k] for k in part], kind='stable')]
        out += [part[j:j + batch_size] for j in range(0, len(part), batch_size)]
    if shuffle:
        out = [out[k] for k in rng.permutation(len(out))]
    return out


def transformer_predictor(model, tokenizer, device, batch_size=32):
    import torch

    def predict(texts):
        model.eval()
        enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN)
        ids = enc['input_ids']
        order = np.argsort([len(x) for x in ids])
        out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            for i in range(0, len(order), batch_size):
                rows = order[i:i + batch_size]
                batch = tokenizer.pad({k: [enc[k][r] for r in rows] for k in enc}, return_tensors='pt').to(device)
                out[rows] = torch.sigmoid(model(**batch).logits.float()).cpu().numpy()
        return out
    return predict


def train_transformer(name, train, val, types, out_dir, epochs=None, seed=SEED, init=None):
    """init: folder of an earlier run of this model to continue from (more epochs, with a new warm-up and decay)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    model_id, n_epochs, lr, bs, accum, checkpointing, adam8 = TRANSFORMERS[name]
    n_epochs = epochs or n_epochs
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(init or model_id)
    # float32 weights (bf16 autocast for speed): training half-precision weights makes AdamW produce NaNs
    model = AutoModelForSequenceClassification.from_pretrained(
        init or model_id, num_labels=len(types), problem_type='multi_label_classification').float().to(device)
    if checkpointing:
        model.gradient_checkpointing_enable()
    if adam8:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    enc = tokenizer(train['text'].tolist(), truncation=True, max_length=MAX_LEN)
    lengths = [len(x) for x in enc['input_ids']]
    y = torch.tensor(train[types].to_numpy(), dtype=torch.float32)
    # Rare types (child safety: under 1% of texts) get a larger weight on their positives, capped at 10
    pos = y.sum(0).clamp(min=1)
    pos_weight = torch.sqrt((len(y) - pos) / pos).clamp(max=10).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    rng = np.random.default_rng(seed)
    steps = n_epochs * math.ceil(len(y) / bs / accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    log(f'{name}: {len(y):,} texts, {n_epochs} epochs, {steps:,} updates, pos_weight '
        f'{[round(x, 2) for x in pos_weight.tolist()]}')

    predict = transformer_predictor(model, tokenizer, device)
    yv = val[types].to_numpy()
    best, history, t0 = -1.0, [], time.time()
    if init:   # the extra epochs must beat the model they start from, or that model is kept
        best = mean_ap(yv, predict(val['text'].tolist()))
        history.append(dict(epoch=0, val_mean_ap=round(best, 4), minutes=0.0))
        log(f'  starting point ({init}): validation mean AP {best:.4f}')
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    for epoch in range(1, n_epochs + 1):
        model.train()
        batches = batches_by_length(lengths, bs, rng)
        for b, rows in enumerate(batches, 1):
            batch = tokenizer.pad({k: [enc[k][r] for r in rows] for k in enc}, return_tensors='pt').to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y[rows].to(device)) / accum
            loss.backward()
            if b % accum == 0 or b == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if b % 500 == 0 or b == len(batches):
                done = (epoch - 1) * len(batches) + b
                left = (time.time() - t0) / done * (n_epochs * len(batches) - done)
                log(f'  epoch {epoch} batch {b:,}/{len(batches):,} loss {loss.item() * accum:.4f} '
                    f'(about {left / 60:.0f} min left)')
            if not math.isfinite(loss.item()):
                raise RuntimeError('loss is not finite')
        pv = predict(val['text'].tolist())
        m = mean_ap(yv, pv)
        history.append(dict(epoch=epoch, val_mean_ap=round(m, 4), minutes=round((time.time() - t0) / 60, 1)))
        log(f'  epoch {epoch}: validation mean AP {m:.4f}')
        if m > best:
            best = m
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    train_seconds = time.time() - t0
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).float().to(device)
    return transformer_predictor(model, tokenizer, device), dict(model_id=model_id, epochs=n_epochs, lr=lr,
                                                                 batch=bs * accum, history=history, seed=seed,
                                                                 continued_from=init,
                                                                 train_seconds=round(train_seconds))


def load_predictor(name, types):
    if name == 'current':
        import joblib
        b = joblib.load(os.path.join(HERE, 'models', 'danger', 'danger_lr.joblib'))
        return lr_predictor(dict(vectorizers=b['vectorizers'], models=b['models']), types), {t: 0.7 for t in types}
    d = os.path.join(HERE, 'models', 'harm', name)
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    if name == 'lr':
        import joblib
        return lr_predictor(joblib.load(os.path.join(d, 'lr.joblib')), types), meta
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AutoModelForSequenceClassification.from_pretrained(d).float().to(device)
    return transformer_predictor(model, AutoTokenizer.from_pretrained(d), device), meta


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--models', default='lr,deberta-v3,modernbert,deberta-v3-large')
    ap.add_argument('--limit', type=int, help='quick check: train on this many texts')
    ap.add_argument('--epochs', type=int, help='override the epochs of every transformer')
    ap.add_argument('--evaluate', action='append', help='model to evaluate on the test sets (repeatable)')
    ap.add_argument('--mode', choices=['whole', 'windows'], help='scoring mode for --evaluate (chosen on validation)')
    ap.add_argument('--seed', type=int, default=SEED, help='random start of a transformer (weights of the new layer, '
                    'order of the texts); the data and the validation sets stay the same')
    ap.add_argument('--init', help='continue from this saved run (models/harm/NAME) instead of the pretrained model')
    ap.add_argument('--tag', help='save under this name instead of the model name, e.g. deberta-v3-seed7')
    args = ap.parse_args()

    with open(args.data, 'rb') as fh:
        saved = pickle.load(fh)
    data, types = saved['data'], saved['types']
    rng = np.random.default_rng(SEED)
    train, val, test = (data[data['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test'))
    os.makedirs(RESULTS, exist_ok=True)

    if args.evaluate:
        assert args.mode, '--evaluate needs --mode (the one chosen on validation)'
        for name in args.evaluate:
            predict, meta = load_predictor(name, types)
            thr = meta if name == 'current' else meta['thresholds'][args.mode]
            rows = metrics(test[types].to_numpy(), score(predict, test['text'], args.mode), thr, types, 'test')
            dil = saved['diluted']
            rows += diluted_metrics(dil, score(predict, dil['text'], args.mode), thr, types, 'diluted test')
            out = pd.DataFrame(rows)
            path = os.path.join(RESULTS, f'harm_test_{name}_{args.mode}.csv')
            out.to_csv(path, index=False)
            print(f'\n{name}, {args.mode}:\n' + out.to_string(index=False))
            log('saved', path)
        return

    # Diluted validation set: short dangerous validation texts inside ordinary (allowed) validation texts
    val_pool = val[(val['blocked'] == 0) & (val['danger'] == 0) & (val['source'] != 'reddit_suicide_mendeley')]
    val_short = val[val['source'] != 'reddit_suicide_mendeley']
    dil_val = diluted_set(val_short, val_pool, np.random.default_rng(SEED), n=300)

    out_root = os.path.join(HERE, 'models', 'harm_check' if args.limit else 'harm')
    if args.limit:
        train = train.iloc[rng.permutation(len(train))[:args.limit]].reset_index(drop=True)
        val = val.iloc[rng.permutation(len(val))[:max(200, args.limit // 5)]].reset_index(drop=True)
        dil_val = dil_val.iloc[:100]
    log(f'{len(train):,} training texts, {len(val):,} validation texts, {len(dil_val)} diluted validation texts; '
        f'training positives {dict(train[types].sum())}')

    names = args.models.split(',')
    assert not (args.tag or args.init) or len(names) == 1, '--tag and --init are for one model at a time'
    for name in names:
        tag = args.tag or name
        out_dir = os.path.join(out_root, tag)
        os.makedirs(out_dir, exist_ok=True)
        log(f'=== {tag}')
        if name == 'lr':
            import joblib
            t0 = time.time()
            bundle = train_lr(train, types)
            info = dict(model_id='TF-IDF words (1-2) + characters (3-5), Logistic Regression C=4, balanced',
                        train_seconds=round(time.time() - t0))
            joblib.dump(bundle, os.path.join(out_dir, 'lr.joblib'), compress=3)
            predict = lr_predictor(bundle, types)
        else:
            init = os.path.join(out_root, args.init) if args.init else None
            predict, info = train_transformer(name, train, val, types, out_dir, args.epochs, args.seed, init)

        yv = val[types].to_numpy()
        thresholds, rows = {}, []
        for mode in ('whole', 'windows'):
            t0 = time.time()
            pv = score(predict, val['text'], mode)
            speed = len(val) / (time.time() - t0)
            thresholds[mode] = choose_thresholds(yv, pv, types)
            rows += [dict(r, mode=mode) for r in metrics(yv, pv, thresholds[mode], types, 'validation')]
            rows += [dict(r, mode=mode) for r in diluted_metrics(dil_val, score(predict, dil_val['text'], mode),
                                                                  thresholds[mode], types, 'diluted validation')]
            rows.append(dict(part='validation', type='texts per second', mode=mode, recall=round(speed, 1)))
        res = pd.DataFrame(rows)
        meta = dict(name=tag, model=name, thresholds=thresholds, data=os.path.basename(args.data), limit=args.limit,
                    train_texts=len(train), types=types, window_chars=WINDOW_CHARS, max_len=MAX_LEN,
                    gpu='RTX 3070, undervolted, memory clock +200 MHz', **info)
        json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8'), indent=1)
        path = os.path.join(out_dir if args.limit else RESULTS, f'harm_val_{tag}.csv')
        res.to_csv(path, index=False)
        print(res.to_string(index=False))
        log('saved', out_dir, 'and', path)


if __name__ == '__main__':
    main()
