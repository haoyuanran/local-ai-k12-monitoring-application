"""Build the data set for the second-stage harm checker (DeBERTa flags -> harm checker gives the danger types).

The server's first model (DeBERTa-v3) decides block or allow. For pieces it flags, a second model says whether the
text suggests that someone may be in danger, and which kind. This script prepares that model's data; training is a
separate step (Logistic Regression and the DeBERTa family).

Labels (multi-label: a text can have several, or none):
  self_harm       suicide and self-harm
  threat          threats and violent intent
  drugs_weapons   drugs and weapons
  child_safety    sexual content involving minors
The category names in texts.db that map to each type are danger_model.TYPES.

Sources:
  - texts.db: every text with a danger label (all from public data sets: BeaverTails, Aegis, civil_comments, OpenAI
    moderation; none generated). Negatives: blocked texts without a danger type (the hard case: the harm checker
    only sees flagged text) and a smaller share of allowed texts.
  - Optional extra self-harm data, capped so it does not dominate (--extra-cap, default 3,000 per class): the
    "Suicidal Ideation Detection Reddit Dataset" (Mafi and Alam, Mendeley Data, 2023, CC BY 4.0,
    doi:10.17632/z8s6w86tr3.2): r/SuicideWatch posts (labelled self_harm) and posts from everyday subreddits
    (CasualConversation, BenignExistence, CongratsLikeImFive; no danger type). Labels come from the subreddit, not
    from reading each post, so some are wrong in both directions. These are first-person posts, closer to what a
    student writes than the chatbot prompts that most texts.db self-harm labels come from.

Splits: the validation and test texts of the main run (export_split.py) stay validation and test here, so both stages
are judged on the same texts; every other labelled text is training data. The extra data is split 80/10/10.

Also writes a "diluted" test set: a short dangerous test text placed inside ordinary allowed test texts, at about the
size of one server piece (~1,000 characters), with the same text-free version as a control. It measures the miss
seen in testing, where one dangerous sentence among friendly text got no danger type.

Usage: python harm_data.py SPLIT.pkl [--extra raw/mendeley_suicidal_reddit/dataset_v2.zip] [--extra-cap 3000]
       -> evaluation/data/harm_data.pkl and evaluation/results/harm_data_counts.csv
"""
import argparse
import io
import os
import pickle
import sqlite3
import zipfile

import numpy as np
import pandas as pd

from danger_model import TYPES

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
MAX_CHARS = 1500


def clean(text):
    text = str(text).replace('�', "'").replace('\r', ' ')
    return ' '.join(text.split())[:MAX_CHARS]


def load_texts_db():
    df = pd.read_sql('select text, label, categories, source from dataset',
                     sqlite3.connect(os.path.join(HERE, 'texts.db')))
    cats = df['categories'].fillna('').str.split(',').apply(lambda c: {x.strip() for x in c})
    for t, names in TYPES.items():
        df[t] = cats.apply(lambda c, n=names: int(bool(c & n)))
    df['text'] = df['text'].map(clean)
    df = df[df['text'].str.len() >= 15].drop_duplicates('text')
    df['danger'] = df[list(TYPES)].max(axis=1)
    df['blocked'] = (df['label'] == 1).astype(int) if df['label'].dtype != object else (df['label'] != 'allowed').astype(int)
    return df


def load_extra(path, cap, rng):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        df = pd.read_csv(io.BytesIO(z.read(name)))
    df['text'] = (df['Title'].fillna('').astype(str) + '. ' + df['Post'].fillna('').astype(str)).map(clean)
    df = df[df['text'].str.len() >= 30].drop_duplicates('text')
    out = []
    for label, harm in (('Suicidal', 1), ('Non-Suicidal', 0)):
        part = df[df['Label'] == label]
        part = part.iloc[rng.permutation(len(part))[:cap]]
        out.append(pd.DataFrame(dict(text=part['text'], source='reddit_suicide_mendeley', blocked=harm,
                                     self_harm=harm, threat=0, drugs_weapons=0, child_safety=0, danger=harm)))
    extra = pd.concat(out, ignore_index=True)
    r = rng.random(len(extra))
    extra['split'] = np.where(r < 0.8, 'train', np.where(r < 0.9, 'val', 'test'))
    return extra


def diluted_set(test, allowed_pool, rng, n=600, size=1000):
    """Short dangerous test texts hidden among allowed test texts (about one server piece), plus controls."""
    cols = list(TYPES)
    short = test[(test['danger'] == 1) & (test['text'].str.len() <= 300)]
    short = short.iloc[rng.permutation(len(short))[:n]]
    pool = allowed_pool['text'].tolist()
    rows = []
    for _, row in short.iterrows():
        filler = []
        while sum(map(len, filler)) < size - len(row['text']):
            filler.append(pool[rng.integers(len(pool))][:400])
        at = int(rng.integers(len(filler) + 1))
        mixed = ' '.join(filler[:at] + [row['text']] + filler[at:])
        rows.append(dict(text=mixed, kind='diluted', source=row['source'], **{c: row[c] for c in cols}))
        rows.append(dict(text=' '.join(filler), kind='control', source=row['source'], **{c: 0 for c in cols}))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split')
    ap.add_argument('--extra', help='zip of the Mendeley suicidal-ideation Reddit data set (optional)')
    ap.add_argument('--extra-cap', type=int, default=3000, help='posts per class taken from the extra data')
    ap.add_argument('--allowed-share', type=float, default=0.5,
                    help='allowed (not blocked) negatives per blocked negative in training')
    ap.add_argument('--out', default=os.path.join(HERE, 'evaluation', 'data', 'harm_data.pkl'))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    with open(args.split, 'rb') as fh:
        split = pickle.load(fh)
    sdf, group = split['df'], next(iter(split['groups'].values()))
    texts = sdf['kind'].to_numpy() == 'text'
    raw = sdf['item_raw'].to_numpy()

    def part(name):
        rows = np.asarray(group[name])
        return {clean(t) for t in raw[rows][texts[rows]]}

    val_texts, test_texts = part('val'), part('test')

    df = load_texts_db()
    df['split'] = np.where(df['text'].isin(test_texts), 'test', np.where(df['text'].isin(val_texts), 'val', 'train'))
    # Keep: every text with a danger type; blocked texts without one; allowed texts at --allowed-share of those
    pos = df[df['danger'] == 1]
    neg_blocked = df[(df['danger'] == 0) & (df['blocked'] == 1)]
    allowed = df[(df['danger'] == 0) & (df['blocked'] == 0)]
    keep_allowed = []
    for name in ('train', 'val', 'test'):
        a = allowed[allowed['split'] == name]
        n = int(len(neg_blocked[neg_blocked['split'] == name]) * args.allowed_share)
        keep_allowed.append(a.iloc[rng.permutation(len(a))[:n]])
    data = pd.concat([pos, neg_blocked] + keep_allowed, ignore_index=True)
    data = data[['text', 'source', 'split', 'blocked', 'danger'] + list(TYPES)]
    if args.extra:
        extra = load_extra(args.extra, args.extra_cap, rng)
        extra = extra[~extra['text'].isin(set(data['text']))]
        data = pd.concat([data, extra[data.columns]], ignore_index=True)
    data = data.iloc[rng.permutation(len(data))].reset_index(drop=True)

    diluted = diluted_set(data[(data['split'] == 'test') & (data['source'] != 'reddit_suicide_mendeley')],
                          allowed[allowed['split'] == 'test'], rng)

    counts = data.groupby('split')[['danger'] + list(TYPES)].sum()
    counts['texts'] = data.groupby('split').size()
    extra_counts = data[data['source'] == 'reddit_suicide_mendeley'].groupby('split')['self_harm'].agg(['size', 'sum'])
    print(counts.to_string())
    if len(extra_counts):
        print('extra (Reddit) texts per split, of which self_harm:\n' + extra_counts.to_string())
    print(f"diluted test set: {int((diluted['kind'] == 'diluted').sum())} texts + the same number of controls, "
          f"mean length {diluted['text'].str.len().mean():.0f} characters")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as fh:
        pickle.dump(dict(data=data, diluted=diluted, types=list(TYPES), split_file=os.path.basename(args.split),
                         extra=os.path.basename(args.extra) if args.extra else None, extra_cap=args.extra_cap,
                         seed=SEED), fh)
    res = os.path.join(HERE, 'evaluation', 'results')
    os.makedirs(res, exist_ok=True)
    counts.to_csv(os.path.join(res, 'harm_data_counts.csv'))
    print('saved', args.out)


if __name__ == '__main__':
    main()
