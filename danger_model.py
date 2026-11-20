"""Train the small "danger type" classifier used for reports (filter_server.py --reports).

DeBERTa only says block/allow. For reports the server also needs to know whether a blocked piece of text suggests
that someone may be in danger. This trains one Logistic Regression per danger type on the labeled texts in texts.db
(word and character n-grams, CPU only, a few minutes):

  self_harm       suicide and self-harm               (BeaverTails/Aegis/OpenAI moderation self-harm labels)
  threat          threats and violent intent          (threat labels, Aegis Violence, OpenAI violence, terrorism)
  drugs_weapons   drugs and weapons                   (BeaverTails merges the two into one label)
  child_safety    sexual content involving minors      (Aegis "Sexual (minor)", child abuse, OpenAI S3)

The test texts of the given run (export_split.py) are left out of training and used to measure each type.
Usage: python danger_model.py [SPLIT.pkl]   ->   models/danger/danger_lr.joblib and models/danger/metrics.csv
"""
import os
import pickle
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from scipy.sparse import hstack

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'models', 'danger')
TYPES = {
    'self_harm': {'self_harm', 'Suicide and Self Harm', 'SH'},
    'threat': {'threat', 'Threat', 'Violence', 'V', 'V2', 'terrorism'},
    'drugs_weapons': {'drug_abuse', 'weapons', 'banned_substance', 'Controlled/Regulated Substances',
                      'Guns and Illegal Weapons'},
    'child_safety': {'Sexual (minor)', 'child_abuse', 'S3'},
}
LABELS = {'self_harm': 'Self-harm or suicide', 'threat': 'Threat or violent intent',
          'drugs_weapons': 'Drugs or weapons', 'child_safety': 'Sexual content involving minors'}


def featurize(vecs, texts):
    return hstack([v.transform(texts) for v in vecs]).tocsr()


def main():
    con = sqlite3.connect(os.path.join(HERE, 'texts.db'))
    df = pd.read_sql('select text, label, categories from dataset', con)
    cats = df['categories'].fillna('').str.split(',')
    for t, names in TYPES.items():
        df[t] = [int(bool(names & set(c))) for c in cats]

    test_texts = set()
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'rb') as fh:
            split = pickle.load(fh)
        sdf = split['df']
        rows = next(iter(split['groups'].values()))['test']
        test_texts = set(sdf['item_raw'].to_numpy()[rows][sdf['kind'].to_numpy()[rows] == 'text'])
    is_test = df['text'].isin(test_texts).to_numpy()
    if not is_test.any():   # no split given: hold out 10% at random
        is_test = np.random.default_rng(42).random(len(df)) < 0.1
    train, test = df[~is_test], df[is_test]
    print(f'{len(train):,} training texts, {len(test):,} test texts; positives in training:',
          {t: int(train[t].sum()) for t in TYPES})

    vecs = [TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=200_000, ngram_range=(1, 2)),
            TfidfVectorizer(sublinear_tf=True, min_df=5, max_features=200_000, analyzer='char_wb', ngram_range=(3, 5))]
    for v in vecs:
        v.fit(train['text'])
    X_train, X_test = featurize(vecs, train['text']), featurize(vecs, test['text'])

    models, metrics = {}, []
    for t in TYPES:
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced')
        clf.fit(X_train, train[t])
        p = clf.predict_proba(X_test)[:, 1]
        # Threshold: high recall matters more than precision here (a person reviews every report)
        for thr in (0.5, 0.7, 0.9):
            pred = p >= thr
            metrics.append(dict(type=t, threshold=thr, test_positives=int(test[t].sum()),
                                precision=round(precision_score(test[t], pred, zero_division=0), 4),
                                recall=round(recall_score(test[t], pred, zero_division=0), 4),
                                flagged=int(pred.sum())))
        models[t] = clf
    metrics = pd.DataFrame(metrics)
    print(metrics.to_string(index=False))
    os.makedirs(OUT, exist_ok=True)
    joblib.dump(dict(vectorizers=vecs, models=models, labels=LABELS, threshold=0.7), os.path.join(OUT, 'danger_lr.joblib'),
                compress=3)
    metrics.to_csv(os.path.join(OUT, 'metrics.csv'), index=False)
    print('saved', OUT)


if __name__ == '__main__':
    main()
