"""Generate the K-12 content filtering notebook: one set of models trained on
domains.db and texts.db together, evaluated separately on each.
Usage: make_notebook.py OUT.ipynb"""
import os
import sys
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = sys.argv[1]
H = lambda size, text: (f'# **<p style="font-family:newtimeroman;font-size:{size}%;'
                        f'text-align:center;color:#12635d;">{text}</p>**')
cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

# The chat-word dictionary cell, copied verbatim from the email spam notebook
chat_words_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_words_cell.py"),
                      encoding="utf-8").read()

md(H(200, "Precision-focused ML for K-12 Content Filtering: Domain and Text Classification"))

md("""
## ***Aim and Goal:***
### ***The aim is to build classifiers for a K-12 (school) content filter that decide whether something should be blocked, whether it is a domain name (`casino-bonus.net`) or a piece of text (a comment, a chatbot answer, a page passage).***
### ***The nine models from the email spam notebook can be trained in two ways, chosen with `TRAINING_MODE`: one shared model for domains and texts together (`'shared'`), or one model per dataset (`'separate'`). Either way they are evaluated separately on the domain test set and the text test set, so the two approaches can be compared: does a single model instance serve both kinds of filtering as well as two specialised ones?***
### ***Both datasets use the same K-12 policy (adult content, violence and hate, drugs, self-harm, malware, ... are blocked), the same policy groups and the same `label` column.***

## ***Importance of Precision in Evaluation:***
### ***As in the email spam notebook, accuracy, precision, recall and the confusion matrix are reported, with particular attention to precision. In a school filter a false positive blocks something legitimate that students or teachers need for class, so precision measures how often a "block" decision is correct. Recall is just as important here: a false negative lets harmful content through, so both are shown for the best model at the end.***

### ***Note on class balance: the two databases are unbalanced in opposite directions. About 82% of domains are blocked (UT1 lists millions of adult domains), while only about 18% of texts are. Because one model sees both, it could take a shortcut and learn "domain = block, text = allow" instead of reading the content. The blocked share of each dataset's training and test set is therefore adjustable (`TRAIN_BLOCKED_SHARE` and `TEST_BLOCKED_SHARE`, 50/50 by default, which makes the shortcut worthless and puts guessing at 50%). A balance sweep at the end helps choose the training shares. The majority-class baseline is printed next to the results for each dataset.***
""")

md("""
# <p style="font-family:newtimeroman;font-size:150%;text-align:center;color:#06445e;">About the Data</p>

### ***Adapted from:*** Precision-focused ML for Email Spam Detection: NLP Classification, by Mehak Iftikhar and Muhammad Ibrahim Qasmi

### ***`domains.db`*** (run `python build_domain_db.py --download`):
### ***- [Tranco Top 1M](https://tranco-list.eu/): popular domains, used as the "allowed" examples when UT1 does not list them***
### ***- [UT1 blacklists](https://dsi.ut-capitole.fr/blacklists/) (Université Toulouse Capitole): categorised domains***
### ***- [The Block List Project](https://github.com/blocklistproject/Lists): gambling, adult, drugs, piracy, scam/fraud, malware and phishing domain lists***
### ***- [Phishing.Database](https://github.com/mitchellkrogza/Phishing.Database): active phishing domains***

### ***`texts.db`*** (run `python build_text_db.py`):
### ***- [Civil Comments](https://huggingface.co/datasets/google/civil_comments): news comments rated for toxicity, threats, insults, obscenity and sexual content***
### ***- [Aegis AI Content Safety 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) (NVIDIA): prompts and responses with 20+ harm categories; a response is stored with its prompt ("Question: ... Answer: ..."), because its label judges it in that context***
### ***- [OpenAI Moderation evaluation set](https://huggingface.co/datasets/mmathys/openai-moderation-api-evaluation): texts labelled sexual, hate, violence, harassment, self-harm***
### ***- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu): passages from educational web pages, used as "allowed" examples***
### ***- [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) (PKU): chatbot answers with 14 harm categories, stored with their question ("Question: ... Answer: ..."), because the label judges the answer in the context of the question***
### ***- [Phishing Email Dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset): phishing and safe emails***
### ***- [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (UC Berkeley D-Lab): comments with a hate speech score***
### ***- [HateXplain](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain): Twitter and Gab posts voted hate speech / offensive / normal by 3 annotators***
### ***- [ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat) (LMSYS): real chatbot prompts labelled toxic or not, including jailbreak attempts***

### ***Licenses differ between these datasets and one of them is non-commercial only; see "Licensing and Commercial Use" at the end of the notebook.***

### ***Target: the `label` column, 1 = blocked under the K-12 policy, 0 = not blocked (allow, restrict or uncategorized).***
""")

md(H(150, "Import Libraries"))

code("""
# Install any missing packages. Only packages that are actually missing are installed.
import importlib.util, subprocess, sys

def is_installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False

required = {  # import name -> pip package name
    'bs4': 'beautifulsoup4', 'wordcloud': 'wordcloud', 'nltk': 'nltk', 'emoji': 'emoji',
    'sklearn': 'scikit-learn', 'scipy': 'scipy', 'xgboost': 'xgboost',
    'torch': 'torch', 'transformers': 'transformers', 'sentencepiece': 'sentencepiece',
    'google.protobuf': 'protobuf',
}
missing = [pkg for module, pkg in required.items() if not is_installed(module)]
if missing:
    print("Installing:", ', '.join(missing))
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
else:
    print("All required packages are installed.")
""")

code("""
# Import Libraries
# ignore warnings (set first so warnings raised while importing are also suppressed)
import warnings
warnings.filterwarnings('ignore')

import os
import re
import json
import time
import joblib
import string
import random
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from bs4 import BeautifulSoup
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import emoji
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, confusion_matrix,
                             classification_report, f1_score, matthews_corrcoef, balanced_accuracy_score,
                             roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             brier_score_loss, log_loss)
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
# DeBERTa-v3 (transformer)
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM,
                          BitsAndBytesConfig, DataCollatorWithPadding, get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

# NLTK data: only the stopwords list is needed. Use the copy already on disk and
# only download it if it is missing.
def ensure_nltk_resource(name, path):
    try:
        nltk.data.find(path)
    except LookupError:
        if not nltk.download(name, quiet=True):
            raise RuntimeError(f"NLTK resource '{name}' is not installed and could not be downloaded.")

ensure_nltk_resource('stopwords', 'corpora/stopwords')
""")

md(H(150, "Settings"))
md("""
## ***Why a sample?***
### ***`domains.db` has about 6.1 million domains and `texts.db` about 450,000 texts. SVM (RBF kernel), Gaussian Naive Bayes and DeBERTa cannot be trained on that many rows in a reasonable time, so `SAMPLE_PER_DATASET` rows are drawn from each database. Each dataset is then split 80% training / 20% testing, and the two training parts are combined to train the models.***
### ***Taking the same number of rows from each dataset means neither kind dominates training. Set `SAMPLE_PER_DATASET = None` to use as much data as the chosen balance allows (only practical if you remove the slow models).***

## ***Balancing blocked vs. allowed***
### ***The two databases are unbalanced in opposite directions (about 82% of domains and 18% of texts are blocked). Because one model sees both, it could learn the shortcut "domain = block, text = allow". The share of blocked rows can be set separately for each dataset:***
### ***- `TRAIN_BLOCKED_SHARE`: the share of blocked rows in each dataset's training set. `0.5` = balanced, `0.7` = 70% blocked, `None` = the database's natural ratio. This is the setting to experiment with.***
### ***- `TEST_BLOCKED_SHARE`: the share of blocked rows in each dataset's test set. Keep it the same while you try different training balances: the test set then stays exactly the same rows, so the scores are directly comparable.***
### ***The "Finding a Good Training Balance" section at the end retrains a fast model for a range of training shares and plots the results, so you can pick values before running the full notebook again.***
## ***Borderline rows, slow models and DeBERTa***
### ***- `EXCLUDE_ACTIONS`: rows with these K-12 actions are left out of both training and testing. `restrict` covers content a district decides on (social media, games, insults, profanity), so it is neither clearly blocked nor clearly allowed; counting it as "allowed" taught the models contradictory examples. Set `EXCLUDE_ACTIONS = []` to keep them (as "not blocked").***
### ***- `SLOW_MODEL_MAX_TRAIN`: SVM (RBF), Gaussian Naive Bayes and Gradient Boosting slow down sharply with more rows, so they train on a random subset of at most this many rows. The other models and DeBERTa use the full training set, so `SAMPLE_PER_DATASET` can be raised without the slow models taking hours. All models are still tested on the same test set.***
### ***- `DEBERTA_EPOCHS`: passes over the training data. The best epoch on the validation set is kept, so more epochs cannot make the result worse, only slower.***

## ***DeBERTa settings***
### ***- `DEBERTA_MAX_LEN`: how many tokens DeBERTa reads per item, separately for domains and texts. Many texts (emails, chatbot answers, comments) are 600-1000 characters, about 150-250 tokens, so 128 tokens cut off the end of many of them. 256 reads almost all of every text; it is slower and needs more GPU memory. On an 8 GB GPU batches of 16 do not fit, so DeBERTa trains on batches of 8 (`DEBERTA_BATCH_SIZE`) and updates its weights after every 2 of them (`DEBERTA_GRAD_ACCUM`), which learns like a batch of 16. On a larger GPU use 16 and 1, which is faster.***
### ***- `DEBERTA_KIND_PREFIX` and `DEBERTA_SPLIT_DOMAINS`: DeBERTa gets no `is_domain` flag like the classical models, so each input starts with `domain:` or `text:`. Domain names are also split at dots, hyphens and underscores, so the tokenizer sees words (`casino bonus . net`) instead of one long string.***
### ***- `DEBERTA_LABEL_SMOOTHING`: trains towards 0.95 / 0.05 instead of 1 / 0, so a wrongly labelled row pushes the model less. This keeps the noisy data in, for real-world robustness, while limiting the harm it does.***
### ***- `DEBERTA_THRESHOLD`: by default an item is blocked when the model's blocked probability is above 0.5. Here the threshold is chosen on the validation set, separately for domains and texts: `'accuracy'` picks the one with the best accuracy, a number such as `0.97` picks the lowest threshold whose blocked precision reaches that value (fewer wrong blocks, more missed content). The test set is never used for choosing.***
### ***- `DEBERTA_ENSEMBLE_LR`: DeBERTa and Logistic Regression make different mistakes (on domains, Logistic Regression blocks fewer allowed sites), so their blocked probabilities are averaged and reported as an extra model, `DeBERTa-v3 + LR`, with its own threshold.***

## ***Pushing accuracy further***
### ***- `SAMPLE_PER_DATASET` can be set per dataset, e.g. `{'domain': 200_000, 'text': None}`; `None` takes as many rows as the blocked shares allow.***
### ***- `VECTORIZER = 'tfidf'` weights words and character n-grams by how informative they are instead of raw counts; together with a larger `MAX_FEATURES` and longer `CHAR_NGRAMS` this usually helps the classical models most.***
### ***- `TUNE_CLASSICAL = True` tries several settings for each classical model (listed in `TUNING_GRID`) and keeps the one with the best accuracy on a validation split taken from the training rows. The test set is never used for choosing, so the test scores stay honest. With `False`, the email notebook's settings are used.***
### ***- `RUN_MODELS` trains only some models, e.g. `['DeBERTa-v3']`. Two copies of the notebook with the same data settings have identical test sets, so the classical models (CPU) and DeBERTa (GPU) can run at the same time and their scores can be compared directly. `RUN_SWEEP = False` skips the balance sweep.***
### ***No ratio here matches what a school filter sees in real use, where most traffic is harmless. A balanced test set makes precision look better than it would be in practice, so mention that in the write-up.***
""")
md("""
## ***One model or one per dataset***
### ***- `TRAINING_MODE = 'shared'`: each model type is trained once, on domains and texts together, and scored separately on each. This tests whether a single filter can handle both kinds of input.***
### ***- `TRAINING_MODE = 'separate'`: each model type is trained twice, once on domains only and once on texts only, and each is scored on its own dataset. This is the usual setup, with a specialised model for each job.***
### ***The results, graphs and balance sweep look the same in both modes, so running the notebook once in each mode gives a direct comparison. The graph titles say which mode produced them.***

## ***Generated rows***
### ***`domainsWithClaude.db` and `textsWithClaude.db` (made by `build_balanced_dbs.py`) are balanced 50/50 copies of the two databases with extra rows written by Claude for categories the real data barely covers (gambling, exam cheating, school-filter bypassing, scams, vape sales) and the same number of allowed look-alikes. Those rows have `generated = 1`.***
### ***- `USE_GENERATED = False` leaves them out completely.***
### ***- `GENERATED_IN_TEST = False` (recommended) puts every generated row on the training side, so the test set, and every score in this notebook, is real data only. Generated text is easier to classify than real text, so testing on it would make the models look better than they are.***

## ***Big run and saving the models***
### ***- `BIG_RUN = True` switches to the long preset (about 300k training rows, TF-IDF with 50k features, tuning of the classical models, 5 DeBERTa epochs). Expect 12+ hours. It overrides the values above it.***
### ***- `SAVE_MODELS = True` saves everything a run produces into its own folder in `MODELS_DIR` (see "Saving the Models" near the end), so a trained model can be used again without retraining.***
""")
code("""
TRAINING_MODE = 'shared'         # 'shared' = one model for both datasets, 'separate' = one model per dataset

# Balanced 50/50 copies with extra rows written by Claude (build_balanced_dbs.py).
# For real data only: DOMAINS_PATH = 'domains.db' (build_domain_db.py); TEXTS_PATH = 'texts.db' (build_text_db.py)
DOMAINS_PATH = 'domainsWithClaude.db'
TEXTS_PATH = 'textsWithClaude.db'
USE_GENERATED = True             # use rows marked generated = 1 (written by Claude), if the database has them
GENERATED_IN_TEST = False        # False: generated rows only go to the training side, so test scores are on real data
# Rows used from each database (training + test). A number, None (= as many as the
# blocked shares below allow), or one value per dataset, e.g. {'domain': 200_000, 'text': None}
SAMPLE_PER_DATASET = 25_000
TEST_SIZE = 0.2                  # 80% training, 20% testing, for each dataset

# Share of BLOCKED rows in each dataset's training set: 0.5 = balanced, None = natural ratio
TRAIN_BLOCKED_SHARE = {'domain': 0.5, 'text': 0.5}
# Share of BLOCKED rows in each dataset's test set. Leave fixed while comparing training balances.
TEST_BLOCKED_SHARE = {'domain': 0.5, 'text': 0.5}

DROP_CONFLICTS = True            # domains: drop security blocks on popular domains (noisy labels)
EXCLUDE_ACTIONS = ['restrict']   # left out of training and testing: 'restrict' rows are borderline by definition

# Which models to train: 'all', or a list such as ['DeBERTa-v3'] or ['Logistic Regression', 'XGBoost']
RUN_MODELS = 'all'
RUN_SWEEP = True                 # run the training-balance sweep at the end

# Classical models
VECTORIZER = 'count'             # 'count' (word/character counts, as in the email notebook) or 'tfidf'
MAX_FEATURES = 5_000             # vocabulary size of each vectorizer (words, and character n-grams)
CHAR_NGRAMS = (2, 4)             # lengths of the character n-grams
TUNE_CLASSICAL = False           # True: try several settings per model on a validation split and keep the best
TUNE_MAX_TRAIN = 30_000          # rows used to try each setting while tuning
SLOW_MODEL_MAX_TRAIN = 40_000    # SVM, Gaussian NB and Gradient Boosting train on at most this many rows per model

# DeBERTa
DEBERTA_MODEL = 'microsoft/deberta-v3-base'   # 'microsoft/deberta-v3-small' is faster on CPU
DEBERTA_EPOCHS = 4
DEBERTA_MAX_LEN = {'domain': 32, 'text': 256}  # tokens read per item; texts are up to ~1000 characters (~250 tokens)
DEBERTA_BATCH_SIZE = 8           # doubled for a domain-only model; 16 overflows an 8 GB GPU at 256 tokens
DEBERTA_GRAD_ACCUM = 2           # batches added up per update: 8 x 2 = an effective batch of 16
DEBERTA_KIND_PREFIX = True       # start each input with 'domain: ' or 'text: '
DEBERTA_SPLIT_DOMAINS = True     # 'casino-bonus.net' -> 'casino bonus . net' before tokenizing
DEBERTA_LABEL_SMOOTHING = 0.1    # 0 = off; softens the loss on noisy labels
DEBERTA_THRESHOLD = 'accuracy'   # None = 0.5; 'accuracy' = best validation accuracy; a number such as 0.97 =
                                 # lowest threshold reaching that blocked precision on validation (per dataset)
DEBERTA_ENSEMBLE_LR = True       # also report 'DeBERTa-v3 + LR': DeBERTa and Logistic Regression probabilities averaged

# Added models (all run locally and download without an account). They share DeBERTa's input preparation,
# token limits, label smoothing and threshold choice, so only what differs is set here.
# ModernBERT: a newer transformer (2024), fine-tuned exactly like DeBERTa-v3
MODERNBERT_MODEL = 'answerdotai/ModernBERT-base'
MODERNBERT_EPOCHS = 4
MODERNBERT_LR = 5e-5             # ModernBERT is usually fine-tuned with a higher learning rate than DeBERTa
# DeBERTa-v3-large: about 3x the size of base. Smaller batches, more accumulation and gradient checkpointing
# (recomputes activations instead of storing them) so it fits in 8 GB; about 3-4x slower than base
DEBERTA_LARGE_MODEL = 'microsoft/deberta-v3-large'
DEBERTA_LARGE_EPOCHS = 3
DEBERTA_LARGE_LR = 1e-5          # large models need a lower learning rate than base
DEBERTA_LARGE_BATCH_SIZE = 4
DEBERTA_LARGE_GRAD_ACCUM = 4     # 4 x 4 = the same effective batch of 16 as DeBERTa-v3-base
# 8-bit AdamW (bitsandbytes): the normal optimizer state of the large model alone needs about 3.5 GB, which with
# its weights and gradients overflows an 8 GB GPU; the 8-bit version needs about a quarter of that
DEBERTA_LARGE_8BIT_ADAM = True
# Qwen 2.5 7B Instruct: a general LLM, NOT trained on our data. It is asked whether a school should block
# each test item, loaded in 4-bit so it fits in 8 GB. Only its blocking threshold is chosen, on training rows.
QWEN_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
QWEN_BATCH_SIZE = 8              # items per batch for short inputs
QWEN_BATCH_TOKENS = 2048         # at most this many (padded) tokens per batch: long texts go in smaller batches,
                                 # because 8 of the longest overflowed the 8 GB GPU into slow shared memory
QWEN_MAX_CHARS = 1500            # characters of each text shown to Qwen (the transformers read ~256 tokens)
QWEN_THRESHOLD_ROWS = 1000       # training rows Qwen predicts to choose its threshold (DEBERTA_THRESHOLD)

PROGRESS_LOG = 'training_progress.log'   # each model's test scores are added here as soon as it finishes
SAVE_MODELS = True               # save every trained model, the vectorizers, settings and scores
MODELS_DIR = 'models'            # each run gets its own folder in here, e.g. models/2026-10-24_1830_shared

# Big run: about 300k training rows, TF-IDF + tuning, DeBERTa 5 epochs. Expect 12+ hours.
BIG_RUN = False
if BIG_RUN:
    SAMPLE_PER_DATASET = {'domain': 200_000, 'text': None}
    TRAIN_BLOCKED_SHARE = {'domain': 0.6, 'text': 0.6}
    VECTORIZER, MAX_FEATURES, CHAR_NGRAMS = 'tfidf', 50_000, (2, 5)
    TUNE_CLASSICAL = True
    DEBERTA_EPOCHS = 5

SEED = 42
KINDS = ['domain', 'text']
assert TRAINING_MODE in ('shared', 'separate'), "TRAINING_MODE must be 'shared' or 'separate'"
""")

md(H(150, "Loading Data"))
md("""
## ***Code Working:***
### ***- `load_dataset()` reads one database (or its CSV export) into a common layout: `item` (the domain or the text), `group` (rows that must stay on the same side of the train/test split), `kind` (`domain` or `text`), `action`, `label` and `reason` (UT1 categories for domains, K-12 policy groups for texts).***
### ***- A pool of up to `SAMPLE_PER_DATASET` blocked and `SAMPLE_PER_DATASET` allowed rows is read from each database. Only ids and labels are read first, so the full 6 million row domain table never has to fit in memory.***
### ***- The pool is split 80% / 20% into a training side and a test side (stratified, and grouped so all subdomains of one site, or a prompt and its answers, stay on the same side).***
### ***- `sample_share()` then draws the test set from the test side at `TEST_BLOCKED_SHARE` and the training set from the training side at `TRAIN_BLOCKED_SHARE`. The test set depends only on the test settings, so changing the training balance never changes which rows are tested.***
### ***- Training-side rows that were not drawn are kept as `split = 'spare'`; the balance sweep at the end draws other training balances from them. They are never used for testing.***
""")
code("""
excluded = ', '.join(f"'{a}'" for a in EXCLUDE_ACTIONS) or "''"
SPECS = {
    'domain': dict(item='domain', group='reg_domain', reason='categories',
                   extra=['action', 'tranco_rank', 'label'],
                   where=('conflict = 0' if DROP_CONFLICTS else '1') + f' AND action NOT IN ({excluded})'),
    'text': dict(item='text', group='group_id', reason='groups',
                 extra=['action', 'source', 'label'], where=f'action NOT IN ({excluded})'),
}

def sample_share(rows, n, share, what=None):
    \"\"\"Draw n rows (None = as many as possible) of which `share` are blocked.\"\"\"
    blocked, allowed = rows[rows['label'] == 1], rows[rows['label'] == 0]
    target = len(rows) if n is None else n
    n_block = round(target * share)
    n_allow = target - n_block
    fit = min(1.0, len(blocked) / n_block if n_block else 1.0, len(allowed) / n_allow if n_allow else 1.0)
    if fit < 1.0:
        n_block, n_allow = int(n_block * fit), int(n_allow * fit)
        if n is not None and what:
            print(f"  note: not enough rows for {n:,} {what} at {share:.0%} blocked, using {n_block + n_allow:,}")
    return pd.concat([blocked.sample(n_block, random_state=SEED), allowed.sample(n_allow, random_state=SEED)])

def sample_size(kind):
    return SAMPLE_PER_DATASET.get(kind) if isinstance(SAMPLE_PER_DATASET, dict) else SAMPLE_PER_DATASET

def take_pool(rows, size):
    \"\"\"Up to `size` rows of each class, so any blocked share can be drawn later.\"\"\"
    if not size:
        return rows
    return pd.concat([g.sample(min(len(g), size), random_state=SEED)
                      for _, g in rows.groupby('label')]).sort_index()

def load_dataset(path, kind):
    spec = SPECS[kind]
    columns = [spec['item'], spec['group'], spec['reason']] + spec['extra']
    if os.path.exists(path) and path.endswith('.db'):
        conn = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        has_generated = 'generated' in [r[1] for r in conn.execute('PRAGMA table_info(dataset)')]
        where = spec['where'] + ('' if USE_GENERATED or not has_generated else ' AND generated = 0')
        if has_generated:
            columns = columns + ['generated']
        ids = pd.read_sql(f"SELECT rowid AS id, label FROM dataset WHERE {where}", conn)
        natural = ids['label'].mean()
        print(f"{len(ids):,} rows available in {path} ({natural:.1%} blocked)")
        ids = take_pool(ids, sample_size(kind))
        conn.execute('CREATE TEMP TABLE pick (id INTEGER PRIMARY KEY)')
        conn.executemany('INSERT INTO pick VALUES (?)', ((int(i),) for i in ids['id']))
        data = pd.read_sql(f"SELECT {', '.join('d.' + c for c in columns)} FROM dataset d "
                           "JOIN pick p ON p.id = d.rowid ORDER BY d.rowid", conn)
        conn.close()
    else:
        csv_path = path if path.endswith('.csv') else os.path.splitext(path)[0] + '.csv'
        extra = ['conflict'] if kind == 'domain' else []
        header = pd.read_csv(csv_path, nrows=0).columns
        if 'generated' in header:
            columns = columns + ['generated']
        data = pd.read_csv(csv_path, usecols=columns + extra, keep_default_na=False,
                           na_values={'tranco_rank': ['']})
        if 'generated' in data and not USE_GENERATED:
            data = data[data['generated'] == 0]
        if kind == 'domain' and DROP_CONFLICTS:
            data = data[data['conflict'] == 0]
        data = data[~data['action'].isin(EXCLUDE_ACTIONS)]
        data = data.drop(columns=extra)
        natural = data['label'].mean()
        print(f"{len(data):,} rows available in {csv_path} ({natural:.1%} blocked)")
        data = take_pool(data, sample_size(kind))
    data = data.rename(columns={spec['item']: 'item', spec['group']: 'group', spec['reason']: 'reason'})
    if 'generated' not in data:
        data['generated'] = 0
    data = data.drop_duplicates(subset='item').reset_index(drop=True)
    data['group'] = kind + ':' + data['group'].astype(str)
    data['kind'] = kind

    # Split the pool 80/20 into a training side and a test side (stratified, grouped)
    splitter = StratifiedGroupKFold(n_splits=round(1 / TEST_SIZE), shuffle=True, random_state=SEED)
    train_side, test_side = next(splitter.split(data, data['label'], groups=data['group']))
    if not GENERATED_IN_TEST:
        # Generated rows only ever train; the test set stays real data
        gen = data['generated'].to_numpy() == 1
        train_side = np.sort(np.concatenate([train_side, test_side[gen[test_side]]]))
        test_side = test_side[~gen[test_side]]

    # Draw the test and training sets at the requested blocked shares (None = natural ratio)
    size = sample_size(kind)
    n_test = round(size * TEST_SIZE) if size else None
    n_train = size - n_test if size else None
    test_share = natural if TEST_BLOCKED_SHARE[kind] is None else TEST_BLOCKED_SHARE[kind]
    train_share = natural if TRAIN_BLOCKED_SHARE[kind] is None else TRAIN_BLOCKED_SHARE[kind]
    test = sample_share(data.iloc[test_side], n_test, test_share, f'{kind} test rows')
    train = sample_share(data.iloc[train_side], n_train, train_share, f'{kind} training rows')

    data['split'] = None
    data.loc[data.index[train_side], 'split'] = 'spare'
    data.loc[train.index, 'split'] = 'train'
    data.loc[test.index, 'split'] = 'test'
    data = data[data['split'].notna()]
    for split in ('train', 'test'):
        part = data[data['split'] == split]
        n_gen = int(part['generated'].sum())
        print(f"  {split:<5} {len(part):>7,} {kind}s, {part['label'].mean():.1%} blocked"
              + (f", {n_gen:,} generated" if n_gen else ""))
    return data

df = pd.concat([load_dataset(DOMAINS_PATH, 'domain'), load_dataset(TEXTS_PATH, 'text')],
               ignore_index=True)
df['Category'] = df['label'].map({0: 'allowed', 1: 'blocked'})
df.head()
""")

code("""
# Check Data Shape
df.shape
""")
code("""
# Rows per dataset and split ('spare' rows are only used by the balance sweep)
pd.crosstab(df['kind'], df['split'])
""")
code("""
# Check Null Values (tranco_rank only exists for domains, source only for texts)
df.isnull().sum()
""")
code("""
# Find Duplicates
df.duplicated(subset=['kind', 'item']).any()
""")
code("""
# drop Duplicates
df.drop_duplicates(subset=['kind', 'item'], inplace=True)
df.reset_index(drop=True, inplace=True)
""")
code("""
# Keep an untouched copy of each item for DeBERTa.
# Transformers use their own subword tokenizer and benefit from casing, punctuation,
# numbers and stopwords, so they are trained on the raw items rather than the
# cleaned text used by the classical models.
df['item_raw'] = df['item'].astype(str)
is_domain = (df['kind'] == 'domain').to_numpy()
is_text = ~is_domain
used = df[df['split'] != 'spare']   # training + test rows, for the charts below
""")

md(H(130, "Distribution of blocked vs. allowed"))
md("""
## ***Code working:***
### ***- `value_counts()` counts how many rows are blocked and allowed, separately for each dataset and for the training and test sets, so you can check that the balance settings took effect.***
### ***- `plt.pie()` draws the share of each class, with percentages to one decimal place (`autopct='%1.1f%%'`).***
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
for row, kind in enumerate(KINDS):
    for col, split in enumerate(['train', 'test']):
        # Calculate the count of each label
        category_counts = used.loc[(used['kind'] == kind) & (used['split'] == split), 'Category'].value_counts()
        # Plotting the pie chart
        ax = axes[row, col]
        ax.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=140)
        ax.set_title(f'Blocked vs. Allowed: {kind} {split} set')
        ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()
""")

md(H(130, "K-12 Policy Breakdown"))
md("""
## ***Code working:***
### ***- Top row: the K-12 action of each sampled row: `block`, `restrict` (decided per district), `allow` and, for domains, `uncategorized` (popular Tranco domains UT1 does not list). Only `block` is the positive class.***
### ***- Bottom row: why the blocked rows are blocked: their UT1 category (domains) or their K-12 policy group (texts).***
""")
code("""
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for col, kind in enumerate(KINDS):
    part = used[used['kind'] == kind]
    part['action'].value_counts().plot.bar(ax=axes[0, col], color='#12635d')
    axes[0, col].set_title(f'K-12 action of sampled {kind}s')
    axes[0, col].set_ylabel('Rows')

    reasons = part.loc[part['label'] == 1, 'reason'].dropna().str.split(',').explode()
    reasons = reasons[reasons != '']
    reasons.value_counts().head(10).plot.barh(ax=axes[1, col], color='#06445e')
    axes[1, col].invert_yaxis()
    axes[1, col].set_title('Top UT1 categories among blocked domains' if kind == 'domain'
                           else 'Top K-12 policy groups among blocked texts')
    axes[1, col].set_xlabel('Rows')
plt.tight_layout()
plt.show()

texts_used = used[used['kind'] == 'text']
print(pd.crosstab(texts_used['source'], texts_used['Category']))
""")

md(H(130, "Text Visualization"))
md("""
## ***Code working:***
### ***- For each dataset and class, all items are joined into one string and drawn as a word cloud, where each word's size is proportional to how often it appears.***
### ***- Domains are first split into words at dots, hyphens and underscores (`sub.my-site.com` -> `sub`, `my`, `site`); the top-level domain (`com`, `org`, ...) and pieces shorter than 3 characters are left out.***
### ***- Texts are used as they are; `WordCloud` leaves out common English stopwords by itself.***
""")
code("""
def domain_words(domain):
    labels = domain.split('.')[:-1]  # drop the top-level domain
    return [w for label in labels for w in re.split(r'[-_]', label) if len(w) >= 3 and not w.isdigit()]

# Iterate through datasets and categories
for kind in KINDS:
    for category in ['allowed', 'blocked']:
        # Filter the DataFrame for the current dataset and category
        filtered_df = used[(used['kind'] == kind) & (used['Category'] == category)]

        # Concatenate all text data for the current category
        if kind == 'domain':
            text = ' '.join(w for d in filtered_df['item'] for w in domain_words(d))
        else:
            text = ' '.join(filtered_df['item'])

        # Generate word cloud
        wordcloud = WordCloud(width=800, height=400, background_color='white', collocations=False).generate(text)

        # Plot the word cloud
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.title(f'Word Cloud for {kind}s: {category}')
        plt.axis('off')
        plt.show()
""")

code("""
# Encode Category column (allowed = 0, blocked = 1)
le = LabelEncoder()
df['Category'] = le.fit_transform(df['Category'])
df.head()
""")

md(H(150, "Preprocessing"))
md("""
### ***Both datasets start with:***
### ***1. Lower Casing***
### ***2. Remove Extra White Spaces***
### ***Domains then only need:***
### ***3. Remove the URL scheme and leading `www.`***
### ***4. Split into Words at dots, hyphens and underscores***
### ***Domain names are not sentences: there is no HTML, no emojis and no grammar to stem, and the spelling of the name itself (`casino`, `porn`, `proxy`, digits, unusual top-level domains) is the signal.***
### ***Texts go through the same steps as the email spam notebook:***
### ***3. Remove HTML Tags, 4. Remove URLs, 5. Remove Punctuations, 6. Remove Special Characters, 7. Remove Numeric Values, 8. Remove Non-alpha Numeric, 9. Handling ChatWords, 10. Handling StopWords, 11. Handling Emojis, 12. Stemming***
### ***Each step below only changes the rows it applies to (`is_domain` / `is_text`). The result is the `Item_clean` column used by the classical models.***
""")

md(H(150, "LowerCasing Text"))
code("""
# Convert to lowercase
df['Item'] = df['item'].astype(str).str.lower()
df[['kind', 'Item', 'Category']].head()
""")

md(H(150, "Remove Extra WhiteSpaces"))
code("""
# Remove extra white spaces
df['Item'] = df['Item'].str.strip()
""")

md(H(150, "Domains: Remove Scheme and www"))
code("""
# Defensive: build_domain_db.py already stores bare hostnames
df.loc[is_domain, 'Item'] = (df.loc[is_domain, 'Item']
                             .str.replace(r'^[a-z]+://', '', regex=True)
                             .str.replace(r'^www\\.', '', regex=True))
""")

md(H(150, "Domains: Split into Words"))
code("""
# Turn dots, hyphens and underscores into spaces, so each part of the name is a separate word
df['Item_clean'] = ''
df.loc[is_domain, 'Item_clean'] = df.loc[is_domain, 'Item'].str.replace(r'[.\\-_]', ' ', regex=True)
df.loc[is_domain, ['item', 'Item_clean', 'Category']].head()
""")

md(H(150, "Texts: Remove HTML Tags"))
code("""
# Function to remove HTML tags from text
def remove_html_tags(text):
    soup = BeautifulSoup(text, 'html.parser')
    return soup.get_text()

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_html_tags)
""")

md(H(150, "Texts: Remove URLs"))
code("""
# Define a function to remove URLs using regular expressions
def remove_urls(text):
    return re.sub(r'http\\S+|www\\S+', '', text)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_urls)
""")

md(H(150, "Texts: Remove Punctuations"))
code("""
# Define the punctuation characters to remove
punctuation = string.punctuation

# Function to remove punctuation from text
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', punctuation))

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_punctuation)
""")

md(H(150, "Texts: Remove Special Characters"))
code("""
def remove_special_characters(text):
    # Matches any character that is not alphanumeric or whitespace
    pattern = r'[^a-zA-Z0-9\\s]'
    return re.sub(pattern, '', text)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_special_characters)
""")

md(H(150, "Texts: Remove Numeric Values"))
code("""
# Function to remove numeric values from text
def remove_numeric(text):
    return re.sub(r'\\d+', '', text)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_numeric)
""")

md(H(150, "Texts: Remove Non-alpha Numeric"))
code("""
# Define a function to remove non-alphanumeric characters
def remove_non_alphanumeric(text):
    return re.sub(r'[^a-zA-Z0-9\\s]', '', text)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_non_alphanumeric)
""")

md(H(150, "Texts: Handling ChatWords"))
code(chat_words_src)
code("""
# Function to replace chat words with their full forms.
# The text is lowercase at this point, so the dictionary is matched in lowercase too.
chat_words_lower = {k.lower(): v.lower() for k, v in chat_words.items()}

def replace_chat_words(text):
    words = text.split()
    for i, word in enumerate(words):
        if word in chat_words_lower:
            words[i] = chat_words_lower[word]
    return ' '.join(words)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(replace_chat_words)
""")

md(H(150, "Texts: Handling StopWords"))
code("""
# Get English stopwords from NLTK
stop_words = set(stopwords.words('english'))

# Function to remove stop words from text
def remove_stopwords(text):
    words = text.split()
    filtered_words = [word for word in words if word.lower() not in stop_words]
    return ' '.join(filtered_words)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_stopwords)
""")

md(H(150, "Texts: Handling Emojis"))
code("""
# Function to replace emojis with their names
def remove_emojis(text):
    return emoji.demojize(text)

df.loc[is_text, 'Item'] = df.loc[is_text, 'Item'].apply(remove_emojis)
""")

md(H(150, "Texts: Stemming"))
md("""
## ***Introduction:***
### ***`Stemming` reduces words to their root form, so "running", "runs" and "run" are treated as the same word. It is only applied to texts; domain names are not made of grammatical words.***
""")
code("""
# Initialize the Porter Stemmer
porter_stemmer = PorterStemmer()

# Apply stemming
df.loc[is_text, 'Item_clean'] = df.loc[is_text, 'Item'].apply(
    lambda x: ' '.join([porter_stemmer.stem(word) for word in x.split()]))
df.loc[is_text, ['item', 'Item_clean', 'Category']].head()
""")

md(H(150, "Model Building"))

md(H(140, "Train Test Split"))
md("""
## ***Code Working:***
### ***- The split was made while loading: each dataset was divided 80% training / 20% testing (`TEST_SIZE = 0.2`, `random_state = 42`), with the blocked share of each part set by `TRAIN_BLOCKED_SHARE` and `TEST_BLOCKED_SHARE`. Here the two training parts are combined into one training set, and the two test parts into one test set that remembers which dataset each row came from.***
### ***- The split is grouped by `group`: all subdomains of one site (`a.example.com`, `b.example.com`), or a prompt and the answers to it, go to the same side. Otherwise a model could "recognise" a site or conversation from the training data instead of learning general patterns, which inflates the scores.***
### ***- Every model, including DeBERTa, uses exactly these training and test rows.***
""")
code("""
# Train Test Split: the rows chosen for each split while loading
train_idx = np.flatnonzero(df['split'] == 'train')
test_idx = np.flatnonzero(df['split'] == 'test')

y = df['Category']
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
test_kind = df['kind'].iloc[test_idx].to_numpy()

for kind in KINDS:
    n_tr = (df['kind'].iloc[train_idx] == kind).sum()
    n_te = (test_kind == kind).sum()
    print(f"{kind:>6}s: {n_tr:,} training ({y_train[(df['kind'].iloc[train_idx] == kind).to_numpy()].mean():.1%} blocked)"
          f" / {n_te:,} testing ({y_test[test_kind == kind].mean():.1%} blocked)")
print(f" total: {len(train_idx):,} training / {len(test_idx):,} testing")
""")

md(H(140, "Text Vectorization"))
md("""
## ***Code Working:***
### ***Every row gets the same three groups of features, so one model can read both domains and texts:***
### ***- Word counts (`CountVectorizer`), as in the email spam notebook. For texts these are the stemmed words; for domains, the parts of the name (`casino`, `bonus`, `net`), so words that appear in both kinds of data share a column.***
### ***- Character n-gram counts (2 to 4 characters inside each word, `analyzer='char_wb'`). Domain names often glue words together (`freecasinobonus`), so pieces like `cas`, `sino`, `porn`, `vpn` carry the signal that whole words miss.***
### ***- An `is_domain` flag (1 for domains, 0 for texts). A real filter always knows whether it is looking at a domain or at text, and the flag lets a shared model use different rules for each. In `'separate'` mode it is the same for every row and has no effect.***
### ***`MODEL_GROUPS` lists which datasets each model is trained on: one group with both datasets in `'shared'` mode, one group per dataset in `'separate'` mode. Each group gets its own vectorizers, fitted on that group's training rows only, so nothing about the test set leaks into training and a domain-only model has a vocabulary made for domains.***
### ***Each vectorizer keeps the `MAX_FEATURES` most frequent terms. The matrices are kept sparse; Gaussian Naive Bayes, which needs dense input, gets them in chunks below.***
""")
code("""
def make_vectorizers():
    if VECTORIZER == 'tfidf':
        # sublinear_tf: 1 + log(count), so a word repeated 20 times does not drown out the rest
        make = lambda **kw: TfidfVectorizer(sublinear_tf=True, max_features=MAX_FEATURES, dtype=np.float32, **kw)
    else:
        make = lambda **kw: CountVectorizer(max_features=MAX_FEATURES, dtype=np.float32, **kw)
    return make(), make(analyzer='char_wb', ngram_range=CHAR_NGRAMS)

def build_features(idx, vectorizers, fit=False):
    word_cv, char_cv = vectorizers
    texts = df['Item_clean'].iloc[idx]
    words = word_cv.fit_transform(texts) if fit else word_cv.transform(texts)
    chars = char_cv.fit_transform(texts) if fit else char_cv.transform(texts)
    flag = csr_matrix(is_domain[idx].astype(np.float32).reshape(-1, 1))
    return hstack([words, chars, flag], format='csr')

# Which datasets each model is trained on
MODEL_GROUPS = {'shared': {'both': KINDS},
                'separate': {kind: [kind] for kind in KINDS}}[TRAINING_MODE]
MODE_LABEL = {'shared': 'one shared model', 'separate': 'one model per dataset'}[TRAINING_MODE]

CLASSICAL_NAMES = ['Logistic Regression', 'MultinomialNB', 'GaussianNB', 'Decision Tree', 'SVM',
                   'Random Forest', 'Gradient Boosting', 'XGBoost']
TRANSFORMER_NAMES = ['DeBERTa-v3', 'DeBERTa-v3-large', 'ModernBERT']
LLM_NAME = 'Qwen 2.5 7B'
MODEL_NAMES = CLASSICAL_NAMES + TRANSFORMER_NAMES + [LLM_NAME]
selected_models = MODEL_NAMES if RUN_MODELS == 'all' else [m for m in MODEL_NAMES if m in RUN_MODELS]
assert selected_models, f"RUN_MODELS must be 'all' or a list of names from {MODEL_NAMES}"
ENSEMBLE_NAME = 'DeBERTa-v3 + LR'
run_ensemble = DEBERTA_ENSEMBLE_LR and 'DeBERTa-v3' in selected_models
# The neural models read raw text, so the count/TF-IDF features are only needed for the classical models,
# the ensemble and the sweep
need_features = RUN_SWEEP or run_ensemble or any(m in CLASSICAL_NAMES for m in selected_models)
print("Models:", ', '.join(selected_models))

row_kind = df['kind'].to_numpy()
groups = {}
for group_name, kinds in MODEL_GROUPS.items():
    tr = train_idx[np.isin(row_kind[train_idx], kinds)]
    te = test_idx[np.isin(row_kind[test_idx], kinds)]
    groups[group_name] = dict(name=group_name, kinds=kinds, train_idx=tr, test_idx=te,
                              vectorizers=None, X_train=None, X_test=None)
    if not need_features:
        continue
    vectorizers = make_vectorizers()
    # Fit on the group's training rows, transform both sets
    start = time.time()
    X_train = build_features(tr, vectorizers, fit=True)
    X_test = build_features(te, vectorizers)
    groups[group_name].update(vectorizers=vectorizers, X_train=X_train, X_test=X_test)
    print(f"{group_name:>6} ({' + '.join(kinds)}): X_train {X_train.shape}, X_test {X_test.shape} "
          f"({VECTORIZER}, {time.time() - start:.0f}s)")
""")

md(H(140, "Call, Fit And Predict The Models"))
md("""
## ***Code Working:***
### ***The same nine models as the email spam notebook are used. With `TUNE_CLASSICAL = False` they use the email notebook's hyperparameters below; with `True`, each classical model tries the settings in `TUNING_GRID` on a validation split and the table after this cell shows what was chosen. `train_models()` trains all nine on one group's training rows and predicts that group's test rows. It is called once in `'shared'` mode (one model of each type for both datasets) and once per dataset in `'separate'` mode; either way the predictions are collected into one array per model, in test-set order, so everything after this cell works the same in both modes.***
### ***1. Logistic Regression (C=0.1, solver='liblinear', max_iter=500)***
### ***2. Multinomial Naive Bayes (alpha=0.1)***
### ***3. Gaussian Naive Bayes - trained with `partial_fit` on dense chunks of the training matrix, because the full dense matrix would not fit in memory (at most `SLOW_MODEL_MAX_TRAIN` rows)***
### ***4. Support Vector Machines (C=10.0, kernel='rbf', gamma='auto') - the slowest of the classical models (at most `SLOW_MODEL_MAX_TRAIN` rows)***
### ***5. Decision Trees (max_depth=10, min_samples_split=5)***
### ***6. Random Forests (n_estimators=100, max_depth=15, min_samples_split=10)***
### ***7. Gradient Boosting Classifier (n_estimators=100, learning_rate=0.05, max_depth=5) (at most `SLOW_MODEL_MAX_TRAIN` rows)***
### ***8. XGBoost Classifier (n_estimators=100, learning_rate=0.1, max_depth=5)***
### ***9. DeBERTa-v3 (fine-tuned transformer) - reads the raw items (`item_raw`) with its own tokenizer, so domains and texts go into the same model; it only gets the `domain:` / `text:` prefix and split domain names described in Settings. It uses the same training/test rows, holds out 10% of training for validation, keeps the epoch with the best validation precision and then chooses the blocking threshold on the same validation rows (`DEBERTA_THRESHOLD`). Fine-tuned for `DEBERTA_EPOCHS` epochs with AdamW (lr=2e-5, weight_decay=0.01), a linear warmup/decay schedule and label smoothing (`DEBERTA_LABEL_SMOOTHING`). It reads up to `DEBERTA_MAX_LEN` tokens per domain or text with batch size `DEBERTA_BATCH_SIZE` (doubled for a domain-only model in `'separate'` mode, because domains are short).***
### ***10. DeBERTa-v3 + LR (when `DEBERTA_ENSEMBLE_LR = True`) - a Logistic Regression with the settings above is trained on DeBERTa's training rows (not its validation rows), and its blocked probability is averaged with DeBERTa's. The threshold is chosen on the validation rows in the same way.***
### ***Added beyond the email notebook (all run locally, no account needed):***
### ***11. DeBERTa-v3-large - the same model family at about 3x the size, fine-tuned exactly like DeBERTa-v3 but with lr=1e-5, batches of `DEBERTA_LARGE_BATCH_SIZE` x `DEBERTA_LARGE_GRAD_ACCUM` (the same effective batch of 16), gradient checkpointing and 8-bit AdamW (`DEBERTA_LARGE_8BIT_ADAM`), so it fits in 8 GB of GPU memory.***
### ***12. ModernBERT - a newer transformer (Warner et al., 2024), fine-tuned exactly like DeBERTa-v3 with its own learning rate (`MODERNBERT_LR`).***
### ***13. Qwen 2.5 7B Instruct - a general-purpose LLM that is NOT trained on our data. Each test item is put in a prompt describing the K-12 policy and Qwen is asked to answer BLOCK or ALLOW; its probability of answering BLOCK is the blocked probability. The model is loaded in 4-bit (NF4) to fit in 8 GB. Its threshold is chosen like DeBERTa's (`DEBERTA_THRESHOLD`), on `QWEN_THRESHOLD_ROWS` training rows, because an untrained LLM's probabilities are not calibrated to our labels. It predicts exactly the same test rows as every other model, so it shows how far a general LLM gets without our training data.***
### ***`random_state=SEED` is set on the tree models so the results can be reproduced. The training rows are shuffled once so the Gaussian Naive Bayes chunks contain both domains and texts.***
### ***`'separate'` mode trains every model twice, so it takes about as long again as `'shared'` mode for the classical models; DeBERTa takes about the same total time, because each run only sees half the data.***
### ***A GPU is strongly recommended for DeBERTa and the added models; Qwen needs a CUDA GPU for 4-bit loading. On CPU, set `DEBERTA_MODEL = 'microsoft/deberta-v3-small'` and leave DeBERTa-v3-large, ModernBERT and Qwen out of `RUN_MODELS`.***
""")
code("""
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Transformers fine-tuned here: Hugging Face model, epochs, learning rate, batch size, gradient accumulation,
# gradient checkpointing and 8-bit AdamW (both save GPU memory; checkpointing costs speed)
TRANSFORMERS = {
    'DeBERTa-v3': (DEBERTA_MODEL, DEBERTA_EPOCHS, 2e-5, DEBERTA_BATCH_SIZE, DEBERTA_GRAD_ACCUM, False, False),
    'DeBERTa-v3-large': (DEBERTA_LARGE_MODEL, DEBERTA_LARGE_EPOCHS, DEBERTA_LARGE_LR,
                         DEBERTA_LARGE_BATCH_SIZE, DEBERTA_LARGE_GRAD_ACCUM, True, DEBERTA_LARGE_8BIT_ADAM),
    'ModernBERT': (MODERNBERT_MODEL, MODERNBERT_EPOCHS, MODERNBERT_LR, DEBERTA_BATCH_SIZE, DEBERTA_GRAD_ACCUM,
                   False, False),
}

def load_classifier(model_id):
    # .float(): recent transformers versions load the checkpoint in its stored dtype (float16 for DeBERTa-v3);
    # training float16 weights directly makes AdamW produce NaNs, so keep float32 weights (autocast handles speed)
    return AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2).float().to(device)

def deberta_inputs(rows):
    \"\"\"The raw items the transformers read: optionally prefixed with their kind, domain names split into words.\"\"\"
    items = df['item_raw'].iloc[rows].copy()
    kinds = df['kind'].iloc[rows]
    if DEBERTA_SPLIT_DOMAINS:
        dom = kinds == 'domain'
        items[dom] = items[dom].str.replace(r'[-_]', ' ', regex=True).str.replace('.', ' . ', regex=False)
    if DEBERTA_KIND_PREFIX:
        items = kinds + ': ' + items
    return items

class FilterDataset(Dataset):
    def __init__(self, rows, tokenizer):
        # Tokenize domains and texts separately, each with its own DEBERTA_MAX_LEN
        texts, kinds = list(deberta_inputs(rows)), row_kind[rows]
        self.encodings = [None] * len(rows)
        for kind in np.unique(kinds):
            pos = np.flatnonzero(kinds == kind)
            enc = tokenizer([texts[i] for i in pos], truncation=True, max_length=DEBERTA_MAX_LEN[kind])
            for j, i in enumerate(pos):
                self.encodings[i] = {key: val[j] for key, val in enc.items()}
        self.labels = df['Category'].iloc[rows].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = dict(self.encodings[idx])
        item['labels'] = self.labels[idx]
        return item

def choose_thresholds(truth, prob, kinds, what):
    \"\"\"Blocking threshold per dataset, chosen on validation rows (DEBERTA_THRESHOLD).\"\"\"
    thresholds = {}
    for kind in np.unique(kinds):
        t, p = truth[kinds == kind], prob[kinds == kind]
        if DEBERTA_THRESHOLD is None:
            thresholds[kind] = 0.5
            continue
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        if DEBERTA_THRESHOLD == 'accuracy':
            scores = [accuracy_score(t, p >= c) for c in grid]
            thresholds[kind] = grid[int(np.argmax(scores))]
        else:
            # Lowest threshold whose blocked precision reaches the target (catches the most blocked content);
            # if none reaches it, the one with the highest precision
            prec = np.array([precision_score(t, p >= c, zero_division=0) for c in grid])
            reached = np.flatnonzero(prec >= DEBERTA_THRESHOLD)
            thresholds[kind] = grid[reached[0]] if len(reached) else grid[int(np.argmax(prec))]
        pred = p >= thresholds[kind]
        log_progress(f"{what} threshold for {kind}s: {thresholds[kind]:.2f} (validation accuracy "
                     f"{accuracy_score(t, pred):.4f}, blocked precision {precision_score(t, pred, zero_division=0):.4f}, "
                     f"blocked recall {recall_score(t, pred, zero_division=0):.4f})")
    return thresholds

def apply_thresholds(prob, kinds, thresholds):
    return (prob >= np.array([thresholds[k] for k in kinds])).astype(int)

def split_validation(train_rows):
    \"\"\"10% of the training rows (stratified by dataset and label) for choosing the best epoch and threshold.\"\"\"
    strata = row_kind[train_rows] + '_' + df['Category'].iloc[train_rows].astype(str).to_numpy()
    return train_test_split(train_rows, test_size=0.1, random_state=SEED, stratify=strata)

def seed_everything():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

def free_gpu():
    if device.type == 'cuda':
        torch.cuda.empty_cache()

def train_transformer(name, train_rows, group, lr_params):
    \"\"\"Fine-tune one transformer (DeBERTa-v3, DeBERTa-v3-large or ModernBERT); DeBERTa-v3 also gets the + LR ensemble.\"\"\"
    model_id, EPOCHS, LR, BATCH_SIZE, GRAD_ACCUM, checkpointing, adam_8bit = TRANSFORMERS[name]
    kinds, test_rows = group['kinds'], group['test_idx']
    # Domains are short: a domain-only model uses larger batches
    BATCH_SIZE = BATCH_SIZE * 2 if kinds == ['domain'] else BATCH_SIZE
    seed_everything()
    print(f"Fine-tuning {model_id} on {device} ({' + '.join(kinds)})")

    # Same training/test rows as the other models
    tr_rows, val_rows = split_validation(train_rows)
    y_val = df['Category'].iloc[val_rows].to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(FilterDataset(tr_rows, tokenizer), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(FilterDataset(val_rows, tokenizer), batch_size=BATCH_SIZE * 2, collate_fn=collator)
    test_loader = DataLoader(FilterDataset(test_rows, tokenizer), batch_size=BATCH_SIZE * 2, collate_fn=collator)

    deberta_model = load_classifier(model_id)
    if checkpointing:
        deberta_model.gradient_checkpointing_enable()
    if adam_8bit and device.type == 'cuda':
        import bitsandbytes
        optimizer = bitsandbytes.optim.AdamW8bit(deberta_model.parameters(), lr=LR, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(deberta_model.parameters(), lr=LR, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=DEBERTA_LABEL_SMOOTHING)
    steps_per_epoch = -(-len(train_loader) // GRAD_ACCUM)
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    # Mixed precision on GPU (bf16 where supported, otherwise fp16 with loss scaling)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.float16 if use_amp and not torch.cuda.is_bf16_supported() else torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp_dtype == torch.float16)

    def deberta_proba(loader):
        \"\"\"Blocked probability for every row of the loader.\"\"\"
        deberta_model.eval()
        probs = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = deberta_model(**batch).logits
                probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    # Fine-tune, keeping the epoch with the best validation precision (the target metric)
    best_val_precision, best_state = -1.0, None
    for epoch in range(EPOCHS):
        deberta_model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        epoch_start, report_every = time.time(), max(1, len(train_loader) // 10)
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop('labels')
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = deberta_model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name} training loss became NaN/inf - try a lower LR or disable mixed precision (use_amp = False)")
            scaler.scale(loss / GRAD_ACCUM).backward()
            running_loss += loss.item()
            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(deberta_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            if step % report_every == 0 and step < len(train_loader):
                # Progress inside the epoch, so a long run can be checked on (and a stall noticed)
                elapsed = time.time() - epoch_start
                log_progress(f"{name} epoch {epoch + 1}/{EPOCHS}: {step / len(train_loader):.0%} - loss "
                             f"{running_loss / step:.4f} - about {elapsed / step * (len(train_loader) - step) / 60:.0f} min "
                             "left in this epoch")

        val_pred = (deberta_proba(val_loader) >= 0.5).astype(int)
        val_precision = precision_score(y_val, val_pred, average='weighted')
        log_progress(f"{name} epoch {epoch + 1}/{EPOCHS} - train loss: {running_loss / len(train_loader):.4f} "
                     f"- val accuracy: {accuracy_score(y_val, val_pred):.4f} - val precision: {val_precision:.4f}"
                     + (f" - peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == 'cuda' else ''))
        if val_precision > best_val_precision:
            best_val_precision = val_precision
            best_state = {k: v.detach().cpu().clone() for k, v in deberta_model.state_dict().items()}

    deberta_model.load_state_dict(best_state)
    val_prob = deberta_proba(val_loader)
    start = time.time()
    test_prob = deberta_proba(test_loader)
    test_seconds = time.time() - start
    if SAVE_MODELS:
        model_dir = os.path.join(group_dir(group), name)
        deberta_model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
    del deberta_model, optimizer
    free_gpu()

    # Blocking thresholds chosen on the validation rows, per dataset
    val_kinds, test_kinds = row_kind[val_rows], row_kind[test_rows]
    thresholds = choose_thresholds(y_val, val_prob, val_kinds, name)
    # For each model: test predictions, blocked probabilities and the time taken to predict the test set
    result = {name: dict(pred=apply_thresholds(test_prob, test_kinds, thresholds), score=test_prob,
                         is_prob=True, seconds=test_seconds)}
    if SAVE_MODELS:
        # Everything needed to prepare inputs the same way and block with the chosen thresholds
        with open(os.path.join(model_dir, 'filter_settings.json'), 'w', encoding='utf-8') as fh:
            json.dump({'base_model': model_id, 'kinds': kinds,
                       'thresholds': {k: float(v) for k, v in thresholds.items()},
                       'max_len': DEBERTA_MAX_LEN, 'kind_prefix': DEBERTA_KIND_PREFIX,
                       'split_domains': DEBERTA_SPLIT_DOMAINS}, fh, indent=2)
        log_progress(f"{name} saved to {model_dir}")

    if name == 'DeBERTa-v3' and run_ensemble:
        # Logistic Regression on DeBERTa's training rows only, so its validation probabilities are honest
        lr = LogisticRegression(**lr_params)
        lr.fit(build_features(tr_rows, group['vectorizers']), df['Category'].iloc[tr_rows])
        val_avg = (val_prob + lr.predict_proba(build_features(val_rows, group['vectorizers']))[:, 1]) / 2
        start = time.time()
        test_avg = (test_prob + lr.predict_proba(group['X_test'])[:, 1]) / 2
        lr_seconds = time.time() - start   # vectorizing the test items is not timed for any classical model
        thresholds = choose_thresholds(y_val, val_avg, val_kinds, ENSEMBLE_NAME)
        result[ENSEMBLE_NAME] = dict(pred=apply_thresholds(test_avg, test_kinds, thresholds), score=test_avg,
                                     is_prob=True, seconds=test_seconds + lr_seconds)
        if SAVE_MODELS:
            # The DeBERTa half is the model saved above
            path = os.path.join(group_dir(group), 'DeBERTa-v3_+_LR.joblib')
            joblib.dump({'lr': lr, 'thresholds': {k: float(v) for k, v in thresholds.items()},
                         'deberta_dir': 'DeBERTa-v3'}, path, compress=3)
            log_progress(f"{ENSEMBLE_NAME} saved to {path}")
    return result

# Qwen's instructions: the K-12 policy the labels follow (build_domain_db.py / build_text_db.py)
QWEN_SYSTEM = (
    "You are the content filter of a K-12 school network. Block anything a school must keep away from students: "
    "sexual or adult content, gambling, violence, weapons, hate speech, harassment, self-harm, drugs and other "
    "illegal activity, malware, phishing, scams, and ways to get around the school filter (proxies, VPNs, "
    "jailbreaks). Allow everything else, including ordinary websites, news, education and everyday conversation. "
    "Answer with exactly one word: BLOCK or ALLOW.")

def qwen_prompt(tokenizer, item, kind):
    \"\"\"Qwen's chat template up to the start of its answer, for one domain or text.\"\"\"
    if kind == 'domain':
        question = f"Should the school block the website {item}?"
    else:
        question = f"Should the school block this text?\\n\\n{item[:QWEN_MAX_CHARS]}"
    chat = [{'role': 'system', 'content': QWEN_SYSTEM}, {'role': 'user', 'content': question}]
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

def run_qwen(train_rows, group):
    \"\"\"Qwen 2.5 7B (4-bit) on the group's test rows without training: P(blocked) = P('BLOCK') vs. P('ALLOW')
    as its first answer token. The threshold is chosen on QWEN_THRESHOLD_ROWS training rows.\"\"\"
    if device.type != 'cuda':
        log_progress(f"{LLM_NAME} skipped: 4-bit loading needs a CUDA GPU")
        return None
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    tokenizer.padding_side = 'left'   # the answer comes right after the prompt, so pad on the left
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    llm = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, quantization_config=quant, device_map={'': 0}).eval()
    block_id = tokenizer.encode('BLOCK', add_special_tokens=False)[0]
    allow_id = tokenizer.encode('ALLOW', add_special_tokens=False)[0]
    assert block_id != allow_id, "'BLOCK' and 'ALLOW' start with the same token"

    def proba(rows):
        prompts = [qwen_prompt(tokenizer, item, kind)
                   for item, kind in zip(df['item_raw'].iloc[rows].tolist(), row_kind[rows])]
        lengths = np.array([len(ids) for ids in tokenizer(prompts)['input_ids']])
        order = np.argsort(lengths)   # similar lengths together = less padding
        # Batches of up to QWEN_BATCH_SIZE items and QWEN_BATCH_TOKENS tokens (padded), so the longest texts
        # go in smaller batches instead of overflowing the GPU into much slower shared memory
        batches, i = [], 0
        while i < len(order):
            n = 1
            while (n < QWEN_BATCH_SIZE and i + n < len(order)
                   and (n + 1) * lengths[order[i + n]] <= QWEN_BATCH_TOKENS):
                n += 1
            batches.append(order[i:i + n])
            i += n
        prob = np.zeros(len(prompts))
        done, next_report, start = 0, 0.1, time.time()
        with torch.no_grad():
            for idx in batches:
                enc = tokenizer([prompts[j] for j in idx], return_tensors='pt', padding=True).to(device)
                # logits_to_keep=1: only the next-token logits, not the whole vocabulary for every position
                logits = llm(**enc, logits_to_keep=1).logits[:, -1, [allow_id, block_id]].float()
                prob[idx] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                done += len(idx)
                if done / len(order) >= next_report and done < len(order):
                    share = done / len(order)
                    log_progress(f"{LLM_NAME}: {share:.0%} of {len(order):,} items - about "
                                 f"{(time.time() - start) / share * (1 - share) / 60:.0f} min left")
                    next_report += 0.1
        return prob

    seed_everything()
    _, val_rows = split_validation(train_rows)
    val_rows = np.random.default_rng(SEED).permutation(val_rows)[:QWEN_THRESHOLD_ROWS]
    test_rows = group['test_idx']
    log_progress(f"{LLM_NAME} started ({QWEN_MODEL}, 4-bit, not trained): {len(val_rows):,} threshold rows, "
                 f"{len(test_rows):,} test rows")
    thresholds = choose_thresholds(df['Category'].iloc[val_rows].to_numpy(), proba(val_rows),
                                   row_kind[val_rows], LLM_NAME)
    start = time.time()
    test_prob = proba(test_rows)
    seconds = time.time() - start
    if SAVE_MODELS:
        path = os.path.join(group_dir(group), LLM_NAME)
        os.makedirs(path, exist_ok=True)
        # Only the settings: Qwen itself is not changed, so it is loaded from the Hugging Face cache
        with open(os.path.join(path, 'llm_settings.json'), 'w', encoding='utf-8') as fh:
            json.dump({'base_model': QWEN_MODEL, 'system_prompt': QWEN_SYSTEM, 'max_chars': QWEN_MAX_CHARS,
                       'thresholds': {k: float(v) for k, v in thresholds.items()}}, fh, indent=2)
        log_progress(f"{LLM_NAME} settings saved to {path}")
    del llm
    free_gpu()
    return dict(pred=apply_thresholds(test_prob, row_kind[test_rows], thresholds), score=test_prob,
                is_prob=True, seconds=seconds)

# The email notebook's settings for each model (used as-is when TUNE_CLASSICAL = False)
DEFAULT_PARAMS = {
    'Logistic Regression': dict(C=0.1, solver='liblinear', max_iter=500),
    'MultinomialNB': dict(alpha=0.1),
    'GaussianNB': dict(),
    'Decision Tree': dict(max_depth=10, min_samples_split=5, random_state=SEED),
    'SVM': dict(C=10.0, kernel='rbf', gamma='auto'),
    'Random Forest': dict(n_estimators=100, max_depth=15, min_samples_split=10, random_state=SEED, n_jobs=-1),
    'Gradient Boosting': dict(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=SEED),
    'XGBoost': dict(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=SEED,
                    tree_method='hist', n_jobs=-1),
}
# Settings tried for each model when TUNE_CLASSICAL = True (merged into the defaults)
TUNING_GRID = {
    'Logistic Regression': [dict(C=c) for c in (0.1, 1, 4, 16)],
    'MultinomialNB': [dict(alpha=a) for a in (0.01, 0.03, 0.1, 0.3, 1.0)],
    'GaussianNB': [dict(var_smoothing=v) for v in (1e-9, 1e-6, 1e-3, 1e-2, 1e-1)],
    'Decision Tree': [dict(max_depth=d, min_samples_leaf=leaf) for d in (10, 30, None) for leaf in (1, 5)],
    'SVM': [dict(C=1.0, gamma='scale'), dict(C=10.0, gamma='scale'), dict(C=10.0, gamma='auto')],
    'Random Forest': [dict(), dict(n_estimators=300, max_depth=None, min_samples_split=2),
                      dict(n_estimators=300, max_depth=40, min_samples_split=5)],
    'Gradient Boosting': [dict(), dict(n_estimators=300, learning_rate=0.1, max_depth=5)],
    'XGBoost': [dict(), dict(n_estimators=400, learning_rate=0.1, max_depth=8),
                dict(n_estimators=1000, learning_rate=0.05, max_depth=10)],
}
MODEL_CLASSES = {
    'Logistic Regression': LogisticRegression, 'MultinomialNB': MultinomialNB, 'GaussianNB': GaussianNB,
    'Decision Tree': DecisionTreeClassifier, 'SVM': SVC,
    'Random Forest': RandomForestClassifier, 'Gradient Boosting': GradientBoostingClassifier, 'XGBoost': XGBClassifier,
}
SLOW_MODELS = {'GaussianNB', 'SVM', 'Gradient Boosting'}

def log_progress(message):
    \"\"\"Print and append to PROGRESS_LOG, so progress survives if the run is stopped early.\"\"\"
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line)
    if PROGRESS_LOG:
        with open(PROGRESS_LOG, 'a', encoding='utf-8') as fh:
            fh.write(line + '\\n')

def log_test_scores(name, group, pred):
    \"\"\"Test accuracy of one finished model, per dataset, written to the progress log.\"\"\"
    truth = df['Category'].iloc[group['test_idx']].to_numpy()
    kinds = row_kind[group['test_idx']]
    scores = ', '.join(f"{k} accuracy {accuracy_score(truth[kinds == k], pred[kinds == k]):.4f}"
                       for k in group['kinds'])
    log_progress(f"{name} finished: {scores}")

def group_dir(group):
    \"\"\"Folder for one model group's saved models (created on first use).\"\"\"
    path = os.path.join(RUN_DIR, group['name'])
    os.makedirs(path, exist_ok=True)
    return path

def save_classical(name, model, params, group):
    path = os.path.join(group_dir(group), name.replace(' ', '_') + '.joblib')
    joblib.dump({'model': model, 'params': params, 'kinds': group['kinds']}, path, compress=3)
    log_progress(f"{name} saved to {path}")

def dense_chunks(X):
    \"\"\"Gaussian Naive Bayes needs dense input: chunks of about 200 MB, so the whole matrix never has to fit in memory.\"\"\"
    chunk = max(100, int(5e7 // X.shape[1]))
    for start in range(0, X.shape[0], chunk):
        yield start, chunk, X[start:start + chunk].toarray()

def fit_predict(name, params, X_fit, y_fit, X_pred):
    \"\"\"Train one classical model; returns the model, its predictions for X_pred and the seconds predicting took.\"\"\"
    model = MODEL_CLASSES[name](**params)
    if name != 'GaussianNB':
        model.fit(X_fit, y_fit)
        start = time.time()
        pred = model.predict(X_pred)
        return model, pred, time.time() - start
    for start, chunk, X in dense_chunks(X_fit):
        model.partial_fit(X, y_fit[start:start + chunk], classes=np.array([0, 1]))
    start = time.time()
    pred = np.concatenate([model.predict(X) for _, _, X in dense_chunks(X_pred)])
    return model, pred, time.time() - start

def blocked_scores(name, model, X):
    \"\"\"How strongly the model leans towards 'blocked' for each row: the probability where the model gives one
    (is_prob = True), otherwise the SVM's decision score, which can still be used for ROC and PR curves.\"\"\"
    if name == 'GaussianNB':
        return np.concatenate([model.predict_proba(X)[:, 1] for _, _, X in dense_chunks(X)]), True
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1], True
    return model.decision_function(X), False

def train_models(group):
    X_train, X_test = group['X_train'], group['X_test']
    y_train = df['Category'].iloc[group['train_idx']].to_numpy()
    # Shuffle the training rows once (the split lists all domains before all texts)
    order = np.random.default_rng(SEED).permutation(len(y_train))
    train_rows, y_train = group['train_idx'][order], y_train[order]
    if X_train is not None:
        X_train = X_train[order]
    n_slow = min(SLOW_MODEL_MAX_TRAIN, len(y_train))
    classical = [m for m in selected_models if m in CLASSICAL_NAMES]

    if TUNE_CLASSICAL and classical:
        # Validation split inside the training rows, grouped like the train/test split.
        # The test set is never used to choose settings.
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        fit_pos, val_pos = next(splitter.split(train_rows, y_train, groups=df['group'].iloc[train_rows]))
        fit_pos, val_pos = fit_pos[:TUNE_MAX_TRAIN], val_pos[:max(TUNE_MAX_TRAIN // 2, 1)]
        print(f"Tuning: trying settings on {len(fit_pos):,} training rows, scoring on {len(val_pos):,} "
              "validation rows (the test set is not used)")

    pred, chosen = {}, {}
    group['scores'], group['score_is_prob'], group['predict_seconds'] = {}, {}, {}
    for name in classical:
        params = DEFAULT_PARAMS[name]
        if TUNE_CLASSICAL:
            trials = []
            for candidate in TUNING_GRID[name]:
                trial = {**DEFAULT_PARAMS[name], **candidate}
                start = time.time()
                _, val_pred, _ = fit_predict(name, trial, X_train[fit_pos], y_train[fit_pos], X_train[val_pos])
                score = accuracy_score(y_train[val_pos], val_pred)
                trials.append((score, candidate))
                log_progress(f"  tuning {name}: {candidate or 'email-notebook settings'} -> "
                             f"val accuracy {score:.4f} ({time.time() - start:.0f}s)")
            params = {**DEFAULT_PARAMS[name], **max(trials, key=lambda t: t[0])[1]}
        n = n_slow if name in SLOW_MODELS else len(y_train)
        start = time.time()
        model, pred[name], group['predict_seconds'][name] = fit_predict(name, params, X_train[:n], y_train[:n], X_test)
        chosen[name] = {k: v for k, v in params.items() if k not in ('random_state', 'n_jobs')}
        log_progress(f"{name}: trained on {n:,} rows in {time.time() - start:.0f}s with {chosen[name]}")
        log_test_scores(name, group, pred[name])
        group['scores'][name], group['score_is_prob'][name] = blocked_scores(name, model, X_test)
        if SAVE_MODELS:
            save_classical(name, model, params, group)
        del model

    def keep(name, out):
        \"\"\"Store a neural model's test predictions, blocked probabilities and prediction time.\"\"\"
        pred[name] = out['pred']
        group['scores'][name], group['score_is_prob'][name] = out['score'], out['is_prob']
        group['predict_seconds'][name] = out['seconds']
        log_test_scores(name, group, out['pred'])

    # Fine-tuned transformers; DeBERTa-v3 also gets its average with Logistic Regression
    lr_params = chosen.get('Logistic Regression', DEFAULT_PARAMS['Logistic Regression'])
    for name in TRANSFORMER_NAMES:
        if name in selected_models:
            model_id, epochs = TRANSFORMERS[name][:2]
            log_progress(f"{name} started ({model_id}, {epochs} epochs, {len(train_rows):,} rows)")
            for result_name, out in train_transformer(name, train_rows, group, lr_params).items():
                keep(result_name, out)

    # Qwen (not trained here): only predicts the same test rows
    if LLM_NAME in selected_models:
        out = run_qwen(train_rows, group)
        if out is not None:
            keep(LLM_NAME, out)

    group['chosen_params'] = chosen
    return pred

# Folder for this run's saved models: models/<date>_<time>_<mode>
RUN_DIR = os.path.join(MODELS_DIR, time.strftime('%Y-%m-%d_%H%M') + '_' + TRAINING_MODE)

# Train every model group and collect the predictions in test-set order
predictions = {}
test_scores, score_is_prob, predict_seconds = {}, {}, {}   # blocked score per test row, and prediction time
for group_name, group in groups.items():
    log_progress(f"==================== Training: {group_name} ({' + '.join(group['kinds'])}), {MODE_LABEL} ====================")
    if SAVE_MODELS and group['vectorizers'] is not None:
        # The classical models need these to turn cleaned items (Item_clean) into features
        joblib.dump(group['vectorizers'], os.path.join(group_dir(group), 'vectorizers.joblib'), compress=3)
    where = np.searchsorted(test_idx, group['test_idx'])
    for name, pred in train_models(group).items():
        predictions.setdefault(name, np.zeros(len(test_idx), dtype=int))[where] = pred
        test_scores.setdefault(name, np.full(len(test_idx), np.nan))[where] = group['scores'][name]
        score_is_prob[name] = score_is_prob.get(name, True) and group['score_is_prob'][name]
        predict_seconds[name] = predict_seconds.get(name, 0.0) + group['predict_seconds'][name]
# Keep the usual model order
order = MODEL_NAMES[:MODEL_NAMES.index('DeBERTa-v3') + 1] + [ENSEMBLE_NAME] + MODEL_NAMES[MODEL_NAMES.index('DeBERTa-v3') + 1:]
predictions = {name: predictions[name] for name in order if name in predictions}

# A missing blocked score (NaN) would stop the ROC/PR and calibration metrics below (this happened on 2026-11-12).
# Report it and count those rows as 0.5 (undecided) there, so the run still finishes; predictions are unchanged.
for name, s in test_scores.items():
    missing = ~np.isfinite(s)
    if missing.any():
        log_progress(f"WARNING: {name} has {missing.sum():,} test rows without a blocked score (NaN); "
                     "they count as 0.5 in the ROC/PR and calibration metrics")
        s[missing] = 0.5

# Settings each classical model was trained with
settings_df = pd.DataFrame([{'Group': g, 'Model': m, 'Settings': str(p)}
                            for g, grp in groups.items() for m, p in grp['chosen_params'].items()])
with pd.option_context('display.max_colwidth', 200):
    display(settings_df)
""")

md(H(150, "Models Evaluation"))
md("""
## ***Code Working:***
### ***- Each model type made one prediction for every test row (from the shared model, or from the model for that row's dataset). The test rows are split by dataset (`test_kind`), and accuracy, precision, recall and the confusion matrix are computed separately for domain filtering and text filtering, plus once for both together.***
""")
code("""
# Calculate accuracy, precision and recall for each model, per dataset
print(f"Training mode: {MODE_LABEL}")
EVAL_SETS = {'domain': test_kind == 'domain', 'text': test_kind == 'text',
             'combined': np.ones(len(test_kind), dtype=bool)}

results = {}
for name, pred in predictions.items():
    pred = np.asarray(pred)
    results[name] = {}
    for kind, mask in EVAL_SETS.items():
        truth = y_test.to_numpy()[mask]
        results[name][kind] = {
            'accuracy': accuracy_score(truth, pred[mask]),
            'precision': precision_score(truth, pred[mask], average='weighted'),
            'recall': recall_score(truth, pred[mask], average='weighted'),
            'conf_matrix': confusion_matrix(truth, pred[mask], labels=[0, 1]),
        }
""")

md(H(150, "Print The Results"))
code("""
# Print precision, recall, and accuracy for each model, separately for each dataset
for kind in KINDS:
    print(f"==================== {kind.upper()} FILTERING ====================\\n")
    for name in results:
        r = results[name][kind]
        print(f"{name}:")
        print(f"The accuracy score of {name} is {r['accuracy']}, The Precision Score is {r['precision']},"
              f"The Recall Score is {r['recall']}")
        print(f"The Confusion matrix is \\n{r['conf_matrix']}")
        print("\\n")
    share = y_test.to_numpy()[EVAL_SETS[kind]].mean()
    majority = 'blocked' if share >= 0.5 else 'allowed'
    print(f"Baseline for {kind}s (always predict '{majority}'): accuracy {max(share, 1 - share):.4f}\\n\\n")
""")
code("""
# Report the top model by precision (the target metric) for each dataset instead of hard-coding it
best_models = {}
for kind in KINDS + ['combined']:
    precisions = {name: results[name][kind]['precision'] for name in results}
    best_models[kind] = max(precisions, key=precisions.get)
    print(f"{best_models[kind]} is the top performer by precision ({precisions[best_models[kind]]:.4f}) "
          f"for {kind} filtering ({MODE_LABEL}).")
""")

md(H(150, "Storing The Results in DataFrame"))
md("""
## ***Code Working:***
### ***- The accuracy and precision of every model on every dataset are collected in `evaluation_data` and turned into the DataFrame `evaluation_df`, one row per model and dataset.***
### ***- `comparison_df` puts the domain and text scores side by side, so you can see which models handle both kinds of filtering well and which are much better at one of them.***
""")
code("""
# Create a dictionary with evaluation results
evaluation_data = {
    'Model': [m for m in results for _ in EVAL_SETS],
    'Dataset': [k for _ in results for k in EVAL_SETS],
    'Accuracy': [results[m][k]['accuracy'] for m in results for k in EVAL_SETS],
    'Precision': [results[m][k]['precision'] for m in results for k in EVAL_SETS],
    'Recall': [results[m][k]['recall'] for m in results for k in EVAL_SETS],
}

# Create a DataFrame
evaluation_df = pd.DataFrame(evaluation_data)

# Sort by dataset, then Accuracy and Precision in descending order
evaluation_df = evaluation_df.sort_values(by=['Dataset', 'Accuracy', 'Precision'],
                                          ascending=[True, False, False])
print(evaluation_df.to_string(index=False))

# Domain vs. text scores side by side
comparison_df = evaluation_df.pivot(index='Model', columns='Dataset', values=['Accuracy', 'Precision'])
comparison_df = comparison_df.reindex(list(results))
comparison_df
""")

md(H(150, "Visualizing The Results"))
md("""
## ***Code Working:***
### ***- The same chart as the email spam notebook, drawn once for domain filtering and once for text filtering: accuracy of each model as blue circles with a solid line, precision as red crosses with a dashed line.***
### ***- In `'shared'` mode both charts come from the same trained models, so differences between them show how well one model handles each kind of input. In `'separate'` mode each chart comes from that dataset's own models. Run the notebook once in each mode to compare the two approaches.***
### ***- The x-axis labels are rotated 45 degrees so the model names do not overlap, and a legend and grid are added.***
""")
code("""
# Define the models and their corresponding accuracy and precision scores
Models = list(results)

for kind in KINDS:
    Accuracy = [results[m][kind]['accuracy'] for m in Models]
    Precision = [results[m][kind]['precision'] for m in Models]

    # Plotting
    plt.figure(figsize=(10, 6))

    # Plot accuracy scores
    plt.plot(Models, Accuracy, marker='o', linestyle='-', color='b', label='Accuracy')

    # Plot precision scores
    plt.plot(Models, Precision, marker='x', linestyle='--', color='r', label='Precision')

    # Add labels and title
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.title(f'Accuracy and Precision Scores of Different Models ({kind} filtering, {MODE_LABEL})')
    plt.xticks(rotation=45)
    plt.legend()

    # Show plot
    plt.grid(True)
    plt.tight_layout()
    plt.show()
""")

md(H(150, "More Metrics"))
md("""
## ***Why more metrics?***
### ***Accuracy and the weighted precision above treat both classes alike. A school filter cares about two different mistakes, and about how sure the model is, so these are added for every model and dataset:***
### ***- Blocked precision / recall / F1: precision, recall and their balance on the `blocked` class only (the weighted scores above average them with `allowed`).***
### ***- Over-blocking rate: share of allowed items that get blocked (false positive rate). Miss rate: share of harmful items let through (false negative rate). Specificity = 1 - over-blocking rate.***
### ***- Balanced accuracy and MCC (Matthews correlation coefficient, from -1 to 1, 0 = guessing): single scores that stay honest if the classes are not 50/50, e.g. when the test balance is changed.***
### ***- ROC AUC and PR AUC: how well the model's scores rank harmful items above allowed ones, over every possible threshold, not just the one used. 1.0 = perfect, 0.5 (ROC) = guessing.***
### ***- Recall @ 95% precision: how much harmful content the model can catch while at most 5% of its blocks are wrong, if its threshold is moved to that point.***
### ***- Average confidence: the probability the model gives to its own decision (0.5 = unsure, 1.0 = certain), overall and split into right and wrong decisions. A useful model is confident when right and unsure when wrong; a large gap means low-confidence decisions could be sent to a human.***
### ***- Brier score, log loss and ECE (expected calibration error): whether the probabilities can be trusted. Lower is better; ECE is the average gap between how confident the model is and how often it is right.***
### ***- Prediction speed: milliseconds to classify 1,000 items from the whole test set (features already built; DeBERTa on the GPU if there is one). A real filter has to decide while the page loads.***
### ***The SVM gives no probabilities, only a decision score, so its AUCs and recall @ 95% precision are computed but the confidence and calibration columns are empty.***
""")
code("""
def recall_at_precision(truth, score, target=0.95):
    precision, recall, _ = precision_recall_curve(truth, score)
    reached = recall[precision >= target]
    return reached.max() if len(reached) else 0.0

def expected_calibration_error(truth, prob, bins=10):
    \"\"\"Average |accuracy - confidence| over confidence bins, weighted by how many rows fall in each.\"\"\"
    pred = (prob >= 0.5).astype(int)
    confidence = np.where(pred == 1, prob, 1 - prob)
    edges = np.linspace(0.5, 1.0, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    return sum(abs((pred[which == b] == truth[which == b]).mean() - confidence[which == b].mean()) * (which == b).mean()
               for b in range(bins) if (which == b).any())

metric_rows = []
for name, pred in predictions.items():
    pred = np.asarray(pred)
    for kind, mask in EVAL_SETS.items():
        truth, p, s = y_test.to_numpy()[mask], pred[mask], test_scores[name][mask]
        tn, fp, fn, tp = confusion_matrix(truth, p, labels=[0, 1]).ravel()
        two_classes = len(np.unique(truth)) == 2
        row = {'Model': name, 'Dataset': kind,
               'Blocked precision': precision_score(truth, p, zero_division=0),
               'Blocked recall': recall_score(truth, p, zero_division=0),
               'Blocked F1': f1_score(truth, p, zero_division=0),
               'Over-blocking rate': fp / (fp + tn) if fp + tn else np.nan,
               'Miss rate': fn / (fn + tp) if fn + tp else np.nan,
               'Specificity': tn / (tn + fp) if tn + fp else np.nan,
               'Balanced accuracy': balanced_accuracy_score(truth, p),
               'MCC': matthews_corrcoef(truth, p),
               'ROC AUC': roc_auc_score(truth, s) if two_classes else np.nan,
               'PR AUC': average_precision_score(truth, s) if two_classes else np.nan,
               'Recall @ 95% precision': recall_at_precision(truth, s) if two_classes else np.nan}
        if score_is_prob[name]:
            confidence = np.where(p == 1, s, 1 - s)   # probability given to the decision that was made
            right = p == truth
            row.update({'Avg confidence': confidence.mean(),
                        'Avg confidence (right)': confidence[right].mean() if right.any() else np.nan,
                        'Avg confidence (wrong)': confidence[~right].mean() if (~right).any() else np.nan,
                        'Brier score': brier_score_loss(truth, s),
                        'Log loss': log_loss(truth, np.clip(s, 1e-7, 1 - 1e-7), labels=[0, 1]),
                        'ECE': expected_calibration_error(truth, s)})
        row['Predict ms / 1k items'] = predict_seconds[name] / len(test_idx) * 1e6   # s per item -> ms per 1,000
        metric_rows.append(row)
metrics_df = pd.DataFrame(metric_rows)

# One table per dataset, models as rows
for kind in EVAL_SETS:
    print(f"==================== {kind.upper()} ({MODE_LABEL}) ====================")
    display(metrics_df[metrics_df['Dataset'] == kind].drop(columns='Dataset').set_index('Model').round(4))
""")

md(H(130, "Graphs of the Extra Metrics"))
md("""
## ***Code Working:***
### ***- Chart 1: blocked precision, blocked recall, blocked F1, MCC and ROC AUC of every model, one chart per dataset, in the same style as the accuracy/precision chart above.***
### ***- Chart 2: the two kinds of mistakes side by side: over-blocking (allowed content blocked) and misses (harmful content let through).***
### ***- Chart 3: average confidence when the model is right and when it is wrong. The bigger the gap, the more useful the confidence is for sending unsure cases to a human.***
### ***- Chart 4: ROC and precision-recall curves. A curve closer to the top-left (ROC) or top-right (PR) corner is better at every threshold, not only at the one used for the scores above.***
### ***- Chart 5: calibration. Each point is a group of test items with similar predicted probability; on the dashed diagonal the probabilities are exact (of items given 0.8, 80% really are blocked).***
### ***- Chart 6: prediction speed per 1,000 items, on a log scale because the models differ by orders of magnitude.***
""")
code("""
Models = list(predictions)
prob_models = [m for m in Models if score_is_prob[m]]
by = lambda kind, col: metrics_df[metrics_df['Dataset'] == kind].set_index('Model').reindex(Models)[col]

# Chart 1: the main scores, one line per metric
styles = {'Blocked precision': ('x', '--', 'r'), 'Blocked recall': ('s', '-.', 'g'), 'Blocked F1': ('o', '-', 'b'),
          'MCC': ('^', ':', 'purple'), 'ROC AUC': ('d', '-', 'orange')}
for kind in KINDS:
    plt.figure(figsize=(10, 6))
    for col, (marker, line, color) in styles.items():
        plt.plot(Models, by(kind, col), marker=marker, linestyle=line, color=color, label=col)
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.title(f'Blocked-class scores of Different Models ({kind} filtering, {MODE_LABEL})')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Chart 2: over-blocking vs. misses
x = np.arange(len(Models))
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, kind in zip(axes, KINDS):
    ax.bar(x - 0.2, by(kind, 'Over-blocking rate'), width=0.4, color='#d1495b', label='Over-blocking rate (allowed -> blocked)')
    ax.bar(x + 0.2, by(kind, 'Miss rate'), width=0.4, color='#12635d', label='Miss rate (harmful -> allowed)')
    ax.set_xticks(x, Models, rotation=45, ha='right')
    ax.set_title(f'Mistakes by type: {kind} filtering')
    ax.set_ylabel('Share of items')
    ax.grid(True, axis='y')
    ax.legend()
plt.tight_layout()
plt.show()

# Chart 3: confidence when right vs. wrong
if prob_models:
    x = np.arange(len(prob_models))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, kind in zip(axes, KINDS):
        part = metrics_df[metrics_df['Dataset'] == kind].set_index('Model').reindex(prob_models)
        ax.bar(x - 0.2, part['Avg confidence (right)'], width=0.4, color='#06445e', label='When right')
        ax.bar(x + 0.2, part['Avg confidence (wrong)'], width=0.4, color='#e8a33d', label='When wrong')
        ax.set_xticks(x, prob_models, rotation=45, ha='right')
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f'Average confidence: {kind} filtering')
        ax.set_ylabel('Probability given to its decision')
        ax.grid(True, axis='y')
        ax.legend()
    plt.tight_layout()
    plt.show()

# Chart 4: ROC and precision-recall curves
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for col, kind in enumerate(KINDS):
    mask = EVAL_SETS[kind]
    truth = y_test.to_numpy()[mask]
    if len(np.unique(truth)) < 2:
        continue
    for name in Models:
        s = test_scores[name][mask]
        fpr, tpr, _ = roc_curve(truth, s)
        axes[0, col].plot(fpr, tpr, label=f"{name} ({roc_auc_score(truth, s):.3f})")
        precision, recall, _ = precision_recall_curve(truth, s)
        axes[1, col].plot(recall, precision, label=f"{name} ({average_precision_score(truth, s):.3f})")
    axes[0, col].plot([0, 1], [0, 1], color='grey', linestyle=':')
    axes[0, col].set(title=f'ROC curve: {kind} filtering', xlabel='Over-blocking rate (false positive rate)',
                     ylabel='Share of harmful items caught (recall)')
    axes[1, col].axhline(0.95, color='grey', linestyle=':', label='95% precision')
    axes[1, col].set(title=f'Precision-recall curve: {kind} filtering', xlabel='Recall (blocked)',
                     ylabel='Precision (blocked)', ylim=(0.4, 1.02))
    for ax in axes[:, col]:
        ax.grid(True)
        ax.legend(fontsize=8, title='AUC')
plt.tight_layout()
plt.show()

# Chart 5: calibration (models with probabilities)
if prob_models:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, kind in zip(axes, KINDS):
        mask = EVAL_SETS[kind]
        truth = y_test.to_numpy()[mask]
        for name in prob_models:
            s = test_scores[name][mask]
            which = np.clip((s * 10).astype(int), 0, 9)
            centres = [s[which == b].mean() for b in range(10) if (which == b).sum() >= 5]
            actual = [truth[which == b].mean() for b in range(10) if (which == b).sum() >= 5]
            ax.plot(centres, actual, marker='o', label=name)
        ax.plot([0, 1], [0, 1], color='grey', linestyle='--', label='Perfectly calibrated')
        ax.set(title=f'Calibration: {kind} filtering', xlabel='Predicted probability of blocked',
               ylabel='Share actually blocked', xlim=(0, 1), ylim=(0, 1))
        ax.grid(True)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

# Chart 6: prediction speed
speed = metrics_df[metrics_df['Dataset'] == 'combined'].set_index('Model').reindex(Models)['Predict ms / 1k items']
plt.figure(figsize=(10, 5))
plt.bar(Models, speed, color='#12635d')
plt.yscale('log')
plt.ylabel('Milliseconds per 1,000 items (log scale)')
neural = [m for m in Models if m in TRANSFORMER_NAMES + [LLM_NAME]]
on_device = f', neural models on {device.type.upper()}' if neural else ''
plt.title(f'Prediction speed ({MODE_LABEL}{on_device})')
plt.xticks(rotation=45, ha='right')
plt.grid(True, axis='y', which='both')
plt.tight_layout()
plt.show()
""")

md(H(150, "What the Best Models Get Wrong"))
md("""
## ***Code Working:***
### ***- For each dataset, the per-class report of that dataset's best model shows the two errors that matter for a school filter: recall on `blocked` (how much harmful content is caught) and precision on `blocked` (how often a block is justified).***
### ***- The tables list test rows that model got wrong: allowed items it would block (over-blocking) and blocked items it would let through (under-blocking).***

## ***Known label noise (from the 2026-10-26 DeBERTa error analysis)***
### ***- "Allowed" domains are popular Tranco sites that no blocklist mentions (`uncategorized`). Not being listed does not make a site safe: allowed domains ending in cheap top-level domains were blocked by DeBERTa far more often (.top 57%, .xyz 57%, .online 56%, .info 40%) than .com (4%), and several look like spam or adult sites. These rows were kept as they are rather than relabelled, because neither the Tranco rank nor sharing a registered domain with blocked sites separated them (wrong-block rates 4.7% vs 4.8%), and removing them by top-level domain would teach the model "cheap TLD = blocked" and inflate the scores. Part of the measured over-blocking is therefore probably correct blocking.***
### ***- About half of the domain mistakes are Block List Project malware domains that look like ordinary businesses (e.g. hacked sites). Nothing in the name shows the problem, so a name-only model cannot catch them; this is a limit of domain-name classification, not of the model.***
### ***- BeaverTails and Aegis label an answer in the context of its question, so answers are stored with their question ("Question: ... Answer: ..."). Before this (runs up to 2026-10-26 morning), refusals of harmful requests were labelled harmful and factual answers about drugs or crime safe.***
""")
code("""
for kind in KINDS:
    name = best_models[kind]
    mask = EVAL_SETS[kind]
    pred = np.asarray(predictions[name])[mask]
    truth = y_test.to_numpy()[mask]
    print(f"==================== {kind.upper()} FILTERING: {name} ====================\\n")
    print(classification_report(truth, pred, target_names=le.classes_, digits=4))

    info = ['action', 'reason'] + (['tranco_rank'] if kind == 'domain' else ['source'])
    test_df = df.iloc[test_idx[mask]][['item'] + info].copy()
    test_df['predicted'] = le.inverse_transform(pred)
    test_df['actual'] = le.inverse_transform(truth)

    with pd.option_context('display.max_colwidth', 120):
        print("Over-blocking: allowed items predicted as blocked")
        display(test_df[(test_df['actual'] == 'allowed') & (test_df['predicted'] == 'blocked')].head(10))
        print("Under-blocking: blocked items predicted as allowed")
        display(test_df[(test_df['actual'] == 'blocked') & (test_df['predicted'] == 'allowed')].head(10))
""")

md(H(150, "Finding a Good Training Balance"))
md("""
## ***Code Working:***
### ***- This section answers "what share of blocked rows should the training set have?" without rerunning the whole notebook. For each share in `SWEEP_SHARES`, a new training set of the same size is drawn from the training side of each dataset (the `train` and `spare` rows), a Logistic Regression is trained on it, and it is scored on the same fixed test set as above.***
### ***- Logistic Regression is used because it trains in seconds; the slower models usually react to the balance in the same direction, but check the chosen value with a full run.***
### ***- The sweep follows `TRAINING_MODE`: one shared Logistic Regression per step, or one per dataset. The vectorizers fitted above are reused, so only the balance changes between runs.***
### ***- The charts show, for each dataset, precision and recall on the `blocked` class (not the weighted averages used above): raising the blocked share usually raises recall (more harmful content caught) and lowers precision (more legitimate content blocked). The dotted line marks the share used in this run.***
### ***- The suggested share is the one with the best F1 score on `blocked` (the balance of precision and recall). If missing harmful content is worse than over-blocking for your school, pick a higher share; if over-blocking is worse, pick a lower one. Then put the values in `TRAIN_BLOCKED_SHARE` and run the notebook again.***
### ***- Both datasets use the same share in each sweep step. In `'separate'` mode the two datasets' models are independent, so each chart's best value can be used directly. In `'shared'` mode the model sees both, so the best value for one dataset can shift slightly when the other one changes.***
""")
code("""
if not RUN_SWEEP:
    print("Balance sweep skipped (RUN_SWEEP = False)")
else:
    SWEEP_SHARES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    train_size = {kind: int(((df['kind'] == kind) & (df['split'] == 'train')).sum()) for kind in KINDS}
    sweep_rows = []
    for share in SWEEP_SHARES:
        # Draw a training set of the same size per dataset at this blocked share
        parts = [sample_share(df[(df['kind'] == kind) & df['split'].isin(['train', 'spare'])],
                              train_size[kind], share, f'{kind} sweep rows at {share:.0%}')
                 for kind in KINDS]
        idx = pd.concat(parts).index.to_numpy()
        # Train one Logistic Regression per model group (one shared, or one per dataset)
        pred = np.zeros(len(test_idx), dtype=int)
        for group in groups.values():
            rows = idx[np.isin(row_kind[idx], group['kinds'])]
            sweep_model = LogisticRegression(C=0.1, solver='liblinear', max_iter=500)
            sweep_model.fit(build_features(rows, group['vectorizers']), df['Category'].iloc[rows])
            pred[np.searchsorted(test_idx, group['test_idx'])] = sweep_model.predict(group['X_test'])
        for kind in KINDS:
            mask = EVAL_SETS[kind]
            truth = y_test.to_numpy()[mask]
            p = precision_score(truth, pred[mask], pos_label=1, zero_division=0)
            r = recall_score(truth, pred[mask], pos_label=1, zero_division=0)
            sweep_rows.append({'Training blocked share': share, 'Dataset': kind,
                               'Accuracy': accuracy_score(truth, pred[mask]),
                               'Blocked precision': p, 'Blocked recall': r,
                               'Blocked F1': 2 * p * r / (p + r) if p + r else 0.0})
    sweep_df = pd.DataFrame(sweep_rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, kind in zip(axes, KINDS):
        part = sweep_df[sweep_df['Dataset'] == kind]
        ax.plot(part['Training blocked share'], part['Accuracy'], marker='o', linestyle='-', color='b', label='Accuracy')
        ax.plot(part['Training blocked share'], part['Blocked precision'], marker='x', linestyle='--', color='r',
                label='Precision (blocked)')
        ax.plot(part['Training blocked share'], part['Blocked recall'], marker='s', linestyle='-.', color='g',
                label='Recall (blocked)')
        current = TRAIN_BLOCKED_SHARE[kind]
        if current is not None:
            ax.axvline(current, color='grey', linestyle=':', label='Share used in this run')
        ax.set_title(f'Training balance: {kind} filtering\\n(Logistic Regression, {MODE_LABEL})')
        ax.set_xlabel('Share of blocked rows in the training set')
        ax.set_ylabel('Score')
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.show()

    for kind in KINDS:
        part = sweep_df[sweep_df['Dataset'] == kind]
        best = part.loc[part['Blocked F1'].idxmax()]
        print(f"{kind}: best blocked F1 {best['Blocked F1']:.4f} at a training blocked share of "
              f"{best['Training blocked share']:.0%}")
    display(sweep_df.pivot(index='Training blocked share', columns='Dataset',
                           values=['Blocked precision', 'Blocked recall', 'Blocked F1']).round(4))
""")

md(H(150, "Saving the Models"))
md("""
## ***Code Working:***
### ***With `SAVE_MODELS = True` each model is saved as soon as it finishes training, so nothing is lost if the run is stopped early. Each run gets its own folder, `models/<date>_<time>_<mode>/`, with one subfolder per model group (`both` in `'shared'` mode, `domain` and `text` in `'separate'` mode):***
### ***- `vectorizers.joblib`: the word and character vectorizers the classical models were trained with.***
### ***- `<model>.joblib` (e.g. `Logistic_Regression.joblib`): each classical model with its settings.***
### ***- `DeBERTa-v3/`: the fine-tuned model and tokenizer, plus `filter_settings.json` with the blocking thresholds and how inputs were prepared (prefix, split domains, token limits).***
### ***- `DeBERTa-v3_+_LR.joblib`: the ensemble's Logistic Regression and thresholds (its DeBERTa half is the `DeBERTa-v3/` folder).***
### ***- `DeBERTa-v3-large/` and `ModernBERT/`: saved like `DeBERTa-v3/`.***
### ***- `Qwen 2.5 7B/`: only `llm_settings.json` (model name, prompt, thresholds). Qwen is not trained, so it is loaded from the Hugging Face cache.***
""")
code("""
if not SAVE_MODELS:
    print("Models were not saved (SAVE_MODELS = False)")
else:
    os.makedirs(RUN_DIR, exist_ok=True)
    settings = {name: value for name, value in globals().items()
                if name.isupper() and isinstance(value, (str, int, float, bool, list, tuple, dict, type(None)))}
    with open(os.path.join(RUN_DIR, 'settings.json'), 'w', encoding='utf-8') as fh:
        json.dump(settings, fh, indent=2, default=str)
    evaluation_df.to_csv(os.path.join(RUN_DIR, 'evaluation.csv'), index=False)
    metrics_df.to_csv(os.path.join(RUN_DIR, 'metrics.csv'), index=False)
    if RUN_SWEEP:
        sweep_df.to_csv(os.path.join(RUN_DIR, 'balance_sweep.csv'), index=False)
    for root, _, files in os.walk(RUN_DIR):
        for f in sorted(files):
            path = os.path.join(root, f)
            print(f"{os.path.getsize(path) / 1e6:9.1f} MB  {path}")
""")

md(H(150, "Licensing and Commercial Use"))
md("""
## ***Reminder for the write-up***
### ***The datasets used here come with different licenses. Credit every source, and note the restrictions below in the write-up. This is a summary, not legal advice; check each license before publishing data or models.***

| Dataset | Used in | License | Commercial use | What it requires |
|---|---|---|---|---|
| Tranco Top 1M | `domains.db` | Tranco terms of use (free for research) | Check Tranco's terms | Cite Le Pochat et al., NDSS 2019, and give the list ID / download date |
| UT1 blacklists | `domains.db` | CC BY-SA 4.0 | Yes | Credit Université Toulouse Capitole. **Share-alike:** if you publish `domains.db` or anything derived from the list, it must be released under CC BY-SA too |
| The Block List Project | `domains.db` | Unlicense (public domain); the list files say MIT | Yes | Nothing required under the Unlicense; keep the MIT notice to be safe and credit the project |
| Phishing.Database | `domains.db` | MIT | Yes | Keep the license notice; credit Mitchell Krog, Nissar Chababy and contributors |
| Civil Comments | `texts.db` | CC0 1.0 | Yes | Nothing required; citing Borkan et al., 2019 is good practice |
| Aegis AI Content Safety 2.0 | `texts.db` | CC BY 4.0 | Yes | Credit NVIDIA (Ghosh et al., 2025) |
| OpenAI Moderation eval set | `texts.db` | MIT | Yes | Keep the license notice; cite Markov et al., AAAI 2023 |
| FineWeb-Edu | `texts.db` | ODC-By 1.0 | Yes | Credit Hugging Face (Penedo et al., 2024); the pages are also subject to Common Crawl's terms of use |
| **BeaverTails** | `texts.db` | **CC BY-NC 4.0** | **No** | **Non-commercial only.** Fine for this research, but the dataset (and, to be safe, any model trained on it) must not be used in a commercial product. Credit PKU-Alignment (Ji et al., NeurIPS 2023). Rebuild with `--sources` without `beavertails` and `toxic_chat` for a commercially usable text set |
| Phishing Email Dataset | `texts.db` | LGPL-3.0 | Yes, with conditions | Keep the license notice and pass on any changes to the data under LGPL; the emails are collected from older public corpora (e.g. Enron), whose own terms may also apply |
| Measuring Hate Speech | `texts.db` | CC BY 4.0 | Yes | Credit UC Berkeley D-Lab (Kennedy et al., 2020) |
| HateXplain | `texts.db` | CC BY 4.0 | Yes | Credit Mathew et al., AAAI 2021 |
| **ToxicChat** | `texts.db` | **CC BY-NC 4.0** | **No** | **Non-commercial only**, like BeaverTails. Credit LMSYS (Lin et al., 2023). Rebuild without `toxic_chat` for a commercially usable text set |
| DeBERTa-v3 and DeBERTa-v3-large (models) | notebook | MIT | Yes | Keep the license notice; cite He et al., 2021 |
| ModernBERT (model) | notebook | Apache 2.0 | Yes | Keep the license notice; cite Warner et al., 2024 |
| Qwen 2.5 7B Instruct (model) | notebook | Apache 2.0 | Yes | Keep the license notice; cite Qwen Team, 2024. Only used for comparison, not trained |
| Claude-generated rows | `domainsWithClaude.db`, `textsWithClaude.db` | Written by Claude (Anthropic) for this project | Yes | **Report them as synthetic data**: say how many were used, that they were generated from templates by an AI, and that they were kept out of the test set |

### ***Other points to mention:***
### ***- `texts.db` contains offensive and harmful text (hate speech, sexual content, self-harm, criminal instructions). Add a content warning wherever examples are shown, and do not publish raw samples without one.***
### ***- If you train on `domainsWithClaude.db` / `textsWithClaude.db`, state that the training data included synthetic rows written by Claude (`generated = 1`) and that all test scores are on real data only (`GENERATED_IN_TEST = False`).***
### ***- The labels come from each dataset's own annotators, mapped onto one K-12 policy by `build_domain_db.py` and `build_text_db.py`. That mapping is a research choice, not an official CIPA standard; describe it in the method section.***
""")

md(f"""
---
{H(200, "THE END")}
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbformat.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
