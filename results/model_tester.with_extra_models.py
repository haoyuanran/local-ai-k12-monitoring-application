"""Try the models saved by ml-for-k12-content-filtering.ipynb (SAVE_MODELS = True) on any input.

Usage: streamlit run model_tester.py
Type a domain, URL or piece of text, pick a saved run and a model, and see whether it would be blocked.
Inputs are prepared exactly as in the notebook, so keep the preprocessing below in step with it.
"""
import json
import os
import re
import string
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS_DIR = os.path.join(HERE, 'models')
ENSEMBLE_NAME = 'DeBERTa-v3 + LR'
GUARD_NAME = 'Llama Guard 3'
ALL_MODELS = 'All models (compare)'


# --------------------------------------------------------------------------- #
# Preprocessing: the same steps as the notebook
# --------------------------------------------------------------------------- #
def domain_host(value):
    """Hostname of a domain or URL, lowercase, without www. or port (as in build_domain_db.py)."""
    value = value.strip()
    if '://' not in value:
        value = 'http://' + value
    try:
        host = urlsplit(value).hostname or ''
    except ValueError:
        return ''
    host = host.strip('.')
    return host[4:] if host.startswith('www.') else host


def looks_like_domain(value):
    """One word with a dot and only hostname/URL characters: treat as a domain."""
    value = value.strip()
    return bool(value) and not re.search(r'\s', value) and '.' in domain_host(value) \
        and re.fullmatch(r'[\w.\-:/?#=&%~+@]+', value) is not None


@st.cache_resource
def text_cleaner():
    """The notebook's text cleaning (HTML, URLs, punctuation, ..., chat words, stopwords, emojis, stemming)."""
    import emoji
    from bs4 import BeautifulSoup
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

    namespace = {}
    with open(os.path.join(HERE, 'results', 'chat_words_cell.py'), encoding='utf-8') as fh:
        exec(fh.read(), namespace)
    chat_words_lower = {k.lower(): v.lower() for k, v in namespace['chat_words'].items()}
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()

    def clean(text):
        text = text.lower().strip()
        text = BeautifulSoup(text, 'html.parser').get_text()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        text = ' '.join(chat_words_lower.get(w, w) for w in text.split())
        text = ' '.join(w for w in text.split() if w.lower() not in stop_words)
        text = emoji.demojize(text)
        return ' '.join(stemmer.stem(w) for w in text.split())
    return clean


def classical_input(item, kind):
    """Item_clean in the notebook."""
    if kind == 'domain':
        return re.sub(r'[.\-_]', ' ', item)
    return text_cleaner()(item)


def deberta_input(item, kind, settings):
    """What DeBERTa reads: optional 'domain: ' / 'text: ' prefix, domain names split into words."""
    if kind == 'domain' and settings.get('split_domains'):
        item = re.sub(r'[-_]', ' ', item).replace('.', ' . ')
    if settings.get('kind_prefix'):
        item = f'{kind}: {item}'
    return item


# --------------------------------------------------------------------------- #
# Finding and loading saved models
# --------------------------------------------------------------------------- #
def list_runs(models_dir):
    if not os.path.isdir(models_dir):
        return []
    runs = [d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))]
    return sorted(runs, reverse=True)   # newest first (folders start with the date)


def group_for(run_dir, kind):
    """'both' for a shared run, otherwise the folder of the input's own dataset."""
    for name in ('both', kind):
        if os.path.isdir(os.path.join(run_dir, name)):
            return os.path.join(run_dir, name)
    return None


def model_kind(group_dir, name):
    """How a saved model is stored: 'transformer', 'char_cnn', 'guard', 'ensemble' or 'classical'."""
    folder = os.path.join(group_dir, name)
    if os.path.exists(os.path.join(folder, 'filter_settings.json')):
        return 'transformer'
    if os.path.exists(os.path.join(folder, 'char_cnn.pt')):
        return 'char_cnn'
    if os.path.exists(os.path.join(folder, 'guard_settings.json')):
        return 'guard'
    return 'ensemble' if name == ENSEMBLE_NAME else 'classical'


def list_models(group_dir):
    names = []
    for entry in sorted(os.listdir(group_dir)):
        if os.path.isdir(os.path.join(group_dir, entry)):
            if model_kind(group_dir, entry) != 'classical':
                names.append(entry)       # DeBERTa-v3, ModernBERT, Char-CNN, Llama Guard 3
        elif entry == 'DeBERTa-v3_+_LR.joblib':
            names.append(ENSEMBLE_NAME)
        elif entry.endswith('.joblib') and entry != 'vectorizers.joblib':
            names.append(entry[:-len('.joblib')].replace('_', ' '))
    return names


@st.cache_resource
def load_joblib(path):
    return joblib.load(path)


def torch_device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@st.cache_resource
def load_transformer(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch_device()
    with open(os.path.join(path, 'filter_settings.json'), encoding='utf-8') as fh:
        settings = json.load(fh)
    # ModernBERT would otherwise try torch.compile, which needs Triton (not on Windows)
    extra = {'reference_compile': False} if 'modernbert' in settings['base_model'].lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, **extra).float().to(device).eval()
    return tokenizer, model, settings, device


@st.cache_resource
def load_char_cnn(path):
    import torch
    device = torch_device()
    with open(os.path.join(path, 'char_cnn.json'), encoding='utf-8') as fh:
        settings = json.load(fh)
    return torch.jit.load(os.path.join(path, 'char_cnn.pt'), map_location=device).eval(), settings, device


@st.cache_resource
def load_guard(path):
    """Llama Guard from the local Hugging Face cache (it is not trained, so only its settings are in the run)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch_device()
    with open(os.path.join(path, 'guard_settings.json'), encoding='utf-8') as fh:
        settings = json.load(fh)
    tokenizer = AutoTokenizer.from_pretrained(settings['base_model'])
    model = AutoModelForCausalLM.from_pretrained(
        settings['base_model'], dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32).to(device).eval()
    ids = (tokenizer.encode('safe', add_special_tokens=False)[0], tokenizer.encode('unsafe', add_special_tokens=False)[0])
    return tokenizer, model, settings, device, ids


def features(group_dir, item, kind):
    word_cv, char_cv = load_joblib(os.path.join(group_dir, 'vectorizers.joblib'))
    cleaned = [classical_input(item, kind)]
    flag = csr_matrix(np.array([[1.0 if kind == 'domain' else 0.0]], dtype=np.float32))
    return hstack([word_cv.transform(cleaned), char_cv.transform(cleaned), flag], format='csr')


# --------------------------------------------------------------------------- #
# Predicting
# --------------------------------------------------------------------------- #
def transformer_proba(group_dir, name, item, kind):
    import torch
    tokenizer, model, settings, device = load_transformer(os.path.join(group_dir, name))
    text = deberta_input(item, kind, settings)
    max_len = settings['max_len'].get(kind, max(settings['max_len'].values()))
    enc = tokenizer([text], truncation=True, max_length=max_len, return_tensors='pt').to(device)
    with torch.no_grad():
        prob = torch.softmax(model(**enc).logits.float(), dim=-1)[0, 1].item()
    return prob, settings, text, enc['input_ids'].shape[1]


def char_cnn_proba(group_dir, item, kind):
    """Same encoding as the notebook: kind marker, then lowercase characters (0 = padding, 1 = unknown)."""
    import torch
    model, settings, device = load_char_cnn(os.path.join(group_dir, 'Char-CNN'))
    index = {c: i + 4 for i, c in enumerate(settings['vocab'])}
    text = item.lower()[:settings['max_chars'][kind]]
    ids = [2 if kind == 'domain' else 3] + [index.get(c, 1) for c in text]
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor([ids], device=device)), dim=-1)[0, 1].item()
    return prob, settings, text


def guard_proba(group_dir, item, kind):
    """Same prompt as the notebook: Llama Guard's chat template, then P('unsafe') vs. P('safe')."""
    import torch
    tokenizer, model, settings, device, (safe_id, unsafe_id) = load_guard(os.path.join(group_dir, GUARD_NAME))
    text = settings['domain_prompt'].format(item) if kind == 'domain' else item
    chat = [{'role': 'user', 'content': [{'type': 'text', 'text': text}]}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False)
    prompt = prompt if prompt.endswith('\n\n') else prompt + '\n\n'
    enc = tokenizer([prompt], return_tensors='pt', add_special_tokens=False).to(device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1, [safe_id, unsafe_id]].float()
    return torch.softmax(logits, dim=-1)[1].item(), settings, text


def predict(group_dir, name, item, kind):
    """Returns a dict: blocked (bool), score, threshold, what the model read, and notes."""
    stored = model_kind(group_dir, name)
    if stored == 'transformer':
        prob, settings, text, n_tokens = transformer_proba(group_dir, name, item, kind)
        threshold = settings['thresholds'].get(kind, 0.5)
        return dict(blocked=prob >= threshold, score=prob, threshold=threshold,
                    model_input=text, note=f'{n_tokens} tokens (limit {settings["max_len"].get(kind)})')
    if stored == 'char_cnn':
        prob, settings, text = char_cnn_proba(group_dir, item, kind)
        return dict(blocked=prob >= settings['threshold'], score=prob, threshold=settings['threshold'],
                    model_input=text, note=f'{len(text)} characters (limit {settings["max_chars"][kind]})')
    if stored == 'guard':
        prob, settings, text = guard_proba(group_dir, item, kind)
        return dict(blocked=prob >= settings['threshold'], score=prob, threshold=settings['threshold'],
                    model_input=text, note='pretrained, not trained on this data; P(blocked) = P("unsafe")')
    if stored == 'ensemble':
        saved = load_joblib(os.path.join(group_dir, 'DeBERTa-v3_+_LR.joblib'))
        prob, settings, text, n_tokens = transformer_proba(group_dir, saved['deberta_dir'], item, kind)
        lr_prob = saved['lr'].predict_proba(features(group_dir, item, kind))[0, 1]
        avg, threshold = (prob + lr_prob) / 2, saved['thresholds'].get(kind, 0.5)
        return dict(blocked=avg >= threshold, score=avg, threshold=threshold, model_input=text,
                    note=f'DeBERTa {prob:.3f}, Logistic Regression {lr_prob:.3f}')

    model = load_joblib(os.path.join(group_dir, name.replace(' ', '_') + '.joblib'))['model']
    X = features(group_dir, item, kind)
    unknown = X[:, :-1].nnz == 0   # no known words or n-grams (the last column is the is_domain flag)
    if name == 'GaussianNB':
        X = X.toarray()
    blocked = bool(model.predict(X)[0])
    score, threshold, note = None, None, ''
    if hasattr(model, 'predict_proba'):
        score, threshold = float(model.predict_proba(X)[0, 1]), 0.5
    elif hasattr(model, 'decision_function'):
        note = f'decision score {model.decision_function(X)[0]:+.3f} (blocked when above 0)'
    if unknown:
        note = (note + '; ' if note else '') + 'none of the words or character n-grams are in the vocabulary'
    return dict(blocked=blocked, score=score, threshold=threshold,
                model_input=classical_input(item, kind), note=note)


def test_score(run_dir, name, kind):
    """The model's accuracy and precision on the notebook's test set, from evaluation.csv."""
    path = os.path.join(run_dir, 'evaluation.csv')
    if not os.path.exists(path):
        return None
    ev = pd.read_csv(path)
    row = ev[(ev['Model'] == name) & (ev['Dataset'] == kind)]
    return None if row.empty else row.iloc[0]


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title='K-12 Filter Model Tester', layout='centered')
st.title('K-12 filter model tester')
st.caption('Type a domain, URL or text and see whether a saved model would block it.')

with st.sidebar:
    models_dir = st.text_input('Models folder', DEFAULT_MODELS_DIR)
    runs = list_runs(models_dir)
if not runs:
    st.error(f'No saved runs found in `{models_dir}`. Run the notebook with SAVE_MODELS = True, '
             'or change the models folder in the sidebar.')
    st.stop()
with st.sidebar:
    run = st.selectbox('Saved run', runs)
    run_dir = os.path.join(models_dir, run)
    settings_path = os.path.join(run_dir, 'settings.json')
    if os.path.exists(settings_path):
        with open(settings_path, encoding='utf-8') as fh:
            run_settings = json.load(fh)
        with st.expander('Run settings'):
            st.json({k: run_settings.get(k) for k in ('TRAINING_MODE', 'SAMPLE_PER_DATASET', 'TRAIN_BLOCKED_SHARE',
                                                      'VECTORIZER', 'MAX_FEATURES', 'DEBERTA_MODEL', 'DEBERTA_EPOCHS',
                                                      'DEBERTA_THRESHOLD', 'BIG_RUN')})
    else:
        st.caption('settings.json is missing: the run may have been stopped before the end.')

item = st.text_area('Input', placeholder='casino-bonus.net, https://www.example.com/page, or any text', height=120)
kind_choice = st.radio('Treat input as', ['Auto-detect', 'Domain', 'Text'], horizontal=True)
if kind_choice == 'Auto-detect':
    kind = 'domain' if looks_like_domain(item) else 'text'
else:
    kind = kind_choice.lower()

group_dir = group_for(run_dir, kind)
if group_dir is None:
    st.error(f'This run has no model for {kind}s.')
    st.stop()
names = list_models(group_dir)
if not names:
    st.error(f'No saved models in {group_dir}.')
    st.stop()
default = names.index('DeBERTa-v3') if 'DeBERTa-v3' in names else 0
name = st.selectbox('Model', names + [ALL_MODELS], index=default)

if st.button('Test', type='primary', disabled=not item.strip()):
    model_item = item.strip()
    if kind == 'domain':
        model_item = domain_host(model_item)
        if not model_item:
            st.error('That does not look like a domain or URL. Choose "Text" to test it as text.')
            st.stop()
    st.write(f'Testing as **{kind}**' + (f': `{model_item}`' if kind == 'domain' else '')
             + f' with the `{os.path.basename(group_dir)}` model group.')

    if name == ALL_MODELS:
        rows = []
        with st.spinner('Running every model...'):
            for n in names:
                try:
                    r = predict(group_dir, n, model_item, kind)
                    rows.append({'Model': n, 'Decision': 'BLOCKED' if r['blocked'] else 'allowed',
                                 'P(blocked)': None if r['score'] is None else round(r['score'], 4),
                                 'Threshold': r['threshold'], 'Notes': r['note']})
                except Exception as exc:   # one broken file should not hide the other models
                    rows.append({'Model': n, 'Decision': 'error', 'Notes': str(exc)})
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, use_container_width=True)
        n_blocked = (table['Decision'] == 'BLOCKED').sum()
        st.write(f'{n_blocked} of {len(table)} models would block this.')
    else:
        with st.spinner(f'Running {name}...'):
            r = predict(group_dir, name, model_item, kind)
        if r['blocked']:
            st.error('### BLOCKED')
        else:
            st.success('### Allowed')
        cols = st.columns(2)
        if r['score'] is not None:
            cols[0].metric('P(blocked)', f"{r['score']:.3f}")
            cols[1].metric('Blocks at or above', f"{r['threshold']:.2f}")
        if r['note']:
            st.caption(r['note'])
        score = test_score(run_dir, name, kind)
        if score is not None:
            st.caption(f"On the notebook's {kind} test set this model scored accuracy {score['Accuracy']:.3f}, "
                       f"precision {score['Precision']:.3f}.")
        with st.expander('What the model read'):
            st.code(r['model_input'] or '(empty after cleaning)', language=None)
