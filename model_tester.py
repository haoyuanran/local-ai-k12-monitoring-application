"""Try the models saved by ml-for-k12-content-filtering.ipynb (SAVE_MODELS = True) on any input.

Usage: streamlit run model_tester.py
Type a domain, URL or piece of text, pick a saved run and a model, and see whether it would be blocked.
Website mode checks a page from its link and its HTML, as a browser extension would (fake pages to try
are in sample_sites/).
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
    with open(os.path.join(HERE, 'results', 'scripts', 'chat_words_cell.py'), encoding='utf-8') as fh:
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
def is_run(path):
    """A saved run holds its models in both/ (shared mode) or domain/ and text/ (separate mode)."""
    return any(os.path.isdir(os.path.join(path, name)) for name in ('both', 'domain', 'text'))


def list_runs(models_dir):
    """Saved runs in models_dir, also inside group folders one level down (e.g. models/2026-11_newer/<run>),
    as paths relative to models_dir with '/', newest first (run folders start with the date)."""
    if not os.path.isdir(models_dir):
        return []
    runs = []
    for entry in os.listdir(models_dir):
        path = os.path.join(models_dir, entry)
        if not os.path.isdir(path):
            continue
        if is_run(path):
            runs.append(entry)
        else:
            runs += [f'{entry}/{sub}' for sub in os.listdir(path) if is_run(os.path.join(path, sub))]
    return sorted(runs, key=lambda r: r.split('/')[-1], reverse=True)


def list_model_groups(models_dir):
    """Group folders in models_dir that hold saved runs (to test one set of runs only)."""
    if not os.path.isdir(models_dir):
        return []
    return sorted((d for d in os.listdir(models_dir)
                   if os.path.isdir(os.path.join(models_dir, d)) and not is_run(os.path.join(models_dir, d))
                   and list_runs(os.path.join(models_dir, d))), reverse=True)


def group_for(run_dir, kind):
    """'both' for a shared run, otherwise the folder of the input's own dataset."""
    for name in ('both', kind):
        if os.path.isdir(os.path.join(run_dir, name)):
            return os.path.join(run_dir, name)
    return None


def model_kind(group_dir, name):
    """How a saved model is stored: 'transformer', 'llm', 'ensemble' or 'classical'."""
    folder = os.path.join(group_dir, name)
    if os.path.exists(os.path.join(folder, 'filter_settings.json')):
        return 'transformer'
    if os.path.exists(os.path.join(folder, 'llm_settings.json')):
        return 'llm'
    return 'ensemble' if name == ENSEMBLE_NAME else 'classical'


def list_models(group_dir):
    names = []
    for entry in sorted(os.listdir(group_dir)):
        if os.path.isdir(os.path.join(group_dir, entry)):
            if model_kind(group_dir, entry) != 'classical':
                names.append(entry)       # DeBERTa-v3, DeBERTa-v3-large, ModernBERT, Qwen 2.5 7B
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


def free_gpu(cached_loader):
    """Drop a cached loader's models and return their GPU memory: Qwen (about 5.5 GB) and the fine-tuned
    transformers together do not fit in 8 GB, so only one of the two kinds is kept loaded at a time."""
    import gc
    import torch
    cached_loader.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@st.cache_resource
def load_transformer(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    free_gpu(load_llm)
    device = torch_device()
    with open(os.path.join(path, 'filter_settings.json'), encoding='utf-8') as fh:
        settings = json.load(fh)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
    return tokenizer, model, settings, device


@st.cache_resource
def load_llm(path):
    """Qwen in 4-bit from the local Hugging Face cache (it is not trained, so only its settings are in the run)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    free_gpu(load_transformer)
    with open(os.path.join(path, 'llm_settings.json'), encoding='utf-8') as fh:
        settings = json.load(fh)
    tokenizer = AutoTokenizer.from_pretrained(settings['base_model'])
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(settings['base_model'], quantization_config=quant,
                                                 device_map={'': 0}).eval()
    ids = (tokenizer.encode('ALLOW', add_special_tokens=False)[0], tokenizer.encode('BLOCK', add_special_tokens=False)[0])
    return tokenizer, model, settings, ids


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


def llm_proba(group_dir, name, item, kind):
    """Same prompt as the notebook: Qwen's chat template, then P('BLOCK') vs. P('ALLOW') as its first answer token."""
    import torch
    tokenizer, model, settings, (allow_id, block_id) = load_llm(os.path.join(group_dir, name))
    if kind == 'domain':
        question = f'Should the school block the website {item}?'
    else:
        question = f"Should the school block this text?\n\n{item[:settings['max_chars']]}"
    chat = [{'role': 'system', 'content': settings['system_prompt']}, {'role': 'user', 'content': question}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    enc = tokenizer([prompt], return_tensors='pt').to(model.device)
    with torch.no_grad():
        logits = model(**enc, logits_to_keep=1).logits[0, -1, [allow_id, block_id]].float()
    return torch.softmax(logits, dim=-1)[1].item(), settings, question


def predict(group_dir, name, item, kind):
    """Returns a dict: blocked (bool), score, threshold, what the model read, and notes."""
    stored = model_kind(group_dir, name)
    if stored == 'llm':
        prob, settings, text = llm_proba(group_dir, name, item, kind)
        threshold = settings['thresholds'].get(kind, 0.5)
        return dict(blocked=prob >= threshold, score=prob, threshold=threshold, model_input=text,
                    note='not trained on this data; P(blocked) = P("BLOCK") vs. P("ALLOW")')
    if stored == 'transformer':
        prob, settings, text, n_tokens = transformer_proba(group_dir, name, item, kind)
        threshold = settings['thresholds'].get(kind, 0.5)
        return dict(blocked=prob >= threshold, score=prob, threshold=threshold,
                    model_input=text, note=f'{n_tokens} tokens (limit {settings["max_len"].get(kind)})')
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
# Website check: what a browser extension sees (the page's URL and its HTML)
# --------------------------------------------------------------------------- #
HIDDEN_TAGS = ('script', 'style', 'noscript', 'template', 'svg', 'iframe', 'object', 'canvas')
HIDDEN_STYLE = re.compile(r'display\s*:\s*none|visibility\s*:\s*hidden', re.I)
PREFERRED_MODELS = ('DeBERTa-v3-large', 'DeBERTa-v3', 'ModernBERT', 'Logistic Regression')


def page_content(html):
    """Title, description and visible text of a page, in reading order, as an extension would read the DOM.
    Scripts, styles and hidden elements are left out, because a student never sees them."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    meta = {}
    for tag in soup.find_all('meta'):
        key = (tag.get('name') or tag.get('property') or '').lower()
        if key in ('description', 'keywords', 'og:title', 'og:description', 'og:url') and tag.get('content'):
            meta[key] = tag['content'].strip()
    canonical = soup.find('link', rel='canonical')
    hidden = soup(HIDDEN_TAGS) + soup.select('[hidden], [aria-hidden="true"]') + soup.find_all(style=HIDDEN_STYLE)
    for tag in hidden:
        tag.decompose()
    body = soup.body or soup
    blocks = [re.sub(r'\s+', ' ', line).strip() for line in body.get_text('\n').split('\n')]
    return dict(title=title, meta=meta, canonical=canonical.get('href', '') if canonical else '',
                blocks=[b for b in blocks if b])


def chunk_blocks(blocks, size):
    """Join the page's text blocks into pieces of at most `size` characters. The text models were trained on
    single comments, messages and answers, so a whole page is checked piece by piece."""
    chunks, current = [], ''
    for block in blocks:
        while len(block) > size:   # one very long block: cut at a space near the limit
            cut = block.rfind(' ', 0, size)
            cut = cut if cut > size // 2 else size
            if current:
                chunks.append(current)
                current = ''
            chunks.append(block[:cut].strip())
            block = block[cut:].strip()
        if current and len(current) + 1 + len(block) > size:
            chunks.append(current)
            current = block
        else:
            current = f'{current}\n{block}' if current else block
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


def model_options(models_dir, runs, kind):
    """Every saved model that can check this kind of input, in any run: (label, group folder, model name)."""
    options = []
    for run in runs:
        group_dir = group_for(os.path.join(models_dir, run), kind)
        if group_dir:
            options += [(f"{name}  ({run.split('/')[-1]})", group_dir, name) for name in list_models(group_dir)]
    best = next((i for pref in PREFERRED_MODELS for i, (_, _, name) in enumerate(options) if name == pref), 0)
    return options, best


def website_page(models_dir, runs):
    st.caption('Check a web page the way a browser extension would: from its link (the domain) and its HTML '
               '(the text on the page). Save a page with Ctrl+S ("Webpage, HTML only") or paste its source.')
    url = st.text_input('Link', placeholder='https://www.example.com/some/page')
    upload = st.file_uploader('HTML file', type=['html', 'htm', 'txt'])
    with st.expander('...or paste the HTML'):
        pasted = st.text_area('HTML source', height=150, label_visibility='collapsed')
    html = upload.getvalue().decode('utf-8', errors='replace') if upload is not None else pasted

    domain_opts, domain_best = model_options(models_dir, runs, 'domain')
    text_opts, text_best = model_options(models_dir, runs, 'text')
    cols = st.columns(2)
    domain_choice = cols[0].selectbox('Domain model', domain_opts, index=domain_best, format_func=lambda o: o[0])
    text_choice = cols[1].selectbox('Page text model', text_opts, index=text_best, format_func=lambda o: o[0])
    with st.expander('Page settings'):
        chunk_size = st.slider('Characters per piece of page text', 300, 1500, 1000, 100,
                               help='The text models were trained on texts of up to about 1,000 characters.')
        max_chunks = st.slider('Most pieces checked per page', 5, 200, 50, 5)
        min_blocked = st.slider('Pieces that must be blocked to block the page', 1, 10, 1,
                                help='1 = any blocked piece blocks the page. Higher values allow pages where '
                                     'only a small part (e.g. one comment) is flagged.')

    if not st.button('Check page', type='primary', disabled=not (url.strip() or html.strip())):
        return
    reasons, page_blocked, domain_result = [], False, None

    host = domain_host(url) if url.strip() else ''
    if url.strip() and not host:
        st.warning('The link does not contain a domain; only the page text is checked.')
    if host:
        _, group_dir, name = domain_choice
        with st.spinner(f'Checking the domain with {name}...'):
            domain_result = predict(group_dir, name, host, 'domain')
        if domain_result['blocked']:
            reasons.append(f'the domain `{host}` is blocked')

    content, rows = None, []
    if html.strip():
        content = page_content(html)
        header = ' '.join(x for x in (content['title'], content['meta'].get('description', '')) if x)
        chunks = ([header] if header else []) + chunk_blocks(content['blocks'], chunk_size)
        checked = chunks[:max_chunks]
        _, group_dir, name = text_choice
        progress = st.progress(0.0, text=f'Checking the page text with {name}...')
        for i, chunk in enumerate(checked):
            r = predict(group_dir, name, chunk, 'text')
            rows.append({'Piece': i + 1, 'Decision': 'BLOCKED' if r['blocked'] else 'allowed',
                         'P(blocked)': None if r['score'] is None else round(r['score'], 3),
                         'Text': ('[title] ' if header and i == 0 else '') + chunk[:300]})
            progress.progress((i + 1) / len(checked), text=f'Checking the page text with {name}... {i + 1}/{len(checked)}')
        progress.empty()
        n_blocked = sum(r['Decision'] == 'BLOCKED' for r in rows)
        page_blocked = n_blocked >= min_blocked
        if page_blocked:
            reasons.append(f'{n_blocked} of {len(rows)} pieces of page text are blocked')

    if reasons:
        st.error('### BLOCKED\nBecause ' + ' and '.join(reasons) + '.')
    else:
        st.success('### Allowed')

    if domain_result is not None:
        st.subheader('Domain')
        cols = st.columns(3)
        cols[0].metric('Domain', host)
        cols[1].metric('P(blocked)', '-' if domain_result['score'] is None else f"{domain_result['score']:.3f}")
        cols[2].metric('Decision', 'BLOCKED' if domain_result['blocked'] else 'allowed')
        # The page's own address (canonical link or og:url), to spot a file that is not the linked page
        page_hosts = set()
        if content is not None:
            page_hosts = {domain_host(v) for v in (content['meta'].get('og:url', ''), content['canonical']) if v} - {''}
        if page_hosts and host not in page_hosts:
            st.caption(f"Note: the HTML says it belongs to {', '.join(sorted(page_hosts))}, not {host}. "
                       'Check that the file and the link are the same page.')
    if content is not None:
        st.subheader('Page text')
        if not rows:
            st.info('No visible text was found in the HTML.')
        else:
            scores = [r['P(blocked)'] for r in rows if r['P(blocked)'] is not None]
            cols = st.columns(3)
            cols[0].metric('Pieces blocked', f"{sum(r['Decision'] == 'BLOCKED' for r in rows)} / {len(rows)}")
            cols[1].metric('Highest P(blocked)', f'{max(scores):.3f}' if scores else '-')
            cols[2].metric('Page title', content['title'][:40] or '(none)')
            if len(chunks) > max_chunks:
                st.caption(f'Only the first {max_chunks} of {len(chunks)} pieces were checked (see Page settings).')
            table = pd.DataFrame(rows).sort_values('P(blocked)', ascending=False, na_position='last')
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={'Text': st.column_config.TextColumn(width='large')})
        with st.expander('All text the extension sees'):
            st.code('\n'.join(content['blocks']) or '(none)', language=None)
    st.caption('The text models were trained on single comments, messages and answers, not whole web pages, '
               'so a page is checked in pieces; menus, ads and comment sections are checked like everything else.')


# --------------------------------------------------------------------------- #
# Single input: one domain, URL or text
# --------------------------------------------------------------------------- #
def single_input_page(models_dir, runs):
    st.caption('Type a domain, URL or text and see whether a saved model would block it.')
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

    if not st.button('Test', type='primary', disabled=not item.strip()):
        return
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
            # Qwen last: loading it unloads the fine-tuned transformers (they do not fit on the GPU together)
            for n in sorted(names, key=lambda n: model_kind(group_dir, n) == 'llm'):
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


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    st.set_page_config(page_title='K-12 Filter Model Tester', layout='centered')
    st.title('K-12 filter model tester')

    with st.sidebar:
        mode = st.radio('Mode', ['Single input', 'Website (link + HTML)'])
        ALL_RUNS, OTHER = 'All runs', 'Other folder...'
        groups = list_model_groups(DEFAULT_MODELS_DIR)
        choice = st.selectbox('Models', groups + [ALL_RUNS, OTHER],
                              help='A group folder inside models/ (only those runs), every saved run, or another folder.')
        if choice == OTHER:
            models_dir = st.text_input('Models folder', DEFAULT_MODELS_DIR)
        elif choice == ALL_RUNS:
            models_dir = DEFAULT_MODELS_DIR
        else:
            models_dir = os.path.join(DEFAULT_MODELS_DIR, choice)
        runs = list_runs(models_dir)
        st.caption(f'{len(runs)} run(s): ' + ', '.join(r.split('/')[-1] for r in runs))
    if not runs:
        st.error(f'No saved runs found in `{models_dir}`. Run the notebook with SAVE_MODELS = True, '
                 'or change the models folder in the sidebar.')
        st.stop()
    if mode == 'Single input':
        single_input_page(models_dir, runs)
    else:
        website_page(models_dir, runs)
