# Recovery for a run whose models were trained and saved but whose evaluation failed afterwards.
# Inserted by results/scripts/make_recovery_notebook.py in place of training: every saved model predicts the same
# test rows again, the blocked scores are cached in the run folder, and the notebook continues as usual.
SCORES_CACHE = os.path.join(RUN_DIR, 'recovered_test_scores.npz')

def cached_scores():
    return {k: v for k, v in np.load(SCORES_CACHE).items()} if os.path.exists(SCORES_CACHE) else {}

def cache_scores(name, score, seconds):
    cache = cached_scores()
    cache[name], cache[name + '__seconds'] = score, np.array(seconds)
    np.savez(SCORES_CACHE, **cache)

def saved_transformer_proba(name, group):
    \"\"\"Blocked probability of a saved fine-tuned transformer for the group's test rows, and its thresholds.\"\"\"
    path = os.path.join(group_dir(group), name)
    with open(os.path.join(path, 'filter_settings.json'), encoding='utf-8') as fh:
        thresholds = json.load(fh)['thresholds']
    cache = cached_scores()
    if name in cache:
        return cache[name], thresholds, float(cache[name + '__seconds'])
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
    loader = DataLoader(FilterDataset(group['test_idx'], tokenizer), batch_size=DEBERTA_BATCH_SIZE * 2,
                        collate_fn=DataCollatorWithPadding(tokenizer))
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    probs, start = [], time.time()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    seconds = time.time() - start
    del model
    free_gpu()
    prob = np.concatenate(probs)
    cache_scores(name, prob, seconds)
    return prob, thresholds, seconds

def recover_models(group):
    \"\"\"Same output as train_models(), from the models saved in RUN_DIR instead of training them again.\"\"\"
    pred, chosen = {}, {}
    group['scores'], group['score_is_prob'], group['predict_seconds'] = {}, {}, {}
    test_kinds = row_kind[group['test_idx']]
    # The classical models were trained on features from these vectorizers
    group['vectorizers'] = joblib.load(os.path.join(group_dir(group), 'vectorizers.joblib'))
    group['X_test'] = X_test = build_features(group['test_idx'], group['vectorizers'])

    def keep(name, p, score, is_prob, seconds):
        pred[name] = p
        group['scores'][name], group['score_is_prob'][name], group['predict_seconds'][name] = score, is_prob, seconds
        log_test_scores(name, group, p)
        if np.isnan(score).any():
            log_progress(f"{name}: {int(np.isnan(score).sum()):,} NaN scores")

    for name in [m for m in selected_models if m in CLASSICAL_NAMES]:
        saved = joblib.load(os.path.join(group_dir(group), name.replace(' ', '_') + '.joblib'))
        model = saved['model']
        chosen[name] = {k: v for k, v in saved['params'].items() if k not in ('random_state', 'n_jobs')}
        start = time.time()
        p = (np.concatenate([model.predict(X) for _, _, X in dense_chunks(X_test)]) if name == 'GaussianNB'
             else model.predict(X_test))
        seconds = time.time() - start
        score, is_prob = blocked_scores(name, model, X_test)
        keep(name, p, score, is_prob, seconds)

    for name in [m for m in TRANSFORMER_NAMES if m in selected_models]:
        prob, thresholds, seconds = saved_transformer_proba(name, group)
        keep(name, apply_thresholds(prob, test_kinds, thresholds), prob, True, seconds)
        if name == 'DeBERTa-v3' and run_ensemble:
            saved = joblib.load(os.path.join(group_dir(group), 'DeBERTa-v3_+_LR.joblib'))
            start = time.time()
            avg = (prob + saved['lr'].predict_proba(X_test)[:, 1]) / 2
            keep(ENSEMBLE_NAME, apply_thresholds(avg, test_kinds, saved['thresholds']), avg, True,
                 seconds + time.time() - start)

    if LLM_NAME in selected_models:
        cache = cached_scores()
        if LLM_NAME in cache:
            with open(os.path.join(group_dir(group), LLM_NAME, 'llm_settings.json'), encoding='utf-8') as fh:
                thresholds = json.load(fh)['thresholds']
            prob = cache[LLM_NAME]
            keep(LLM_NAME, apply_thresholds(prob, test_kinds, thresholds), prob, True,
                 float(cache[LLM_NAME + '__seconds']))
        else:
            # The same shuffled training rows as train_models(), so Qwen's threshold rows are the same as in training
            order = np.random.default_rng(SEED).permutation(len(group['train_idx']))
            out = run_qwen(group['train_idx'][order], group)
            cache_scores(LLM_NAME, out['score'], out['seconds'])
            keep(LLM_NAME, out['pred'], out['score'], True, out['seconds'])

    missing = {name: int(np.isnan(s).sum()) for name, s in group['scores'].items() if np.isnan(s).any()}
    log_progress(f"Recovered {len(pred)} models; models with NaN scores: {missing or 'none'}")
    group['chosen_params'] = chosen
    return pred
