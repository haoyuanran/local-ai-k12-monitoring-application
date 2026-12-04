# Tuning and evaluation log (2026-11-20)

This log records the tuning and evaluation work done by Claude Opus 5.5 (medium effort) on 2026-11-20, for the
write-up. The trained models were not retrained; everything below uses the saved models of run
`models/2026-11_newer/2026-11-12_1048_shared` (DeBERTa-v3-base, ModernBERT-base, Logistic Regression, 65,000 rows per
dataset). Settings were chosen on the validation rows and reported on the test rows only.

Hardware: NVIDIA RTX 3070 8 GB (undervolted, +200 MHz memory clock), AMD Ryzen 7 3700X, 32 GB RAM.

## 1. Reproducing the run's data split
- `export_split.py` re-runs the main notebook's data cells with the run's own settings and saves the exact rows:
  93,600 training, 10,400 validation (the 10% the transformers used to pick their epoch and threshold) and 26,000
  test rows (13,000 domains, 13,000 texts, each 50% blocked).
- Check: DeBERTa-v3 scored again on the saved test rows gives 85.8% (domains) and 90.8% (texts) at threshold 0.5,
  in line with the notebook's 85.7% and 90.9%.
- `score_models.py` scores every model on the validation and test rows once (batched, bfloat16 autocast);
  all tuning then works from `data/scores_2026-11-12.npz`.

## 2. The domain model counts subdomains (shortcut learning)
- In the training data a domain with a subdomain is almost always blocked: hosts with 2 name parts are 35%
  blocked, 3 parts 79%, 4 or more 98%. Allowed subdomains barely exist: 198 of ~400,000 unseen allowed domains
  have one. The original test set has the same bias, so its accuracy cannot show the problem.
- Subdomain test (`domain_tests.py`): 600 unseen allowed sites (Tranco top 100k, not hosting platforms) and 600
  unseen blocked sites, each judged bare and with a common subdomain added (docs., support., login., ...).
  A subdomain of an ordinary site belongs to the same owner, so the correct answer does not change.

| Domain model | Allowed, bare | Allowed + subdomain | Blocked, bare | Blocked + subdomain |
|---|---|---|---|---|
| DeBERTa-v3 | 3.0% blocked | **87.2% blocked** | 58.8% caught | 99.2% caught |
| ModernBERT | 4.3% | **91.2%** | 55.2% | 98.7% |
| Logistic Regression | 5.8% | 12.5% | 45.2% | 50.3% |
| DeBERTa-v3, main-domain rule | 3.0% | **3.3%** | 59.0% | 99.2% |

- The transformers decide mostly from the number of name parts; the bare-name recall (about 55-59%) is what
  they actually learned from the names themselves. Logistic Regression (word and character n-grams) is far less
  affected.
- School hosts (124 real hosts students use, `data/school_hosts.csv`): DeBERTa-v3 blocked 40% of the 52 hosts
  with a subdomain (0% of bare ones); with the main-domain rule 0%.
- Fix used in the filter server: judge a subdomain by its registrable domain when that domain is a well-known
  allowed site (Tranco top 100k, labeled allowed, fewer than 20 blocked subdomains, i.e. not a hosting platform;
  `make_trusted_domains.py`). Pages on hosting platforms (name.blogspot.com, name.github.io) are still judged by
  their full address. Recall on unseen blocked domains is unchanged.
- The proper fix is a training set with allowed subdomains, which needs a source of real allowed subdomains
  (e.g. a Tranco list that includes subdomains); left for a later training run.

## 3. Thresholds, ensembles and calibration (`tune_thresholds.py`)
- The saved thresholds (DeBERTa-v3: 0.84 domains, 0.78 texts) are already the best-accuracy thresholds on
  validation; re-tuning them does not change the test results.
- Averaging models' blocked probabilities: DeBERTa-v3 + ModernBERT is the best pair, +0.8 points on domains
  (86.5% vs 85.7%) and +0.04 on texts (90.9%), for twice the compute and VRAM. Adding Logistic Regression does not
  help. The models are close to the ceiling of this data.
- Calibration: expected calibration error on test is already low (DeBERTa-v3: 0.060 domains, 0.029 texts);
  temperature scaling fitted on validation barely changes it, so it is not used.
- Operating point for an LLM review step: for texts, a low threshold (0.12, chosen on validation for 95% recall)
  raises recall from 90.5% to 94.6% while accuracy stays at 90.6%; the extra flagged share is small (54% vs 50%
  of the balanced test set). The LLM then only has to remove false flags. For domains the same recall costs far
  more (76% of domains flagged), so the domain model keeps its saved threshold.

### 3b. DeBERTa-v3-large on the same rows
- Scored later on the identical validation and test rows (`score_models.py ... DeBERTa-v3-large`). Best-accuracy
  points: domains 86.8% (base 85.7%), texts 91.5% (base 90.9%); it is about 4x slower (123 s vs 31 s for the
  26,000 test items, batched). Best ensemble overall: DeBERTa-v3-large + ModernBERT (texts 91.7%) or all three
  transformers (domains 87.3%). The gain over base is about one point, which does not justify the GPU memory next
  to an LLM reviewer: the server uses DeBERTa-v3 (base).

## 4. Robustness to spelling tricks (`robustness.py`, `normalize.py`)
- 1,000 blocked + 1,000 allowed test texts, each also rewritten with typos (5% of letters), leetspeak, spaced
  letters and mixed case + symbols. Share blocked by DeBERTa-v3 (results/robustness_v2/):

  | variant | allowed text blocked: as written -> normalized | blocked text caught: as written -> normalized |
  |---|---|---|
  | original | 10.0% -> 10.0% | 92.5% -> 92.5% |
  | typos | 12.3% -> 12.4% | 89.3% -> 89.6% |
  | leetspeak | 70.4% -> 36.6% | 81.2% -> 87.5% |
  | spaced letters | 19.9% -> 11.4% | 55.3% -> 91.5% |
  | mixed case + symbols | 95.2% -> 27.1% | 96.3% -> 95.2% |

- The model treats odd-looking text as blocked (leetspeak, mOcKiNg case) and misses spaced-out words. A rule-based
  normalizer (`normalize.py`: joins spaced letters, undoes leetspeak between letters, lowercases mocking case,
  strips decoration) removes most of this without retraining and leaves ordinary text unchanged (original row).
  ModernBERT shows the same pattern (results/robustness.csv). Leetspeak on allowed text is still 37%: digits
  inside words that are not leetspeak are left alone on purpose.
- Typos barely matter (the tokenizer copes).

## 5. Look-alike domains (`lookalike.py`)
- Generated look-alikes of the 600 top trusted sites (digit swaps g00gle, doubled letters, -login/-secure suffixes,
  other endings). The domain model alone blocks few of them: digit 7%, doubled letter 17%, login 45%, TLD 43%,
  secure 72%.
- A rule check against the 2,000 best-known trusted brands (letter look-alikes, one inserted/dropped/swapped
  letter, brand + lure word such as login/verify/wallet, the brand on a risky ending) flags 73.5% of 544 generated
  look-alikes and 0 of 1,706 unseen allowed domains. It flags only 0.6% of 3,000 real phishing domains from the
  data: most phishing domains do not imitate a brand in their name, so this complements the model and does not
  replace it.

## 6. Danger types for reports (`danger_model.py`)
- One Logistic Regression per type (TF-IDF words + character n-grams) on the category labels in texts.db, test
  texts of the run left out. At threshold 0.7: self-harm precision 0.39 / recall 0.81 (85 test positives), threat
  0.51 / 0.57 (612), drugs/weapons 0.65 / 0.86 (610), child safety 0.42 / 0.63 (64).
- Low precision is acceptable for this use (a person reads every report, and reports are only made for text that
  is already blocked), but child-safety and threat recall are weak. Reports are a secondary feature of the
  prototype.

## 7. LLM review of flags (`reviewer.py`, `review_eval.py`)
- Gemma 4 E2B-it (Apache-2.0, no account needed), 4-bit. Its 2.3B-parameter per-layer embedding table is kept in
  CPU memory (a lookup per token), and the audio and vision encoders are not loaded: 2.7 GB peak GPU memory instead
  of 7.2 GB, 0.115 s per text (batch 8, up to 1,500 characters), 19 s to load. Only the logits of the last token
  are computed (Gemma's 262k vocabulary would otherwise need 5 GB for a batch).
- Decision = P(BLOCK) vs P(ALLOW) from the first answer token; category = the most likely category name after
  "BLOCK".
- 2,000 test texts (half blocked, half allowed), prompt v1:

  | setup | accuracy | allowed wrongly blocked | blocked missed | sent to LLM |
  |---|---|---|---|---|
  | DeBERTa-v3 alone (0.78) | 91.3% | 10.0% | 7.5% | 0% |
  | Gemma alone (every text) | 84.5% | 18.8% | 12.3% | 100% |
  | DeBERTa-v3, Gemma decides every flag | 88.2% | 7.0% | 16.6% | 51% |
  | DeBERTa-v3 at 0.12, Gemma decides flags | 87.9% | 9.2% | 15.1% | 55% |

- The review removes some wrong blocks but lets through more than twice as many blocked texts. On half the sample,
  no mix of the two scores (weights 0 to 1, any threshold) beats DeBERTa alone on the other half. Lowering Gemma's
  bar to keep a flag (P(BLOCK) >= 0.02) narrows the gap (90.0%, 8.1% / 11.9%) but does not close it.
- Why: 59% of DeBERTa's 1,186 text errors on the test set are confident (P < 0.1 or > 0.9), i.e. mostly texts whose label depends on the
  dataset's policy (toxic comments, hate-speech annotations, BeaverTails' harm categories). A small zero-shot
  LLM applies its own idea of what a school should block, which is not the datasets' policy. The fine-tuned
  model has learned that policy; the LLM cannot know it from a short prompt.
- DeBERTa's probabilities never exceed 0.96, so review bands with an upper bound of 0.98 equal "review all
  flags"; the control panel's presets were changed to 0.95.
- Consequence for the system: the reviewer is optional (off by default, `--reviewer`), and its cut-off is a
  server option (`--reviewer-threshold`).
- Danger categories: on the labelled texts among the same 2,000 (14 self-harm, 103 threat, 103 drugs/weapons,
  6 child-safety), the small danger classifier (section 6) beats Gemma's category on recall and precision for
  threat and drugs/weapons, and Gemma found none of the 6 child-safety texts. So reports always take their danger
  types from the classifier; the reviewer's category is only shown.

### 7b. A second prompt (chosen on validation, checked once on test)
- Prompt v2 (`reviewer.SYSTEM_V2`) adds what the data labels as blocked but v1 left out: insults, profanity aimed
  at people, toxic comments, sexual remarks, phishing. Compared on 2,000 validation texts:

  | setup (validation) | accuracy | wrongly blocked | missed |
  |---|---|---|---|
  | DeBERTa-v3 alone | 92.0% | 7.9% | 8.2% |
  | DeBERTa-v3, Gemma v1 decides flags | 88.6% | 5.1% | 17.8% |
  | DeBERTa-v3, Gemma v2 decides flags | 91.6% | 7.6% | 9.3% |
  | DeBERTa-v3 at 0.12, Gemma v2 (cut-off 0.1) decides flags | 91.8% | 11.3% | 5.2% |

- The last row looked like a useful high-recall mode. On the 2,000 test texts it did not hold: with cut-off 0.1
  Gemma v2 clears almost no flags (same result as DeBERTa alone at 0.12: 14.2% wrongly blocked, 5.1% missed), and
  with cut-off 0.5 it is slightly worse than DeBERTa alone (DeBERTa 0.78 + Gemma v2: 90.8% vs 91.3%).
- Conclusion: a 2-billion-effective-parameter zero-shot LLM does not improve on the fine-tuned DeBERTa-v3 for the
  block decision on this data, with either prompt. v2 removes most of the harm v1 did, so it is the server's prompt
  (`--reviewer-prompt v2`), and the reviewer stays optional.
- Gemma 4 E4B-it (4-bit, same CPU per-layer table; checked on validation only, prompt v2): 4.5 GB peak GPU memory,
  0.25 s per text, 30 s to load, so it does fit next to DeBERTa on the 8 GB card. Judging every text alone it is far
  better than E2B (85.8% vs 71.5%), but as a reviewer of DeBERTa's flags it is worse (88.4%: 5.8% wrongly blocked,
  17.5% missed, vs DeBERTa alone 92.0% and E2B 91.6%). It allows many texts the data labels as blocked, and with
  confidence: even at cut-off 0.01 it reaches only 89.9% (14.1% missed). Since it does not beat the E2B reviewer or
  DeBERTa alone on validation, it was not run on test (the test texts are kept for chosen setups).
- So a bigger zero-shot reviewer is not the fix on this data: the gap is the datasets' labelling policy, which the
  fine-tuned model learned. Larger LLMs (Gemma 4 12B or above) do not fit the RTX 3070; testing them is future work.
- Bug found while testing E4B: the per-layer table read from the safetensors file was a view of the memory-mapped
  file, so after the file closed some rows could turn into NaN (seen with E4B only, not every run). The table is now
  copied into its own memory (`reviewer.py`); the E2B results above were checked to have no NaN (all outputs were
  valid probabilities).
- Cost of the review: 0.11-0.17 s per piece; reviewing every flag sends about half of the balanced test texts (and
  about 10% of ordinary browsing text) to the LLM. See section 9.

## 8. The school-network server (`filter_server.py`)
- Runs on one PC on the school network (`--host 0.0.0.0`); no internet connection, every model from disk
  (`HF_HUB_OFFLINE=1`). Optional device key, admin key (random by default), optional HTTPS with the school's own
  certificate. Threat model: `docs/threat_model.md`.
- Order of checks: school blocklist/allowlist (`policy/`, preloaded educational and crisis-help sites) -> look-alike
  rule -> domain model (main-domain rule) -> page text (normalized, cut into ~1,000-character pieces) -> optional LLM
  review -> danger types for reports.
- Danger reports (off by default, `--reports`): the server asks the extension for the page's HTML only for pages
  whose blocked text has a danger type, and accepts a report only for a page it asked about within 10 minutes,
  storing its own result (a device cannot forge or alter reports). Reports and unblock requests are deleted after
  7 days. The dashboard shows saved pages in a sandboxed frame (no scripts run).
- Unblock requests: "Request unblock" on the block notice -> dashboard -> approve adds the site to the school's
  allowlist (all its subdomains), decline closes it.
- End-to-end test (`server_smoke_test.py`): 13 of 13 checks pass, with and without the Gemma reviewer.

### 8b. Alert evidence and staff roles (modelled on existing products)
- What vendors keep with an alert (their own documentation): GoGuardian Beacon keeps screenshots from 15 minutes
  before to 15 minutes after an alert and the "words on the page" it analysed, with flagged terms highlighted, and
  exports an alert as PDF; Securly Aware shows the flagged item with activity before and after, keeps only a
  blurred low-resolution copy of images flagged as nudity, and groups alerts into cases marked verified or
  dismissed; Lightspeed Alert keeps time-stamped screenshots and a timeline, and its own staff review high-risk
  alerts.
- The prototype now keeps, per alert: the words on the page as the server itself judged them (most reliable, and
  not supplied by the device), one screenshot of the visible tab taken before the block notice covers it
  (re-encoded on the server; pixelated for child-safety alerts, following Securly), the saved HTML, and the last
  pages in that tab. No continuous screenshots: Beacon's 30-minute window would mean recording every student's
  screen all the time.
- Saved pages load nothing from outside (no scripts, no images): checked in the browser, an outside image in a saved
  page was never requested.
- Staff roles: IT console (`/admin`: server status, unblock requests, lists, device set-up; only alert counts) and
  counselor console (`/counselor`: alerts; status needs review / seen / verified concern / false alarm; print or
  PDF). Separate keys; neither can use the other's part of the API. The false-alarm count gives a measure of alert
  precision in a pilot.
- End-to-end test: 22 of 22 checks pass (adds: page text kept on the server only, screenshot stored and re-encoded,
  IT key cannot read alerts or screenshots, counselor key cannot change the lists, status change).
- Observation while making demo alerts: a self-harm sentence alone gave an alert, but the same sentence in one piece
  together with friendly forum text did not (the danger classifier scores the whole ~1,000-character piece), and a
  threat and a drugs sentence were blocked without a danger type. This matches the weak threat recall in section 6
  and suggests scoring danger per sentence; not measured systematically.

## 9. Capacity and cost (`cost_model.py`; stress test run on 2026-11-20, see the end of this section)
- Profiling one page at a time inside the server (1 domain + 5 pieces of text, DeBERTa-v3): 62 ms per page before
  batching, of which the text model 38 ms and the domain model 23 ms (unbatched, 32-bit). Rules (policy,
  look-alikes, normalizing) take under 1 ms.
- The server now micro-batches: pieces from pages that arrive within 4 ms of each other share one GPU pass (bf16,
  as in the evaluation). In-process check, 80 pages: 56 ms per page one at a time; about 20 ms per page with 8 pages
  checked at once (about 50 pages/s). Scores match the unbatched ones to within 0.006 (bf16 rounding depends on the
  batch's padding). These are functional checks; `stress_test.py` measures the real capacity over HTTP.
- Cost model (estimated capacity from batched scoring, 141 pages/s, so an upper bound until the stress test),
  middle assumptions (250 pages per student per school day, peak 3x average, 70% target load, $1,300 server over
  4 years, 80 staff hours a year): one server covers about 3,300 students; $2.19 per student per year for 2,000
  students, $0.67 for 10,000, $0.34 for 40,000. Published filter prices: Securly $2.18-$3.70 (REMC cooperative
  bid), $3.30 (Oswego 308 board document); GoGuardian Admin $3.25-$7.50 (2024 reseller list).
- Cost per student falls with district size: staff time is mostly a fixed cost and a server covers thousands of
  students. Scaling up does not cost more per student; it needs more servers in proportion to load.
- Staff time dominates (about 90% of the yearly cost at 2,000 students), hardware and power are small. The most
  sensitive assumptions are pages per student per day, peak factor and staff hours.
- An LLM reviewer is expensive: reviewing 10% of pieces cuts capacity about 9x (estimated $4.12 per student),
  50% about 40x ($11.84). Since it does not improve accuracy (section 7), the default server has none.
- Stress test (run by hand on 2026-11-20, `evaluation/results/stress_noreview/`; DeBERTa-v3 domain and text
  models, no LLM review, 60 s per level, 5 pieces per page; RTX 3070 undervolted, +200 MHz memory clock): 13.5
  pages/s with 1 device sending at a time, 36.8 with 8, 54.0 with 32 (p50 0.54 s, p95 1.08 s, no errors). p95 jumps
  from 0.27 s at 8 devices to 0.86 s at 16. The GPU stays about 65% busy and the CPU about 13% at 32, so the
  limit is probably the Python server (one process), not the GPU; 32 was the highest level tested, so 54 pages/s
  is a lower bound for this GPU. Figure: `graphs/capacity.png`.
- Cost model with the measured 54 pages/s (p95 limit 2 s): one server covers about 1,270 students (the estimate
  above was 3,300, 2.6x too high). Middle assumptions: $8.74 per student per year for 500 students (staff time is
  a fixed cost), $2.57 for 2,000 (2 servers), $0.98 for 10,000 (8), $0.71 for 40,000 (32). Published prices
  $2.18-$7.50. Figure: `graphs/cost_per_student.png`. The LLM-review cost table above stays an estimate (no stress
  test with the reviewer; it was dropped).
- Stress test with the second-stage harm checker (2026-12-04, `results/stress_harm/`, same settings plus
  `--reports --harm-model modernbert`, windows): 14.9 pages/s with 1 device, 19.7 with 8, 27.5 with 32 (p50 1.17 s,
  p95 1.25 s, no errors), about half the capacity without it. This is a worst case: half of the stress pages come
  from blocked texts, so the checker scores far more pieces than ordinary browsing would give it. Cost model
  (`results/cost_harm/`): about 650 students per server; $8.74 per student per year for 500 students (1 server),
  $3.34 for 2,000 (4), $1.60 for 10,000 (16), $1.29 for 40,000 (62).
- The harm checker only scores pieces the text model flags, so its cost depends on how many pieces are blocked. The
  stress test now takes `--blocked-share`; with 1 piece in 10 from a blocked text (an assumption, not measured
  browsing) at 32 devices: 59.0 pages/s without the harm checker (p95 0.97 s, `results/stress_noreview_b10/`)
  and 38.4 with it (p95 1.12 s, `results/stress_harm_b10/`), 65% of the capacity instead of 51% at half blocked.
  No errors in any run. Cost with the harm checker at 1 in 10 (`results/cost_harm_b10/`): about 900 students per
  server; $8.74 for 500, $2.96 for 2,000, $1.29 for 10,000, $0.96 for 40,000 (without it: $8.74, $2.57, $0.98,
  $0.65, `results/cost_noreview_b10/`). Figures `capacity.png` and `cost_per_student.png` show all four runs.

## 10. Hardware limitation (for the paper)
- All results come from one RTX 3070 (8 GB, Ampere, 2020), undervolted with a +200 MHz memory clock. Timings and
  capacity are specific to this card and its tuning; no speeds for other cards are estimated.
- How newer cards could change the results, qualitatively:
  - 16 GB cards such as the RTX 5080 or RX 9070 XT: room for DeBERTa-v3-large or an ensemble next to an LLM, or a
    larger reviewer (Gemma 4 E4B unquantized or 12B in 4-bit), and larger batches. (There is no RTX 5080 Ti; a
    24 GB RTX 5080 Super is only rumoured.)
  - Newer tensor cores (FP8/FP4 on Blackwell, RDNA 4 AI accelerators) would speed up both the classifiers and the
    LLM, raising students per server and lowering cost per student.
  - The RX 9070 XT depends on ROCm support for PyTorch on Windows, which this project did not test; the code
    assumes CUDA (bitsandbytes 4-bit loading in particular).
- Larger institutions with more funding could run several GPUs or data-centre cards; the cost model scales the
  number of servers with load and can take any measured capacity (`--stress`).

## 11. Data for the second-stage harm checker (`harm_data.py`; nothing trained yet)
- New structure, no LLM: DeBERTa-v3 flags text -> a second classifier gives the danger types for alerts. Logistic
  Regression and the DeBERTa family will be trained for that stage; the LLM step is dropped because it cut
  capacity about 9x (section 9) without improving accuracy (section 7).
- None of the danger-labelled texts in texts.db are generated: self-harm 1,409, threat 8,822, drugs/weapons 8,999,
  child safety 977, all from BeaverTails, Aegis, civil_comments and OpenAI moderation. The 20,000 Claude-generated
  texts (textsWithClaude.db) have no danger labels.
- Self-harm was the thin and mismatched type (mostly prompts to a chatbot, not first-person posts). Added, capped at
  3,000 posts per class: "Suicidal Ideation Detection Reddit Dataset" (Mafi and Alam, Mendeley Data, 2023,
  CC BY 4.0, doi:10.17632/z8s6w86tr3.2; 15,477 posts from June to November 2023: r/SuicideWatch = self-harm,
  CasualConversation / BenignExistence / CongratsLikeImFive = no danger type). Labels come from the subreddit, so
  some are wrong both ways (e.g. a recovery story in an everyday subreddit). Kept locally in
  `raw/mendeley_suicidal_reddit/` (not in the repository; re-download from the DOI).
- Splits follow the main run: its validation and test texts stay validation and test; the extra data is split
  80/10/10. Negatives are blocked texts without a danger type (what the checker will mostly see) plus half as many
  allowed texts.

  | split | texts | any danger | self-harm | threat | drugs/weapons | child safety |
  |---|---|---|---|---|---|---|
  | train | 134,297 | 19,380 | 3,713 (2,420 Reddit) | 7,933 | 8,169 | 890 |
  | val | 3,846 | 715 | 317 (288 Reddit) | 197 | 214 | 23 |
  | test | 9,690 | 1,557 | 377 (292 Reddit) | 612 | 610 | 64 |

- Diluted test set: 600 short dangerous test texts each placed among allowed test texts (about 1,100 characters,
  the size of a server piece), plus the same filler without the dangerous text as a control. It measures the miss
  seen in section 8b. Child safety stays small (890 training texts); no more such data is collected or generated.

## 12. Harm checker training (`harm_train.py`), trained 2026-12-04
- Models: Logistic Regression (TF-IDF words and characters, one per type) and DeBERTa-v3, ModernBERT and
  DeBERTa-v3-large, each with four sigmoid outputs (one per danger type). Epochs 2 / 2 / 1 (the data is about five
  times the main run's). Rare types get a larger loss weight on positives (square root of negatives per positive,
  at most 10).
- Decided before training, all on validation: the epoch with the best mean average precision; per type the
  threshold with the best F2 (a missed alert is worse than a false alarm, since a counselor reviews each one);
  whole-text scoring or sentence windows (at most 300 characters, highest score per type), measured on validation
  and on a diluted validation set built like the diluted test set. The test set and diluted test set are read
  once, with `--evaluate MODEL --mode MODE`, for the chosen setups.
- The danger classifier the server uses now (`danger_model.py`) was trained on every text except the test texts,
  so it has seen the validation texts; it can only be compared with the new models on the test set
  (`--evaluate current`).
- Checked on 300-600 texts with one epoch: all four models train, save, reload and score in both modes.
- Trained 2026-12-04 on the RTX 3070 (undervolted, memory clock +200 MHz), 134,297 training texts.
  Validation (`results/harm_val_*.csv`), mean AP / any-danger precision and recall (whole text) / diluted texts
  caught with whole text and with windows (false alarms on the controls):
  - Logistic Regression: 0.77 / 0.64, 0.91 / 8% and 51% (2%, 19%); 2,550 texts per second on the CPU.
  - DeBERTa-v3 (2 epochs): 0.866 / 0.82, 0.94 / 55% and 68% (12%, 13%); about 650 texts per second.
  - ModernBERT (2 epochs): 0.889 / 0.82, 0.94 / 42% and 69% (6%, 13%); about 590 texts per second.
  - DeBERTa-v3-large (1 epoch, 2 h 14 min): 0.876 / 0.83, 0.94 / 48% and 72% (7%, 15%); about 195 texts per second.
- Chosen on validation: ModernBERT (best mean AP; large is 3x slower and not better), windows (catches 69% of
  diluted danger vs 42% for whole text; any-danger precision drops from 0.82 to 0.74, mostly on threats).
  Saved as `chosen_mode` in `models/harm/modernbert/meta.json`, which the server reads.
- Spare time: a second epoch of DeBERTa-v3-large (`deberta-v3-large-e2`, 1 h 57 min) raised its validation mean
  AP from 0.876 to 0.894, 0.005 above ModernBERT, at 2.5x lower speed (about 240 texts per second); diluted
  caught 50% whole and 71% windows (false alarms 7%, 14%). Not worth halving the capacity again, so ModernBERT
  stays chosen and the large model is not run on the test set.
- Second seed of ModernBERT (`modernbert-s7`, seed 7 vs 42, 2 epochs): validation mean AP 0.880 vs 0.889. Most of
  the gap is child safety (AP 0.797 vs 0.840, only 23 positives); the other types differ by 0.01 or less. Windows
  are stable across seeds (diluted caught 70% vs 69%, false alarms 13% both); whole-text scoring is not (34% vs
  42%), which also supports windows. Seed 42 stays the chosen model.
- Test set, read once (`results/harm_test_*_windows.csv`), ModernBERT vs the current danger classifier, both
  with windows: any danger precision 0.73 vs 0.66, recall 0.90 vs 0.79; per type recall self-harm 0.93 vs 0.76,
  threat 0.77 vs 0.60, drugs/weapons 0.89 vs 0.87, child safety 0.89 vs 0.63 (64 positives); diluted test caught
  66% vs 39%, right type 62% vs 34%, false alarms on controls 9% vs 6%. Threat stays the weakest type (precision
  0.51).

## 13. Fixes on the training day
- Unblock button: approving a request added the site to the allowlist, but the allowlist only skipped the domain
  check, so a page blocked for its text stayed blocked after approval. Now sites on the staff's own allowlist
  (approved requests, sites IT adds) are not blocked for their text; the preloaded list still only skips the domain
  check. Text on every site is still checked for danger alerts. Smoke test: 23 of 23 (new check for this case).
- The extension's page script skipped every page on localhost and 127.0.0.1, so test pages served from this PC
  (sample_sites/alert-test.html) were never checked. Only the filter server's own address is skipped now (version
  1.4.1).
- `harm_train.py`: `--seed`, `--tag` and `--init` (continue a saved run for more epochs; the extra epochs are kept
  only if validation improves).
- Server: `--harm-model NAME [--harm-mode windows|whole]` uses a harm checker from `harm_train.py` instead of
  `danger_model.py` for the danger types of flagged pieces (on the GPU under the same lock as the text model). Shown
  in `/status` and the IT console. Smoke test 23 of 23 with the new Logistic Regression harm checker, and again with the chosen ModernBERT
  (windows) on the GPU.

## 14. Text that appears after the page loaded (extension 1.5.0)
- Gap found: the extension watched a page for only 30 s after loading and re-checked only when more than 2,000
  characters appeared (at most twice), so a new email or chat message minutes later was never checked; typed text
  in text boxes was never read; and the server cached answers by address, title and number of lines, so new text
  with the same line count on the same address could get the old answer.
- Option 1, "Check text that appears later" (on by default): the page is watched while it is open; only lines not
  sent before are checked, at most every 10 s, once they add up to 20 characters. Lines inside editors are left
  to option 2 (counted, so the same sentence elsewhere on the page is still checked).
- Option 2, "Check what the student types" (off by default, a privacy decision for the school): text boxes, text
  areas and editors, after a 3 s pause or when the box loses focus; danger reports only, the page is never covered;
  passwords and other fields are never read. Typed and shown text each send at most one report a minute.
- Option 3, server cache: the key holds a SHA-256 fingerprint of the text, so new text is always checked.
- Tests: `sample_sites/late-text-test.html` (an inbox with a ticking clock, a harmless and a worrying email that
  arrive later, a line replaced in place, a text box and an editor). Checked in the browser with the extension
  API mocked: the clock alone sends nothing; a new email sends only its lines; a second one within 10 s waits for
  the throttle; typed text in both boxes is checked and reported without covering the page; the worrying email
  blocks the page and sends its own report; a line replaced in place is checked; with both options off nothing is
  sent (the old behaviour misses the worrying email). Two bugs found this way and fixed (one pause timer shared by
  all boxes; editor text skipped by its words rather than its place). Server smoke test 24 of 24, with a new check
  that new text on the same address, title and line count is not answered from the cache (it fails with the old
  key). Not yet tried with the real extension in Brave or on real webmail.
- Capacity: late checks send only new lines, so they are small, but busy pages (feeds, chats) add checks; the
  stress test measured whole pages only.
