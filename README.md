# Network-local K-12 web filtering (MA research prototype)

A school web filter and monitoring system that runs entirely on the school's own network: no cloud service, no
accounts, no outside connections. It does the core of what commercial products such as Securly and GoGuardian do
(block pages, review flags, alert staff to students who may be in danger) with locally trained models on one GPU
server. It is a proof of concept for larger institutions to test at scale, not a finished product; classroom
features such as screen viewing are out of scope.

## What is here

| Part | Files |
|---|---|
| Training data | `build_domain_db.py`, `build_text_db.py`, `build_balanced_dbs.py`, `synthetic_data.py` (databases: Git LFS backups in `databases/`) |
| Model training | `ml-for-k12-content-filtering.ipynb` (one notebook; each run saves to `models/`) |
| Filter server | `filter_server.py` with `policy.py` (allow/block lists, `policy/`), `normalize.py` (spelling tricks), `lookalike.py` (look-alike domains), `reviewer.py` (optional LLM review), `danger_model.py` and `reports.py` (danger reports), `admin/` (dashboard) |
| Browser extension | `browser_extension/` (Brave/Chrome, Manifest V3); setup in its [README](browser_extension/README.md) |
| Evaluation | `evaluation/`: tuning, robustness, LLM review, cost model, stress test, figures; results in [evaluation/LOG.md](evaluation/LOG.md) |
| Design notes | `docs/threat_model.md` |

Only what is needed to recreate the experiment is on GitHub. Convenience tools (the single-input model tester
and its demo sites, the `.exe` launchers), superseded training runs, per-row prediction tables and write-up drafts
are kept on the research PC only.

## Quick start

```bash
python filter_server.py                                    # this PC only
python filter_server.py --host 0.0.0.0 --client-key KEY    # the school network
```

Then load `browser_extension/` in Brave (`brave://extensions` → Developer mode → Load unpacked). The staff consoles
are `http://SERVER:8765/admin` (IT: set-up, lists, unblock requests) and `http://SERVER:8765/counselor` (danger
alerts); each has its own key, printed when the server starts.

## Hardware

All results come from one PC with an NVIDIA RTX 3070 (8 GB), undervolted and with a +200 MHz memory clock. The
hardware is a major limitation of the study; timings and the cost model's capacity depend on it.

## Main findings so far

See [evaluation/LOG.md](evaluation/LOG.md). In short: DeBERTa-v3 reaches about 86% accuracy on domains and 91%
on page text. The domain model learned that subdomains look blocked, which a main-domain rule fixes. A
rule-based normalizer removes most of the damage from spelling tricks. A small local LLM (Gemma 4 E2B) as a
reviewer of flags did not improve accuracy. With the text model alone, one server is estimated to cover a few
thousand students at a cost close to the cheapest vendor prices; the stress test still has to confirm this.
