# Evaluation and tuning

Scripts that test the trained models and the filter server without retraining. Results and the reasoning behind
them are in [LOG.md](LOG.md); figures are in `results/graphs/`. Everything runs offline on the local GPU.
Timings are from an RTX 3070 (undervolted, +200 MHz memory clock); state this with any timing you quote.

| Step | Script | Output |
|---|---|---|
| Re-create a run's exact split | `export_split.py RUN.ipynb data/split_DATE.pkl` | `data/split_*.pkl` (not in git, ~110 MB) |
| Score models on validation and test rows | `score_models.py SPLIT RUN_DIR data/scores_DATE.npz [MODEL ...]` | `data/scores_*.npz` |
| Thresholds, ensembles, calibration | `tune_thresholds.py SCORES SPLIT results` | `results/tuning.csv`, `tuning_log.md` |
| Domain test sets (unseen sites, school hosts) | `make_domain_testsets.py SPLIT` | `data/*.csv` |
| Subdomain shortcut and main-domain rule | `domain_tests.py ...` | `results/domain_tests.csv` |
| Spelling tricks and look-alike domains | `robustness.py SPLIT RUN_DIR OUT_DIR [MODEL ...]` | `results/robustness_v2/` |
| LLM review of flags | `review_eval.py SPLIT SCORES results [N] [MODEL] [val/test] [v1/v2]` | `results/review_eval_*` |
| Cost per student | `cost_model.py results/cost [--stress STRESS_DIR]` | `results/cost/` |
| Stress test of a running server | `stress_test.py SPLIT OUT_DIR --server URL` | not run yet |
| End-to-end check of a running server | `server_smoke_test.py URL CLIENT_KEY ADMIN_KEY COUNSELOR_KEY` | pass/fail list |
| Figures | `make_graphs.py` | `results/graphs/*.png` |

Rules followed: thresholds, ensembles and prompts are chosen on validation rows; the test rows are used to report.
The run evaluated is `models/2026-11_newer/2026-11-12_1048_shared` (DeBERTa-v3, ModernBERT, Logistic Regression);
DeBERTa-v3-large comes from `2026-11-13_0900_shared`, which has the identical split.

## Stress test (to run with the server)

1. Start the server as it would run in a school, e.g.
   `python filter_server.py --host 0.0.0.0 --client-key KEY` (add `--reviewer google/gemma-4-E2B-it` for the second run).
2. Close other GPU programs, then run
   `python evaluation/stress_test.py evaluation/data/split_2026-11-12.pkl evaluation/results/stress_noreview --key KEY --review off`
   and again with `--review flags` into `results/stress_review`.
3. `python evaluation/cost_model.py evaluation/results/cost --stress evaluation/results/stress_noreview` replaces the
   estimated capacity in the cost model with the measured one.
