# results/

Tools for running the main notebook. Run them from the project folder (`E:\MA research`).

- `make_notebook.py`: generates the main notebook. Run `python results/scripts/make_notebook.py ml-for-k12-content-filtering.ipynb`. It reads `chat_words_cell.py` from the same folder.
- `run_notebook.py`: executes a notebook in place and saves its outputs, even if it fails. Run `python results/scripts/run_notebook.py NAME.ipynb`.

Each training run's results are saved with its models in `models/` (`evaluation.csv`, `metrics.csv`, `settings.json`). The executed copies of earlier runs, their logs, graphs and old script versions are kept in `archive/` on the research PC only (not on GitHub).
