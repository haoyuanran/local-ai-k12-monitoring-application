# results/

Tools for running the main notebook and building the two `.exe` launchers. Run them from the project folder (`E:\MA research`).

- `make_notebook.py`: generates the main notebook. Run `python results/scripts/make_notebook.py ml-for-k12-content-filtering.ipynb`. It reads `chat_words_cell.py` from the same folder, and the tester reads that file too.
- `run_notebook.py`: executes a notebook in place and saves its outputs, even if it fails. Run `python results/scripts/run_notebook.py NAME.ipynb`.
- `combine_results.py`: combines the evaluation tables of several runs into one CSV and graph.
- `tester_launcher.py` / `server_launcher.py`: the sources of `K-12 Model Tester.exe` and `K-12 Filter Server.exe`. Rebuild them with `python -m PyInstaller --onefile --console --name "K-12 Model Tester" --distpath . results/scripts/tester_launcher.py`, and the same for the server.

Each training run's results are saved with its models in `models/` (`evaluation.csv`, `metrics.csv`, `settings.json`). The executed copies of earlier runs, their logs, graphs and old script versions are kept in `archive/` on the research PC only (not on GitHub).
