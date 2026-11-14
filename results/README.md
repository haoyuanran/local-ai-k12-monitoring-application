# results/

| Folder | What is in it |
|---|---|
| `notebooks/` | Executed training runs, named `<date>_<mode>_<rows per dataset>[_note].ipynb`. `2026-11-12_shared_65k.ipynb` is the recovered copy of the run in `.failed.ipynb`. The saved models of each run are in `models/` (`2026-10_older/`, `2026-11_newer/`). |
| `graphs/` | Exported graphs, one folder per date. |
| `logs/` | Progress and run logs from training and from rebuilding the databases. |
| `scripts/` | Tools for running and comparing the notebooks (see below). |
| `old_versions/` | Earlier copies of scripts, kept before larger changes. Not used by anything. |
| `old_data/` | The text database before the question-context change (large; not in git). |

## Scripts (run them from the project folder, `E:\MA research`)

- `make_notebook.py`: generates the main notebook. Run `python results/scripts/make_notebook.py ml-for-k12-content-filtering.ipynb`. It reads `chat_words_cell.py` from the same folder, and the tester reads that file too.
- `run_notebook.py`: executes a notebook in place and saves its outputs, even if it fails. Run `python results/scripts/run_notebook.py results/notebooks/NAME.ipynb`.
- `make_recovery_notebook.py` + `recover_cell.py`: finish a crashed run's evaluation from its saved models.
- `combine_results.py`: combines the evaluation tables of several runs into one CSV and graph.
- `tester_launcher.py` / `server_launcher.py`: the sources of `K-12 Model Tester.exe` and `K-12 Filter Server.exe`. Rebuild them with `python -m PyInstaller --onefile --console --name "K-12 Model Tester" --distpath . results/scripts/tester_launcher.py`, and the same for the server.
