"""Build a notebook that finishes the evaluation of an already trained run from its saved models.

Usage: python results/scripts/make_recovery_notebook.py SOURCE.ipynb RUN_DIR OUT.ipynb
SOURCE is the run's notebook (its settings cell is used); RUN_DIR is e.g. models/2026-11-12_1048_shared.
The training call is replaced by recover_models() from results/scripts/recover_cell.py; everything else runs as usual.
"""
import json
import os
import sys

source, run_dir, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
main = json.load(open(os.path.join(here, '..', 'ml-for-k12-content-filtering.ipynb'), encoding='utf-8'))
run = json.load(open(source, encoding='utf-8'))
text = lambda cell: ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']

# The run's own settings cell, the current notebook for everything else (it has the latest fixes)
settings = next(text(c) for c in run['cells'] if c['cell_type'] == 'code' and text(c).startswith("TRAINING_MODE = "))
if 'QWEN_BATCH_TOKENS' not in settings:   # added after 2026-11-12: smaller batches for long texts
    settings = settings.replace("QWEN_MAX_CHARS =", "QWEN_BATCH_TOKENS = 2048\nQWEN_MAX_CHARS =")
recover = open(os.path.join(here, 'recover_cell.py'), encoding='utf-8').read().replace('\\"', '"')
done = set()
for cell in main['cells']:
    src = text(cell)
    if cell['cell_type'] == 'code' and src.startswith("TRAINING_MODE = "):
        cell['source'] = settings
        done.add('settings')
    if "for name, pred in train_models(group).items():" in src:
        start = src.index("# Folder for this run's saved models")
        src = (src[:start] + f"RUN_DIR = {run_dir!r}   # recovering this run: models are loaded, not trained\n\n"
               + recover + "\n" + src[start:])
        src = src.replace("RUN_DIR = os.path.join(MODELS_DIR, time.strftime('%Y-%m-%d_%H%M') + '_' + TRAINING_MODE)\n", '')
        src = src.replace("if SAVE_MODELS and group['vectorizers'] is not None:", "if False:   # recovery: keep the saved vectorizers")
        src = src.replace("train_models(group).items()", "recover_models(group).items()")
        cell['source'] = src
        done.add('training')
    cell.pop('outputs', None) if cell['cell_type'] != 'code' else cell.update(outputs=[], execution_count=None)
assert done == {'settings', 'training'}, done
json.dump(main, open(out, 'w', encoding='utf-8'), indent=1)
print('wrote', out)
