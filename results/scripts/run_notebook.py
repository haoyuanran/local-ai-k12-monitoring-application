"""Execute a notebook in place with E:/MA research as the working directory, saving outputs even if it fails.
Usage: python results/scripts/run_notebook.py results/notebooks/NAME.ipynb"""
import sys
import time
import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
start = time.time()
try:
    NotebookClient(nb, timeout=None, kernel_name='python3',
                   resources={'metadata': {'path': 'E:/MA research'}}).execute()
    print(f'OK in {(time.time() - start) / 3600:.2f} h')
finally:
    nbformat.write(nb, path)
