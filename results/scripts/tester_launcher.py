"""Launcher for model_tester.py, built into "K-12 Model Tester.exe" with PyInstaller
(python -m PyInstaller --onefile --console --name "K-12 Model Tester" --distpath . results/scripts/tester_launcher.py).

The exe only starts the tester with this PC's Python, which already has Streamlit, PyTorch and the
other packages installed; the models and the tester stay in E:/MA research. Closing this window stops it.
"""
import os
import shutil
import subprocess
import sys

# The project folder: where the exe is, or two folders above results/scripts/ when this script is run directly
if getattr(sys, 'frozen', False):
    HERE = os.path.dirname(sys.executable)
else:
    HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTER = os.path.join(HERE, 'model_tester.py')
PYTHON_CANDIDATES = [
    os.path.expandvars(r'%LOCALAPPDATA%\Programs\Python\Python313\python.exe'),   # the Python the models were built with
    shutil.which('python'),
    shutil.which('py'),
]


def find_python():
    for path in PYTHON_CANDIDATES:
        if path and os.path.exists(path):
            check = subprocess.run([path, '-c', 'import streamlit, torch, transformers'], capture_output=True)
            if check.returncode == 0:
                return path
    return None


def main():
    print('K-12 filter model tester')
    print('========================')
    if not os.path.exists(TESTER):
        print(f'model_tester.py was not found in {HERE}. Keep the exe in the project folder.')
        input('Press Enter to close.')
        return
    python = find_python()
    if python is None:
        print('No Python with streamlit, torch and transformers was found on this PC.')
        input('Press Enter to close.')
        return
    print(f'Python:  {python}')
    print(f'Tester:  {TESTER}')
    print('Starting... the tester opens in your browser. Close this window to stop it.\n')
    # Streamlit picks the next free port if 8501 is taken, and opens the browser itself
    subprocess.run([python, '-m', 'streamlit', 'run', TESTER, '--server.headless', 'false',
                    '--browser.gatherUsageStats', 'false'], cwd=HERE)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
