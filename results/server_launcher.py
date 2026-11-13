"""Launcher for filter_server.py (the browser extension's local server), built into "K-12 Filter Server.exe".

Like the tester's launcher it only starts the server with this PC's Python; the models stay in E:/MA research.
Extra arguments are passed on, e.g. "K-12 Filter Server.exe" --text-model DeBERTa-v3. Closing the window stops it.
"""
import os
import subprocess
import sys

from tester_launcher import HERE, find_python

SERVER = os.path.join(HERE, 'filter_server.py')


def main():
    if not os.path.exists(SERVER):
        print(f'filter_server.py was not found in {HERE}. Keep the exe in the project folder.')
        input('Press Enter to close.')
        return
    python = find_python()
    if python is None:
        print('No Python with streamlit, torch and transformers was found on this PC.')
        input('Press Enter to close.')
        return
    result = subprocess.run([python, SERVER] + sys.argv[1:], cwd=HERE)
    if result.returncode:
        input('\nThe server stopped with an error (see above). Press Enter to close.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
