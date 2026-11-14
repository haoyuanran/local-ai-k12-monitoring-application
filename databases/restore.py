"""Unpack the compressed databases in this folder into the project folder (where the scripts expect them).

Usage (from the project folder):  python databases/restore.py            # every file that is missing
                                  python databases/restore.py --force    # also overwrite existing files
Only the Python standard library is used. Files are streamed, so this needs little memory.
"""
import lzma
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def main():
    force = '--force' in sys.argv
    for name in sorted(os.listdir(HERE)):
        src = os.path.join(HERE, name)
        if name.endswith('.tar.xz'):            # the raw source lists -> raw/
            if os.path.isdir(os.path.join(PROJECT, 'raw')) and not force:
                print(f'skip {name}: raw/ already exists (use --force)')
                continue
            with tarfile.open(src, 'r:xz') as tar:
                tar.extractall(PROJECT, filter='data')
            print(f'unpacked {name} -> raw/')
        elif name.endswith('.xz'):
            dst = os.path.join(PROJECT, name[:-3])
            if os.path.exists(dst) and not force:
                print(f'skip {name}: {name[:-3]} already exists (use --force)')
                continue
            if os.path.getsize(src) < 1000:     # a Git LFS pointer, not the real file
                print(f'skip {name}: only the Git LFS pointer is here; run "git lfs pull" first')
                continue
            with lzma.open(src) as fin, open(dst, 'wb') as fout:
                shutil.copyfileobj(fin, fout, 16 * 1024 * 1024)
            print(f'unpacked {name} -> {name[:-3]} ({os.path.getsize(dst) / 1e6:,.0f} MB)')


if __name__ == '__main__':
    main()
