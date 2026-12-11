"""Explicit offline setup: run with Windows CPython 3.12, outside project .venv.

Download the locked wheels from official PyPI and model files listed in the
manifest beforehand. Runtime never installs packages or downloads models.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import struct
import sys
import venv


def main():
    # FIX-PLATE-04: opt-in offline setup never modifies the application environment.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--wheelhouse', required=True, type=Path)
    parser.add_argument('--model-source', required=True, type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        parser.error('Use Windows x64 CPython 3.12.')
    if args.destination.exists():
        parser.error('Destination must not exist; existing environments are never modified.')
    project = Path(__file__).resolve().parents[2]
    destination = args.destination.resolve()
    if destination == project or project in destination.parents:
        parser.error('Destination must be outside the project.')
    manifest = json.loads(Path(__file__).with_name('model-manifest.json').read_text())
    for entry in manifest:
        path = args.model_source / entry['file']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            parser.error(f'Model missing or hash mismatch: {path}')
    lock = Path(__file__).with_name('requirements.lock')
    # pip dry-run validates the complete dependency closure and wheel hashes.
    command = ['-m', 'pip', 'install', '--no-index', '--find-links', str(args.wheelhouse.resolve()),
               '--require-hashes', '-r', str(lock)]
    if args.verify_only:
        subprocess.run([sys.executable, '-B', *command, '--dry-run', '--ignore-installed'], check=True)
        return
    venv.EnvBuilder(with_pip=True).create(destination / 'venv')
    python = destination / 'venv/Scripts/python.exe'
    subprocess.run([str(python), '-B', *command], check=True)
    (destination / 'latin-model').mkdir()
    for entry in manifest:
        shutil.copy2(args.model_source / entry['file'], destination / 'latin-model' / entry['file'])
    print(f'Worker Python: {python}\nModel directory: {destination / "latin-model"}')


if __name__ == '__main__':
    main()
