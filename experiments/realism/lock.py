"""lock.py holds a study to its planned setup: `plan` writes the setup once, and every later step
runs only while the setup, its commit included, is the same.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def write_setup(path: Path, setup: dict) -> None:
    """Writes the setup, refusing to replace one that differs: a changed setup is a new study."""
    if path.exists() and json.loads(path.read_text()) != setup:
        raise RuntimeError(f'{path} holds another setup: move it aside to start a new study')
    path.write_text(json.dumps(setup, indent=1) + '\n')


def refuse_other_setup(path: Path, setup: dict) -> None:
    """A step runs only the planned setup, at the planned commit."""
    if not path.exists() or json.loads(path.read_text()) != setup:
        raise RuntimeError(f'the setup differs from {path}: plan first')


def read_commit() -> str:
    """The commit the code runs at, refused where the code or the pinned packages differ from it."""
    code = ['--', '*.py', 'pyproject.toml', 'uv.lock']
    status = ['git', 'status', '--porcelain', '--untracked-files=no', *code]
    changed = subprocess.run(status, capture_output=True, text=True, check=True)
    if changed.stdout:
        raise RuntimeError(f'the code differs from its commit:\n{changed.stdout}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    return head.stdout.strip()
