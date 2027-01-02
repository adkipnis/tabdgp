"""The packages of TabDGP stand side by side."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / 'src' / 'tabdgp'
PACKAGES = ['scm', 'models', 'realism']


def _read_imports(path: Path) -> list[str]:
    """Every module that a module imports, and every name as if it were one
    (`from tabdgp import scm` gives `tabdgp` and `tabdgp.scm`).
    """
    imports: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            imports += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports += [node.module, *(f'{node.module}.{alias.name}' for alias in node.names)]
    return imports


@pytest.mark.parametrize('package', PACKAGES)
def test_a_package_imports_neither_of_the_other_two(package: str) -> None:
    """A new module of one package could otherwise tie it to another without any test failing."""
    others = [f'tabdgp.{other}' for other in PACKAGES if other != package]
    paths = sorted((SOURCE / package).glob('*.py'))
    assert paths
    for path in paths:
        for name in _read_imports(path):
            assert '.'.join(name.split('.')[:2]) not in others, f'{path.name} imports {name}'
