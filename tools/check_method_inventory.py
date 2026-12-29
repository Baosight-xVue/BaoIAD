"""Check the method catalog without importing training dependencies."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_inventory(root: Path = ROOT):
    path = root / 'baoiad' / 'method_inventory.py'
    spec = importlib.util.spec_from_file_location('baoiad_method_inventory', path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_inventory(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    module = load_inventory(root)
    methods = tuple(module.METHODS)
    if len(methods) != 37:
        errors.append(f'expected 37 methods, found {len(methods)}')
    families = tuple(module.families())
    if len(families) != 9:
        errors.append(f'expected 9 families, found {len(families)}')
    slugs = [m.slug for m in methods]
    if len(set(slugs)) != len(slugs):
        errors.append('duplicate method slugs')
    for entry in methods:
        if not (root / entry.readme_path).is_file():
            errors.append(f'{entry.slug}: missing README {entry.readme_path}')
        for config in entry.config_paths:
            if not (root / config).is_file():
                errors.append(f'{entry.slug}: missing config {config}')
    return errors


if __name__ == '__main__':
    errors = validate_inventory()
    if errors:
        sys.exit('\n'.join(errors))
