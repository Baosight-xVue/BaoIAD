#!/usr/bin/env python3
"""Validate the repo-local BaoIAD method inventory and documentation layout."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_FIELDS = {'slug', 'display', 'family', 'config_paths', 'readme_path'}
FORBIDDEN_FIELD_NAMES = {'track', 'status', 'closed', 'caveat'}
PUBLIC_FORBIDDEN = (
    '../baoiad-paper', 'docs/evidence', 'paper-facing',
    'Track', 'Status', 'closed', 'caveat',
)
@dataclass(frozen=True)
class Hit:
    path: Path
    label: str
    line: int
    text: str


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
    if not methods:
        errors.append('empty method inventory')
    slugs = [m.slug for m in methods]
    if len(set(slugs)) != len(slugs):
        errors.append('duplicate method slugs')
    for entry in methods:
        fields = set(getattr(entry, '__dataclass_fields__', {}))
        if fields != ALLOWED_FIELDS:
            errors.append(f'{entry.slug}: inventory fields differ from allowed contract: {sorted(fields)}')
        if FORBIDDEN_FIELD_NAMES & fields:
            errors.append(f'{entry.slug}: forbidden inventory field present')
        directory = Path('configs') / entry.slug
        if Path(entry.readme_path) != directory / 'README.md':
            errors.append(f'{entry.slug}: expected a method-specific README')
        if not (root / entry.readme_path).is_file():
            errors.append(f'{entry.slug}: missing README {entry.readme_path}')
        if not entry.config_paths:
            errors.append(f'{entry.slug}: no configurations')
        for cfg in entry.config_paths:
            if Path(cfg).parent != directory:
                errors.append(f'{entry.slug}: expected {cfg} under {directory}')
            if not (root / cfg).is_file():
                errors.append(f'{entry.slug}: missing config {cfg}')
    return errors


def residual_hits(root: Path = ROOT, paths: tuple[str, ...] | None = None) -> list[Hit]:
    if paths is None:
        paths = (
            'README.md',
            'README_zh-CN.md',
            'docs',
            'configs',
            'tools/benchmark.py',
        )
    files: list[Path] = []
    for raw in paths:
        p = root / raw
        if not p.exists():
            continue
        if p.is_dir():
            files.extend(x for x in p.rglob('*') if x.is_file())
        else:
            files.append(p)
    hits: list[Hit] = []
    skip_parts = {'.git', '.omx', '__pycache__', '.pytest_cache', '_build'}
    for file in files:
        rel = file.relative_to(root)
        if skip_parts & set(rel.parts):
            continue
        is_phase1_user_docs = rel.parts[:2] == ('docs', 'en')
        try:
            text = file.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            terms = PUBLIC_FORBIDDEN
            if is_phase1_user_docs:
                # Phase 1 English documentation intentionally includes a method-specific
                # caveats guide. Keep the public-contract ban on status/caveat inventory
                # fields, but do not reject user-facing guide prose or toctree entries.
                terms = tuple(t for t in terms if t != 'caveat')
            for term in terms:
                if re.search(r'(?<![\w-])' + re.escape(term) + r'(?![\w-])', line):
                    hits.append(Hit(rel, term, lineno, line.strip()))
            if re.search(r'\|\s*strict\s*\|', line):
                hits.append(Hit(rel, 'strict-status-column', lineno, line.strip()))
    return hits


def main(argv: list[str] | None = None) -> int:
    errors = validate_inventory(ROOT)
    hits = residual_hits(ROOT)
    if hits:
        errors.extend(f'residual {h.label}: {h.path}:{h.line}: {h.text}' for h in hits)
    if errors:
        print('FAIL method inventory validation')
        for err in errors:
            print(f'- {err}')
        return 1
    print('PASS method inventory validation')
    inventory = load_inventory(ROOT)
    print(f'method entries: {len(inventory.METHODS)}')
    print(f'families: {len(inventory.families())}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
