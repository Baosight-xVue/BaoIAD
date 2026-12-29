"""Check the method catalog, guides and both model indexes without ML extras."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from baoiad.deploy.catalog import ADAPTER_METHODS
from baoiad.method_inventory import METHODS, families

LINK = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
ADAPTERS = {m.slug for m in ADAPTER_METHODS}
CATALOG = {m.slug: m for m in (*METHODS, *ADAPTER_METHODS)}


def check_guide(path: Path, configs: set[str], revision: str) -> list[str]:
    if not path.is_file():
        return [f'{path.parent.name}: missing README']
    text = path.read_text(encoding='utf-8')
    links = [urlsplit(url) for _, url in LINK.findall(text)]
    local = {link.path.removeprefix('./') for link in links if not link.scheme and link.path}
    errors = []
    for target in local:
        if not (path.parent / target).exists():
            errors.append(f'{path.parent.name}: broken README link {target}')
    for name in configs - local:
        errors.append(f'{path.parent.name}: missing README link to {name}')
    if not any(link.scheme == 'https' for link in links):
        errors.append(f'{path.parent.name}: missing source link')
    slug = path.parent.name
    if slug in ADAPTERS:
        source = re.compile(
            rf'https://github.com/open-edge-platform/anomalib/(?:tree|blob)/{revision}'
            r'/src/anomalib/models/image/([^/]+)'
        )
        modules = {m[1].replace('_', '') for link in links if (m := source.match(link.geturl()))}
        if slug not in modules:
            errors.append(f'{slug}: missing pinned Anomalib source')
        if slug != 'vlmad' and not any(
            line.startswith('- **Paper**') and LINK.search(line) for line in text.splitlines()
        ):
            errors.append(f'{slug}: missing paper link')
    return errors


def read_index(path: Path, configs: dict[str, set[str]], errors: list[str]) -> list:
    """Read method, identifier and configuration columns in display order."""
    rows = []
    seen = set()
    if not path.is_file():
        errors.append(f'missing model index {path}')
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.startswith('|') or '../../configs/' not in line:
            continue
        columns = [s.strip() for s in line.strip('|').split('|')]
        guide = LINK.fullmatch(columns[0])
        if len(columns) != 3 or not guide:
            errors.append(f'{path}: invalid method row {line}')
            continue
        slug = columns[1].strip('`')
        if slug in seen or slug not in CATALOG:
            errors.append(f'{path}: duplicate or unknown method {slug}')
            continue
        seen.add(slug)
        entry = CATALOG[slug]
        if guide[2] != f'../../{entry.readme_path}':
            errors.append(f'{path}: wrong README for {slug}')
        links = [url for _, url in LINK.findall(columns[2])]
        expected = {f'../../{c}' for c in entry.config_paths}
        if slug in ADAPTERS:
            expected = {f'../../configs/{slug}/{c}' for c in configs[slug]}
        if set(links) != expected or len(links) != len(expected):
            errors.append(f'{path}: wrong configuration links for {slug}')
        rows.append((columns[0], slug, links))
    for slug in CATALOG.keys() - seen:
        errors.append(f'{path}: missing method {slug}')
    return rows


def validate_inventory(root: Path = ROOT) -> list[str]:
    errors = []
    if len(METHODS) != 37 or len(families()) != 9 or len(ADAPTER_METHODS) != 14:
        errors.append('expected 37 core methods in 9 families and 14 adapters')
    if len(CATALOG) != len(METHODS) + len(ADAPTER_METHODS):
        errors.append('duplicate method slugs')
    for path in (root / 'configs').glob('*'):
        if path.is_dir() and not path.name.startswith(('_', '.')) and path.name not in CATALOG:
            errors.append(f'unlisted method directory {path.name}')
    project = (root / 'pyproject.toml').read_text(encoding='utf-8')
    pin = re.search(r'anomalib\.git@([0-9a-f]{40})', project)
    if not pin:
        return errors + ['missing Anomalib revision in pyproject.toml']
    configs = {}
    for slug, entry in CATALOG.items():
        folder = root / 'configs' / slug
        if entry.readme_path != f'configs/{slug}/README.md':
            errors.append(f'{slug}: wrong README path')
        for config in entry.config_paths:
            if not (root / config).is_file():
                errors.append(f'{slug}: missing config {config}')
        configs[slug] = {p.name for p in folder.glob('*.py')}
        errors.extend(check_guide(folder / 'README.md', configs[slug], pin[1]))
    en, zh = (read_index(root / 'docs' / lang / 'model_zoo.md', configs, errors)
              for lang in ('en', 'zh_cn'))
    if en != zh:
        errors.append('English and Chinese model indexes differ in names, order or link targets')
    return sorted(errors)


if __name__ == '__main__':
    errors = validate_inventory()
    if errors:
        sys.exit('\n'.join(errors))
    print(f'Checked {len(METHODS)} core methods, {len(ADAPTER_METHODS)} adapters and both model indexes.')
