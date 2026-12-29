"""Inspect the resolved validation data source before training or benchmark selection."""
from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import Path

_TEST_SPLITS = {'test', 'test_public', 'test_private'}
# These concrete BaoIAD datasets use split='train' when the option is omitted.
_TRAIN_DEFAULTS = {'MVTecADDataset', 'MVTecAD2Dataset', 'MVTec3DDataset', 'MVTecLOCODataset', 'VisADataset'}


def _splits(dataset: object, location: str) -> Iterator[tuple[str, str | None]]:
    if not isinstance(dataset, Mapping):
        yield location, None
        return
    wrapper = 'dataset' in dataset or 'datasets' in dataset
    split = dataset.get('split')
    if isinstance(split, str) and split.strip() and '{{' not in split and '${' not in split:
        yield f'{location}.split', split.strip().lower()
    elif not wrapper or 'split' in dataset:
        kind = dataset.get('type')
        if 'split' not in dataset and isinstance(kind, str) and kind in _TRAIN_DEFAULTS:
            yield location, 'train'
        else:
            yield location, None

    if wrapper:
        if 'dataset' in dataset:
            yield from _splits(dataset['dataset'], f'{location}.dataset')
        if 'datasets' in dataset:
            children = dataset['datasets']
            if isinstance(children, (list, tuple)) and children:
                for i, child in enumerate(children):
                    yield from _splits(child, f'{location}.datasets[{i}]')
            else:
                yield f'{location}.datasets', None


def _strict_mvtec_path(path: str | Path | None) -> bool:
    if path is None:
        return False
    config = Path(path)
    stem = config.stem.lower()
    return 'strict' in re.split(r'[_-]', stem) and 'mvtec' in stem


def validation_protocol_issue(
    cfg, config_path: str | Path | None = None, *, validation_loader_key: str = 'val_dataloader'
) -> str | None:
    """Return evidence of Test-as-validation, or an unresolved strict MVTec config.

    Pass the effective config after merging overrides. A missing/disabled validation
    loader in a resolved config means this check has no validation data to inspect.
    A None result makes no claim about sample overlap between separately named splits.
    """
    if cfg is None:
        if _strict_mvtec_path(config_path):
            return f'Cannot resolve validation data for strict MVTec config {config_path}.'
        return None
    loader = cfg.get(validation_loader_key)
    if loader is None:
        return None
    dataset = loader.get('dataset') if isinstance(loader, Mapping) else None
    unresolved = None
    for location, split in _splits(dataset, f'{validation_loader_key}.dataset'):
        if split in _TEST_SPLITS:
            return f'{location} uses split={split!r} for validation.'
        if split is None and unresolved is None:
            unresolved = location
    if unresolved is not None and _strict_mvtec_path(config_path):
        return f'Cannot resolve the validation split at {unresolved} in strict MVTec config {config_path}.'
    return None


def enforce_training_protocol(
    cfg, path: str | Path | None, protocol: str | None, *, validation_loader_key: str = 'val_dataloader'
) -> None:
    """Require explicit author-reference selection for configured Test validation."""
    issue = validation_protocol_issue(cfg, path, validation_loader_key=validation_loader_key)
    if protocol == 'author-reference':
        label = 'Author-reference training (--protocol author-reference).'
        print(f'{label} {issue}' if issue else label)
    elif issue:
        raise ValueError(
            f'{issue} Select --protocol author-reference for this configured procedure '
            'or use a supported independent-fixed-last recipe.'
        )
