"""The model indexes and method guides are checked without downloading assets."""
import shutil
from pathlib import Path

import pytest

from tools.check_method_inventory import validate_inventory

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def docs(tmp_path):
    shutil.copytree(ROOT / 'configs', tmp_path / 'configs')
    shutil.copytree(ROOT / 'docs', tmp_path / 'docs')
    shutil.copyfile(ROOT / 'pyproject.toml', tmp_path / 'pyproject.toml')
    assert validate_inventory(tmp_path) == []
    return tmp_path


def test_method_guides_and_indexes():
    assert validate_inventory(ROOT) == []


@pytest.mark.parametrize(('target', 'error'), [
    ('configs/fre/README.md', 'fre: missing README'),
    ('configs/rd/rd_wrn50_256_visa.py', 'rd: missing config'),
    ('configs/patchflow/patchflow_author_768_mvtec_pixel.py', 'broken README link'),
])
def test_missing_files(docs, target, error):
    (docs / target).unlink()
    assert any(error in message for message in validate_inventory(docs))


def test_unlinked_config(docs):
    (docs / 'configs/fre/new.py').touch()
    assert 'fre: missing README link to new.py' in validate_inventory(docs)


def test_missing_paper(docs):
    path = docs / 'configs/fre/README.md'
    path.write_text('\n'.join(line for line in path.read_text().splitlines() if '**Paper**' not in line))
    assert 'fre: missing paper link' in validate_inventory(docs)


def test_stale_upstream_link(docs):
    path = docs / 'configs/fre/README.md'
    path.write_text(path.read_text().replace('open-edge-platform/anomalib/', 'other/anomalib/'))
    assert 'fre: missing pinned Anomalib source' in validate_inventory(docs)


@pytest.mark.parametrize(('old', 'new', 'error'), [
    ('[RAD]', '[FRE]', 'model indexes differ'),
    ('rad/README.md', 'fre/README.md', 'wrong README for rad'),
    ('rad/rad.py', 'fre/fre.py', 'wrong configuration links for rad'),
])
def test_translated_index_mismatch(docs, old, new, error):
    path = docs / 'docs/zh_cn/model_zoo.md'
    path.write_text(path.read_text().replace(old, new))
    assert any(error in message for message in validate_inventory(docs))


def test_adapter_guide_commands(monkeypatch):
    """Check the documented entry points without loading weights or datasets."""
    import shlex
    import sys

    from mmengine.config import Config
    from tools import test, train

    guide = (ROOT / 'docs/adapters.md').read_text()
    commands = [shlex.split(line) for line in guide.splitlines() if line.startswith('python tools/')]
    assert {args[1] for args in commands} == {'tools/train.py', 'tools/fit.py', 'tools/test.py'}
    for _, script, *args in commands:
        cfg = Config.fromfile(str(ROOT / args[0]), import_custom_modules=False)
        if script == 'tools/fit.py':
            assert '--work-dir' in args and cfg.train_cfg.type == 'FitLoop'
            assert cfg.optim_wrapper is None
        else:
            monkeypatch.setattr(sys, 'argv', [script, *args])
            cli = train if script == 'tools/train.py' else test
            parsed = cli.parse_args()
            assert parsed.work_dir
            cfg.merge_from_dict(parsed.cfg_options or {})
        # MMEngine requires the loader, loop and evaluator to be enabled together.
        for split in ('val', 'test'):
            keys = (f'{split}_dataloader', f'{split}_cfg', f'{split}_evaluator')
            assert len({cfg.get(k) is None for k in keys}) == 1, args[0]
