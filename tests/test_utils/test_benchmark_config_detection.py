"""Tests for repo-local benchmark method selection."""

import importlib.util
import json
import sys
from functools import lru_cache
from io import StringIO
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _method_slugs():
    namespace = {}
    exec((ROOT / 'baoiad' / 'method_inventory.py').read_text(), namespace)
    return tuple(entry.slug for entry in namespace['METHODS'])

METHOD_SLUGS = _method_slugs()

@lru_cache(maxsize=1)
def _load_benchmark_module():
    benchmark_path = ROOT / 'tools' / 'benchmark.py'
    spec = importlib.util.spec_from_file_location('baoiad_benchmark', benchmark_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_benchmark_all_methods_uses_repo_inventory():
    benchmark = _load_benchmark_module()
    assert benchmark.get_all_methods() == list(_method_slugs())
    assert len(benchmark.get_all_methods()) == 37


def test_repo_inventory_configs_exist():
    for slug in METHOD_SLUGS:
        assert (ROOT / 'configs' / slug).is_dir(), slug
        assert list((ROOT / 'configs' / slug).glob('*.py')), slug
    public_dirs = {p.name for p in (ROOT / 'configs').iterdir() if p.is_dir() and not p.name.startswith('_')}
    from baoiad.deploy.catalog import ALL_METHODS, ADAPTER_METHODS
    assert public_dirs == {entry.slug for entry in ALL_METHODS}
    assert public_dirs - {entry.slug for entry in ADAPTER_METHODS} == set(_method_slugs())


def test_benchmark_priority_is_limited_to_repo_methods():
    benchmark = _load_benchmark_module()
    assert set(benchmark._METHOD_CONFIG_PRIORITY) == set(_method_slugs())


def test_representative_methods_prefer_repo_configs():
    benchmark = _load_benchmark_module()
    expected = {
        'patchcore': 'patchcore_wrn50_256_mvtec_strict.py',
        'rd': 'rd_wrn50_256_mvtec_strict.py',
        'rdpp': 'rdpp_wrn50_256_mvtec_strict.py',
        'uflow': 'uflow_mcait_448_mvtec_strict.py',
        'vitad': 'vitad_256_mvtec_strict.py',
        'dfkde': 'dfkde_256_mvtec_community.py',
        'differnet': 'differnet_author_alexnet_448_mvtec.py',
        'winclip': 'winclip_256_mvtec.py',
    }
    for slug, filename in expected.items():
        assert benchmark.find_config(slug).endswith(filename)


def test_trusted_checkpoint_banner_is_visible_despite_child_warning_filter():
    benchmark = _load_benchmark_module()
    child_env = benchmark._prepare_subprocess_env({
        'PYTHONWARNINGS': 'ignore',
    })
    stream = StringIO()

    benchmark._emit_trusted_checkpoint_banner(True, stream=stream)

    assert child_env['PYTHONWARNINGS'] == 'ignore'
    assert 'SECURITY WARNING' in stream.getvalue()
    assert '--trusted-checkpoint' in stream.getvalue()
    assert 'execute arbitrary code' in stream.getvalue()


@pytest.mark.parametrize('category,epochs', [('bottle', 320), ('hazelnut', 560)])
def test_nsa_benchmark_uses_terminal_checkpoint_without_training_validation(monkeypatch, tmp_path, category, epochs):
    benchmark = _load_benchmark_module()
    cfg_path = ROOT / 'configs/nsa/nsa_rn18_256_mvtec_strict.py'
    calls = []
    terminal = tmp_path / f'epoch_{epochs}.pth'

    class Process:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            calls.append(cmd)

        def communicate(self, timeout):
            if len(calls) == 1:
                terminal.touch()
                return '', ''
            return 'Epoch(test) [1/1]    ad/image_auroc: 0.7500', ''

    monkeypatch.setattr(benchmark.subprocess, 'Popen', Process)
    monkeypatch.setattr(benchmark.os, 'umask', lambda _: 0)
    result, _ = benchmark.run_method(
        str(cfg_path), str(tmp_path / 'input'), category, 'cpu', None, None, str(tmp_path), 10,
    )
    assert len(calls) == 2
    assert any(item.endswith('/tools/train.py') for item in calls[0])
    assert any(item.endswith('/tools/test.py') for item in calls[1])
    assert str(terminal) in calls[1]
    assert f"train_dataloader.dataset.cls_names=['{category}']" in calls[0]
    assert not any(arg.startswith(('train_cfg.max_epochs=', 'param_scheduler.0.T_max=')) for arg in calls[0])
    assert not any(arg.startswith('val_dataloader.') for cmd in calls for arg in cmd)
    assert result['image_auroc'] == 0.75



def test_image_only_benchmark_prints_na_for_missing_metrics(monkeypatch, tmp_path, capsys):
    benchmark = _load_benchmark_module()
    output = tmp_path / 'benchmark.json'
    (tmp_path / 'bottle' / 'train').mkdir(parents=True)
    monkeypatch.setattr(sys, 'argv', [
        'benchmark.py', '--methods', 'dfkde', '--categories', 'bottle',
        '--data_root', str(tmp_path), '--output', str(output),
    ])
    monkeypatch.setattr(benchmark, 'run_method', lambda *a: (
        {'image_auroc': 0.0}, 'fixture',
    ))
    benchmark.main()
    report = capsys.readouterr().out
    assert 'img=0.0000 pxl=NA f1=NA' in report
    table_row = next(line for line in report.splitlines() if line.startswith('dfkde'))
    assert table_row.split()[1:7] == ['0.0000', 'NA', 'NA', 'NA', 'NA', 'NA']
    results = json.loads(output.read_text())
    assert 'pixel_auroc' not in results['dfkde']['bottle']



def test_simplenet_benchmark_uses_exact_image_auc_and_pixel_tie_break():
    benchmark = _load_benchmark_module()
    path = benchmark.find_config('simplenet')
    selector = benchmark.benchmark_result_selector(path)
    assert benchmark.keep_checkpoint_hooks(path)
    log = '\n'.join([
        'ad/image_auroc: 0.800001 ad/pixel_auroc: 0.9 ad/aupro: 0.11',
        'ad/image_auroc: 0.800002 ad/pixel_auroc: 0.2 ad/aupro: 0.22',
        'ad/image_auroc: 0.800002 ad/pixel_auroc: 0.4 ad/aupro: 0.33',
        'ad/image_auroc: 0.800002 ad/pixel_auroc: 0.4 ad/aupro: 0.44',
    ])
    assert benchmark.parse_metrics(log, selector) == {
        'image_auroc': 0.800002, 'pixel_auroc': 0.4, 'aupro': 0.33,
    }


def test_amazon_release_benchmark_does_not_override_disabled_loaders(monkeypatch, tmp_path):
    benchmark = _load_benchmark_module()
    config = ROOT / 'configs/patchcore/patchcore_wrn50_224_mvtec_amazon_release.py'
    commands = []

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            commands.append(command)

        def communicate(self, timeout):
            return 'ad/image_auroc: 0.8 ad/pixel_auroc: 0.7 ad/anomaly_pixel_auroc: 0.6', ''

    monkeypatch.setattr(benchmark.subprocess, 'Popen', Process)
    monkeypatch.setattr(benchmark.os, 'umask', lambda _: 0)
    result, _ = benchmark.run_method(
        str(config), str(tmp_path), 'carpet', 'cpu', None, None, str(tmp_path), 10,
        extra_cfg_options=['model.index_path=carpet.faiss'],
    )
    command, = commands
    assert any(item.endswith('/tools/test.py') for item in command)
    assert not any(item.startswith(('train_dataloader.', 'val_dataloader.')) for item in command)
    assert "test_dataloader.dataset.cls_names=['carpet']" in command
    assert 'model.index_path=carpet.faiss' in command
    assert result == {'image_auroc': 0.8, 'pixel_auroc': 0.7, 'anomaly_pixel_auroc': 0.6}
