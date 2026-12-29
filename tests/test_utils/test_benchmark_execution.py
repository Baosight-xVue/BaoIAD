"""Checks for method selection and the work included in a timing sample."""

import sys
from types import SimpleNamespace

import pytest
import torch

from baoiad.models.heads.memory_bank_head import MemoryBankHead
from tools import benchmark, benchmark_speed


@pytest.mark.parametrize('methods', [['patchcore', 'rd'], ['all']])
def test_explicit_config_requires_one_method(monkeypatch, tmp_path, methods):
    cfg = benchmark_speed.find_config('patchcore')
    monkeypatch.setattr(sys, 'argv', ['benchmark.py', '--methods', *methods,
                                     '--config', cfg, '--data_root', str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2


def test_patchcore_speed_bank_matches_patch_features():
    feats = (torch.randn(1, 3, 4, 4), torch.randn(1, 5, 4, 4))
    model = SimpleNamespace(head=MemoryBankHead(), extract_feat=lambda _: feats)
    benchmark_speed._setup_dummy_banks(model, 'cpu')
    assert model.head.memory_bank.shape == (10000, 8)
    assert len(model.head.predict(feats)) == 1


def test_timing_does_not_retry_failed_predict(monkeypatch, tmp_path):
    calls = []

    class Encoder(torch.nn.Module):
        def forward(self, inputs, mode='tensor'):
            calls.append(mode)
            if mode == 'predict':
                raise NotImplementedError
            return inputs

    monkeypatch.setattr(benchmark_speed.MODELS, 'build', lambda _: Encoder())
    monkeypatch.setattr(benchmark_speed, 'collect_test_images',
                        lambda *_: [torch.zeros(3, 4, 4)])
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _: None)
    cfg = tmp_path / 'encoder.py'
    cfg.write_text("model = dict(type='Encoder')\n")
    result = benchmark_speed.benchmark_one(
        'encoder', tmp_path, 'cpu', warmup=1, runs=2, config=str(cfg))
    assert result['forward_mode'] == 'tensor'
    assert calls == ['predict', 'tensor', 'tensor', 'tensor', 'tensor']


def test_small_knn_head_has_enough_neighbors_after_subsampling():
    from baoiad.models.heads.scoring_heads import KNNScoringHead

    feats = (torch.randn(1, 8, 4, 4),)
    head = KNNScoringHead(blur_sigma=0, input_size=(4, 4))
    model = SimpleNamespace(head=head, extract_feat=lambda _: feats)
    benchmark_speed._setup_dummy_banks(model, 'cpu')
    assert head.feature_selection == "coreset"
    assert len(head.memory_bank) >= head.num_neighbors
    assert len(head.predict(feats)) == 1
