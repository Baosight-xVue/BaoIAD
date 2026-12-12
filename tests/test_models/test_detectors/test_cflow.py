"""Tests for CFlowDetector."""

from pathlib import Path

from mmengine.config import Config
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from unittest import TestCase
from baoiad.structures import ADDataSample

import baoiad  # noqa: F401
from baoiad.registry import MODELS


def _make_data_samples(batch_size, H=256, W=256):
    samples = []
    for i in range(batch_size):
        s = ADDataSample()
        s.gt_label = i % 2
        s.gt_mask = torch.zeros(H, W)
        s.cls_name = 'bottle'
        s.img_path = f'/fake/{i}.png'
        s.defect_type = 'good'
        samples.append(s)
    return samples


class TestCFlowDetector(TestCase):
    def setUp(self):
        self.cfg = dict(
            type='CFlowDetector',
            backbone=dict(type='FeatureExtractor', backbone_name='resnet18', pretrained=False),
            condition_dim=64,
            coupling_blocks=2,
            clamp_alpha=1.9,
            fiber_batch_size=64,
        )

    def test_forward_tensor(self):
        model = MODELS.build(self.cfg)
        model.eval()
        out = model(torch.randn(2, 3, 64, 64), mode='tensor')
        assert isinstance(out, (tuple, list, torch.Tensor))

    def test_forward_loss(self):
        model = MODELS.build(self.cfg)
        model.train()
        data_samples = _make_data_samples(2, 64, 64)
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='loss')
        assert isinstance(out, dict)

    def test_forward_predict(self):
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert isinstance(out, list)
        assert len(out) == 2

    def test_cohort_scoring_matches_author_reduction_across_steps(self):
        model = MODELS.build(dict(self.cfg, cohort_normalization=True)).eval()
        inputs = torch.linspace(-2, 2, steps=3 * 3 * 64 * 64).reshape(3, 3, 64, 64)
        samples = _make_data_samples(3, 64, 64)
        first = model.test_step(dict(inputs=inputs[:1], data_samples=samples[:1]))
        second = model.test_step(dict(inputs=inputs[1:], data_samples=samples[1:]))
        chunks = [layers for _, layers, _ in model._pending_predictions]
        reference_layers = []
        for blocks in zip(*chunks):
            combined = torch.cat(blocks).double()
            likelihood = torch.tensor(combined.flatten().tolist(), dtype=torch.double)
            probability = (likelihood - likelihood.max()).exp().reshape_as(combined)
            reference_layers.append(F.interpolate(
                probability.unsqueeze(1), size=(64, 64), mode='bilinear', align_corners=True,
            ).squeeze(1).numpy())
        aggregate = np.zeros_like(reference_layers[0])
        for layer in reference_layers:
            aggregate += layer
        expected = aggregate.max() - aggregate
        first_batch, second_batch = (
            model._score_maps(layers, (64, 64)).numpy() for layers in chunks
        )
        assert not np.allclose(np.concatenate([first_batch, second_batch]), expected)
        outputs = model.score_all()
        assert outputs == first + second
        assert [sample.img_path for sample in outputs] == [sample.img_path for sample in samples]
        for sample, reference_map in zip(outputs, expected):
            np.testing.assert_array_equal(sample.pred_anomaly_map[0].numpy(), reference_map)
            assert sample.pred_score == reference_map.max()
        assert not model.score_all()

    def test_missing_official_reference_can_be_required(self):
        cfg = dict(self.cfg)
        cfg['reference_repo'] = '/tmp/missing-cflow-ref'
        cfg['require_official_reference'] = True
        with pytest.raises(FileNotFoundError):
            MODELS.build(cfg)


def test_strict_config_matches_official_defaults():
    root = Path(__file__).resolve().parents[3]
    cfg = Config.fromfile(root / 'configs' / 'cflow' / 'cflow_mvtec_strict.py')

    assert cfg.model['backbone']['type'] == 'FeatureExtractor'
    assert cfg.model['backbone']['backbone_name'] == 'wide_resnet50_2'
    assert not cfg.model.backbone.include_classifier
    visa = Config.fromfile(root / 'configs/cflow/cflow_visa.py')
    assert visa.model.backbone.include_classifier
    assert tuple(cfg.model['backbone']['out_indices']) == (2, 3, 4)
    assert cfg.model['permute_soft'] is True
    assert cfg.model['fiber_batch_size'] == 256
    assert cfg.model['require_official_reference'] is True
    assert cfg.model['cohort_normalization'] is True
    assert cfg.train_cfg['type'] == 'CFlowOfficialTrainLoop'
    assert cfg.train_cfg['max_epochs'] == 25
    assert cfg.train_cfg['sub_epochs'] == 8
    assert cfg.train_dataloader['batch_size'] == 32
    assert cfg.train_dataloader.sampler.type == 'PersistentShuffleSampler'
    assert not cfg.train_dataloader.persistent_workers
    assert cfg.train_dataloader.worker_init_fn.type == 'keep_torch_worker_seed'
    assert cfg.default_hooks.checkpoint.save_best == 'ad/pixel_auroc'
    assert cfg.val_evaluator.metrics[0].gt_mask_nonzero_is_anomaly
    assert cfg.val_evaluator.metrics[0].cflow_release_pro
    assert cfg.benchmark_result_selector['mode'] == 'best_per_metric'
