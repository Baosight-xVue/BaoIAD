"""Tests for PaDiMDetector."""

import pytest
import torch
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

class TestPaDiMDetector(TestCase):
    def setUp(self):
        self.cfg = dict(
            type='PaDiMDetector',
            backbone=dict(type='TIMMBackbone', model_name='resnet18', pretrained=False),
            d_reduced=50,
            eps=0.01,
        )

    def test_forward_tensor(self):
        model = MODELS.build(self.cfg)
        model.eval()
        out = model(torch.randn(2, 3, 64, 64), mode='tensor')
        assert out is not None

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
        # Memory bank methods need collect phase before predict
        # Run a few forward passes in loss mode to populate memory
        for _ in range(3):
            model(torch.randn(2, 3, 64, 64), _make_data_samples(2, 64, 64), mode='loss')
        if hasattr(model, 'fit'):
            model.fit()
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert isinstance(out, list)
        assert len(out) == 2

    def test_predict_raises_before_statistics_are_built(self):
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_data_samples(1, 64, 64)
        with pytest.raises(RuntimeError, match='Gaussian statistics are not built'):
            model(torch.randn(1, 3, 64, 64), data_samples, mode='predict')

    def test_build_memory_bank_from_dataloader(self):
        model = MODELS.build(self.cfg)
        loader = [
            dict(
                inputs=torch.randn(2, 3, 64, 64),
                data_samples=_make_data_samples(2, 64, 64),
            )
        ]
        model.build_memory_bank(loader)

        assert model.mean is not None
        assert model.cov_inv is not None

        outputs = model(torch.randn(1, 3, 64, 64), _make_data_samples(1, 64, 64), mode='predict')
        assert outputs[0].pred_anomaly_map.shape == (1, 64, 64)
        assert torch.isfinite(outputs[0].pred_anomaly_map).all()

    def test_feature_cache_round_trips_through_state_dict(self):
        model = MODELS.build(self.cfg)
        model.train()
        model(torch.randn(2, 3, 64, 64), _make_data_samples(2, 64, 64), mode='loss')
        assert model._features

        restored = MODELS.build(self.cfg)
        restored.load_state_dict(model.state_dict(), strict=False)

        assert len(restored._features) == len(model._features)
        assert torch.allclose(restored._features[0], model._features[0])

    def test_fitted_buffers_round_trip_with_original_stride(self):
        cfg = dict(self.cfg, d_reduced=4, community_contraction=True)
        original = MODELS.build(cfg).eval()
        inputs = torch.randn(1, 3, 32, 32)
        height, width = original.extract_features(inputs).shape[-2:]
        positions = height * width
        original.mean = torch.randn(positions, 4)
        original.cov_inv = torch.eye(4).repeat(positions, 1, 1).transpose(-2, -1)

        restored = MODELS.build(cfg).eval()
        restored.load_state_dict(original.state_dict(), strict=True)
        assert restored.cov_inv.stride() == original.cov_inv.stride()
        assert torch.equal(restored.mean, original.mean)
        assert torch.equal(restored.cov_inv, original.cov_inv)

        expected, = original(inputs, _make_data_samples(1, 32, 32), mode='predict')
        actual, = restored(inputs, _make_data_samples(1, 32, 32), mode='predict')
        assert torch.equal(expected.pred_anomaly_map, actual.pred_anomaly_map)
        assert expected.pred_score == actual.pred_score

    def test_anomalib_fit_regularizes_covariance_and_reflects_at_boundaries(self):
        cfg = dict(self.cfg, d_reduced=2, anomalib_fit=True)
        model = MODELS.build(cfg)
        model._features = [torch.zeros(2, 1, 1)]
        with pytest.raises(ValueError, match='at least two normal images'):
            model.fit()
        model._features.append(torch.tensor([2., 0.]).reshape(2, 1, 1))
        model.fit()

        assert torch.equal(model.mean, torch.tensor([[1., 0.]]))
        expected_precision = torch.tensor([1 / 2.01001, 1 / 0.01001])
        assert torch.allclose(model.cov_inv[0], torch.diag(expected_precision))
        assert '_feature_cache' not in model.state_dict()
        assert torch.allclose(model.blur(torch.ones(1, 1, 32, 32)),
                              torch.ones(1, 1, 32, 32), atol=1e-5)
