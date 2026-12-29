"""Tests for NSADetector."""

from pathlib import Path
from unittest import TestCase

import numpy as np
import pytest
import torch
import torch.nn as nn

from baoiad.structures import ADDataSample

import baoiad  # noqa: F401
from baoiad.registry import MODELS, TRANSFORMS
from mmcv.transforms import Compose
from mmengine import Config
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Normalize, Pad, Resize, ToTensor


def test_mvtec_pipeline_preserves_object_coordinates(tmp_path):
    root = Path(__file__).resolve().parents[3]
    cfg = Config.fromfile(root / 'configs/nsa/nsa_rn18_256_mvtec_strict.py')
    image = np.zeros((384, 384, 3), dtype=np.uint8)
    image[0, 0] = 255
    image[48:78, 57:96] = 100
    mask = (image[..., 0] > 0).astype(np.uint8) * 255
    mask[73, 90] = 128
    image_path = tmp_path / 'image.png'
    mask_path = tmp_path / 'mask.png'
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    packed = Compose([TRANSFORMS.build(transform) for transform in cfg.test_pipeline])(dict(
        img_path=str(image_path), gt_mask_path=str(mask_path), gt_label=1, cls_name='bottle',
    ))
    model = MODELS.build(cfg.model).eval()
    inputs = packed['inputs'].unsqueeze(0)
    sample = packed['data_samples']
    assert inputs.shape[-2:] == (256, 256)
    reference_input = ToTensor()(Resize(256, InterpolationMode.LANCZOS)(Image.fromarray(image)))
    reference_mask = ToTensor()(Resize(256, InterpolationMode.NEAREST)(Image.fromarray(mask)))
    torch.testing.assert_close(inputs[0], reference_input, atol=0, rtol=0)
    torch.testing.assert_close(sample.gt_mask, reference_mask[0], atol=0, rtol=0)
    with torch.inference_mode():
        result, = model(inputs, [sample], mode='predict')
        normalized = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(reference_input)
        crop = CenterCrop(224)(normalized.unsqueeze(0))
        probabilities = model.model(crop).sigmoid()
    torch.testing.assert_close(result.pred_anomaly_map, Pad(16)(probabilities)[0], atol=0, rtol=0)
    assert result.pred_score == probabilities.mean().item()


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


def _make_cls_samples(batch_size, cls_name, H=256, W=256):
    samples = _make_data_samples(batch_size, H=H, W=W)
    for sample in samples:
        sample.cls_name = cls_name
    return samples

class TestNSADetector(TestCase):
    def setUp(self):
        self.cfg = dict(type='NSADetector', backbone='resnet18', anomaly_ratio=1.0, seg_base_width=32)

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
        assert 'loss' in out

    def test_forward_loss_prefers_dataset_masks(self):
        model = MODELS.build(self.cfg)
        model.train()
        data_samples = _make_data_samples(2, 64, 64)
        model._generate_nsa = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError('_generate_nsa should not be called when gt_mask is provided'))
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='loss')
        assert 'loss' in out

    def test_forward_predict(self):
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert isinstance(out, list)
        assert len(out) == 2

    def test_loss_fn_is_bce_with_logits(self):
        model = MODELS.build(self.cfg)
        assert isinstance(model.loss_fn, nn.BCEWithLogitsLoss)
        assert len(model.model.uplayer1) == 1
        assert len(model.model.uplayer2) == 1
        assert len(model.model.uplayer3) == 1

    def test_predict_scores_in_unit_interval(self):
        """Predict mode uses sigmoid, so all scores must lie in [0, 1]."""
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        for sample in out:
            assert 0 <= sample.pred_score <= 1
            assert ((sample.pred_anomaly_map >= 0) & (sample.pred_anomaly_map <= 1)).all()

    def test_object_full_size_predict_keeps_256_maps(self):
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_cls_samples(2, cls_name='bottle', H=256, W=256)
        out = model(torch.randn(2, 3, 256, 256), data_samples, mode='predict')
        for sample in out:
            assert sample.pred_anomaly_map.shape == (1, 256, 256)
            assert 0 <= sample.pred_score <= 1

    def test_texture_predict_uses_mean_score(self):
        model = MODELS.build(self.cfg)
        model.eval()
        data_samples = _make_cls_samples(2, cls_name='tile', H=256, W=256)
        out = model(torch.randn(2, 3, 256, 256), data_samples, mode='predict')
        for sample in out:
            assert sample.pred_anomaly_map.shape == (1, 256, 256)
            assert sample.pred_score == pytest.approx(
                sample.pred_anomaly_map.mean().item(), rel=1e-5, abs=1e-6)

    def test_object_predict_score_uses_unpadded_crop_mean(self):
        model = MODELS.build(self.cfg)
        model.eval()
        inputs = torch.randn(2, 3, 256, 256)
        data_samples = _make_cls_samples(2, cls_name='bottle', H=256, W=256)
        out = model(inputs, data_samples, mode='predict')
        score_map, img_scores = model._predict_score_map(inputs, 'bottle')
        for i, sample in enumerate(out):
            assert sample.pred_score == pytest.approx(float(img_scores[i].item()), rel=1e-5, abs=1e-6)
            assert sample.pred_score != pytest.approx(
                score_map[i].mean().item(), rel=1e-5, abs=1e-6)

    def test_compute_image_scores_from_map_reference_mean_matches_object_crop(self):
        score_map = torch.zeros(1, 1, 256, 256)
        score_map[:, :, 16:240, 16:240] = 1.0
        score_map[:, :, :16, :] = 5.0
        score_map[:, :, 240:, :] = 5.0
        score_map[:, :, :, :16] = 5.0
        score_map[:, :, :, 240:] = 5.0

        score = MODELS.build(self.cfg)._compute_image_scores_from_map(
            score_map,
            cls_name='bottle',
            input_hw=(256, 256),
            mode='reference_mean',
        )
        assert score.item() == pytest.approx(1.0, rel=1e-6, abs=1e-6)

    def test_compute_image_scores_from_map_full_mean_uses_full_map(self):
        score_map = torch.zeros(1, 1, 256, 256)
        score_map[:, :, :16, :] = 1.0

        score = MODELS.build(self.cfg)._compute_image_scores_from_map(
            score_map,
            cls_name='bottle',
            input_hw=(256, 256),
            mode='full_mean',
        )
        expected = float(score_map.mean().item())
        assert score.item() == pytest.approx(expected, rel=1e-6, abs=1e-6)

    def test_compute_image_scores_from_map_topk_mean_uses_reference_region(self):
        score_map = torch.zeros(1, 1, 256, 256)
        score_map[:, :, 16:240, 16:240] = 0.2
        score_map[:, :, 100:104, 100:104] = 0.9
        score_map[:, :, :16, :] = 3.0

        score = MODELS.build(self.cfg)._compute_image_scores_from_map(
            score_map,
            cls_name='bottle',
            input_hw=(256, 256),
            mode='topk_mean',
            topk_ratio=16 / float(224 * 224),
        )
        assert score.item() == pytest.approx(0.9, rel=1e-4, abs=1e-4)

    def test_compute_image_scores_from_map_texture_reference_mean_uses_full_map(self):
        score_map = torch.zeros(1, 1, 256, 256)
        score_map[:, :, :16, :] = 1.0

        score = MODELS.build(self.cfg)._compute_image_scores_from_map(
            score_map,
            cls_name='tile',
            input_hw=(256, 256),
            mode='reference_mean',
        )
        expected = float(score_map.mean().item())
        assert score.item() == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_generate_nsa_uses_category_specific_clone_mode(monkeypatch):
    from baoiad.models.detectors import nsa as nsa_module

    record = []

    def fake_patch_ex(**kwargs):
        record.append(kwargs['mode'])
        dest = kwargs['ima_dest']
        label = np.zeros(dest.shape[:2] + (1,), dtype=np.float32)
        return dest.copy(), label

    monkeypatch.setattr(nsa_module, '_official_patch_ex', fake_patch_ex)

    model = MODELS.build(dict(type='NSADetector', backbone='resnet18', anomaly_ratio=1.0))
    model.train()

    for cls_name in ['bottle', 'tile']:
        record.clear()
        model._current_cls_name = cls_name
        _ = model._generate_nsa(torch.rand(2, 3, 64, 64))
        expected = nsa_module.CV2_NORMAL_CLONE if cls_name == 'bottle' else nsa_module.CV2_MIXED_CLONE
        assert len(record) == 2
        assert all(mode == expected for mode in record)


def test_synthetic_labels_use_configured_median_radius(monkeypatch):
    from baoiad.models.detectors import nsa

    radii = []

    def record_filter(image, radius):
        radii.append(radius)
        return image

    monkeypatch.setattr(nsa, '_median_filter_disk', record_filter)
    model = MODELS.build(dict(type='NSADetector', median_filter_radius=2))
    model._generate_nsa(torch.rand(1, 3, 64, 64))
    assert radii == [2]
