"""Tests for ASTDetector."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch

from baoiad.structures import ADDataSample

import baoiad  # noqa: F401
from baoiad.registry import MODELS


def _make_data_samples(batch_size, H=64, W=64):
    samples = []
    for i in range(batch_size):
        s = ADDataSample()
        s.gt_label = i % 2
        s.gt_mask = torch.zeros(H, W)
        s.cls_name = 'bottle'
        s.img_path = f'/fake/{i}.png'
        s.defect_type = 'good' if i % 2 == 0 else 'broken'
        samples.append(s)
    return samples


try:
    import timm  # noqa: F401
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


@pytest.mark.skipif(not HAS_TIMM, reason='timm not installed')
class TestASTDetector(TestCase):
    def setUp(self):
        self.cfg = dict(
            type='ASTDetector',
            backbone=dict(model_name='tf_efficientnet_b5', pretrained=False),
            extract_layer=35,
            n_feat=8,
            map_len=4,
            n_coupling_blocks=2,
            channels_hidden_teacher=16,
            channels_hidden_student=32,
            n_student_blocks=2,
            img_size=64,
            score_map_size=16,
            pos_enc=True,
            pos_enc_dim=8,
        )

    def _mock_feats(self, model, batch_size):
        return torch.randn(batch_size, model.n_feat, model.map_len, model.map_len)

    def test_reference_mean_uses_native_residual_map(self):
        model = MODELS.build(dict(self.cfg, image_score_mode='mean', mean_before_upsampling=True))
        residual = torch.zeros(1, 24, 24)
        residual[0, 0, 0] = 16.0
        model.score_map_size = 192
        result, = model._build_results(None, residual)
        upsampled = torch.nn.Upsample(scale_factor=8, mode='bicubic', align_corners=False)(residual[:, None])
        torch.testing.assert_close(result.pred_anomaly_map, upsampled[0], rtol=0, atol=0)
        assert result.pred_score == result.pred_score_mean == residual.mean().item()
        assert result.pred_score_max == upsampled.max().item()
        assert result.pred_score_mean != upsampled.mean().item()

    def test_strict_validation_scores_native_max_without_changing_test_scores(self):
        model = MODELS.build(dict(self.cfg, author_rgb_training=True,
                                  mean_before_upsampling=True, training_phase='teacher')).eval()
        residual = torch.zeros(2, 4, 4)
        residual[0, 0, 0] = 16
        residual[1, :, :] = 17
        batch = dict(inputs=[torch.zeros(3, 64, 64) for _ in range(2)])
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)), patch.object(
                model, '_teacher_forward', return_value=(None, None, residual, None)):
            validation = model.val_step(batch)
            independent = model.test_step(batch)
        for index, (val, test) in enumerate(zip(validation, independent)):
            assert val.pred_score_max == residual[index].max().item()
            assert val.pred_score == val.pred_score_max
            assert val.pred_score_mean == test.pred_score_mean == residual[index].mean().item()
            assert test.pred_score_max == test.pred_anomaly_map.max().item()
            torch.testing.assert_close(val.pred_anomaly_map, test.pred_anomaly_map, rtol=0, atol=0)
        assert validation[0].pred_score_max < validation[1].pred_score_max
        assert independent[0].pred_score_max > independent[1].pred_score_max

    def test_forward_tensor(self):
        model = MODELS.build(self.cfg)
        model.eval()
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), mode='tensor')
        assert out is not None

    def test_forward_loss_joint_returns_teacher_and_student_losses(self):
        model = MODELS.build(self.cfg)
        model.train()
        data_samples = _make_data_samples(2, 64, 64)
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), data_samples, mode='loss')
        assert set(out.keys()) == {'loss', 'loss_teacher', 'loss_student'}
        assert torch.isfinite(out['loss'])

    def test_forward_predict_student_exposes_mean_and_max_scores(self):
        model = MODELS.build(dict(**self.cfg, training_phase='student'))
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert isinstance(out, list)
        assert len(out) == 2
        assert hasattr(out[0], 'pred_score')
        assert hasattr(out[0], 'pred_score_mean')
        assert hasattr(out[0], 'pred_score_max')
        assert out[0].pred_score == pytest.approx(out[0].pred_score_max)
        assert out[0].pred_anomaly_map.shape == (1, 16, 16)

    def test_forward_predict_mean_mode_uses_mean_score_as_primary(self):
        model = MODELS.build(dict(**self.cfg, training_phase='student', image_score_mode='mean'))
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert out[0].pred_score == pytest.approx(out[0].pred_score_mean)

    def test_teacher_phase_only_returns_teacher_loss(self):
        model = MODELS.build(dict(**self.cfg, training_phase='teacher'))
        model.train()
        data_samples = _make_data_samples(2, 64, 64)
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), data_samples, mode='loss')
        assert set(out.keys()) == {'loss', 'loss_teacher'}
        assert all(not param.requires_grad for param in model.student.parameters())

    def test_teacher_phase_predict_uses_teacher_scores(self):
        model = MODELS.build(dict(**self.cfg, training_phase='teacher'))
        model.eval()
        data_samples = _make_data_samples(2, 64, 64)
        with patch.object(model, 'extract_features', return_value=self._mock_feats(model, 2)):
            out = model(torch.randn(2, 3, 64, 64), data_samples, mode='predict')
        assert hasattr(out[0], 'pred_score_mean')
        assert hasattr(out[0], 'pred_score_max')


def test_ast_strict_uses_author_rgb_backbone_and_preserves_visa_route():
    from mmengine import Config

    directory = Path(__file__).resolve().parents[3] / 'configs/ast'
    strict = Config.fromfile(directory / 'ast_effnet_b5_768_mvtec_strict.py')
    visa = Config.fromfile(directory / 'ast_effnet_b5_768_visa.py')
    assert strict.model.backbone.type == 'ASTAuthorEfficientNetB5'
    assert strict.model.extract_layer == 35
    assert strict.model.author_rgb_training
    assert not visa.model.author_rgb_training
    assert strict.val_evaluator[0].metrics == ['image_auroc', 'image_auroc_mean', 'image_auroc_max']
    assert visa.val_evaluator[0] == visa.test_evaluator[0]
    assert strict.train_dataloader.num_workers == 0
    assert strict.train_dataloader.drop_last
    assert strict.train_dataloader.sampler.type == 'PersistentShuffleSampler'
    assert visa.train_dataloader.num_workers == 4
    assert not visa.train_dataloader.drop_last
    assert visa.train_dataloader.sampler.type == 'DefaultSampler'
    assert strict.test_dataloader.dataset.pipeline[2] == {
        'type': 'ASTAuthorInput', 'image_size': 768, 'mask_size': 192,
    }
    assert visa.model.backbone == 'tf_efficientnet_b5'
    assert visa.test_dataloader.dataset.pipeline[2].type == 'ResizeAD'


def test_ast_loads_author_task_checkpoints_strictly(tmp_path):
    from baoiad.models.detectors.ast import ASTDetector

    options = dict(
        backbone=dict(model_name='resnet18', pretrained=False),
        n_feat=8,
        map_len=4,
        n_coupling_blocks=2,
        channels_hidden_teacher=4,
        channels_hidden_student=8,
        n_student_blocks=1,
        pos_enc_dim=8,
        training_phase='student',
    )
    reference = ASTDetector(**options)
    teacher_state = {}
    for key, value in reference.teacher.state_dict().items():
        if key.startswith('blocks.'):
            _, block, suffix = key.split('.', 2)
            teacher_state[f'module_list.{3 + 2 * int(block)}.{suffix}'] = value
    student_state = {
        key.replace('res_blocks.', 'res.', 1): value
        for key, value in reference.student.state_dict().items()
    }
    teacher_path = tmp_path / 'teacher.pth'
    student_path = tmp_path / 'student.pth'
    torch.save(teacher_state, teacher_path)
    torch.save(student_state, student_path)

    loaded = ASTDetector(**options, teacher_checkpoint=str(teacher_path),
                         student_checkpoint=str(student_path))
    for phase in ('teacher', 'student'):
        torch.testing.assert_close(getattr(loaded, phase).state_dict(),
                                   getattr(reference, phase).state_dict(), rtol=0, atol=0)
    teacher_state['module_list.3.s1.conv1.unexpected'] = torch.zeros(1)
    torch.save(teacher_state, teacher_path)
    with pytest.raises(RuntimeError, match='Unexpected key'):
        loaded.load_teacher_checkpoint(str(teacher_path))
