"""Tests for DifferNetDetector."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mmcv.transforms import Compose
from mmengine import Config
from PIL import Image
from torchvision.transforms import RandomRotation
from torchvision.transforms.functional import normalize, resize, rotate, to_tensor

import baoiad  # noqa: F401
from baoiad.models.detectors.differnet import PermuteLayer, SubnetFC
from baoiad.registry import MODELS, TRANSFORMS
from baoiad.structures import ADDataSample


def _make_data_samples(batch_size, height=64, width=64):
    samples = []
    for i in range(batch_size):
        sample = ADDataSample()
        sample.gt_label = i % 2
        sample.gt_mask = torch.zeros(height, width)
        sample.cls_name = 'bottle'
        sample.img_path = f'/fake/{i}.png'
        sample.defect_type = 'good'
        samples.append(sample)
    return samples


def _build_model(**overrides):
    cfg = dict(
        type='DifferNetDetector',
        backbone='alexnet',
        n_coupling_blocks=2,
        clamp=3.0,
        pretrained=False,
        n_transforms=2,
        n_train_transforms=2,
        scales=((128, 128), (96, 96), (64, 64)),
    )
    cfg.update(overrides)
    return MODELS.build(cfg)


def test_forward_tensor_returns_expected_feature_shape():
    model = _build_model()
    model.eval()

    features = model(torch.randn(2, 3, 64, 64), mode='tensor')

    assert tuple(features.shape) == (2, 768)
    assert torch.isfinite(features).all()


def test_strict_pipeline_passes_author_views_to_test_step(tmp_path):
    root = Path(__file__).resolve().parents[3]
    config = Config.fromfile(root / 'configs/differnet/differnet_alexnet_256_mvtec_strict.py')
    image = Image.fromarray(np.arange(140 * 150 * 3, dtype=np.int32).reshape(140, 150, 3).astype(np.uint8))
    path = tmp_path / 'input.png'
    image.save(path)
    model = _build_model(data_preprocessor=config.model.data_preprocessor).eval()
    for loader, fixed in ((config.test_dataloader, True), (config.train_dataloader, False),
                          (config.val_dataloader, False)):
        specs = [dict(spec) for spec in loader.dataset.pipeline]
        specs[2]['size'] = 128
        specs[3]['num_views'] = 2
        pipeline = Compose([TRANSFORMS.build(spec) for spec in specs])
        torch.manual_seed(42)
        packed = pipeline(dict(img_path=str(path), cls_name='bottle', gt_label=0))
        torch.manual_seed(42)
        angles = [0, 180] if fixed else [RandomRotation.get_params([-180., 180.]) for _ in range(2)]
        expected = torch.stack([
            normalize(to_tensor(rotate(resize(image, [128, 128]), angle)),
                      (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            for angle in angles
        ])
        torch.testing.assert_close(packed['inputs'], expected, rtol=0, atol=0)
        with torch.no_grad():
            result, = model.test_step(dict(inputs=[packed['inputs']], data_samples=[packed['data_samples']]))
            latent, _ = model.flow(model.extract_features(expected))
        assert result.pred_score == latent.square().mean().item()


def test_strict_training_protocol_reports_last_observation_and_saves_last_checkpoint():
    root = Path(__file__).resolve().parents[3] / 'configs/differnet'
    strict = Config.fromfile(root / 'differnet_alexnet_256_mvtec_strict.py')
    assert strict.train_cfg.max_epochs == 192
    assert strict.train_cfg.val_interval == 8
    assert strict.benchmark_result_selector == dict(mode='last')
    assert strict.benchmark_preserve_checkpoint_hooks
    assert strict.default_hooks.checkpoint.interval == -1
    assert strict.default_hooks.checkpoint.save_last
    assert strict.default_hooks.checkpoint.get('save_best') is None

    author = Config.fromfile(root / 'differnet_author_alexnet_448_mvtec.py')
    assert author.model.author_flow_order
    for phase in (author.train_dataloader, author.val_dataloader):
        assert phase.num_workers == 0
        assert not phase.persistent_workers
        assert phase.pin_memory
        assert not phase.drop_last
        assert phase.sampler.type == 'PersistentShuffleSampler'
    assert author.test_dataloader.dataset.pipeline[3].fixed
    assert author.val_evaluator.metrics == [dict(type='AnomalyDetectionMetric', metrics=['image_auroc'])]
    assert author.test_evaluator == author.val_evaluator
    assert strict.train_dataloader.sampler.type == 'DefaultSampler'

    visa = Config.fromfile(root / 'differnet_alexnet_256_visa.py')
    assert visa.train_cfg.val_interval == 24
    assert visa.benchmark_result_selector == dict(mode='best', metric='image_auroc')
    assert not visa.benchmark_preserve_checkpoint_hooks


def test_author_feature_pyramid_preserves_first_view_and_uses_nearest():
    model = _build_model(author_feature_pyramid=True).eval()
    inputs = torch.linspace(0, 1, 3 * 112 * 112).reshape(1, 3, 112, 112)
    views = [inputs, F.interpolate(inputs, size=96), F.interpolate(inputs, size=64)]
    with torch.no_grad():
        expected = torch.cat([model.backbone_features(view).mean(dim=(2, 3)) for view in views], dim=1)
        actual = model(inputs, mode='tensor')
        model.author_feature_pyramid = False
        previous = model(inputs, mode='tensor')
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(previous, expected)


def test_forward_loss_returns_finite_scalar():
    model = _build_model()
    model.train()

    losses = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='loss')

    assert set(losses.keys()) == {'loss'}
    assert losses['loss'].ndim == 0
    assert torch.isfinite(losses['loss'])


def test_forward_predict_returns_uniform_maps_matching_scores():
    model = _build_model()
    model.eval()

    results = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='predict')

    assert len(results) == 2
    for sample in results:
        assert hasattr(sample, 'pred_score')
        assert hasattr(sample, 'pred_anomaly_map')
        assert math.isfinite(float(sample.pred_score))
        assert tuple(sample.pred_anomaly_map.shape) == (1, 64, 64)
        assert torch.isfinite(sample.pred_anomaly_map).all()
        expected_map = torch.full((1, 64, 64), float(sample.pred_score))
        assert torch.allclose(sample.pred_anomaly_map, expected_map)


def test_subnet_fc_uses_reference_internal_size():
    model = _build_model()
    coupling = model.flow.layers[1]

    assert coupling.s1.fc1.in_features == 384
    assert coupling.s1.fc1.out_features == 2048
    assert coupling.s1.fc3.out_features == 768
    assert coupling.s2.fc1.in_features == 384
    assert coupling.s2.fc1.out_features == 2048
    assert coupling.s2.fc3.out_features == 768


def test_subnet_fc_internal_size_override():
    model = _build_model(fc_internal_size=1536)
    coupling = model.flow.layers[1]

    assert coupling.s1.fc1.out_features == 1536
    assert coupling.s2.fc1.out_features == 1536


def test_subnet_fc_forward_skips_batchnorm(monkeypatch):
    subnet = SubnetFC(size_in=4, size=6)
    called = False

    def _raise_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError('BatchNorm should not be used in SubnetFC.forward().')

    monkeypatch.setattr(subnet.bn, 'forward', _raise_if_called)

    out = subnet(torch.randn(2, 4))

    assert tuple(out.shape) == (2, 6)
    assert called is False


def test_loss_rotates_each_image_individually(monkeypatch):
    model = _build_model(n_train_transforms=2, n_transforms=1)
    recorded_angles = []
    angle_iter = iter([-10.0, 10.0, -20.0, 20.0])

    monkeypatch.setattr(model, '_apply_color_jitter', lambda x: x)

    def fake_rotate(tensor, angle):
        recorded_angles.append(angle)
        return tensor

    def fake_extract_features(x):
        return torch.zeros(x.shape[0], 768, device=x.device)

    def fake_flow_forward(feats, rev=False):
        return feats, torch.zeros(feats.shape[0], device=feats.device)

    monkeypatch.setattr(model, '_rotate_tensor', fake_rotate)
    monkeypatch.setattr(model, 'extract_features', fake_extract_features)
    monkeypatch.setattr(model.flow, 'forward', fake_flow_forward)
    monkeypatch.setattr(
        'baoiad.models.detectors.differnet.random.uniform',
        lambda _low, _high: next(angle_iter),
    )

    losses = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='loss')

    assert recorded_angles == [-10.0, 10.0, -20.0, 20.0]
    assert torch.isfinite(losses['loss'])


def test_loss_matches_reference_dimension_normalized_nll(monkeypatch):
    model = _build_model(n_train_transforms=2, n_transforms=1)

    monkeypatch.setattr(model, '_apply_color_jitter', lambda x: x)
    monkeypatch.setattr(model, '_apply_random_rotations', lambda x: x)
    monkeypatch.setattr(
        model,
        'extract_features',
        lambda x: torch.ones(x.shape[0], 768, device=x.device),
    )
    monkeypatch.setattr(
        model.flow,
        'forward',
        lambda feats, rev=False: (feats, torch.zeros(feats.shape[0], device=feats.device)),
    )

    losses = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='loss')

    assert losses['loss'] == torch.tensor(0.5)


def test_predict_rotates_each_image_individually(monkeypatch):
    model = _build_model(n_transforms=2, n_train_transforms=1)
    recorded_angles = []
    angle_iter = iter([-15.0, 15.0, -30.0, 30.0])

    monkeypatch.setattr(model, '_apply_color_jitter', lambda x: x)

    def fake_rotate(tensor, angle):
        recorded_angles.append(angle)
        return tensor

    monkeypatch.setattr(model, '_rotate_tensor', fake_rotate)
    monkeypatch.setattr(
        model,
        'extract_features',
        lambda x: torch.zeros(x.shape[0], 768, device=x.device),
    )
    monkeypatch.setattr(
        model.flow,
        'forward',
        lambda feats, rev=False: (feats, torch.zeros(feats.shape[0], device=feats.device)),
    )
    monkeypatch.setattr(
        'baoiad.models.detectors.differnet.random.uniform',
        lambda _low, _high: next(angle_iter),
    )

    results = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='predict')

    assert len(results) == 2
    assert recorded_angles == [-15.0, 15.0, -30.0, 30.0]


def test_loss_can_disable_dimension_normalization(monkeypatch):
    model = _build_model(
        n_train_transforms=2,
        n_transforms=1,
        loss_normalize_by_dim=False,
    )

    monkeypatch.setattr(model, '_apply_color_jitter', lambda x: x)
    monkeypatch.setattr(model, '_apply_random_rotations', lambda x: x)
    monkeypatch.setattr(
        model,
        'extract_features',
        lambda x: torch.ones(x.shape[0], 768, device=x.device),
    )
    monkeypatch.setattr(
        model.flow,
        'forward',
        lambda feats, rev=False: (feats, torch.zeros(feats.shape[0], device=feats.device)),
    )

    losses = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='loss')

    assert losses['loss'] == torch.tensor(384.0)


def test_predict_can_use_fixed_test_rotations(monkeypatch):
    model = _build_model(n_transforms=4, test_rotation_mode='fixed')
    recorded_angles = []

    monkeypatch.setattr(model, '_apply_color_jitter', lambda x: x)

    def fake_rotate(tensor, angle):
        recorded_angles.append(angle)
        return tensor

    monkeypatch.setattr(model, '_rotate_tensor', fake_rotate)
    monkeypatch.setattr(
        model,
        'extract_features',
        lambda x: torch.zeros(x.shape[0], 768, device=x.device),
    )
    monkeypatch.setattr(
        model.flow,
        'forward',
        lambda feats, rev=False: (feats, torch.zeros(feats.shape[0], device=feats.device)),
    )

    results = model(torch.randn(2, 3, 64, 64), _make_data_samples(2), mode='predict')

    assert len(results) == 2
    assert recorded_angles == [0.0, 90.0, 180.0, 270.0]


def test_author_permutation_matches_random_state_and_rejects_legacy_weights():
    expected = torch.from_numpy(np.random.RandomState(3).permutation(768))
    legacy = PermuteLayer([(768,)], seed=3)
    author = PermuteLayer([(768,)], seed=3, author_order=True)

    assert torch.equal(author.perm, expected)
    assert torch.equal(author.perm[author.perm_inv], torch.arange(768))
    assert not torch.equal(legacy.perm, author.perm)
    author.load_state_dict(author.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match='does not match the DifferNet author order'):
        author.load_state_dict(legacy.state_dict(), strict=False)
