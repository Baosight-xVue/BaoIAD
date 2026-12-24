"""Small CPU contracts for the declared PCA FRE variant."""

from pathlib import Path

from mmengine import Config
import numpy as np
import pytest
import torch
from torch import nn

from baoiad.models.detectors.anomalib14_fre_pca import (
    PaperShapedFREPCADetector,
    fit_full_image_pca,
)


def test_resolved_fit_config_does_not_leak_mmengine_delete_marker():
    config_path = Path(__file__).resolve().parents[2] / "configs/anomalib14/fre_pca.py"
    cfg = Config.fromfile(config_path)
    assert dict(cfg.train_cfg) == {"type": "Anomalib14FitLoop"}
    assert "_delete_" not in cfg.train_cfg


def test_pca_projection_matches_numpy_full_image_oracle():
    samples = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0],
         [2.0, 2.0, 0.0, 0.0], [3.0, 3.0, 0.0, 0.0]]
    )
    mean, components = fit_full_image_pca(samples, 0.995)
    centered = samples.numpy() - samples.numpy().mean(0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    torch.testing.assert_close(mean, torch.from_numpy(samples.numpy().mean(0)))
    torch.testing.assert_close(
        components.T @ components,
        torch.from_numpy(vh[:1].T @ vh[:1]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_fit_uses_one_observation_per_image_without_pooling():
    model = PaperShapedFREPCADetector(
        feature_extractor=nn.Identity(), pretrained=False
    )
    first = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    second = (torch.arange(12, dtype=torch.float32) + 100).reshape(1, 3, 2, 2)
    model.collect_fit_batch(first)
    model.collect_fit_batch(second)
    assert [tuple(x.shape) for x in model._full_image_vectors] == [(2, 12), (1, 12)]
    model.finalize_fit_pass()
    assert tuple(model.core.feature_shape.tolist()) == (3, 2, 2)
    assert model.core.mean.numel() == 12
    assert model.core.components.shape[1] == 12
    assert model.is_fitted and int(model.fit_batch_count) == 0


def test_signed_residual_score_map_and_strict_checkpoint_roundtrip():
    train = torch.tensor(
        [[[[0.0, 0.0], [0.0, 0.0]]],
         [[[1.0, 0.0], [0.0, 0.0]]],
         [[[2.0, 0.0], [0.0, 0.0]]]]
    )
    model = PaperShapedFREPCADetector(
        feature_extractor=nn.Identity(), pretrained=False
    )
    model.collect_fit_batch(train)
    model.finalize_fit_pass()
    query = torch.tensor([[[[1.0, 2.0], [0.0, 0.0]]]])
    before = model(query, mode="predict")[0]
    assert float(before.pred_score) == pytest.approx(2.0)
    torch.testing.assert_close(
        before.pred_anomaly_map, torch.tensor([[[0.0, 2.0], [0.0, 0.0]]])
    )

    restored = PaperShapedFREPCADetector(
        feature_extractor=nn.Identity(), pretrained=False
    )
    restored.load_state_dict(model.state_dict(), strict=True)
    after = restored(query, mode="predict")[0]
    torch.testing.assert_close(after.pred_score, before.pred_score, atol=0, rtol=0)
    torch.testing.assert_close(
        after.pred_anomaly_map, before.pred_anomaly_map, atol=0, rtol=0
    )
    assert restored.is_fitted


def test_statistical_variant_refuses_gradient_loss_and_empty_or_constant_fit():
    model = PaperShapedFREPCADetector(
        feature_extractor=nn.Identity(), pretrained=False
    )
    with pytest.raises(RuntimeError, match="no gradient loss"):
        model(torch.ones(2, 1, 2, 2), mode="loss")
    with pytest.raises(ValueError, match="at least two"):
        fit_full_image_pca(torch.ones(1, 4), 0.995)
    with pytest.raises(ValueError, match="constant"):
        fit_full_image_pca(torch.ones(2, 4), 0.995)


def test_pretrained_file_is_explicitly_bound_to_timm_constructor(monkeypatch,tmp_path):
    import timm
    captured={}
    def create_model(*args,**kwargs):
        captured.update(kwargs)
        return nn.Identity()
    monkeypatch.setattr(timm,"create_model",create_model)
    weight=tmp_path/"frozen.safetensors"
    PaperShapedFREPCADetector(pretrained_weight_file=str(weight))
    assert captured["pretrained_cfg_overlay"]=={"file":str(weight)}
    with pytest.raises(ValueError,match="bound pretrained file"):
        PaperShapedFREPCADetector(pretrained=False,pretrained_weight_file=str(weight))
