"""Contracts for CS-Flow's explicit inference-time anomaly-map mode."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from mmengine import Config
from torch import nn
from torch.nn import functional as F

from baoiad.models.detectors import anomalib14_trainable as adapters
from baoiad.structures import ADDataSample


ROOT = Path(__file__).resolve().parents[2]


class _Mode(str, Enum):
    ALL = "all"
    MAX = "max"


class _FeatureExtractor(nn.Module):
    def forward(self, inputs):
        return inputs


class _MapGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mode = _Mode.ALL

    def forward(self, z_dist):
        scale_maps = [value.square().mean(dim=1, keepdim=True) for value in z_dist]
        if self.mode == _Mode.MAX:
            return F.interpolate(
                scale_maps[0], size=(8, 8), mode="bilinear", align_corners=False
            )
        result = torch.ones(
            z_dist[0].shape[0], 1, 8, 8, dtype=z_dist[0].dtype
        )
        for scale_map in scale_maps:
            result = result * F.interpolate(
                scale_map, size=(8, 8), mode="bilinear", align_corners=False
            )
        return result


class _Core(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.kwargs = kwargs
        self.flow_scale = nn.Parameter(torch.tensor(1.0))
        self.feature_extractor = _FeatureExtractor()
        self.anomaly_map_generator = _MapGenerator()

    def latents(self, inputs):
        base = inputs * self.flow_scale
        return [
            F.adaptive_avg_pool2d(base, (4, 4)),
            F.adaptive_avg_pool2d(base + 0.5, (2, 2)),
            F.adaptive_avg_pool2d(base + 1.0, (1, 1)),
        ]

    def forward(self, inputs):
        z_dist = self.latents(inputs)
        if self.training:
            return z_dist, torch.zeros(inputs.shape[0], device=inputs.device)
        flattened = [value.reshape(value.shape[0], -1) for value in z_dist]
        score = torch.cat(flattened, dim=1).square().div(2).mean(dim=1)
        return SimpleNamespace(
            pred_score=score,
            anomaly_map=self.anomaly_map_generator(z_dist),
        )


class _Loss(nn.Module):
    def forward(self, z_dist, jacobians):
        flattened = torch.cat(
            [value.reshape(value.shape[0], -1) for value in z_dist], dim=1
        )
        return (
            0.5 * flattened.square().sum(dim=1) - jacobians
        ).mean() / flattened.shape[1]


def _module_for(import_name, _feature):
    if import_name.endswith("csflow.torch_model"):
        return SimpleNamespace(CsFlowModel=_Core)
    if import_name.endswith("csflow.loss"):
        return SimpleNamespace(CsFlowLoss=_Loss)
    if import_name.endswith("csflow.anomaly_map"):
        return SimpleNamespace(AnomalyMapMode=_Mode)
    raise AssertionError(import_name)


def _samples(count: int) -> list[ADDataSample]:
    return [ADDataSample() for _ in range(count)]


def test_invalid_map_mode_rejects_before_core_import_or_build():
    with patch.object(adapters, "_require_anomalib_module") as require_module:
        with pytest.raises(ValueError, match="exactly 'all' or 'max'"):
            adapters.CSFlowDetector(anomaly_map_mode="largest")
    require_module.assert_not_called()


def test_all_and_author_max_maps_preserve_score_and_state_dict_contract():
    with patch.object(
        adapters, "_require_anomalib_module", side_effect=_module_for
    ) as require_module:
        all_model = adapters.CSFlowDetector(
            input_size=(8, 8),
            cross_conv_hidden_channels=4,
            n_coupling_blocks=1,
        )
        max_model = adapters.CSFlowDetector(
            input_size=(8, 8),
            cross_conv_hidden_channels=4,
            n_coupling_blocks=1,
            anomaly_map_mode="max",
        )

    assert all_model.core.anomaly_map_generator.mode == _Mode.ALL
    assert max_model.core.anomaly_map_generator.mode == _Mode.MAX
    assert set(all_model.state_dict()) == set(max_model.state_dict())
    assert [call.args[0] for call in require_module.call_args_list].count(
        "anomalib.models.image.csflow.anomaly_map"
    ) == 1

    inputs = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    inputs = inputs / inputs.max()
    all_model.eval()
    max_model.eval()
    all_predictions = all_model(inputs, _samples(2), mode="predict")
    max_predictions = max_model(inputs, _samples(2), mode="predict")
    all_scores = torch.stack([sample.pred_score for sample in all_predictions])
    max_scores = torch.stack([sample.pred_score for sample in max_predictions])
    all_maps = torch.stack([sample.pred_anomaly_map for sample in all_predictions])
    max_maps = torch.stack([sample.pred_anomaly_map for sample in max_predictions])

    torch.testing.assert_close(all_scores, max_scores, atol=0, rtol=0)
    z_dist = all_model.core.latents(inputs)
    scale_maps = [value.square().mean(dim=1, keepdim=True) for value in z_dist]
    expected_all = torch.ones_like(all_maps)
    for scale_map in scale_maps:
        expected_all = expected_all * F.interpolate(
            scale_map, size=(8, 8), mode="bilinear", align_corners=False
        )
    expected_max = F.interpolate(
        scale_maps[0], size=(8, 8), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(all_maps, expected_all, atol=0, rtol=0)
    torch.testing.assert_close(max_maps, expected_max, atol=0, rtol=0)
    assert not torch.equal(all_maps, max_maps)


def test_author_largest_config_is_checkpoint_reuse_inference_only():
    cfg = Config.fromfile(
        ROOT / "configs" / "anomalib14" / "csflow_author_largest.py"
    )

    assert cfg.model.type == "CSFlowDetector"
    assert cfg.model.anomaly_map_mode == "max"
    assert tuple(cfg.model.input_size) == (256, 256)
    assert cfg.test_dataloader.batch_size == 16
    assert cfg.train_dataloader is None
    assert cfg.train_cfg is None
    assert cfg.optim_wrapper is None
    assert cfg.param_scheduler is None
    assert cfg.val_dataloader is None
    assert cfg.val_cfg is None
    assert cfg.val_evaluator is None
    assert cfg.inference_only is True
    assert cfg.load_from.endswith(
        "runs/formal-train-csflow-carpet-seed42/job/last.pth"
    )
    assert "author-largest-map-only" in cfg.source_variant
    assert "NOT 768 author reproduction" in cfg.source_variant
    assert cfg.diagnostic_metadata.historical_diagnostic_pixel_auroc_percent == 86.567
    assert cfg.diagnostic_metadata.checkpoint_sha256 == (
        "6fde413e88cfe9f08691cb5befa231a5adc9570b99ff2609aabaddbaf44cf777"
    )
    assert cfg.diagnostic_metadata.formal_result_replacement is False
    assert cfg.diagnostic_metadata.training_or_refit is False
    assert cfg.diagnostic_metadata.test_selection is False
