"""Frozen-feature contracts for optimizer-free statistical-fit detectors."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from baoiad.models import detectors
from baoiad.models.detectors import anomalib_core


class _MockStatisticalCore(nn.Module):
    def __init__(self, feature_name: str) -> None:
        super().__init__()
        setattr(self, feature_name, nn.Linear(3, 2))
        self.register_buffer("fit_buffer", torch.tensor([7.0]))


@pytest.mark.parametrize(
    ("detector_type", "module_name", "feature_name"),
    [
        (detectors.MHPatchCoreDetector, "mh_patchcore.torch_model", "feature_extractor"),
        (detectors.RADDetector, "rad.torch_model", "feature_extractor"),
        (detectors.SuperADDDetector, "super_add.torch_model", "backbone"),
    ],
)
def test_statistical_detector_freezes_only_feature_parameters_and_preserves_fit_state(
    monkeypatch, detector_type, module_name, feature_name
):
    def fake_require_core(requested_module, requested_class):
        assert requested_module == module_name
        assert requested_class
        return lambda **kwargs: _MockStatisticalCore(feature_name)

    monkeypatch.setattr(anomalib_core, "require_core", fake_require_core)
    detector = detector_type()
    feature = getattr(detector.core, feature_name)

    assert list(feature.parameters())
    assert all(not parameter.requires_grad for parameter in feature.parameters())
    assert all(not parameter.requires_grad for parameter in detector.parameters())
    assert feature.training is False
    assert detector.core.fit_buffer.item() == 7.0
    detector.core.fit_buffer.add_(1)
    assert detector.core.fit_buffer.item() == 8.0

    detector.train()
    assert detector.training is True
    assert detector.core.training is True
    assert feature.training is False
    assert all(not parameter.requires_grad for parameter in feature.parameters())
    assert all(not parameter.requires_grad for parameter in detector.parameters())
    assert detector.core.fit_buffer.item() == 8.0

    detector.fit_stage.fill_(detector.fit_passes)
    detector.fit_batch_count.zero_()
    saved = copy.deepcopy(detector.state_dict())
    restored = detector_type()
    restored.load_state_dict(saved, strict=True)
    restored_feature = getattr(restored.core, feature_name)

    assert int(restored.fit_stage) == detector.fit_passes
    assert int(restored.fit_batch_count) == 0
    assert restored.core.fit_buffer.item() == 8.0
    assert all(not parameter.requires_grad for parameter in restored_feature.parameters())
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    for name, value in saved.items():
        restored_value = restored.state_dict()[name]
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(restored_value, value, atol=0, rtol=0)
        else:
            assert restored_value == value
