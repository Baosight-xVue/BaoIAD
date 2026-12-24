"""Offline-constructor regression tests for pinned Anomalib CS-Flow."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch
from torch import nn

from baoiad.models.detectors.anomalib14_base import ANOMALIB_COMMIT
from baoiad.models.detectors.anomalib14_trainable import (
    CSFlowDetector,
    _build_csflow_core,
)


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(2, 2, bias=False)


class _TimmFeatureExtractor(nn.Module):
    calls = []

    def __init__(self, *, backbone, layers) -> None:
        super().__init__()
        self.backbone = backbone
        self.layers = list(layers)
        self.calls.append({"backbone": backbone, "layers": list(layers)})


class _OfficialMultiScaleExtractor(nn.Module):
    def forward(self, inputs):
        return [inputs, inputs, inputs]


class _CrossScaleFlow(nn.Module):
    calls = []

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.calls.append(dict(kwargs))


class _AnomalyMapGenerator(nn.Module):
    calls = []

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.calls.append(dict(kwargs))


class _OfficialCsFlowModel(nn.Module):
    constructor_calls = []

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.constructor_calls.append(dict(kwargs))

    def forward(self, inputs):
        return "inherited-forward", inputs


class _TorchvisionFactory:
    calls = []

    @classmethod
    def build(cls, *, weights):
        cls.calls.append(weights)
        return _Backbone()


def _module():
    return SimpleNamespace(
        CsFlowModel=_OfficialCsFlowModel,
        CsFlowMultiScaleFeatureExtractor=_OfficialMultiScaleExtractor,
        TimmFeatureExtractor=_TimmFeatureExtractor,
        efficientnet_b5=_TorchvisionFactory.build,
        CrossScaleFlow=_CrossScaleFlow,
        AnomalyMapGenerator=_AnomalyMapGenerator,
        AnomalyMapMode=SimpleNamespace(ALL="all"),
    )


def _build(*, pre_trained):
    return _build_csflow_core(
        _module(),
        input_size=(256, 256),
        cross_conv_hidden_channels=64,
        n_coupling_blocks=4,
        clamp=3,
        num_channels=3,
        pre_trained=pre_trained,
    )


def test_detector_exposes_opt_in_pretrained_constructor_flag():
    parameter = inspect.signature(CSFlowDetector.__init__).parameters["pre_trained"]

    assert parameter.default is True


def test_default_path_keeps_official_constructor_unchanged():
    _OfficialCsFlowModel.constructor_calls.clear()

    core = _build(pre_trained=True)

    assert type(core) is _OfficialCsFlowModel
    assert _OfficialCsFlowModel.constructor_calls == [{
        "input_size": (256, 256),
        "cross_conv_hidden_channels": 64,
        "n_coupling_blocks": 4,
        "clamp": 3,
        "num_channels": 3,
    }]


def test_offline_path_preserves_layout_and_inherits_forward_without_download():
    _OfficialCsFlowModel.constructor_calls.clear()
    _TorchvisionFactory.calls.clear()
    _TimmFeatureExtractor.calls.clear()
    _CrossScaleFlow.calls.clear()
    _AnomalyMapGenerator.calls.clear()

    core = _build(pre_trained=False)

    assert isinstance(core, _OfficialCsFlowModel)
    assert _OfficialCsFlowModel.constructor_calls == []
    assert _TorchvisionFactory.calls == [None]
    assert _TimmFeatureExtractor.calls[0]["layers"] == ["features.6.8"]
    assert core.input_dims == (3, 256, 256)
    assert core.clamp == 3
    assert core.cross_conv_hidden_channels == 64
    assert not core.feature_extractor.training
    assert _CrossScaleFlow.calls == [{
        "input_dims": (3, 256, 256),
        "n_coupling_blocks": 4,
        "clamp": 3,
        "cross_conv_hidden_channels": 64,
    }]
    assert _AnomalyMapGenerator.calls == [{
        "input_dims": (3, 256, 256),
        "mode": "all",
    }]
    inputs = torch.ones(1)
    features = core.feature_extractor(inputs)
    assert len(features) == 3
    assert all(feature is inputs for feature in features)
    assert core(inputs)[0] == "inherited-forward"
    assert core(inputs)[1] is inputs
    assert ANOMALIB_COMMIT in type(core).__doc__


def test_offline_layout_strictly_restores_feature_flow_and_map_state():
    source = _build(pre_trained=False)
    target = _build(pre_trained=False)

    state = source.state_dict()
    assert set(state) == {
        "feature_extractor.feature_extractor.backbone.stem.weight",
        "graph.weight",
        "anomaly_map_generator.weight",
    }
    target.load_state_dict(state, strict=True)
