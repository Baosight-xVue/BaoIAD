"""Offline-constructor regression tests for pinned Anomalib CFM."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from baoiad.models.detectors.anomalib14_base import ANOMALIB_COMMIT
from baoiad.models.detectors.anomalib14_special import _build_cfm_core


class _RGBBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(2, 2, bias=False)
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(14))


class _PointBlocks(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(14))


class _PointTransformer(nn.Module):
    calls = []

    def __init__(self, *, group_size, num_group) -> None:
        super().__init__()
        self.identity = nn.Linear(2, 2, bias=False)
        self.blocks = _PointBlocks()
        self.calls.append((group_size, num_group))


class _Timm:
    calls = []

    @classmethod
    def create_model(cls, **kwargs):
        cls.calls.append(kwargs)
        return _RGBBackbone()


class _FeatureExtractors(nn.Module):
    pass


class _MultimodalFeatures(nn.Module):
    pass


class _Projection(nn.Module):
    def __init__(self, in_features, out_features) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))


class _MapGenerator(nn.Module):
    pass


class _OfficialCFMModel(nn.Module):
    constructor_calls = []

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.constructor_calls.append(kwargs)

    def forward(self, rgb, xyz):
        return "inherited-forward", rgb, xyz


def _modules():
    model = SimpleNamespace(
        CFMModel=_OfficialCFMModel,
        CFMAnomalyMapGenerator=_MapGenerator,
    )
    components = SimpleNamespace(
        FeatureExtractors=_FeatureExtractors,
        MultimodalFeatures=_MultimodalFeatures,
        FeatureProjectionMLP=_Projection,
        PointTransformer=_PointTransformer,
        timm=_Timm,
    )
    return model, components


def _build(*, pre_trained):
    model, components = _modules()
    return _build_cfm_core(
        model,
        components,
        rgb_backbone="vit_base_patch8_224.dino",
        group_size=128,
        num_group=1024,
        pointmae_weights=None,
        pre_trained=pre_trained,
    )


def test_default_path_keeps_official_constructor_unchanged():
    _OfficialCFMModel.constructor_calls.clear()

    core = _build(pre_trained=True)

    assert type(core) is _OfficialCFMModel
    assert _OfficialCFMModel.constructor_calls == [{
        "rgb_backbone": "vit_base_patch8_224.dino",
        "group_size": 128,
        "num_group": 1024,
        "pointmae_weights": None,
    }]


def test_offline_path_preserves_layout_and_inherits_forward_without_download():
    _OfficialCFMModel.constructor_calls.clear()
    _Timm.calls.clear()
    _PointTransformer.calls.clear()

    core = _build(pre_trained=False)

    assert isinstance(core, _OfficialCFMModel)
    assert _OfficialCFMModel.constructor_calls == []
    assert _Timm.calls == [{
        "model_name": "vit_base_patch8_224.dino",
        "pretrained": False,
        "features_only": False,
    }]
    assert _PointTransformer.calls == [(128, 1024)]
    assert len(core.feature_extractors.extractors.rgb_backbone.blocks) == 12
    assert len(core.feature_extractors.extractors.xyz_backbone.blocks.blocks) == 12
    assert not core.feature_extractors.training
    assert all(
        not parameter.requires_grad
        for parameter in core.feature_extractors.parameters()
    )
    rgb = torch.ones(1)
    xyz = torch.zeros(1)
    assert core(rgb, xyz) == ("inherited-forward", rgb, xyz)
    assert ANOMALIB_COMMIT in type(core).__doc__


def test_offline_layout_strictly_restores_all_neural_state():
    source = _build(pre_trained=False)
    target = _build(pre_trained=False)

    state = source.state_dict()
    assert set(state) == {
        "feature_extractors.extractors.rgb_backbone.stem.weight",
        "feature_extractors.extractors.xyz_backbone.identity.weight",
        "xyz_to_rgb_mapper.weight",
        "rgb_to_xyz_mapper.weight",
    }
    target.load_state_dict(state, strict=True)
