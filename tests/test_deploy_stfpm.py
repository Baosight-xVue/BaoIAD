"""Offline-constructor regression tests for pinned Anomalib STFPM."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from baoiad.models.detectors.anomalib14_base import ANOMALIB_COMMIT
from baoiad.models.detectors.anomalib14_trainable import _build_stfpm_core


class _Extractor(nn.Module):
    calls = []

    def __init__(
        self,
        *,
        backbone,
        pre_trained,
        layers,
        requires_grad=False,
    ):
        super().__init__()
        self.projection = nn.Linear(2, 2, bias=False)
        for parameter in self.parameters():
            parameter.requires_grad = requires_grad
        self.calls.append(
            dict(
                backbone=backbone,
                pre_trained=pre_trained,
                layers=tuple(layers),
                requires_grad=requires_grad,
            )
        )

    def forward(self, inputs):
        return {"layer1": self.projection(inputs)}


class _AnomalyMapGenerator(nn.Module):
    def forward(self, **_kwargs):
        return torch.zeros(1, 1, 2, 2)


class _OfficialSTFPMModel(nn.Module):
    constructor_calls = []

    def __init__(self, *, backbone, layers):
        super().__init__()
        self.constructor_calls.append((backbone, tuple(layers)))

    def forward(self, inputs):
        return ("inherited-forward", inputs)


def _module():
    return SimpleNamespace(
        STFPMModel=_OfficialSTFPMModel,
        TimmFeatureExtractor=_Extractor,
        AnomalyMapGenerator=_AnomalyMapGenerator,
    )


def test_default_path_keeps_official_constructor_unchanged():
    _OfficialSTFPMModel.constructor_calls.clear()

    core = _build_stfpm_core(
        _module(),
        backbone="resnet18.tv_in1k",
        layers=("layer1", "layer2"),
        pre_trained=True,
    )

    assert type(core) is _OfficialSTFPMModel
    assert _OfficialSTFPMModel.constructor_calls == [
        ("resnet18.tv_in1k", ("layer1", "layer2"))
    ]


def test_offline_path_preserves_layout_and_inherits_forward_without_download():
    _Extractor.calls.clear()
    _OfficialSTFPMModel.constructor_calls.clear()

    core = _build_stfpm_core(
        _module(),
        backbone="resnet18.tv_in1k",
        layers=("layer1", "layer2"),
        pre_trained=False,
    )

    assert isinstance(core, _OfficialSTFPMModel)
    assert _OfficialSTFPMModel.constructor_calls == []
    assert [call["pre_trained"] for call in _Extractor.calls] == [False, False]
    assert core.training
    assert not core.teacher_model.training
    assert all(not parameter.requires_grad for parameter in core.teacher_model.parameters())
    assert all(parameter.requires_grad for parameter in core.student_model.parameters())
    assert core(torch.tensor([[1.0, 2.0]]))[0] == "inherited-forward"
    assert ANOMALIB_COMMIT in type(core).__doc__


def test_offline_layout_strictly_restores_teacher_and_student_state():
    source = _build_stfpm_core(
        _module(),
        backbone="resnet18.tv_in1k",
        layers=("layer1",),
        pre_trained=False,
    )
    target = _build_stfpm_core(
        _module(),
        backbone="resnet18.tv_in1k",
        layers=("layer1",),
        pre_trained=False,
    )

    state = source.state_dict()
    assert set(state) == {
        "teacher_model.projection.weight",
        "student_model.projection.weight",
    }
    target.load_state_dict(state, strict=True)


def test_offline_flags_preserve_existing_positional_constructor_api():
    import inspect
    from baoiad.models.detectors.anomalib14_trainable import STFPMDetector, CSFlowDetector
    from baoiad.models.detectors.anomalib14_special import CFMDetector
    for detector, positional in [
        (STFPMDetector, ['backbone','layers','lr','momentum','weight_decay','data_preprocessor','init_cfg']),
        (CSFlowDetector, ['input_size','cross_conv_hidden_channels','n_coupling_blocks','clamp','num_channels','anomaly_map_mode','data_preprocessor','init_cfg']),
        (CFMDetector, ['rgb_backbone','group_size','num_group','pointmae_weights','lr','data_preprocessor','init_cfg']),
    ]:
        parameters = inspect.signature(detector).parameters
        assert [name for name, p in parameters.items() if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD] == positional
        assert parameters['pre_trained'].kind == inspect.Parameter.KEYWORD_ONLY
        assert parameters['pre_trained'].default is True
