"""Contract tests for the trainable Anomalib14 Bao adapters.

These unit tests isolate the Bao lifecycle from heavyweight pretrained models.
Integration tests require the pinned Anomalib implementation and pretrained weights.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from mmengine import Config
from torch import nn

from baoiad.models.detectors import anomalib14_trainable as adapters
from baoiad.models.detectors import anomalib14_transformer as transformer_adapters
from baoiad.optional import OptionalDependencyError
from baoiad.structures import ADDataSample

ROOT = Path(__file__).resolve().parents[2]


class _EvalModule(nn.Module):
    def forward(self, inputs):
        return inputs


class _FakeFRECore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.fre_model = nn.Linear(4, 4)
        self.feature_extractor = _EvalModule()

    def get_features(self, inputs):
        features_in = inputs.reshape(inputs.shape[0], -1)[:, :4].detach()
        return features_in, self.fre_model(features_in), (inputs.shape[0], 1, 2, 2)

    def forward(self, inputs):
        features_in, features_out, _ = self.get_features(inputs)
        anomaly_map = (features_in - features_out).square().reshape(-1, 1, 2, 2)
        return SimpleNamespace(
            pred_score=anomaly_map.sum(dim=(1, 2, 3)),
            anomaly_map=anomaly_map,
        )


class _FakeSTFPMCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.teacher_model = nn.Conv2d(3, 2, 1)
        self.student_model = nn.Conv2d(3, 2, 1)
        for parameter in self.teacher_model.parameters():
            parameter.requires_grad = False

    def forward(self, inputs):
        teacher = {"layer1": self.teacher_model(inputs)}
        student = {"layer1": self.student_model(inputs)}
        if self.training:
            return teacher, student
        anomaly_map = (teacher["layer1"] - student["layer1"]).square().sum(1, keepdim=True)
        return SimpleNamespace(
            pred_score=anomaly_map.amax(dim=(-2, -1)),
            anomaly_map=anomaly_map,
        )


class _FakeSTFPMLoss(nn.Module):
    def forward(self, teacher, student):
        return sum((teacher[key] - student[key]).square().mean() for key in teacher)


class _FakeCSFlowCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.flow_scale = nn.Parameter(torch.tensor(1.0))
        self.feature_extractor = _EvalModule()

    def forward(self, inputs):
        latent = inputs * self.flow_scale
        if self.training:
            return [latent], torch.zeros(inputs.shape[0], device=inputs.device)
        anomaly_map = latent.square().mean(1, keepdim=True)
        return SimpleNamespace(
            pred_score=anomaly_map.mean(dim=(1, 2, 3)),
            anomaly_map=anomaly_map,
        )


class _FakeCSFlowLoss(nn.Module):
    def forward(self, z_dist, jacobians):
        flattened = torch.cat([z.reshape(z.shape[0], -1) for z in z_dist], dim=1)
        return (0.5 * flattened.square().sum(1) - jacobians).mean() / flattened.shape[1]


class _FakeL2BTCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.teacher = nn.Linear(4, 4)
        self.backward_net = nn.Linear(4, 4)
        self.forward_net = nn.Linear(4, 4)
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

    def forward(self, inputs):
        value = inputs.reshape(inputs.shape[0], -1)[:, :4]
        middle = self.backward_net(value).square().mean()
        last = self.forward_net(value).square().mean()
        if self.training:
            return {"loss": middle + last, "loss_middle": middle, "loss_last": last}
        anomaly_map = value.square().reshape(-1, 1, 2, 2)
        return SimpleNamespace(pred_score=anomaly_map.amax(dim=(-2, -1)), anomaly_map=anomaly_map)


class _FakeGeneralADCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.feature_extractor = _EvalModule()
        self.discriminator = nn.Linear(4, 1)

    def compute_loss(self, inputs):
        values = inputs.reshape(inputs.shape[0], -1)[:, :4]
        return self.discriminator(values).square().mean()

    def forward(self, inputs):
        values = inputs.reshape(inputs.shape[0], -1)[:, :4]
        anomaly_map = values.square().reshape(-1, 1, 2, 2)
        return SimpleNamespace(pred_score=anomaly_map.mean(dim=(1, 2, 3)), anomaly_map=anomaly_map)


class _FakeInpFormerCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.encoder = _EvalModule()
        self.bottleneck = nn.ModuleList([nn.Linear(4, 4)])
        self.decoder = nn.ModuleList([nn.Linear(4, 4)])
        self.aggregation = nn.ModuleList([nn.Linear(4, 4)])
        self.prototype_token = nn.ParameterList([nn.Parameter(torch.randn(1, 4))])

    def forward(self, inputs):
        values = inputs.reshape(inputs.shape[0], -1)[:, :4]
        decoded = self.decoder[0](self.bottleneck[0](values))
        decoded = self.aggregation[0](decoded) + self.prototype_token[0]
        if self.training:
            return decoded.square().mean()
        anomaly_map = decoded.square().reshape(-1, 1, 2, 2)
        return SimpleNamespace(pred_score=anomaly_map.mean(dim=(1, 2, 3)), anomaly_map=anomaly_map)


class _FakeFoundADCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.encoder = _EvalModule()
        self.projector = nn.Linear(4, 4)

    def forward(self, inputs, augmented_images=None):
        values = inputs.reshape(inputs.shape[0], -1)[:, :4]
        projected = self.projector(values)
        if self.training:
            assert augmented_images is not None
            return projected.square().mean()
        anomaly_map = projected.square().reshape(-1, 1, 2, 2)
        return SimpleNamespace(pred_score=anomaly_map.mean(dim=(1, 2, 3)), anomaly_map=anomaly_map)


class _FakePatchFlowCore(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.feature_extractor = _EvalModule()
        self.flow_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        hidden = inputs * self.flow_scale
        if self.training:
            return [hidden], [torch.zeros(inputs.shape[0], device=inputs.device)]
        anomaly_map = hidden.square().mean(1, keepdim=True)
        return SimpleNamespace(pred_score=anomaly_map.mean(dim=(1, 2, 3)), anomaly_map=anomaly_map)


class _FakePatchFlowLoss(nn.Module):
    def forward(self, hidden_variables, jacobians):
        del jacobians
        return sum(value.square().mean() for value in hidden_variables)


class _IdentityAugmentation:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, inputs):
        return inputs


def _samples(batch_size: int) -> list[ADDataSample]:
    return [ADDataSample() for _ in range(batch_size)]


def _module_for(import_name: str, feature: str):
    del feature
    if import_name.endswith("fre.torch_model"):
        return SimpleNamespace(FREModel=_FakeFRECore)
    if import_name.endswith("stfpm.torch_model"):
        return SimpleNamespace(STFPMModel=_FakeSTFPMCore)
    if import_name.endswith("stfpm.loss"):
        return SimpleNamespace(STFPMLoss=_FakeSTFPMLoss)
    if import_name.endswith("csflow.torch_model"):
        return SimpleNamespace(CsFlowModel=_FakeCSFlowCore)
    if import_name.endswith("csflow.loss"):
        return SimpleNamespace(CsFlowLoss=_FakeCSFlowLoss)
    raise AssertionError(import_name)


def _transformer_module_for(import_name: str, feature: str):
    del feature
    if import_name.endswith("general_ad.torch_model"):
        return SimpleNamespace(GeneralADModel=_FakeGeneralADCore)
    if import_name.endswith("inp_former.torch_model"):
        return SimpleNamespace(InpFormerModel=_FakeInpFormerCore)
    if import_name.endswith("foundad.torch_model"):
        return SimpleNamespace(FoundADModel=_FakeFoundADCore)
    if import_name.endswith("foundad.components.cutpaste"):
        return SimpleNamespace(CutPasteUnion=_IdentityAugmentation)
    if import_name.endswith("foundad.components.augmentation"):
        return SimpleNamespace(FewShotAugmentation=_IdentityAugmentation)
    if import_name.endswith("patchflow.torch_model"):
        return SimpleNamespace(PatchflowModel=_FakePatchFlowCore)
    if import_name.endswith("patchflow.loss"):
        return SimpleNamespace(PatchflowLoss=_FakePatchFlowLoss)
    raise AssertionError(import_name)


def test_optional_import_reports_missing_real_dependency():
    missing = ModuleNotFoundError("No module named 'FrEIA'", name="FrEIA")
    with patch.object(adapters, "import_module", side_effect=missing):
        with pytest.raises(OptionalDependencyError, match="FrEIA"):
            adapters._require_anomalib_module("anomalib.models.image.csflow", "CS-Flow")


def test_optional_import_does_not_mask_runtime_errors():
    with patch.object(adapters, "import_module", side_effect=RuntimeError("broken core")):
        with pytest.raises(RuntimeError, match="broken core"):
            adapters._require_anomalib_module("anomalib.models.image.fre", "FRE")


@pytest.mark.parametrize(
    ("detector_cls", "kwargs"),
    [
        (adapters.FREDetector, dict(pre_trained=False, input_dim=4, latent_dim=2)),
        (adapters.STFPMDetector, {}),
        (
            adapters.CSFlowDetector,
            dict(input_size=(4, 4), cross_conv_hidden_channels=4, n_coupling_blocks=1),
        ),
    ],
)
def test_trainable_adapter_loss_gradient_and_prediction(detector_cls, kwargs):
    with patch.object(adapters, "_require_anomalib_module", side_effect=_module_for):
        model = detector_cls(**kwargs)

    inputs = torch.randn(2, 3, 4, 4)
    model.train()
    output = model(inputs, _samples(2), mode="loss")
    assert set(output) == {"loss"}
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    optimizer = model.configure_optimizers()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    model.eval()
    predictions = model(inputs, _samples(2), mode="predict")
    assert len(predictions) == 2
    assert all(hasattr(sample, "pred_score") for sample in predictions)
    assert all(hasattr(sample, "pred_anomaly_map") for sample in predictions)


def test_stfpm_optimizer_and_train_mode_exclude_frozen_teacher():
    with patch.object(adapters, "_require_anomalib_module", side_effect=_module_for):
        model = adapters.STFPMDetector()

    optimizer = model.configure_optimizers()
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert optimized == {id(parameter) for parameter in model.core.student_model.parameters()}
    assert not any(parameter.requires_grad for parameter in model.core.teacher_model.parameters())

    model.train()
    assert model.core.student_model.training
    assert not model.core.teacher_model.training


def test_l2bt_uses_total_loss_once_and_optimizes_students_only():
    module = SimpleNamespace(L2BTModel=_FakeL2BTCore)
    with patch.object(transformer_adapters, "_require_anomalib_module", return_value=module):
        model = transformer_adapters.L2BTDetector()

    model.train()
    output = model(torch.randn(2, 3, 4, 4), _samples(2), mode="loss")
    assert set(output) == {"loss"}
    output["loss"].backward()
    assert all(parameter.grad is None for parameter in model.core.teacher.parameters())

    optimized = {
        id(parameter)
        for group in model.configure_optimizers().param_groups
        for parameter in group["params"]
    }
    expected = {
        id(parameter)
        for module in (model.core.backward_net, model.core.forward_net)
        for parameter in module.parameters()
    }
    assert optimized == expected


@pytest.mark.parametrize(
    "detector_cls",
    [
        transformer_adapters.GeneralADDetector,
        transformer_adapters.InpFormerDetector,
        transformer_adapters.FoundADDetector,
        transformer_adapters.PatchFlowDetector,
    ],
)
def test_transformer_adapter_loss_gradient_and_prediction_contract(detector_cls):
    with patch.object(
        transformer_adapters,
        "_require_anomalib_module",
        side_effect=_transformer_module_for,
    ):
        model = detector_cls()

    inputs = torch.randn(2, 3, 4, 4)
    model.train()
    output = model(inputs, _samples(2), mode="loss")
    assert set(output) == {"loss"}
    assert output["loss"].ndim == 0
    output["loss"].backward()
    optimized = {
        id(parameter)
        for group in model.configure_optimizers().param_groups
        for parameter in group["params"]
    }
    assert optimized
    assert all(parameter.grad is not None for parameter in model.parameters() if id(parameter) in optimized)

    predictions = model(inputs, _samples(2), mode="predict")
    assert all(hasattr(sample, "pred_score") for sample in predictions)
    assert all(hasattr(sample, "pred_anomaly_map") for sample in predictions)


def test_optimizer_hyperparameters_match_pinned_anomalib():
    with patch.object(adapters, "_require_anomalib_module", side_effect=_module_for):
        fre = adapters.FREDetector(pre_trained=False, input_dim=4, latent_dim=2)
        stfpm = adapters.STFPMDetector()
        csflow = adapters.CSFlowDetector(
            input_size=(4, 4), cross_conv_hidden_channels=4, n_coupling_blocks=1
        )

    assert fre.configure_optimizers().defaults["lr"] == 1e-3
    stfpm_defaults = stfpm.configure_optimizers().defaults
    assert stfpm_defaults["lr"] == 0.4
    assert stfpm_defaults["momentum"] == 0.9
    assert stfpm_defaults["weight_decay"] == 1e-4
    csflow_defaults = csflow.configure_optimizers().defaults
    assert csflow_defaults["lr"] == 2e-4
    assert csflow_defaults["eps"] == 1e-4
    assert csflow_defaults["betas"] == (0.5, 0.9)
    assert csflow_defaults["weight_decay"] == 1e-5


@pytest.mark.parametrize(
    ("config_name", "model_type", "batch_size"),
    [
        ("fre.py", "FREDetector", 32),
        ("stfpm.py", "STFPMDetector", 32),
        ("csflow.py", "CSFlowDetector", 16),
    ],
)
def test_single_unit_configs_are_carpet_seed42(config_name, model_type, batch_size):
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / config_name)
    assert cfg.model.type == model_type
    assert cfg.randomness.seed == 42
    assert cfg.randomness.deterministic is True
    assert cfg.train_dataloader.batch_size == batch_size
    assert cfg.train_dataloader.dataset.cls_names == ["carpet"]
    assert cfg.train_dataloader.dataset.multi_class is False
    assert cfg.test_dataloader.dataset.cls_names == ["carpet"]
    assert cfg.param_scheduler == []
    assert cfg.val_dataloader is None
    assert cfg.benchmark_result_selector.mode == "last"


@pytest.mark.parametrize(
    ("config_name", "model_type"),
    [
        ("generalad.py", "GeneralADDetector"),
        ("inpformer.py", "InpFormerDetector"),
        ("l2bt.py", "L2BTDetector"),
        ("foundad.py", "FoundADDetector"),
        ("patchflow.py", "PatchFlowDetector"),
    ],
)
def test_transformer_configs_are_explicit_last_checkpoint_units(config_name, model_type):
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / config_name)
    assert cfg.model.type == model_type
    expected_categories = ["carpet", "grid"] if config_name == "foundad.py" else ["carpet"]
    assert cfg.train_dataloader.dataset.cls_names == expected_categories
    assert cfg.randomness.seed == 42
    assert cfg.val_dataloader is None
    assert cfg.benchmark_result_selector.mode == "last"
    assert set(cfg.custom_imports.imports) == {"baoiad.registration", "baoiad.anomalib14"}


def test_known_protocol_differences_are_explicit_in_configs():
    l2bt = Config.fromfile(ROOT / "configs" / "anomalib14" / "l2bt.py")
    foundad = Config.fromfile(ROOT / "configs" / "anomalib14" / "foundad.py")
    generalad = Config.fromfile(ROOT / "configs" / "anomalib14" / "generalad.py")
    assert l2bt.protocol_gate.status.startswith("RESOLVED")
    assert foundad.protocol_gate.status == "READY_REQUIRES_FROZEN_MANIFEST"
    assert generalad.protocol_gate.status.startswith("RESOLVED")
    assert l2bt.pipeline[2] == dict(type="Anomalib14Preprocess", method="l2bt")
    assert generalad.pipeline[2] == dict(type="Anomalib14Preprocess", method="generalad")
    assert "1036px-lr1e-3" in l2bt.paper_variant_difference
    assert foundad.train_dataloader.dataset.type == "Anomalib14FewShotDataset"
    assert foundad.train_dataloader.dataset.required_categories == ("carpet", "grid")
    assert foundad.train_dataloader.dataset.shots_per_category == 1
    assert foundad.test_dataloader.dataset.cls_names == ["carpet", "grid"]
    assert foundad.val_dataloader is None


@pytest.mark.parametrize(
    ("config_name", "max_epochs"),
    [
        ("fre.py", 220),
        ("stfpm.py", 100),
        ("csflow.py", 240),
        ("generalad.py", 160),
        ("inpformer.py", 200),
        ("l2bt.py", 50),
        ("foundad.py", 2000),
        ("patchflow.py", 200),
    ],
)
def test_trainable_config_budgets_match_pinned_sources(config_name, max_epochs):
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / config_name)
    assert cfg.train_cfg.max_epochs == max_epochs


def test_stfpm_config_is_explicit_author_aligned_variant():
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / "stfpm.py")
    assert cfg.model.backbone == "resnet18.tv_in1k"
    assert cfg.model.weight_decay == 1e-4
    assert cfg.optim_wrapper.optimizer.weight_decay == 1e-4
    assert cfg.source_variant.startswith("author-aligned")


def test_inpformer_shipped_protocol_uses_eight_prototypes():
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / "inpformer.py")
    assert cfg.model.inp_num == 8
    assert cfg.train_dataloader.batch_size == 16
    assert cfg.train_dataloader.drop_last is True
    assert cfg.param_scheduler[0].total_iters == (280//16)*200


def test_l2bt_native_training_budget_preserves_declared_port():
    cfg = Config.fromfile(ROOT / "configs" / "anomalib14" / "l2bt.py")
    assert cfg.train_dataloader.batch_size == 4
    assert cfg.train_cfg.max_epochs == 50
    assert cfg.optim_wrapper.optimizer.lr == 1e-4
    assert "224px" in cfg.source_variant


def test_fre_and_csflow_backbone_parameter_flags_are_explicitly_frozen():
    for detector, fake_core, target in [
        (adapters.FREDetector, _FakeFRECore, "FREModel"),
        (adapters.CSFlowDetector, _FakeCSFlowCore, "CsFlowModel"),
    ]:
        core = fake_core()
        core.feature_extractor = nn.Linear(3, 3)
        # Reuse the adapter import injection to inspect actual requires_grad flags.
        from types import SimpleNamespace
        def modules(name, feature):
            if name.endswith(".loss"):
                return SimpleNamespace(CsFlowLoss=_FakeCSFlowLoss)
            return SimpleNamespace(**{target: lambda **kwargs: core})
        with patch.object(adapters, "_require_anomalib_module", side_effect=modules):
            model = detector()
        assert all(not p.requires_grad for p in model.core.feature_extractor.parameters())
