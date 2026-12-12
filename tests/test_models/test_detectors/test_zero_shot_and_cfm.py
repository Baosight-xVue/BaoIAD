"""Contract tests for special Anomalib adapters without heavyweight models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from mmengine import Config
from torch import nn

from baoiad.evaluation.vlm_classification_metric import VLMClassificationMetric
from baoiad.models import detectors
from baoiad.models.detectors import anomalib_core, vlmad
from baoiad.structures import ADDataSample

ROOT = Path(__file__).resolve().parents[3]


class _FakeAnomalyVFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, inputs):
        score = inputs.mean(dim=(1, 2, 3)) * self.weight
        return score, inputs.mean(dim=1, keepdim=True) * self.weight


class _FakeCFM(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.feature_extractors = nn.Linear(1, 1)
        for parameter in self.feature_extractors.parameters():
            parameter.requires_grad = False
        self.xyz_to_rgb_mapper = nn.Conv2d(3, 3, 1)
        self.rgb_to_xyz_mapper = nn.Conv2d(3, 3, 1)

    def mapper_parameters(self):
        return list(self.xyz_to_rgb_mapper.parameters()) + list(self.rgb_to_xyz_mapper.parameters())

    def forward(self, rgb, xyz):
        pred_rgb = self.xyz_to_rgb_mapper(xyz)
        pred_xyz = self.rgb_to_xyz_mapper(rgb)
        if self.training:
            loss_rgb = (pred_rgb - rgb).square().mean()
            loss_xyz = (pred_xyz - xyz).square().mean()
            return {"loss": loss_rgb + loss_xyz, "loss_rgb": loss_rgb, "loss_xyz": loss_xyz}
        anomaly_map = (pred_rgb - rgb).abs().mean(dim=1, keepdim=True)
        return SimpleNamespace(pred_score=anomaly_map.flatten(1).mean(1), anomaly_map=anomaly_map)


def _samples(count: int, image_path: Path | None = None):
    samples = []
    for index in range(count):
        sample = ADDataSample()
        sample.gt_label = index % 2
        if image_path is not None:
            sample.set_metainfo({"img_path": str(image_path)})
        samples.append(sample)
    return samples


def test_anomalyvfm_is_frozen_zero_shot_and_predicts_raw_outputs():
    with patch.object(anomalib_core, "require_core", return_value=_FakeAnomalyVFM):
        model = detectors.AnomalyVFMDetector()
    assert not any(parameter.requires_grad for parameter in model.core.parameters())
    model.train()
    assert not model.core.training
    with pytest.raises(RuntimeError, match="zero-shot"):
        model(torch.ones(2, 3, 4, 4), _samples(2), mode="loss")
    predictions = model(torch.ones(2, 3, 4, 4), _samples(2), mode="predict")
    assert all(hasattr(sample, "pred_score") for sample in predictions)
    assert all(sample.pred_anomaly_map.shape == (1, 4, 4) for sample in predictions)


def test_cfm_requires_rgb_and_real_three_channel_3d_input():
    with patch.object(anomalib_core, "require_core", return_value=_FakeCFM):
        model = detectors.CFMDetector()
    with pytest.raises(TypeError, match="RGB tensor alone"):
        model(torch.randn(2, 3, 4, 4), mode="loss")
    with pytest.raises(KeyError, match="point_cloud"):
        model({"image": torch.randn(2, 3, 4, 4)}, mode="loss")
    with pytest.raises(TypeError, match="CFM 3D input"):
        model({"image": torch.randn(2, 3, 4, 4), "depth_map": torch.randn(2, 1, 4, 4)}, mode="loss")


def test_cfm_native_loss_prediction_and_mapper_only_optimizer():
    with patch.object(anomalib_core, "require_core", return_value=_FakeCFM):
        model = detectors.CFMDetector(lr=3e-4)
    inputs = {"image": torch.randn(2, 3, 4, 4), "point_cloud": torch.randn(2, 3, 2, 2)}
    model.train()
    losses = model(inputs, _samples(2), mode="loss")
    assert set(losses) == {"loss", "loss_rgb", "loss_xyz"}
    parsed, logs = model.parse_losses(losses)
    torch.testing.assert_close(parsed, losses["loss"])
    assert set(logs) == {"loss", "rgb_component", "xyz_component"}
    losses["loss"].backward()
    optimizer = model.configure_optimizers()
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    expected = {id(parameter) for parameter in model.core.mapper_parameters()}
    assert optimized == expected
    assert optimizer.defaults["lr"] == 3e-4
    assert not model.core.feature_extractors.training
    predictions = model(inputs, _samples(2), mode="predict")
    assert all(hasattr(sample, "pred_anomaly_map") for sample in predictions)


def test_vlmad_rejects_paid_remote_and_missing_local_material_before_import(tmp_path):
    with patch.object(anomalib_core, "import_module") as importer:
        with pytest.raises(ValueError, match="paid and remote"):
            detectors.VLMADDetector(backend="openai", model_name="gpt-4o-mini")
        with pytest.raises(ValueError, match="loopback"):
            detectors.VLMADDetector(backend="ollama", endpoint="https://example.com")
        with pytest.raises(FileNotFoundError, match="material is unavailable"):
            detectors.VLMADDetector(
                backend="huggingface-local",
                model_name="llava-hf/llava-v1.6-vicuna-7b-hf",
                model_path=tmp_path / "missing",
            )
    importer.assert_not_called()


def test_vlmad_uses_paths_prompt_references_and_only_categorical_outputs(tmp_path):
    query = tmp_path / "query.png"
    reference = tmp_path / "reference.png"
    query.write_bytes(b"query")
    reference.write_bytes(b"reference")
    model = detectors.VLMADDetector(
        backend="ollama", reference_image_paths=[reference], predict_prompt="ORIGINAL PREDICT"
    )
    seen = {}

    def fake_predict(image_path, prompt):
        seen["image"] = image_path
        seen["prompt"] = prompt
        seen["references"] = list(model.backend.reference_images)
        return "YES: a crack is visible"

    model.backend.predict = fake_predict
    sample = _samples(1, query)[0]
    prediction = model(torch.empty(1), [sample], mode="predict")[0]
    assert int(prediction.pred_label) == 1
    assert prediction.explanation == "YES: a crack is visible"
    assert not hasattr(prediction, "pred_score")
    assert not hasattr(prediction, "pred_anomaly_map")
    assert seen == {
        "image": query.resolve(),
        "prompt": vlmad.VLMPrompt("ORIGINAL PREDICT", vlmad.DEFAULT_VLM_PROMPT.few_shot),
        "references": [reference.resolve()],
    }


def test_vlmad_requires_original_path_and_strict_binary_response(tmp_path):
    query = tmp_path / "query.png"
    query.write_bytes(b"query")
    model = detectors.VLMADDetector(backend="ollama")
    with pytest.raises(ValueError, match="img_path"):
        model(torch.empty(1), _samples(1), mode="predict")
    model.backend.predict = lambda *_: "maybe anomalous"
    with pytest.raises(RuntimeError, match="YES or NO"):
        model(torch.empty(1), _samples(1, query), mode="predict")
    assert model.response_to_label("YES: anomaly") == 1
    assert model.response_to_label(" yes: anomaly") == 1
    assert model.response_to_label("NO: normal") == 0
    assert model.response_to_label(" no: normal") == 0
    for ambiguous in ("Y", "YEAH", "MAYBE", ""):
        with pytest.raises(RuntimeError, match="YES or NO"):
            model.response_to_label(ambiguous)


def test_vlm_metric_is_classification_only():
    metric = VLMClassificationMetric()
    samples = _samples(4)
    for sample, pred in zip(samples, (0, 1, 1, 0), strict=True):
        sample.pred_label = torch.tensor(pred)
    metric.process({}, samples)
    result = metric.compute_metrics(metric.results)
    assert result == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}


@pytest.mark.parametrize(
    ("name", "model_type"),
    [("anomalyvfm", "AnomalyVFMDetector"), ("cfm", "CFMDetector"), ("vlmad", "VLMADDetector")],
)
def test_special_config_requirements(name, model_type):
    cfg = Config.fromfile(ROOT / "configs" / name / f"{name}.py")
    assert cfg.model.type == model_type
    if name == "cfm":
        assert cfg.protocol_gate.no_rgb_only_substitution
        assert cfg.protocol_gate.pointmae_weights_required
    elif name == "anomalyvfm":
        assert cfg.protocol_gate.repository == "MaticFuc/anomalyvfm_radio"
        assert cfg.protocol_gate.partial_downloads_are_not_valid
    else:
        assert cfg.protocol_gate.network_access_forbidden
    assert cfg.randomness.seed == 42
    assert cfg.randomness.deterministic is True


def test_vlmad_formal_config_is_pinned_local_hf_zero_shot():
    cfg = Config.fromfile(ROOT / "configs" / "vlmad" / "vlmad.py")
    assert cfg.model.backend == "huggingface-local"
    assert cfg.model.model_name == "llava-hf/llava-v1.6-vicuna-7b-hf"
    assert cfg.model.model_revision == "c916e6cdcd760b4cecd1dd4907f84ac649f93b23"
    assert cfg.model.reference_image_paths == ()
    assert cfg.model.max_new_tokens == 100
    assert cfg.model.local_device == "cuda"
    assert cfg.protocol_gate.generation == {"max_new_tokens": 100, "do_sample": False}
    assert "differs from upstream" in cfg.protocol_gate.parsing_variant
    assert cfg.protocol_gate.paid_or_remote_api_forbidden is True
    assert cfg.protocol_gate.output_contract.endswith("no pred_score or pixel map")


def test_real_cfm_config_resolves_classic_mmengine_syntax():
    cfg = Config.fromfile(ROOT / "configs" / "cfm" / "cfm_rgbxyz.py")
    assert cfg.model.type == "CFMDetector"
    assert cfg.train_dataloader.dataset.type == "CFMOrganizedRGBXYZDataset"
    assert cfg.model.pointmae_weights == cfg.frozen_assets.pointmae.path
    assert cfg.protocol_gate.no_rgb_or_invented_depth_substitution
    assert cfg.train_dataloader.batch_size == cfg.test_dataloader.batch_size == 1
