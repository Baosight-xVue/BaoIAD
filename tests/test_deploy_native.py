"""Unit tests for the dependency-light native deployment bridge."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pytest

from baoiad.deploy.native import (
    NativeModel,
    _disable_network_pretraining,
    _disable_implicit_pretraining,
    _checkpoint_state_dict,
    _bind_native_device,
    _expand_sources,
    _find_test_pipeline,
    _prediction_dict,
    build_native,
    canonical_method_slug,
    configured_model_type,
)


class _Sample:
    def __init__(self, **fields):
        self._fields = fields
        for key, value in fields.items():
            setattr(self, key, value)

    def all_keys(self):
        return list(self._fields)


class _Pipeline:
    def __init__(self, configs=None):
        self.configs = list(configs or [])

    def __call__(self, data):
        if "img" not in data and "img_path" not in data:
            raise KeyError("image")
        sample = _Sample(gt_label=data["gt_label"])
        return {"inputs": data.get("img", data.get("img_path")), "data_samples": sample}


class _Model:
    def __init__(self):
        self.tensor_call = None

    def __call__(self, inputs, *, data_samples=None, mode=None):
        self.tensor_call = (inputs, data_samples, mode)
        return "tensor-output"

    def test_step(self, batch):
        return [
            _Sample(
                pred_score=np.float32(index + 0.25),
                pred_anomaly_map=np.full((2, 2), index, dtype=np.float32),
                gt_label=item["data_samples"].gt_label,
            )
            for index, item in enumerate(batch)
        ]


class _Torch:
    contexts = []

    @staticmethod
    def no_grad():
        _Torch.contexts.append("no_grad")
        return nullcontext()

    @staticmethod
    def enable_grad():
        _Torch.contexts.append("enable_grad")
        return nullcontext()


def _native(**kwargs):
    return NativeModel(
        model=_Model(),
        cfg={"model": {"type": "Fake"}},
        pipeline=_Pipeline([{"type": "LoadImage"}, {"type": "PackADInputs"}]),
        pipeline_cfg=[{"type": "LoadImage"}, {"type": "PackADInputs"}],
        device="cpu",
        compose_type=_Pipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
        **kwargs,
    )


def test_resolved_pipeline_property_is_defensive_and_distinguishes_contracts():
    import hashlib
    import json

    native = _native()
    original = native.pipeline_cfg
    changed = native.pipeline_cfg
    changed[0]["type"] = "DifferentLoader"
    assert native.pipeline_cfg == original
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    assert digest(native.pipeline_cfg) != digest(changed)


def test_predict_files_batches_and_serializes_all_prediction_fields(tmp_path):
    second = tmp_path / "nested" / "b.png"
    second.parent.mkdir()
    first = tmp_path / "a.jpg"
    ignored = tmp_path / "notes.txt"
    for path in (second, first, ignored):
        path.write_bytes(b"stub")

    outputs = _native().predict(tmp_path, batch_size=2)

    assert [Path(item["img_path"]).name for item in outputs] == ["a.jpg", "b.png"]
    assert outputs[0]["input_id"] == outputs[0]["img_path"]
    assert outputs[0]["pred_score"] == pytest.approx(0.25)
    assert isinstance(outputs[0]["pred_anomaly_map"], np.ndarray)
    assert "gt_label" not in outputs[0]


def test_predict_array_bypasses_only_the_configured_image_loader():
    native = _native()
    image = np.zeros((8, 6, 3), dtype=np.uint8)

    output = native.predict(image)[0]

    assert output["input_id"] == "array:0"
    assert [item["type"] for item in native._array_pipeline.configs] == ["PackADInputs"]


def test_predict_returns_ground_truth_only_when_caller_supplies_it():
    output = _native().predict(
        {"img": np.zeros((4, 4, 3), dtype=np.uint8), "gt_label": 1}
    )[0]

    assert output["gt_label"] == 1


def test_predict_does_not_expose_placeholder_label_for_mask_only_input():
    output = _native().predict(
        {"img": np.zeros((4, 4, 3), dtype=np.uint8), "gt_mask": np.ones((4, 4))}
    )[0]

    assert "gt_label" not in output


def test_predict_tensors_calls_original_predict_mode():
    native = _native()
    samples = [_Sample()]

    result = native.predict_tensors("tensor", samples)

    assert result == "tensor-output"
    assert native.model.tensor_call == ("tensor", samples, "predict")
    assert native.actual_device is None


def test_local_vlmad_device_binding_uses_requested_runtime_without_mutating_cfg():
    source_cfg = {
        "type": "VLMADDetector",
        "backend": "huggingface-local",
        "local_device": "cuda",
    }
    build_cfg = dict(source_cfg)

    actual_device = _bind_native_device(build_cfg, "cuda:1")

    assert actual_device == "cuda:1"
    assert build_cfg["local_device"] == "cuda:1"
    assert source_cfg["local_device"] == "cuda"


def test_ollama_device_is_external_and_not_claimed_as_local_runtime():
    build_cfg = {"type": "baoiad.VLMADDetector", "backend": "ollama"}

    actual_device = _bind_native_device(build_cfg, "cpu")

    assert actual_device is None
    assert "local_device" not in build_cfg


def test_non_vlm_native_device_reports_requested_runtime():
    build_cfg = {"type": "PatchCore"}

    assert _bind_native_device(build_cfg, "cpu") == "cpu"


def test_predict_context_preserves_test_time_gradient_requirement():
    _Torch.contexts.clear()
    native = _native(predict_requires_grad=True)

    native.predict_tensors("tensor")
    native.predict(np.zeros((4, 4, 3), dtype=np.uint8))

    assert _Torch.contexts == ["enable_grad", "enable_grad"]


def test_native_scope_temporarily_overrides_and_restores_foreign_default_scope():
    class FakeDefaultScope:
        active = "foreign"

        @classmethod
        @contextmanager
        def overwrite_default_scope(cls, scope_name):
            previous = cls.active
            cls.active = scope_name
            try:
                yield
            finally:
                cls.active = previous

    class ScopeAwarePipeline(_Pipeline):
        def __init__(self, configs=None):
            assert FakeDefaultScope.active == "baoiad"
            super().__init__(configs)

        def __call__(self, data):
            assert FakeDefaultScope.active == "baoiad"
            return super().__call__(data)

    class ScopeAwareModel(_Model):
        def test_step(self, batch):
            assert FakeDefaultScope.active == "baoiad"
            return super().test_step(batch)

    native = NativeModel(
        model=ScopeAwareModel(),
        cfg={"default_scope": "baoiad"},
        pipeline=_Pipeline(),
        pipeline_cfg=[{"type": "PackADInputs"}],
        device="cpu",
        compose_type=ScopeAwarePipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
        default_scope_type=FakeDefaultScope,
        scope_name="baoiad",
    )

    native.predict(np.zeros((2, 2, 3)))

    assert FakeDefaultScope.active == "foreign"


def test_predict_prepares_inputs_one_bounded_batch_at_a_time():
    events = []

    class EventPipeline(_Pipeline):
        def __call__(self, data):
            events.append("prepare")
            return super().__call__(data)

    class EventModel(_Model):
        def test_step(self, batch):
            events.append("predict")
            return super().test_step(batch)

    native = NativeModel(
        model=EventModel(),
        cfg={},
        pipeline=EventPipeline(),
        pipeline_cfg=[{"type": "PackADInputs"}],
        device="cpu",
        compose_type=EventPipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
    )

    native.predict([np.zeros((2, 2, 3)) for _ in range(5)], batch_size=2)

    assert events == [
        "prepare",
        "prepare",
        "predict",
        "prepare",
        "prepare",
        "predict",
        "prepare",
        "predict",
    ]


def test_predict_runs_full_test_postprocess_before_serializing():
    class DeferredModel(_Model):
        requires_full_test_postprocess = True

        def __init__(self):
            super().__init__()
            self.pending = []

        def test_step(self, batch):
            samples = [_Sample(pred_score=0.0) for _ in batch]
            self.pending.extend(samples)
            return samples

        def score_all(self):
            for index, sample in enumerate(self.pending):
                sample.pred_score = float(index + 1)
            result = self.pending
            self.pending = []
            return result

    native = NativeModel(
        model=DeferredModel(),
        cfg={},
        pipeline=_Pipeline(),
        pipeline_cfg=[{"type": "PackADInputs"}],
        device="cpu",
        compose_type=_Pipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
        bound_cls_name="bottle",
    )

    outputs = native.predict([np.zeros((2, 2, 3)) for _ in range(3)], batch_size=2)

    assert [item["pred_score"] for item in outputs] == [1.0, 2.0, 3.0]


    def broken_score():
        raise ValueError("partial group")

    native.model.score_all = broken_score
    with pytest.raises((ValueError, RuntimeError)):
        native.predict([np.zeros((2, 2, 3))])
    assert native.model.pending
    with pytest.raises(RuntimeError, match="Reload"):
        native.predict([np.zeros((2, 2, 3))])


def test_full_test_postprocess_rejects_mixed_class_groups():
    class DeferredModel(_Model):
        requires_full_test_postprocess = True

        def score_all(self):
            return []

    native = NativeModel(
        model=DeferredModel(),
        cfg={},
        pipeline=_Pipeline(),
        pipeline_cfg=[{"type": "PackADInputs"}],
        device="cpu",
        compose_type=_Pipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
    )
    sources = [
        {"img": np.zeros((2, 2, 3)), "cls_name": "bottle"},
        {"img": np.zeros((2, 2, 3)), "cls_name": "cable"},
    ]

    with pytest.raises(ValueError, match="one explicitly bound class"):
        native.predict(sources)


def test_vlm_prediction_fields_do_not_require_invented_numeric_score():
    result = _prediction_dict(
        _Sample(pred_label="anomalous", explanation="surface crack", gt_label=0),
        {"input_id": "sample"},
    )

    assert result["pred_label"] == "anomalous"
    assert result["explanation"] == "surface crack"
    assert "pred_score" not in result
    assert "gt_label" not in result


@pytest.mark.parametrize(
    ("model_type", "slug"),
    [
        ("baoiad.AnoVLDetector", "anovl"),
        ("ReverseDistillation", "rd"),
        ("SAADetector", "saaplus"),
        ("AnomalyCLIPOfficialDetector", "anomalyclip"),
        ("PaperShapedFREPCADetector", "fre"),
    ],
)
def test_configured_model_identity_maps_to_catalog_slug(model_type, slug):
    cfg = {"model": {"type": model_type}}

    assert configured_model_type(cfg) == model_type.rsplit(".", 1)[-1]
    assert canonical_method_slug(cfg) == slug


def test_predict_requires_explicit_class_when_config_does_not_bind_one():
    native = _native(requires_cls_name=True)

    with pytest.raises(ValueError, match="explicit class identity"):
        native.predict(np.zeros((4, 4, 3), dtype=np.uint8))

    output = native.predict(
        {"img": np.zeros((4, 4, 3), dtype=np.uint8), "cls_name": "bottle"}
    )[0]
    assert output["cls_name"] == "bottle"


def test_paired_rgb_xyz_mapping_preserves_identity_and_pipeline_metadata():
    seen = {}

    class PairedPipeline(_Pipeline):
        def __call__(self, data):
            seen.update(data)
            return super().__call__(data)

    native = NativeModel(
        model=_Model(),
        cfg={},
        pipeline=PairedPipeline(),
        pipeline_cfg=[{"type": "LoadCFMOrganizedRGBXYZ"}],
        device="cpu",
        compose_type=PairedPipeline,
        pseudo_collate=lambda items: items,
        torch_module=_Torch,
        bound_cls_name="bagel",
    )
    output = native.predict(
        {"img_path": "/data/007.png", "xyz_path": "/data/007.tiff"}
    )[0]

    assert output["xyz_path"] == "/data/007.tiff"
    assert output["cls_name"] == "bagel"
    assert seen["sample_stem"] == "007"
    assert seen["defect_type"] == ""
    assert seen["gt_label"] == 0


def test_expand_sources_rejects_missing_paths(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input source not found"):
        _expand_sources(tmp_path / "missing.png")


def test_build_native_requires_exact_config_and_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        build_native(tmp_path / "missing.py", tmp_path / "missing.pth")


def test_dataset_pipeline_overrides_inherited_top_level_test_pipeline():
    inherited = [
        {"type": "LoadImage"},
        {"type": "ResizeAD", "size": 256},
        {"type": "PackADInputs"},
    ]
    resolved = [
        {"type": "LoadImage", "backend": "pil"},
        {"type": "ResizeAD", "size": 256},
        {"type": "CenterCrop", "size": 224},
        {"type": "PackADInputs"},
    ]
    cfg = {
        "test_pipeline": inherited,
        "test_dataloader": {"dataset": {"pipeline": resolved}},
    }

    selected = _find_test_pipeline(cfg)

    assert selected == resolved
    assert selected is not resolved


def test_nested_test_datasets_accept_one_identical_resolved_pipeline():
    pipeline = [{"type": "LoadImage"}, {"type": "PackADInputs"}]
    cfg = {
        "test_pipeline": [{"type": "WrongFallback"}],
        "test_dataloader": [
            {
                "dataset": {
                    "type": "ConcatDataset",
                    "datasets": [
                        {"pipeline": pipeline},
                        {"dataset": {"pipeline": pipeline}},
                    ],
                }
            },
            {"dataset": {"pipeline": pipeline}},
        ],
    }

    assert _find_test_pipeline(cfg) == pipeline


def test_heterogeneous_or_partially_missing_test_dataset_pipelines_are_rejected():
    first = [{"type": "ResizeAD", "size": 256}]
    second = [{"type": "ResizeAD", "size": 224}]

    with pytest.raises(RuntimeError, match="heterogeneous pipelines"):
        _find_test_pipeline({
            "test_dataloader": [
                {"dataset": {"pipeline": first}},
                {"dataset": {"pipeline": second}},
            ]
        })
    with pytest.raises(RuntimeError, match="some configured datasets"):
        _find_test_pipeline({
            "test_pipeline": first,
            "test_dataloader": {
                "dataset": {
                    "datasets": [
                        {"pipeline": first},
                        {"type": "DatasetWithoutPipeline"},
                    ]
                }
            },
        })


def test_top_level_test_pipeline_is_fallback_when_dataset_has_none():
    pipeline = [{"type": "LoadImage"}, {"type": "PackADInputs"}]
    cfg = {
        "test_pipeline": pipeline,
        "test_dataloader": {"dataset": {"type": "DatasetWithoutPipeline"}},
    }

    assert _find_test_pipeline(cfg) == pipeline


def test_real_resolved_configs_prefer_method_specific_dataset_pipeline():
    mmengine_config = pytest.importorskip("mmengine.config")
    root = Path(__file__).resolve().parents[1]

    for name in ("mhpatchcore.py", "fre_pca.py"):
        cfg = mmengine_config.Config.fromfile(
            root / "configs" / name.split(".")[0].split("_")[0] / name,
            import_custom_modules=False,
        )

        selected = _find_test_pipeline(cfg)

        assert selected == list(cfg.test_dataloader.dataset.pipeline)
        assert selected != list(cfg.test_pipeline)


def test_build_native_merges_custom_import_override_before_import(
    tmp_path, monkeypatch
):
    import baoiad
    import baoiad.checkpoint as checkpoint_module
    import baoiad.config as config_module
    import baoiad.registry as registry_module
    import mmengine.config as mmengine_config
    import mmengine.dataset as mmengine_dataset
    import mmengine.registry as mmengine_registry
    import mmengine.utils as mmengine_utils

    events = []
    replacement_imports = {
        "imports": ["deployment.registration"],
        "allow_failed_imports": False,
    }

    class FakeConfig(dict):
        @classmethod
        def fromfile(cls, path, **kwargs):
            events.append(("fromfile", path, dict(kwargs)))
            return cls({
                "custom_imports": {
                    "imports": ["training.only_hook"],
                    "allow_failed_imports": False,
                },
                "model": {"type": "FakeModel"},
                "test_pipeline": [{"type": "FakeTransform"}],
            })

        @property
        def model(self):
            return self["model"]

        def merge_from_dict(self, options):
            events.append(("merge", dict(options)))
            self.update(options)

    class FakeDefaultScope:
        @staticmethod
        def overwrite_default_scope(scope_name):
            events.append(("scope", scope_name))
            return nullcontext()

    class FakeModel:
        def load_state_dict(self, state, *, strict):
            assert state == {}
            assert strict is True

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    class FakeRegistry:
        @staticmethod
        def get(_module_type):
            return None

        @staticmethod
        def build(config):
            assert config == {"type": "FakeModel"}
            return FakeModel()

    def fake_import_modules_from_strings(**custom_imports):
        events.append(("import", custom_imports))

    config = tmp_path / "config.py"
    checkpoint = tmp_path / "checkpoint.pth"
    config.write_text("custom_imports = dict(imports=['training.only_hook'])\n")
    checkpoint.write_bytes(b"checkpoint")

    monkeypatch.setattr(mmengine_config, "Config", FakeConfig)
    monkeypatch.setattr(
        mmengine_dataset, "Compose", lambda pipeline: _Pipeline(pipeline)
    )
    monkeypatch.setattr(mmengine_dataset, "pseudo_collate", lambda items: items)
    monkeypatch.setattr(mmengine_registry, "DefaultScope", FakeDefaultScope)
    monkeypatch.setattr(
        mmengine_utils,
        "import_modules_from_strings",
        fake_import_modules_from_strings,
    )
    monkeypatch.setattr(
        baoiad,
        "register_all_modules",
        lambda: events.append(("register",)),
    )
    monkeypatch.setattr(
        checkpoint_module,
        "checkpoint_loading_policy",
        lambda _trusted: nullcontext(),
    )
    monkeypatch.setattr(
        checkpoint_module,
        "load_checkpoint",
        lambda *_args, **_kwargs: {"state_dict": {}},
    )
    monkeypatch.setattr(
        config_module,
        "apply_data_root_overrides",
        lambda _cfg: events.append(("data_roots",)),
    )
    monkeypatch.setattr(registry_module, "MODELS", FakeRegistry)

    native = build_native(
        config,
        checkpoint,
        cfg_options={"custom_imports": replacement_imports},
    )

    assert native.cfg["custom_imports"] == replacement_imports
    assert events[0] == (
        "fromfile",
        str(config.resolve()),
        {"import_custom_modules": False},
    )
    assert events.index(("merge", {"custom_imports": replacement_imports})) < events.index(
        ("import", replacement_imports)
    )
    assert not any("training.only_hook" in repr(event) for event in events if event[0] == "import")


def test_checkpoint_state_dict_accepts_bao_training_model_payload():
    tensor = object()

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return value is tensor

    state = OrderedDict([("teacher.stem.weight", tensor)])
    state._metadata = {"": {"version": 1}}
    payload = {"model": state, "optimizer": {"state": {}}}

    selected = _checkpoint_state_dict(payload, FakeTorch)

    assert selected is state
    assert selected._metadata == {"": {"version": 1}}


def test_checkpoint_state_dict_preserves_pytorch_extra_state_and_metadata():
    tensor = object()

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return value is tensor

    state = OrderedDict([
        ("memory_bank", tensor),
        ("_extra_state", {"lifecycle_version": 1}),
        ("nested._extra_state", ("fitted", 2)),
    ])
    state._metadata = {"": {"version": 1}, "nested": {"version": 1}}

    selected = _checkpoint_state_dict({"state_dict": state}, FakeTorch)

    assert selected is state
    assert selected["_extra_state"] == {"lifecycle_version": 1}
    assert selected["nested._extra_state"] == ("fitted", 2)
    assert selected._metadata == {
        "": {"version": 1},
        "nested": {"version": 1},
    }


def test_checkpoint_extra_state_strictly_restores_real_module_lifecycle():
    import torch

    class LifecycleModule(torch.nn.Module):
        def __init__(self, lifecycle_version):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.lifecycle_version = lifecycle_version

        def get_extra_state(self):
            return {"lifecycle_version": self.lifecycle_version}

        def set_extra_state(self, state):
            if set(state) != {"lifecycle_version"}:
                raise ValueError("invalid lifecycle state")
            self.lifecycle_version = int(state["lifecycle_version"])

    source = LifecycleModule(lifecycle_version=1)
    target = LifecycleModule(lifecycle_version=0)
    selected = _checkpoint_state_dict({"state_dict": source.state_dict()}, torch)

    result = target.load_state_dict(selected, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert target.lifecycle_version == 1


def test_checkpoint_state_dict_rejects_nonstring_and_undeclared_nontensor_state():
    tensor = object()

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return value is tensor

    with pytest.raises(TypeError, match="not a tensor state dict"):
        _checkpoint_state_dict(
            {"state_dict": {"weight": tensor, "lifecycle": {"version": 1}}},
            FakeTorch,
        )
    with pytest.raises(TypeError, match="not a tensor state dict"):
        _checkpoint_state_dict(
            {"state_dict": {1: tensor}},
            FakeTorch,
        )


def test_checkpoint_state_dict_supports_standard_and_raw_tensor_mappings():
    tensor = object()

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return value is tensor

    state = OrderedDict([("layer.weight", tensor)])

    assert _checkpoint_state_dict({"state_dict": state}, FakeTorch) is state
    assert _checkpoint_state_dict(state, FakeTorch) is state


def test_checkpoint_state_dict_accepts_only_explicitly_wrapped_empty_state():
    class FakeTorch:
        @staticmethod
        def is_tensor(_value):
            return False

    state = OrderedDict()

    assert _checkpoint_state_dict({"state_dict": state}, FakeTorch) is state
    with pytest.raises(KeyError, match="supported model state"):
        _checkpoint_state_dict(state, FakeTorch)


def test_checkpoint_state_dict_rejects_training_payload_without_tensor_model():
    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return False

    with pytest.raises(TypeError, match="not a tensor state dict"):
        _checkpoint_state_dict({"model": {"epoch": 2}}, FakeTorch)

    with pytest.raises(KeyError, match="supported model state"):
        _checkpoint_state_dict({"optimizer": {"state": {}}}, FakeTorch)


def test_constructor_download_flags_are_disabled_without_removing_local_weights():
    config = {
        "pretrained": True,
        "backbone": {
            "pretrained": "https://example.invalid/model.pth",
            "pre_trained": True,
            "weights": "DEFAULT",
            "local": {"weights": Path("/weights/local.safetensors")},
            "reference_pretrained": "openai",
            "init_cfg": {"type": "Pretrained", "checkpoint": "/weights/local.pth"},
            "nested": {"pretrained": "openai"},
        },
    }

    _disable_network_pretraining(config)

    assert config["pretrained"] is False
    assert config["backbone"]["pretrained"] is None
    assert config["backbone"]["pre_trained"] is False
    assert config["backbone"]["weights"] is None
    assert config["backbone"]["local"]["weights"] == Path(
        "/weights/local.safetensors"
    )
    assert config["backbone"]["reference_pretrained"] == "openai"
    assert config["backbone"]["nested"]["pretrained"] is None
    assert config["backbone"]["init_cfg"]["checkpoint"] == "/weights/local.pth"


def test_omitted_constructor_pretraining_defaults_are_disabled_recursively():
    class DefaultedBackbone:
        def __init__(
            self,
            pre_trained=True,
            weights="DEFAULT",
            pretrained=None,
        ):
            pass

    class FakeRegistry:
        @staticmethod
        def get(module_type):
            if module_type == "DefaultedBackbone":
                return DefaultedBackbone
            return None

    class FakeDefaultScope:
        @staticmethod
        def overwrite_default_scope(_scope_name):
            return nullcontext()

    config = {
        "type": "OuterDetector",
        "backbone": {"type": "DefaultedBackbone"},
    }

    _disable_implicit_pretraining(
        config,
        FakeRegistry,
        FakeDefaultScope,
        "baoiad",
    )

    assert config["backbone"]["pre_trained"] is False
    assert config["backbone"]["weights"] is None
    assert "pretrained" not in config["backbone"]


@pytest.mark.parametrize("by_path", [True, False])
@pytest.mark.parametrize("deferred", [True, False])
def test_native_reorders_identified_predictions(by_path, deferred):
    class Model:
        requires_full_test_postprocess = deferred

        def test_step(self, batch):
            return [_Sample(pred_score=0.) for _ in batch] if deferred else self.score_all()

        def score_all(self):
            if by_path:
                return [_Sample(img_path="./b.png", pred_score=1.), _Sample(img_path="a.png", pred_score=2.)]
            return [dict(input_id="b", pred_score=1.), dict(input_id="a", pred_score=2.)]

    native = _native(bound_cls_name="bottle")
    native.model = Model()
    inputs = [dict(img_path="a.png", input_id="a"), dict(img_path="b.png", input_id="b")]
    outputs = native.predict(inputs, batch_size=2)
    assert [(row["input_id"], row["pred_score"]) for row in outputs] == [("a", 2.), ("b", 1.)]


@pytest.mark.parametrize("bad", [
    {"input_id": "b"},
    {"input_id": "a", "img_path": "b.png"},
    {"img_path": "b.png"},
])
def test_native_does_not_replace_conflicting_identity(bad):
    with pytest.raises(ValueError, match="input_id|img_path"):
        _prediction_dict(dict(pred_score=0., **bad), {"input_id": "a", "img_path": "a.png"})


def test_native_rejects_duplicate_prediction_ids():
    native = _native()
    native.model.test_step = lambda batch: [dict(input_id="a", pred_score=0.) for _ in batch]
    inputs = [dict(img_path="a.png", input_id="a"), dict(img_path="b.png", input_id="b")]
    with pytest.raises(ValueError, match="input_id"):
        native.predict(inputs, batch_size=2)


def test_native_carries_visit_ids_through_packed_samples():
    from baoiad.structures import ADDataSample

    native = _native()
    native.pipeline = lambda data: {
        "inputs": data["gt_label"],
        "data_samples": ADDataSample(metainfo={"img_path": data["img_path"]}),
    }

    def predict(batch):
        for entry in batch:
            entry["data_samples"].pred_score = entry["inputs"]
        return [entry["data_samples"] for entry in reversed(batch)]

    native.model.test_step = predict
    visits = [dict(img_path="a.png", input_id=f"visit:{i}", gt_label=i) for i in range(2)]
    rows = native.predict(visits, batch_size=2)
    assert [(r["input_id"], r["pred_score"]) for r in rows] == [("visit:0", 0), ("visit:1", 1)]


@pytest.mark.parametrize("tensor", [False, True])
def test_grouped_maps_survive_cross_batch_buffer_reuse(tensor):
    import torch

    class Group:
        requires_full_test_postprocess = True

        def __init__(self):
            self.buffer = torch.zeros(1, 1) if tensor else np.zeros((1, 1))
            self.rows = []

        def test_step(self, batch):
            self.buffer[...] = len(self.rows) + 1
            data = dict(pred_score=0., pred_anomaly_map=self.buffer)
            row = _Sample(**data) if tensor else data
            self.rows.append(row)
            return [row]

        def score_all(self):
            for item in self.rows:
                if tensor:
                    item.pred_score = 3.
                else:
                    item["pred_score"] = 3.

    native = _native(bound_cls_name="bottle")
    native.model = Group()
    rows = native.predict([{"img_path": "a.png"}, {"img_path": "b.png"}], batch_size=1)
    assert [item["pred_score"] for item in rows] == [3., 3.]
    assert [item["pred_anomaly_map"].item() for item in rows] == [1., 2.]


def test_grouped_model_must_return_distinct_samples():
    native = _native(bound_cls_name="bottle")
    native.model.requires_full_test_postprocess = True
    native.model.score_all = lambda: None
    sample = _Sample(pred_score=0.)
    native.model.test_step = lambda batch: [sample]
    with pytest.raises(ValueError, match="reused"):
        native.predict([{"img_path": "a.png"}, {"img_path": "b.png"}], batch_size=1)
