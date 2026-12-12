"""Deployment graph contracts that do not require accelerator SDKs."""

from __future__ import annotations

import os
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from baoiad.deploy.backends import (  # noqa: E402
    BackendConfigurationError,
    BackendUnavailableError,
    load_graph,
    require_backend_module,
)
from baoiad.deploy import graph as graph_module  # noqa: E402
from baoiad.deploy.graph import (  # noqa: E402
    TensorTreeWrapper,
    export_graph,
    flatten_tensors,
    unflatten_tensors,
)


pytestmark = pytest.mark.offline


def test_tensor_tree_round_trip_preserves_supported_containers() -> None:
    Pair = namedtuple("Pair", ["score", "features"])
    value = {
        "primary": Pair(torch.tensor([1.0]), [torch.tensor([2.0])]),
        "aux": (torch.tensor([3.0]),),
    }

    leaves, tree = flatten_tensors(value)
    restored = unflatten_tensors(leaves, tree)

    assert [leaf.item() for leaf in leaves] == [1.0, 2.0, 3.0]
    assert list(restored) == ["primary", "aux"]
    assert type(restored["primary"]).__name__ == "Pair"
    assert restored["primary"]._fields == ("score", "features")
    assert torch.equal(restored["primary"].features[0], value["primary"].features[0])


@pytest.mark.parametrize("bad", [{1: torch.tensor(1)}, {"x": 1.0}, None])
def test_tensor_tree_rejects_non_tensor_boundaries(bad) -> None:
    with pytest.raises(TypeError, match="Tensor|mapping keys"):
        flatten_tensors(bad)


def test_unflatten_rejects_leaf_count_mismatch() -> None:
    tree = {"kind": "tuple", "children": [{"kind": "tensor"}]}
    with pytest.raises(ValueError, match="Fewer"):
        unflatten_tensors([], tree)
    with pytest.raises(ValueError, match="More"):
        unflatten_tensors([torch.tensor(1), torch.tensor(2)], tree)


def test_wrapper_freezes_output_structure() -> None:
    class Switching(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nested = False

        def forward(self, value):
            return (value + 1, (value + 2,)) if self.nested else (value + 1, value + 2)

    module = Switching()
    wrapper = TensorTreeWrapper(module)
    wrapper.capture_tree(torch.zeros(1))
    assert len(wrapper(torch.zeros(1))) == 2
    module.nested = True
    with pytest.raises(RuntimeError, match="structure changed"):
        wrapper(torch.zeros(1))


def test_torchscript_export_reloads_with_ordered_outputs(tmp_path: Path) -> None:
    class Split(torch.nn.Module):
        def forward(self, value):
            return {"score": value.mean(dim=1), "map": value.square()}

    source = Split().train()
    example = torch.arange(6, dtype=torch.float32).reshape(1, 6)
    metadata = export_graph(source, example, tmp_path, format="torchscript")
    assert source.training
    assert metadata["artifact"] == "graph.torchscript"
    runtime = load_graph(metadata, tmp_path, "cpu")
    score, anomaly_map = runtime((example + 2).numpy())
    np.testing.assert_array_equal(score, (example + 2).mean(dim=1).numpy())
    np.testing.assert_array_equal(anomaly_map, (example + 2).square().numpy())
    with pytest.raises(BackendConfigurationError, match="input shape"):
        runtime(example.repeat(2, 1).numpy())
    with pytest.raises(BackendConfigurationError, match="fixed batch"):
        export_graph(source, example, tmp_path, format="torchscript", dynamic_batch=True)


def test_real_paddle_reloads_ordered_graph_and_default_pooling(tmp_path: Path) -> None:
    pytest.importorskip("paddle.inference")
    pytest.importorskip("x2paddle.convert")
    pytest.importorskip("onnx")

    class SplitPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(2, 2)
            self.projection = nn.Conv2d(1, 1, 1, bias=False)
            nn.init.ones_(self.projection.weight)

        def forward(self, value):
            value = self.pool(self.projection(value))
            return value + 1, value + 3

    source = SplitPool().eval()
    example = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    metadata = export_graph(source, example, tmp_path, "paddle")
    assert metadata["paddle_unit_maxpool_lowerings"]
    execute = load_graph(metadata, tmp_path, "cpu")
    with torch.no_grad():
        expected = source(example + 5)
    for actual, value in zip(execute((example + 5).numpy()), expected, strict=True):
        np.testing.assert_array_equal(actual, value.numpy())
    with pytest.raises(BackendConfigurationError, match="requires CPU"):
        load_graph(metadata, tmp_path, "cuda:0")


def test_export_uses_eval_copy_without_mutating_source(tmp_path: Path) -> None:
    class TracksTraining(nn.Module):
        def forward(self, value):
            factor = 2 if self.training else 1
            return value * factor

    source = TracksTraining().train()
    observed = {}

    def fake_onnx_export(module, inputs, path, **kwargs):
        observed["wrapper_training"] = module.training
        observed["component_training"] = module.module.training
        observed["dynamo"] = kwargs["dynamo"]
        Path(path).write_bytes(b"fake onnx")

    with (
        patch("baoiad.deploy.graph.require_backend_module"),
        patch("baoiad.deploy.graph.torch.onnx.export", side_effect=fake_onnx_export),
    ):
        metadata = export_graph(source, torch.ones(1), tmp_path, "onnx")

    assert source.training is True
    assert observed == {
        "wrapper_training": False,
        "component_training": False,
        "dynamo": False,
    }
    assert metadata["output_names"] == ["output_0"]


def test_fp32_export_preserves_integer_token_input_dtype(tmp_path: Path) -> None:
    source = nn.Embedding(8, 4)
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.int64)

    def fake_onnx_export(module, inputs, path, **kwargs):
        assert inputs.dtype == torch.int64
        assert module(inputs)[0].dtype == torch.float32
        Path(path).write_bytes(b"fake onnx")

    with (
        patch("baoiad.deploy.graph.require_backend_module"),
        patch("baoiad.deploy.graph.torch.onnx.export", side_effect=fake_onnx_export),
    ):
        metadata = export_graph(
            source, tokens, tmp_path, "onnx", precision="fp32"
        )

    assert metadata["input_dtype"] == "int64"


def test_export_rejects_int8_and_gradient_capture_before_sdk_import(tmp_path: Path) -> None:
    module = nn.Identity()
    with pytest.raises(BackendConfigurationError, match="calibration"):
        export_graph(module, torch.zeros(1), tmp_path, "onnx", precision="int8")
    with pytest.raises(BackendConfigurationError, match="adaptation gradients"):
        export_graph(
            module,
            torch.zeros(1, requires_grad=True),
            tmp_path,
            "onnx",
        )


def test_optional_backend_import_has_actionable_error() -> None:
    with patch(
        "baoiad.deploy.backends.importlib.import_module",
        side_effect=ImportError("missing"),
    ):
        with pytest.raises(BackendUnavailableError, match="target hardware runtime"):
            require_backend_module("some_runtime", feature="Example inference")


def test_load_graph_rejects_artifact_path_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.onnx"
    outside.write_bytes(b"not a graph")
    metadata = {
        "format": "onnx",
        "artifact": "../outside.onnx",
        "input_names": ["input"],
        "output_names": ["output_0"],
    }
    with pytest.raises(BackendConfigurationError, match="escapes"):
        load_graph(metadata, tmp_path, "cpu")


def test_onnx_runtime_uses_only_explicit_requested_provider(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.onnx"
    artifact.write_bytes(b"fake")
    calls = {}

    class FakeOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

        def add_session_config_entry(self, key, value):
            calls["config"] = (key, value)

    class FakeSession:
        def __init__(self, path, *, sess_options, providers):
            calls.update(path=path, providers=providers, options=sess_options)

        def disable_fallback(self):
            calls["fallback_disabled"] = True

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_provider_options(self):
            return {
                "CUDAExecutionProvider": {
                    "device_id": "2",
                    "use_tf32": "0",
                }
            }

        def run(self, output_names, feeds):
            calls.update(outputs=output_names, feeds=feeds)
            return [feeds["input"] + 1]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        SessionOptions=FakeOptions,
        InferenceSession=FakeSession,
    )
    metadata = {
        "format": "onnx",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with (
        patch.dict(os.environ, {"OMP_NUM_THREADS": "2"}),
        patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ort),
    ):
        infer = load_graph(metadata, tmp_path, "cuda:2")
        result = infer(np.array([2.0], dtype=np.float32))

    assert calls["providers"] == [
        ("CUDAExecutionProvider", {"device_id": "2", "use_tf32": "0"})
    ]
    assert calls["config"] == ("session.disable_cpu_ep_fallback", "1")
    assert calls["fallback_disabled"] is True
    assert infer.runtime_info == {
        "backend": "onnxruntime",
        "requested_device": "cuda:2",
        "requested_provider": "CUDAExecutionProvider",
        "requested_provider_options": {"device_id": "2", "use_tf32": "0"},
        "active_providers": ["CUDAExecutionProvider"],
        "active_provider_options": {
            "CUDAExecutionProvider": {"device_id": "2", "use_tf32": "0"}
        },
        "cpu_fallback_disabled": True,
        "fp32_arithmetic": "tf32_disabled",
        "requested_thread_budget": 2,
        "session_intra_op_num_threads": 2,
        "session_inter_op_num_threads": 1,
    }
    np.testing.assert_array_equal(result[0], np.array([3.0], dtype=np.float32))


def test_onnx_runtime_refuses_cuda_tf32_provider_fallback(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.onnx"
    artifact.write_bytes(b"fake")

    class FakeOptions:
        def add_session_config_entry(self, key, value):
            pass

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_provider_options(self):
            return {"CUDAExecutionProvider": {"use_tf32": "1"}}

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider"],
        SessionOptions=FakeOptions,
        InferenceSession=FakeSession,
    )
    metadata = {
        "format": "onnx",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with patch(
        "baoiad.deploy.backends.require_backend_module", return_value=fake_ort
    ):
        with pytest.raises(BackendUnavailableError, match="use_tf32=0"):
            load_graph(metadata, tmp_path, "cuda")


def test_tensorrt_fp32_builder_explicitly_clears_tf32(tmp_path: Path) -> None:
    calls = {}

    class FakeCudaContext:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            calls["active_device"] = str(self.device)

        def __exit__(self, *exc):
            calls["device_released"] = True

    class FakeConfig:
        def set_memory_pool_limit(self, pool, size):
            calls["workspace"] = (pool, size)

        def clear_flag(self, flag):
            calls["cleared"] = flag

    class FakeBuilder:
        platform_has_fast_fp16 = True

        def __init__(self, logger):
            self.config = FakeConfig()

        def create_network(self, flags):
            return "network"

        def create_builder_config(self):
            return self.config

        def build_serialized_network(self, network, config):
            return b"engine"

    class FakeParser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse(self, payload):
            return True

    class FakeLogger:
        WARNING = 1

        def __init__(self, level):
            pass

    fake_trt = SimpleNamespace(
        Logger=FakeLogger,
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        BuilderFlag=SimpleNamespace(FP16="fp16", TF32="tf32"),
        MemoryPoolType=SimpleNamespace(WORKSPACE="workspace"),
    )

    def fake_export_onnx(wrapper, example, path, output_names, dynamic_batch):
        calls["onnx_device"] = calls.get("active_device")
        path.write_bytes(b"onnx")

    with (
        patch("baoiad.deploy.graph.torch.cuda.is_available", return_value=True),
        patch(
            "baoiad.deploy.graph.torch.cuda.device",
            side_effect=FakeCudaContext,
        ),
        patch("baoiad.deploy.graph.require_backend_module", return_value=fake_trt),
        patch("baoiad.deploy.graph._export_onnx", side_effect=fake_export_onnx),
    ):
        metadata = graph_module._export_tensorrt(
            nn.Identity(),
            SimpleNamespace(device=torch.device("cuda:1")),
            tmp_path,
            ["output_0"],
            False,
            "fp32",
            {"precision": "fp32"},
        )

    assert calls["cleared"] == "tf32"
    assert calls["active_device"] == "cuda:1"
    assert calls["onnx_device"] == "cuda:1"
    assert calls["device_released"] is True
    assert metadata["build_device"] == "cuda:1"
    assert metadata["fp32_arithmetic"] == "tf32_disabled"


def test_tensorrt_export_rejects_cpu_example_before_sdk_import(tmp_path: Path) -> None:
    with patch(
        "baoiad.deploy.graph.require_backend_module",
        side_effect=AssertionError("TensorRT SDK must not be imported"),
    ):
        with pytest.raises(BackendConfigurationError, match="CUDA example tensor"):
            graph_module._export_tensorrt(
                nn.Identity(), torch.ones(1), tmp_path, ["output_0"],
                False, "fp32", {"precision": "fp32"},
            )


def test_tensorrt_runtime_deserializes_on_requested_cuda_device(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "graph.engine"
    artifact.write_bytes(b"engine")
    calls = {"active": None}

    class FakeCudaContext:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            calls["active"] = self.index
            calls.setdefault("entered", []).append(self.index)

        def __exit__(self, *exc):
            calls["active"] = None

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            device=FakeCudaContext,
        )
    )

    class FakeEngine:
        def create_execution_context(self):
            calls["context_device"] = calls["active"]
            return object()

    class FakeRuntime:
        def __init__(self, logger):
            calls["runtime_device"] = calls["active"]

        def deserialize_cuda_engine(self, payload):
            calls["deserialize_device"] = calls["active"]
            return FakeEngine()

    class FakeLogger:
        WARNING = 1

        def __init__(self, level):
            pass

    fake_trt = SimpleNamespace(Logger=FakeLogger, Runtime=FakeRuntime)
    metadata = {
        "format": "tensorrt",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with patch(
        "baoiad.deploy.backends.require_backend_module",
        side_effect=[fake_torch, fake_trt],
    ):
        load_graph(metadata, tmp_path, "cuda:1")

    assert calls["entered"] == [1]
    assert calls["runtime_device"] == 1
    assert calls["deserialize_device"] == 1
    assert calls["context_device"] == 1


def test_tensorrt_runtime_rejects_implicit_cuda_device_before_import(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "graph.engine"
    artifact.write_bytes(b"engine")
    metadata = {
        "format": "tensorrt",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with patch(
        "baoiad.deploy.backends.require_backend_module",
        side_effect=AssertionError("backend SDK must not be imported"),
    ):
        with pytest.raises(BackendConfigurationError, match="explicit device"):
            load_graph(metadata, tmp_path, "cuda")


def test_openvino_sets_and_verifies_explicit_precision_hint(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.xml"
    artifact.write_text("fake")
    calls = {}

    class FakeCompiled:
        def get_property(self, name):
            return {
                "INFERENCE_PRECISION_HINT": "f32",
                "INFERENCE_NUM_THREADS": 2,
                "EXECUTION_DEVICES": ["CPU"],
            }[name]

        def output(self, name):
            return name

        def __call__(self, feeds):
            return {"output_0": feeds["input"] + 1}

    class FakeCore:
        available_devices = ["CPU"]

        def read_model(self, path):
            calls["read"] = path
            return "model"

        def compile_model(self, model, device, properties):
            calls["compile"] = (model, device, properties)
            return FakeCompiled()

    fake_ov = SimpleNamespace(Core=FakeCore)
    metadata = {
        "format": "openvino",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with (
        patch.dict(os.environ, {"OMP_NUM_THREADS": "2"}),
        patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ov),
    ):
        infer = load_graph(metadata, tmp_path, "cpu")
        result = infer(np.array([2.0], dtype=np.float32))

    assert calls["compile"] == (
        "model",
        "CPU",
        {
            "INFERENCE_PRECISION_HINT": "f32",
            "INFERENCE_NUM_THREADS": 2,
        },
    )
    assert infer.runtime_info["active_inference_precision_hint"] == "f32"
    assert infer.runtime_info["active_inference_num_threads"] == 2
    assert infer.runtime_info["execution_devices"] == ["CPU"]
    np.testing.assert_array_equal(result[0], np.array([3.0], dtype=np.float32))


def test_openvino_refuses_implicit_precision_fallback(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.xml"
    artifact.write_text("fake")

    class FakeCompiled:
        def get_property(self, name):
            return "bf16"

    class FakeCore:
        available_devices = ["CPU"]

        def read_model(self, path):
            return "model"

        def compile_model(self, model, device, properties):
            return FakeCompiled()

    fake_ov = SimpleNamespace(Core=FakeCore)
    metadata = {
        "format": "openvino",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp32",
    }
    with patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ov):
        with pytest.raises(BackendUnavailableError, match="implicit precision fallback"):
            load_graph(metadata, tmp_path, "cpu")


def test_openvino_does_not_apply_cpu_thread_property_to_gpu(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.xml"
    artifact.write_text("fake")
    calls = {}

    class FakeCompiled:
        def get_property(self, name):
            if name == "INFERENCE_PRECISION_HINT":
                return "f16"
            raise RuntimeError("property unavailable")

    class FakeCore:
        available_devices = ["GPU"]

        def read_model(self, path):
            return "model"

        def compile_model(self, model, device, properties):
            calls["compile"] = (model, device, properties)
            return FakeCompiled()

    metadata = {
        "format": "openvino",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "precision": "fp16",
    }
    with (
        patch.dict(os.environ, {"OMP_NUM_THREADS": "2"}),
        patch(
            "baoiad.deploy.backends.require_backend_module",
            return_value=SimpleNamespace(Core=FakeCore),
        ),
    ):
        infer = load_graph(metadata, tmp_path, "gpu")

    assert calls["compile"] == (
        "model",
        "GPU",
        {"INFERENCE_PRECISION_HINT": "f16"},
    )
    assert infer.runtime_info["requested_thread_budget"] == 2
    assert infer.runtime_info["active_inference_num_threads"] is None


@pytest.mark.parametrize("value", ["", "0", "-1", "2.5", "many"])
def test_runtime_rejects_invalid_explicit_thread_budget(
    tmp_path: Path, value: str
) -> None:
    artifact = tmp_path / "graph.onnx"
    artifact.write_bytes(b"fake")
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=SimpleNamespace,
    )
    metadata = {
        "format": "onnx",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
    }
    with (
        patch.dict(os.environ, {"OMP_NUM_THREADS": value}),
        patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ort),
        pytest.raises(BackendConfigurationError, match="positive integer"),
    ):
        load_graph(metadata, tmp_path, "cpu")


def test_onnx_runtime_refuses_unavailable_requested_provider(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.onnx"
    artifact.write_bytes(b"fake")
    fake_ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    metadata = {
        "format": "onnx",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
    }
    with patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ort):
        with pytest.raises(BackendUnavailableError, match="CUDAExecutionProvider"):
            load_graph(metadata, tmp_path, "cuda")


def test_runtime_validates_declared_dtype_and_dynamic_shape(tmp_path: Path) -> None:
    artifact = tmp_path / "graph.onnx"
    artifact.write_bytes(b"fake")

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, output_names, feeds):
            return [feeds["input"]]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=SimpleNamespace,
        InferenceSession=FakeSession,
    )
    metadata = {
        "format": "onnx",
        "artifact": artifact.name,
        "input_names": ["input"],
        "output_names": ["output_0"],
        "input_dtype": "float16",
        "input_shape": [1, 3, 8, 8],
        "dynamic_batch": True,
    }
    with patch("baoiad.deploy.backends.require_backend_module", return_value=fake_ort):
        infer = load_graph(metadata, tmp_path, "cpu")
    with pytest.raises(BackendConfigurationError, match="expects input dtype"):
        infer(np.zeros((2, 3, 8, 8), dtype=np.float32))
    with pytest.raises(BackendConfigurationError, match="dynamic-batch input shape"):
        infer(np.zeros((2, 3, 9, 8), dtype=np.float16))
    result = infer(np.zeros((2, 3, 8, 8), dtype=np.float16))
    assert result[0].shape == (2, 3, 8, 8)


def test_real_tiny_onnx_lifecycle_when_optional_sdks_are_installed(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    class Tiny(nn.Module):
        def forward(self, value):
            return {"sum": value + 1, "scaled": (value * 2,)}

    sample = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    metadata = export_graph(Tiny(), sample, tmp_path, "onnx", dynamic_batch=True)
    infer = load_graph(metadata, tmp_path, "cpu")
    outputs = infer(sample.numpy())

    assert metadata["execution_scope"] == "component_graph"
    assert metadata["preserves_native_downstream"] is True
    assert metadata["input_names"] == ["input"]
    assert metadata["output_names"] == ["output_0", "output_1"]
    restored = unflatten_tensors(outputs, metadata["output_tree"])
    np.testing.assert_allclose(restored["sum"], sample.numpy() + 1)
    np.testing.assert_allclose(restored["scaled"][0], sample.numpy() * 2)


def test_real_tiny_openvino_lifecycle_when_optional_sdks_are_installed(
    tmp_path: Path,
) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("openvino")

    class Tiny(nn.Module):
        def forward(self, value):
            return value + 1, {"scaled": value * 2}

    sample = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    metadata = export_graph(Tiny(), sample, tmp_path, "openvino")
    infer = load_graph(metadata, tmp_path, "cpu")
    outputs = infer(sample.numpy())
    restored = unflatten_tensors(outputs, metadata["output_tree"])

    assert metadata["artifact"] == "graph.xml"
    assert metadata["output_names"] == ["output_0", "output_1"]
    np.testing.assert_allclose(restored[0], sample.numpy() + 1)
    np.testing.assert_allclose(restored[1]["scaled"], sample.numpy() * 2)


def test_real_coreml_package_export_when_sdk_is_installed(tmp_path):
    pytest.importorskip('coremltools')
    from baoiad.deploy.graph import export_graph
    from baoiad.deploy.backends import load_graph, BackendUnavailableError
    import platform
    model = nn.Sequential(nn.Linear(3, 2), nn.ReLU()).eval()
    metadata = export_graph(model, torch.ones(1, 3), tmp_path, format='coreml')
    artifact = tmp_path / metadata['artifact']
    assert artifact.is_dir()
    assert (artifact/'Manifest.json').is_file()
    assert metadata['minimum_deployment_target'] == 'macOS12'
    if platform.system() != 'Darwin':
        with pytest.raises(BackendUnavailableError, match='macOS'):
            load_graph(metadata, tmp_path, 'cpu')
