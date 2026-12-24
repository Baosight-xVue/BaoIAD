"""Fail-closed runtime adapters for exported BaoIAD component graphs."""

from __future__ import annotations

import asyncio
import importlib
import os
import platform
from threading import Lock
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping

import numpy as np


ONNX_CPU_OPTIMIZATION_LEVELS = {
    "disabled": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
}


class DeploymentBackendError(RuntimeError):
    """Base error for deployment backend selection and execution."""


class BackendUnavailableError(DeploymentBackendError):
    """Raised when an explicitly requested backend is not available."""


class BackendConfigurationError(DeploymentBackendError, ValueError):
    """Raised when metadata or a requested runtime configuration is invalid."""


def require_backend_module(import_name: str, *, feature: str) -> ModuleType:
    """Import one deployment SDK lazily and retain the original import cause."""
    try:
        return importlib.import_module(import_name)
    except (ImportError, OSError) as exc:
        raise BackendUnavailableError(
            f"{feature} requires the optional package {import_name!r}; "
            "install a version compatible with the target hardware runtime"
        ) from exc


def load_graph(
    graph_meta: dict[str, Any], root: Path, device: str, *, cpu_policy=None, torchscript_mode="standard",
    cuda_extensions=()
) -> Callable[[np.ndarray], list[np.ndarray]]:
    """Load one component graph on exactly the requested device.

    The returned callable accepts one NumPy tensor and returns flat NumPy
    outputs ordered according to ``graph_meta['output_names']``.
    """
    if not isinstance(graph_meta, dict):
        raise TypeError("graph_meta must be a dictionary")
    graph_format = str(graph_meta.get("format", "")).strip().lower()
    if cuda_extensions and (graph_format != "onnx" or cpu_policy is not None):
        raise BackendConfigurationError("CUDA extensions require a dedicated ONNX session.")
    if torchscript_mode not in ("standard", "exact"):
        raise BackendConfigurationError("Unknown TorchScript execution mode.")
    if torchscript_mode != "standard" and graph_format != "torchscript":
        raise BackendConfigurationError("The TorchScript execution mode applies only to TorchScript graphs.")
    if graph_format not in {"torchscript", "onnx", "tensorrt", "openvino", "coreml", "coreai", "paddle"}:
        raise BackendConfigurationError(f"Unsupported graph format: {graph_format!r}")
    precision = str(graph_meta.get("precision", "fp32")).lower()
    if precision == "int8":
        raise BackendConfigurationError(
            "INT8 runtime loading is disabled until calibration metadata is implemented"
        )

    artifact = _resolve_artifact(root, graph_meta.get("artifact"))
    input_names = _string_list(graph_meta, "input_names")
    output_names = _string_list(graph_meta, "output_names")
    if len(input_names) != 1:
        raise BackendConfigurationError("Component graph runtime supports exactly one tensor input")

    if graph_format == "torchscript":
        if torchscript_mode == "exact":
            execute = _load_torchscript(artifact, output_names, device, exact=True)
        else:
            execute = _load_torchscript(artifact, output_names, device)
    elif graph_format == "onnx":
        mode = graph_meta.get("onnx_mode", "standard")
        if mode not in ("standard", "exact") or (mode == "exact" and not graph_meta.get("operator_sha256")):
            raise BackendConfigurationError("Invalid ONNX mode or missing exact operator digest")
        execute = _load_onnx(
            artifact, input_names[0], output_names, device, precision,
            graph_meta.get("onnx_cpu_optimization_level"),
            **({"cpu_policy": cpu_policy} if cpu_policy else {}),
            **({"operator_digest": graph_meta["operator_sha256"]} if mode == "exact" else {}),
            **({"cuda_extensions": cuda_extensions} if cuda_extensions else {}),
        )
    elif graph_format == "tensorrt":
        execute = _load_tensorrt(artifact, input_names[0], output_names, device)
    elif graph_format == "openvino":
        execute = _load_openvino(
            artifact, input_names[0], output_names, device, precision,
            **({"cpu_policy": cpu_policy} if cpu_policy is not None else {}),
        )
    elif graph_format == "paddle":
        if device.strip().lower() != "cpu" or precision != "fp32" or graph_meta.get("dynamic_batch"):
            raise BackendConfigurationError("Paddle runtime requires CPU, FP32 and fixed batch")
        parameters = _resolve_artifact(root, graph_meta.get("paddle_parameters"))
        execute = _load_paddle(artifact, parameters, graph_meta, len(output_names))
    elif graph_format == "coreai":
        if precision != "fp32" or graph_meta.get("dynamic_batch") or graph_meta.get("entry_point") != "main":
            raise BackendConfigurationError("Core AI runtime requires FP32, fixed batch and the main entry point")
        execute = _load_coreai(artifact, input_names[0], output_names, device)
    else:
        execute = _load_coreml(artifact, input_names[0], output_names, device)

    def validated_execute(array: np.ndarray) -> list[np.ndarray]:
        _validate_input(array, graph_meta)
        return execute(array)

    validated_execute.runtime_info = getattr(  # type: ignore[attr-defined]
        execute,
        "runtime_info",
        {
            "backend": graph_format,
            "requested_device": device,
            "precision": precision,
        },
    )
    return validated_execute


def _validate_input(array: np.ndarray, metadata: Mapping[str, Any]) -> None:
    if not isinstance(array, np.ndarray):
        raise TypeError("Deployment graph input must be a NumPy ndarray")
    declared_dtype = metadata.get("input_dtype")
    try:
        expected_dtype = None if declared_dtype is None else np.dtype(declared_dtype)
    except TypeError as exc:
        raise BackendConfigurationError("Graph metadata input_dtype is invalid") from exc
    if expected_dtype is not None and array.dtype != expected_dtype:
        raise BackendConfigurationError(
            f"Graph expects input dtype {declared_dtype}, received {array.dtype}; "
            "cast explicitly at the native-to-graph boundary"
        )
    declared_shape = metadata.get("input_shape")
    if declared_shape is None:
        return
    if not isinstance(declared_shape, list) or not all(
        isinstance(dimension, int) and dimension >= 0 for dimension in declared_shape
    ):
        raise BackendConfigurationError("Graph metadata input_shape is invalid")
    actual = list(array.shape)
    expected = declared_shape
    if metadata.get("dynamic_batch"):
        matches = len(actual) == len(expected) and actual[1:] == expected[1:]
    else:
        matches = actual == expected
    if not matches:
        qualifier = "dynamic-batch " if metadata.get("dynamic_batch") else ""
        raise BackendConfigurationError(
            f"Graph expects {qualifier}input shape {expected}, received {actual}"
        )


def _resolve_artifact(root: Path, artifact: Any) -> Path:
    if not isinstance(artifact, str) or not artifact:
        raise BackendConfigurationError("Graph metadata is missing a non-empty artifact path")
    root = Path(root).resolve()
    path = (root / artifact).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise BackendConfigurationError("Graph artifact escapes the bundle root") from exc
    if not path.exists():
        raise BackendConfigurationError(f"Graph artifact does not exist: {path}")
    return path


def _string_list(metadata: Mapping[str, Any], key: str) -> list[str]:
    value = metadata.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise BackendConfigurationError(f"Graph metadata {key!r} must be a non-empty string list")
    return value


def _explicit_thread_budget() -> int | None:
    """Return an explicit OpenMP thread budget or reject ambiguous values."""
    raw = os.environ.get("OMP_NUM_THREADS")
    if raw is None:
        return None
    if not raw.isdecimal() or int(raw) <= 0:
        raise BackendConfigurationError(
            "OMP_NUM_THREADS must be a positive integer when set; "
            f"received {raw!r}"
        )
    return int(raw)


def create_paddle_predictor(artifact: Path, parameters: Path, *, disable_onednn: bool = False):
    inference = require_backend_module("paddle.inference", feature="Paddle Inference")
    config = inference.Config(str(artifact), str(parameters))
    config.disable_gpu()
    if disable_onednn:
        config.disable_onednn()
    threads = _explicit_thread_budget()
    if threads is not None:
        config.set_cpu_math_library_num_threads(threads)
    config.disable_glog_info()
    return inference.create_predictor(config)


def _load_paddle(artifact, parameters, metadata, output_count):
    profile = metadata.get("paddle_cpu_profile", "default")
    if profile not in ("default", "without_onednn"):
        raise BackendConfigurationError("Unknown Paddle CPU execution profile")
    predictor = create_paddle_predictor(
        artifact, parameters, disable_onednn=profile == "without_onednn",
    )
    input_name = metadata.get("paddle_input")
    outputs = _string_list(metadata, "paddle_outputs")
    if (predictor.get_input_names() != [input_name] or
            outputs != [f"fetch_name_{index}" for index in range(output_count)] or
            set(outputs) != set(predictor.get_output_names())):
        raise BackendConfigurationError("Paddle inference interface differs from bundle metadata")
    lock = Lock()

    def infer(array):
        with lock:
            handle = predictor.get_input_handle(input_name)
            handle.reshape(array.shape)
            handle.copy_from_cpu(np.ascontiguousarray(array))
            predictor.run()
            return [predictor.get_output_handle(name).copy_to_cpu() for name in outputs]

    return infer


def _load_torchscript(
    artifact: Path, output_names: list[str], device: str, *, exact: bool = False
) -> Callable[[np.ndarray], list[np.ndarray]]:
    torch = require_backend_module("torch", feature="TorchScript inference")
    normalized = device.strip().lower()
    if normalized != "cpu":
        if normalized != "cuda" and not normalized.startswith("cuda:"):
            raise BackendConfigurationError("TorchScript requires a CPU or CUDA device")
        index = _cuda_index(normalized)
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise BackendUnavailableError(f"Requested CUDA device cuda:{index} is unavailable")
    if exact:
        # Shape constants produced by tracing stay on CPU while parameters
        # and buffers follow the requested device. Callers validate outputs.
        model = torch.jit.load(str(artifact), map_location="cpu").eval().to(normalized)
    else:
        model = torch.jit.load(str(artifact), map_location=normalized).eval()

    def infer(array: np.ndarray) -> list[np.ndarray]:
        with torch.inference_mode():
            inputs = torch.from_numpy(np.ascontiguousarray(array)).to(normalized)
            if exact:
                # Avoid a change in arithmetic on subsequent calls after warmup.
                with torch.jit.optimized_execution(False):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
        if not isinstance(outputs, tuple) or len(outputs) != len(output_names):
            raise BackendConfigurationError("TorchScript output does not match graph metadata")
        return [output.cpu().numpy() for output in outputs]

    if exact:
        infer.runtime_info = dict(backend="torchscript", requested_device=device, mode="exact",
                                  optimized_execution=False, shape_constants="cpu")
    return infer


def _load_onnx(
    artifact: Path,
    input_name: str,
    output_names: list[str],
    device: str,
    precision: str,
    cpu_optimization_level: str | None = None,
    operator_digest: str | None = None,
    cpu_policy=None,
    cuda_extensions=(),
) -> Callable[[np.ndarray], list[np.ndarray]]:
    if cpu_optimization_level is not None and (
        not isinstance(cpu_optimization_level, str)
        or cpu_optimization_level not in ONNX_CPU_OPTIMIZATION_LEVELS
    ):
        raise BackendConfigurationError(
            f"Unsupported ONNX CPU graph optimization level: {cpu_optimization_level!r}"
        )
    thread_budget = _explicit_thread_budget()
    ort = require_backend_module("onnxruntime", feature="ONNX Runtime inference")
    normalized = device.strip().lower()
    if normalized == "cpu":
        provider: str | tuple[str, dict[str, str]] = "CPUExecutionProvider"
        provider_name = provider
        requested_provider_options: dict[str, str] = {}
    elif normalized == "cuda" or normalized.startswith("cuda:"):
        index = _cuda_index(normalized)
        provider_name = "CUDAExecutionProvider"
        requested_provider_options = {"device_id": str(index)}
        if precision == "fp32":
            requested_provider_options["use_tf32"] = "0"
        provider = (provider_name, requested_provider_options)
    else:
        raise BackendConfigurationError("ONNX Runtime device must be 'cpu', 'cuda', or 'cuda:N'")

    available = set(ort.get_available_providers())
    if provider_name not in available:
        raise BackendUnavailableError(
            f"Requested ONNX Runtime provider {provider_name!r} is unavailable; "
            f"available={sorted(available)}"
        )
    options = ort.SessionOptions()
    cpu_level = None
    if provider_name == "CPUExecutionProvider" and cpu_optimization_level is not None:
        level_name = ONNX_CPU_OPTIMIZATION_LEVELS[cpu_optimization_level]
        cpu_level = getattr(ort.GraphOptimizationLevel, level_name)
        options.graph_optimization_level = cpu_level
    if thread_budget is not None:
        options.intra_op_num_threads = thread_budget
        options.inter_op_num_threads = 1
    if provider_name != "CPUExecutionProvider":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if cuda_extensions:
        from .bundle import file_sha256
        if (provider_name != "CUDAExecutionProvider" or precision != "fp32"
                or operator_digest is not None or cpu_policy is not None):
            raise BackendConfigurationError("Expected a CUDA FP32 extension session.")
        for library, digest in cuda_extensions:
            if not library.is_absolute() or file_sha256(library) != digest:
                raise BackendConfigurationError("The approved CUDA extension changed.")
            options.register_custom_ops_library(str(library))
    if cpu_policy is not None:
        if normalized != "cpu" or precision != "fp32" or operator_digest is not None:
            raise BackendConfigurationError("Extensions need a dedicated CPU FP32 session.")
        options.intra_op_num_threads = cpu_policy["threads"]
        options.inter_op_num_threads = 1
        for library, _ in cpu_policy["libraries"]:
            options.register_custom_ops_library(str(library))
    if operator_digest is not None:
        if normalized != "cpu" or precision != "fp32" or cpu_optimization_level != "disabled":
            raise BackendConfigurationError("Exact mode requires CPU FP32 with optimization disabled")
        from .patchcore_exact import operator_library
        library, _ = operator_library(operator_digest)
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.register_custom_ops_library(str(library))
    session = ort.InferenceSession(
        os.fspath(artifact), sess_options=options, providers=[provider]
    )
    session.disable_fallback()
    actual = session.get_providers()
    if not actual or actual[0] != provider_name:
        raise BackendUnavailableError(
            f"ONNX Runtime did not activate requested provider {provider_name!r}; actual={actual}"
        )
    if cpu_level is not None and session.get_session_options().graph_optimization_level != cpu_level:
        raise BackendUnavailableError(
            f"ONNX Runtime did not activate CPU graph optimization level {level_name}"
        )
    active_provider_options = None
    get_provider_options = getattr(session, "get_provider_options", None)
    if callable(get_provider_options):
        active_provider_options = get_provider_options()
        if provider_name == "CUDAExecutionProvider" and precision == "fp32":
            cuda_options = active_provider_options.get(provider_name, {})
            if str(cuda_options.get("use_tf32", "")) != "0":
                raise BackendUnavailableError(
                    "ONNX Runtime CUDA did not retain use_tf32=0 for the "
                    "declared FP32 arithmetic contract"
                )

    def infer(array: np.ndarray) -> list[np.ndarray]:
        outputs = session.run(output_names, {input_name: np.asarray(array)})
        return [np.asarray(output) for output in outputs]

    infer.runtime_info = {  # type: ignore[attr-defined]
        "backend": "onnxruntime",
        **({"extension_sha256": [h for _, h in cuda_extensions]} if cuda_extensions else {}),
        **({"extension_sha256": [h for _, h in cpu_policy["libraries"]],
            "intra_op_threads": cpu_policy["threads"]} if cpu_policy else {}),
        "requested_device": normalized,
        "requested_provider": provider_name,
        "requested_provider_options": dict(requested_provider_options),
        "active_providers": list(actual),
        "active_provider_options": active_provider_options,
        "cpu_fallback_disabled": provider_name != "CPUExecutionProvider",
        "fp32_arithmetic": (
            "tf32_disabled"
            if provider_name == "CUDAExecutionProvider" and precision == "fp32"
            else None
        ),
        "requested_thread_budget": thread_budget,
        "session_intra_op_num_threads": getattr(
            options, "intra_op_num_threads", None
        ),
        "session_inter_op_num_threads": getattr(
            options, "inter_op_num_threads", None
        ),
    }
    if cpu_level is not None:
        infer.runtime_info["onnx_cpu_optimization_level"] = cpu_optimization_level
    return infer


def _load_tensorrt(
    artifact: Path, input_name: str, output_names: list[str], device: str
) -> Callable[[np.ndarray], list[np.ndarray]]:
    normalized = device.strip().lower()
    if not normalized.startswith("cuda:"):
        raise BackendConfigurationError(
            "TensorRT requires an explicit device 'cuda:N'"
        )
    index = _cuda_index(normalized)
    torch = require_backend_module("torch", feature="TensorRT buffer execution")
    trt = require_backend_module("tensorrt", feature="TensorRT inference")
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise BackendUnavailableError(f"Requested CUDA device cuda:{index} is unavailable")

    with torch.cuda.device(index):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(artifact.read_bytes())
        if engine is None:
            raise BackendConfigurationError("TensorRT could not deserialize the engine")
        context = engine.create_execution_context()
        if context is None:
            raise BackendConfigurationError("TensorRT could not create an execution context")

    def infer(array: np.ndarray) -> list[np.ndarray]:
        with torch.cuda.device(index):
            input_tensor = torch.as_tensor(np.ascontiguousarray(array), device=f"cuda:{index}")
            if hasattr(engine, "num_io_tensors"):
                return _run_tensorrt_v3(
                    trt, torch, engine, context, input_tensor, input_name, output_names
                )
            return _run_tensorrt_v2(
                trt, torch, engine, context, input_tensor, input_name, output_names
            )

    return infer


def _run_tensorrt_v3(trt, torch, engine, context, input_tensor, input_name, output_names):
    if not context.set_input_shape(input_name, tuple(input_tensor.shape)):
        raise BackendConfigurationError("TensorRT rejected the input shape")
    tensors = {input_name: input_tensor}
    for name in output_names:
        shape = tuple(context.get_tensor_shape(name))
        if any(dimension < 0 for dimension in shape):
            raise BackendConfigurationError(
                f"TensorRT output {name!r} has unresolved shape {shape}"
            )
        tensors[name] = torch.empty(
            shape,
            dtype=_trt_torch_dtype(trt, engine.get_tensor_dtype(name), torch),
            device=input_tensor.device,
        )
    for name, tensor in tensors.items():
        if not context.set_tensor_address(name, int(tensor.data_ptr())):
            raise BackendConfigurationError(f"TensorRT rejected tensor address for {name!r}")
    stream = torch.cuda.current_stream(input_tensor.device)
    if not context.execute_async_v3(stream.cuda_stream):
        raise DeploymentBackendError("TensorRT execute_async_v3 failed")
    stream.synchronize()
    return [tensors[name].detach().cpu().numpy() for name in output_names]


def _run_tensorrt_v2(trt, torch, engine, context, input_tensor, input_name, output_names):
    input_index = engine.get_binding_index(input_name)
    context.set_binding_shape(input_index, tuple(input_tensor.shape))
    bindings = [0] * engine.num_bindings
    bindings[input_index] = int(input_tensor.data_ptr())
    tensors = {}
    for name in output_names:
        binding_index = engine.get_binding_index(name)
        shape = tuple(context.get_binding_shape(binding_index))
        tensor = torch.empty(
            shape,
            dtype=_trt_torch_dtype(
                trt, engine.get_binding_dtype(binding_index), torch
            ),
            device=input_tensor.device,
        )
        tensors[name] = tensor
        bindings[binding_index] = int(tensor.data_ptr())
    stream = torch.cuda.current_stream(input_tensor.device)
    if not context.execute_async_v2(bindings, stream.cuda_stream):
        raise DeploymentBackendError("TensorRT execute_async_v2 failed")
    stream.synchronize()
    return [tensors[name].detach().cpu().numpy() for name in output_names]


def _trt_torch_dtype(trt, trt_dtype, torch):
    numpy_dtype = np.dtype(trt.nptype(trt_dtype))
    mapping = {
        np.dtype(np.float16): torch.float16,
        np.dtype(np.float32): torch.float32,
        np.dtype(np.int8): torch.int8,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.bool_): torch.bool,
    }
    try:
        return mapping[numpy_dtype]
    except KeyError as exc:
        raise BackendConfigurationError(f"Unsupported TensorRT output dtype {numpy_dtype}") from exc


def _load_openvino(
    artifact: Path,
    input_name: str,
    output_names: list[str],
    device: str,
    precision: str,
    *,
    cpu_policy=None,
) -> Callable[[np.ndarray], list[np.ndarray]]:
    thread_budget = _explicit_thread_budget()
    ov = require_backend_module("openvino", feature="OpenVINO inference")
    normalized = device.strip().upper()
    if normalized.startswith("OPENVINO:"):
        normalized = normalized.split(":", 1)[1]
    if normalized not in {"CPU", "GPU", "NPU"}:
        raise BackendConfigurationError(
            "OpenVINO device must be 'cpu', 'gpu', 'npu', or 'openvino:<device>'"
        )
    core = ov.Core()
    available = {name.upper() for name in core.available_devices}
    device_available = normalized in available or any(
        name.startswith(f"{normalized}.") for name in available
    )
    if not device_available:
        raise BackendUnavailableError(
            f"Requested OpenVINO device {normalized!r} is unavailable; "
            f"available={sorted(available)}"
        )
    evidence = {}
    if cpu_policy is not None:
        if normalized != "CPU" or precision != "fp32":
            raise BackendConfigurationError("Custom OpenVINO operators require FP32 CPU execution.")
        thread_budget = cpu_policy["threads"]
        for path, _ in cpu_policy["libraries"]:
            core.add_extension(str(path))
        for op in cpu_policy["classes"]:
            core.add_extension(op)
        evidence = {
            "extension_sha256": [digest for _, digest in cpu_policy["libraries"]],
            "extension_classes": [op.__name__ for op in cpu_policy["classes"]],
            "snippets_disabled": cpu_policy["disable_snippets"],
        }
    model = core.read_model(artifact)
    if cpu_policy is not None:
        expected = cpu_policy["operators"]
        actual = [node.get_type_name() for node in model.get_ordered_ops()]
        counts = {name: actual.count(name) for name in expected}
        if not all(counts.values()):
            raise BackendConfigurationError("Missing expected OpenVINO graph operators.")
        evidence["registered_operators"] = counts
    precision_hints = {"fp32": "f32", "fp16": "f16"}
    try:
        requested_hint = precision_hints[precision]
    except KeyError as exc:
        raise BackendConfigurationError(
            f"OpenVINO precision must be 'fp32' or 'fp16', received {precision!r}"
        ) from exc
    try:
        compile_properties: dict[str, str | int] = {
            "INFERENCE_PRECISION_HINT": requested_hint
        }
        if normalized == "CPU" and thread_budget is not None:
            compile_properties["INFERENCE_NUM_THREADS"] = thread_budget
        if cpu_policy is not None and cpu_policy["disable_snippets"]:
            compile_properties["SNIPPETS_MODE"] = "DISABLE"
        compiled = core.compile_model(model, normalized, compile_properties)
        actual_hint_value = compiled.get_property("INFERENCE_PRECISION_HINT")
    except Exception as exc:
        raise BackendUnavailableError(
            f"OpenVINO device {normalized!r} cannot prove requested inference "
            f"precision {requested_hint!r}"
        ) from exc
    actual_hint = _normalize_openvino_precision(actual_hint_value)
    if actual_hint != requested_hint:
        raise BackendUnavailableError(
            f"OpenVINO compiled with inference precision hint {actual_hint!r}, "
            f"not requested {requested_hint!r}; refusing implicit precision fallback"
        )
    actual_threads = _openvino_optional_property(
        compiled, "INFERENCE_NUM_THREADS"
    )
    if normalized == "CPU" and thread_budget is not None:
        if actual_threads is None:
            raise BackendUnavailableError(
                "OpenVINO CPU did not expose INFERENCE_NUM_THREADS after an "
                "explicit OMP_NUM_THREADS request"
            )
        try:
            actual_thread_count = int(actual_threads)
        except (TypeError, ValueError) as exc:
            raise BackendUnavailableError(
                "OpenVINO returned a non-integer INFERENCE_NUM_THREADS value: "
                f"{actual_threads!r}"
            ) from exc
        if actual_thread_count != thread_budget:
            raise BackendUnavailableError(
                "OpenVINO CPU activated INFERENCE_NUM_THREADS="
                f"{actual_thread_count}, not requested {thread_budget}"
            )
        actual_threads = actual_thread_count
    execution_devices = _openvino_optional_property(compiled, "EXECUTION_DEVICES")

    def infer(array: np.ndarray) -> list[np.ndarray]:
        results = compiled({input_name: np.asarray(array)})
        return [np.asarray(results[compiled.output(name)]) for name in output_names]

    infer.runtime_info = {  # type: ignore[attr-defined]
        "backend": "openvino",
        **evidence,
        "requested_device": normalized,
        "requested_precision": precision,
        "requested_inference_precision_hint": requested_hint,
        "active_inference_precision_hint": actual_hint,
        "requested_thread_budget": thread_budget,
        "active_inference_num_threads": actual_threads,
        "execution_devices": _jsonable_openvino_property(execution_devices),
    }
    return infer


def _normalize_openvino_precision(value: Any) -> str:
    """Normalize OpenVINO element-type property values without version coupling."""
    text = str(value).strip().lower().replace("float", "f")
    for candidate in ("f32", "f16", "bf16"):
        if candidate in text:
            return candidate
    raise BackendUnavailableError(
        f"OpenVINO returned an unrecognized inference precision hint: {value!r}"
    )


def _openvino_optional_property(compiled: Any, name: str) -> Any | None:
    """Read optional compiled-model evidence without hiding required checks."""
    try:
        return compiled.get_property(name)
    except Exception:
        return None


def _jsonable_openvino_property(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return str(value)


def _load_coreai(
    artifact: Path, input_name: str, output_names: list[str], device: str
) -> Callable[[np.ndarray], list[np.ndarray]]:
    requested = device.strip().lower()
    if requested not in {"cpu", "all"}:
        raise BackendConfigurationError("Core AI device must be 'cpu' or 'all'")
    version = platform.mac_ver()[0].partition(".")[0]
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or not version.isdecimal() or int(version) < 27):
        raise BackendUnavailableError("Core AI inference requires Apple Silicon and macOS 27 or later")
    runtime = require_backend_module("coreai.runtime", feature="Core AI inference")
    if not runtime.SpecializationOptions.is_supported():
        raise BackendUnavailableError("Core AI inference requires the OS runtime (USE_OS_COREAI=1)")
    options = (runtime.SpecializationOptions.cpu_only() if requested == "cpu"
               else runtime.SpecializationOptions.default())

    def require_sync_context() -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise BackendConfigurationError("Use Core AI deployment from a synchronous thread")

    require_sync_context()
    model = asyncio.run(runtime.AIModel.load(artifact, specialization_options=options))
    function = model.load_function("main")

    async def predict(array: np.ndarray) -> list[np.ndarray]:
        results = await function({input_name: runtime.NDArray(data=np.ascontiguousarray(array))})
        if any(not isinstance(results.get(name), runtime.NDArray) for name in output_names):
            raise DeploymentBackendError("Core AI omitted declared tensor outputs or returned a different type")
        return [np.array(results[name].numpy(), copy=True) for name in output_names]

    lock = Lock()

    def infer(array: np.ndarray) -> list[np.ndarray]:
        require_sync_context()
        with lock:
            return asyncio.run(predict(array))

    infer.runtime_info = {  # type: ignore[attr-defined]
        "backend": "coreai", "requested_device": requested, "precision": "fp32",
        "specialization": "cpu_only" if requested == "cpu" else "default_os",
    }
    return infer


def _load_coreml(
    artifact: Path, input_name: str, output_names: list[str], device: str
) -> Callable[[np.ndarray], list[np.ndarray]]:
    if platform.system() != "Darwin":
        raise BackendUnavailableError("Core ML inference requires macOS")
    ct = require_backend_module("coremltools", feature="Core ML inference")
    units = {
        "cpu": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "all": ct.ComputeUnit.ALL,
    }
    normalized = device.strip().lower()
    if normalized not in units:
        raise BackendConfigurationError(
            "Core ML device must be 'cpu', 'cpu_and_gpu', 'cpu_and_ne', or 'all'"
        )
    # coremltools 8.3 accepts str paths for both .mlmodel and .mlpackage.
    model = ct.models.MLModel(str(artifact), compute_units=units[normalized])

    def infer(array: np.ndarray) -> list[np.ndarray]:
        results = model.predict({input_name: np.asarray(array)})
        missing = [name for name in output_names if name not in results]
        if missing:
            raise DeploymentBackendError(f"Core ML omitted declared outputs: {missing}")
        return [np.asarray(results[name]) for name in output_names]

    return infer


def _cuda_index(device: str) -> int:
    if device == "cuda":
        return 0
    try:
        index = int(device.split(":", 1)[1])
    except (IndexError, ValueError) as exc:
        raise BackendConfigurationError("CUDA device must be 'cuda' or 'cuda:N'") from exc
    if index < 0:
        raise BackendConfigurationError("CUDA device index must be non-negative")
    return index


__all__ = [
    "BackendConfigurationError",
    "BackendUnavailableError",
    "DeploymentBackendError",
    "load_graph",
    "require_backend_module",
]
