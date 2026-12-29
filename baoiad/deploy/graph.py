"""Export tensor-only PyTorch component graphs for deployment runtimes.

The exported graph is intentionally a component boundary, not a claim that a
complete anomaly-detection method has been converted.  BaoIAD keeps memory
banks, neighbour search, calibration, and method-specific scoring in the native
pipeline unless a bundle explicitly states otherwise.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from baoiad.deploy.backends import (
    BackendConfigurationError,
    BackendUnavailableError,
    create_paddle_predictor,
    require_backend_module,
)


_FORMATS = frozenset({"torchscript", "onnx", "tensorrt", "openvino", "coreml", "coreai", "paddle"})
_PRECISIONS = frozenset({"fp32", "fp16"})


def flatten_tensors(
    value: Any,
    *,
    allow_constants: bool = False,
) -> tuple[list[Tensor], dict[str, Any]]:
    """Flatten a tensor pytree and return a JSON-serializable tree spec.

    Immutable constants are accepted only when explicitly requested for input
    transport. Graph outputs retain the tensor-only default contract.
    """
    if isinstance(value, Tensor):
        return [value], {"kind": "tensor"}

    if allow_constants:
        constant = _constant_tree(value)
        if constant is not None:
            return [], constant

    if isinstance(value, tuple) and hasattr(value, "_fields"):
        leaves, children = _flatten_children(value, allow_constants=allow_constants)
        return leaves, {
            "kind": "namedtuple",
            "name": type(value).__name__,
            "fields": list(value._fields),
            "children": children,
        }

    if isinstance(value, tuple):
        leaves, children = _flatten_children(value, allow_constants=allow_constants)
        return leaves, {"kind": "tuple", "children": children}

    if isinstance(value, list):
        leaves, children = _flatten_children(value, allow_constants=allow_constants)
        return leaves, {"kind": "list", "children": children}

    if isinstance(value, Mapping):
        leaves: list[Tensor] = []
        children: list[dict[str, Any]] = []
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("Tensor tree mapping keys must be strings")
            child_leaves, child_tree = flatten_tensors(
                child,
                allow_constants=allow_constants,
            )
            leaves.extend(child_leaves)
            children.append({"key": key, "tree": child_tree})
        return leaves, {"kind": "dict", "children": children}

    raise TypeError(
        "Deployment graph outputs must contain only Tensor leaves inside "
        f"tuple/list/dict containers; found {type(value).__name__}"
    )


def _flatten_children(
    values: Iterable[Any],
    *,
    allow_constants: bool = False,
) -> tuple[list[Tensor], list[dict[str, Any]]]:
    leaves: list[Tensor] = []
    children: list[dict[str, Any]] = []
    for child in values:
        child_leaves, child_tree = flatten_tensors(
            child,
            allow_constants=allow_constants,
        )
        leaves.extend(child_leaves)
        children.append(child_tree)
    return leaves, children


def _constant_tree(value: Any) -> dict[str, Any] | None:
    if value is None:
        return {"kind": "constant", "type": "none", "value": None}
    if type(value) is bool:
        return {"kind": "constant", "type": "bool", "value": value}
    if type(value) is int:
        return {"kind": "constant", "type": "int", "value": value}
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError("Deployment graph constants must be finite")
        return {"kind": "constant", "type": "float", "value": value}
    if type(value) is str:
        return {"kind": "constant", "type": "str", "value": value}
    return None


def unflatten_tensors(values: Sequence[Any], tree: Mapping[str, Any]) -> Any:
    """Reconstruct a tensor pytree from leaves and a tree returned above."""
    iterator = iter(values)
    result = _unflatten(iterator, tree)
    try:
        next(iterator)
    except StopIteration:
        return result
    raise ValueError("More tensor leaves were provided than the output tree consumes")


def _unflatten(iterator: Iterator[Any], tree: Mapping[str, Any]) -> Any:
    kind = tree.get("kind")
    if kind == "tensor":
        try:
            return next(iterator)
        except StopIteration as exc:
            raise ValueError(
                "Fewer tensor leaves were provided than the output tree requires"
            ) from exc

    if kind == "constant":
        return _constant_value(tree)

    if kind == "dict":
        return {
            child["key"]: _unflatten(iterator, child["tree"])
            for child in tree.get("children", [])
        }

    children = [_unflatten(iterator, child) for child in tree.get("children", [])]
    if kind == "tuple":
        return tuple(children)
    if kind == "list":
        return children
    if kind == "namedtuple":
        fields = tuple(tree.get("fields", ()))
        if len(fields) != len(children) or not all(isinstance(field, str) for field in fields):
            raise ValueError("Invalid namedtuple output-tree metadata")
        cls = namedtuple(str(tree.get("name", "TensorOutputs")), fields)
        return cls(*children)
    raise ValueError(f"Unknown output-tree node kind: {kind!r}")


def _constant_value(tree: Mapping[str, Any]) -> Any:
    constant_type = tree.get("type")
    value = tree.get("value")
    valid = {
        "none": value is None,
        "bool": type(value) is bool,
        "int": type(value) is int,
        "float": type(value) is float and math.isfinite(value),
        "str": type(value) is str,
    }
    if constant_type not in valid or not valid[constant_type]:
        raise ValueError("Invalid frozen constant tree metadata")
    return value


class TensorTreeWrapper(nn.Module):
    """Expose a nested-output module as a stable tuple-of-tensors graph."""

    def __init__(self, module: nn.Module, output_tree: Mapping[str, Any] | None = None):
        super().__init__()
        self.module = module
        self.output_tree = dict(output_tree) if output_tree is not None else None

    def capture_tree(self, example_input: Tensor) -> dict[str, Any]:
        """Capture and freeze the output structure with one representative input."""
        with torch.inference_mode():
            _, tree = flatten_tensors(self.module(example_input))
        self.output_tree = tree
        return tree

    def forward(self, inputs: Tensor) -> tuple[Tensor, ...]:
        leaves, tree = flatten_tensors(self.module(inputs))
        if self.output_tree is None:
            self.output_tree = tree
        elif tree != self.output_tree:
            raise RuntimeError("Component output structure changed after export-tree capture")
        return tuple(leaves)


class _ExactIntegerUpsampleAdaptiveAvgPool2d(nn.Module):
    """Exact export lowering for fixed integer-upsample pooling boundaries."""

    def __init__(
        self,
        pool: nn.AdaptiveAvgPool2d,
        eligible_input_shapes: Iterable[tuple[int, int]],
    ) -> None:
        super().__init__()
        self.fallback = pool
        self.output_size = _normalized_pool_output_size(pool.output_size)
        if self.output_size is None:
            raise ValueError("Exact pool lowering requires a fixed positive output size")
        self.eligible_input_shapes = frozenset(eligible_input_shapes)

    def forward(self, inputs: Tensor) -> Tensor:
        input_size = (int(inputs.shape[-2]), int(inputs.shape[-1]))
        if input_size not in self.eligible_input_shapes:
            return self.fallback(inputs)
        repeats = (
            self.output_size[0] // input_size[0],
            self.output_size[1] // input_size[1],
        )
        result = inputs
        if repeats[0] != 1:
            result = result.repeat_interleave(repeats[0], dim=-2)
        if repeats[1] != 1:
            result = result.repeat_interleave(repeats[1], dim=-1)
        return result


def _normalized_pool_output_size(value: Any) -> tuple[int, int] | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value, value
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in value)
    ):
        return int(value[0]), int(value[1])
    return None


def _is_exact_integer_upsample(
    input_size: tuple[int, int],
    output_size: tuple[int, int],
) -> bool:
    return all(
        output >= input_ and output % input_ == 0
        for input_, output in zip(input_size, output_size)
    )


def _lower_exact_integer_upsample_pools(
    module: nn.Module,
    example_input: Tensor,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Lower observed exact integer upsampling pools on an export-only copy.

    Adaptive average pooling is bitwise identical to spatial repetition when
    every output dimension is an integer multiple of its input dimension.
    Other observed shapes retain the original pool as a fail-safe fallback.
    """
    paths_by_id: dict[int, list[str]] = {}
    pools: dict[int, nn.AdaptiveAvgPool2d] = {}
    for name, child in module.named_modules(remove_duplicate=False):
        if isinstance(child, nn.AdaptiveAvgPool2d):
            paths_by_id.setdefault(id(child), []).append(name or "<root>")
            pools[id(child)] = child
    if not pools:
        return module, []

    observed: dict[int, set[tuple[int, int]]] = {identity: set() for identity in pools}
    handles = []
    for identity, pool in pools.items():
        def capture(_module, args, *, pool_id=identity):
            if args and isinstance(args[0], Tensor) and args[0].ndim >= 2:
                observed[pool_id].add((int(args[0].shape[-2]), int(args[0].shape[-1])))

        handles.append(pool.register_forward_pre_hook(capture))
    try:
        with torch.inference_mode():
            module(example_input)
    finally:
        for handle in handles:
            handle.remove()

    replacements: dict[int, nn.Module] = {}
    lowerings: list[dict[str, Any]] = []
    for identity, pool in pools.items():
        output_size = _normalized_pool_output_size(pool.output_size)
        if output_size is None:
            continue
        eligible = sorted(
            input_size
            for input_size in observed[identity]
            if _is_exact_integer_upsample(input_size, output_size)
        )
        if not eligible:
            continue
        replacements[identity] = _ExactIntegerUpsampleAdaptiveAvgPool2d(pool, eligible)
        lowerings.append(
            {
                "operator": "AdaptiveAvgPool2d",
                "module_paths": paths_by_id[identity],
                "strategy": "exact_integer_upsample_repeat_interleave",
                "input_spatial_shapes": [list(shape) for shape in eligible],
                "output_spatial_shape": list(output_size),
                "fallback_spatial_shapes": [
                    list(shape) for shape in sorted(observed[identity] - set(eligible))
                ],
                "fixed_spatial_shape_contract": True,
            }
        )

    if not replacements:
        return module, []

    visited: set[int] = set()

    def replace(current: nn.Module) -> nn.Module:
        replacement = replacements.get(id(current))
        if replacement is not None:
            return replacement
        if id(current) in visited:
            return current
        visited.add(id(current))
        for name, child in current._modules.items():
            if child is not None:
                current._modules[name] = replace(child)
        return current

    return replace(module), lowerings


class _ExplicitSwish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


def _lower_efficientnet_swish(module: nn.Module) -> list[str]:
    """Replace the vendor's custom autograd wrapper on the export copy."""
    vendor = sys.modules.get("efficientnet_pytorch.utils")
    original = getattr(vendor, "MemoryEfficientSwish", None)
    if original is None:
        return []
    matched = []
    for path, parent in tuple(module.named_modules()):
        for name, child in parent.named_children():
            if type(child) is original:
                setattr(parent, name, _ExplicitSwish().eval())
                matched.append(f"{path}.{name}" if path else name)
    return matched


class _PaddedPointwiseTranspose(nn.Module):
    """Express a zero-only trailing row and column outside the convolution."""

    def __init__(self, convolution: nn.ConvTranspose2d) -> None:
        super().__init__()
        self.convolution = convolution
        convolution.output_padding = (0, 0)

    def forward(self, value: Tensor) -> Tensor:
        return torch.nn.functional.pad(self.convolution(value), (0, 1, 0, 1))


def _lower_coreml_pointwise_transpose(module: nn.Module) -> list[str]:
    paths = []
    for path, parent in tuple(module.named_modules()):
        for name, child in parent.named_children():
            if (type(child) is nn.ConvTranspose2d and child.bias is None
                    and child.kernel_size == (1, 1) and child.stride == (2, 2)
                    and child.padding == (0, 0) and child.output_padding == (1, 1)):
                setattr(parent, name, _PaddedPointwiseTranspose(child).eval())
                paths.append(f"{path}.{name}" if path else name)
    return paths


class _OpenVINODinomalyLinearAttention(nn.Module):
    """Split the author's three-input contraction for OpenVINO CPU."""

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        self.num_heads = original.num_heads
        self.qkv = original.qkv
        self.proj = original.proj
        self.proj_drop = original.proj_drop

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        batch, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q = torch.nn.functional.elu(qkv[0]) + 1.0
        k = torch.nn.functional.elu(qkv[1]) + 1.0
        v = qkv[2]
        kv = torch.einsum("...sd,...se->...de", k, v)
        z = 1.0 / torch.einsum("...sd,...d->...s", q, k.sum(dim=-2))
        # The authored CPU environment contracts KV with Q before applying Z.
        mixed = (q @ kv) * z.unsqueeze(-1)
        if not torch.onnx.is_in_onnx_export():
            reference = torch.einsum("...de,...sd,...s->...se", kv, q, z)
            if not torch.equal(mixed, reference):
                raise BackendConfigurationError(
                    "Dinomaly OpenVINO lowering cannot reproduce the active Torch contraction order"
                )
        projected = mixed.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(projected)), kv


def _lower_openvino_dinomaly_attention(module: nn.Module) -> list[str]:
    from baoiad.deploy.transport import PackedModule

    if isinstance(module, PackedModule):
        module = module.module
    if (type(module).__module__, type(module).__name__) != ("models.uad", "ViTill"):
        return []
    paths = []
    for path, parent in tuple(module.named_modules()):
        for name, child in parent.named_children():
            if (type(child).__module__, type(child).__name__) == (
                "models.vision_transformer", "LinearAttention2"
            ):
                setattr(parent, name, _OpenVINODinomalyLinearAttention(child).eval())
                paths.append(f"{path}.{name}" if path else name)
    return paths


def export_graph(
    module: nn.Module,
    example_inputs: Tensor,
    output_dir: Path,
    format: str,
    precision: str = "fp32",
    dynamic_batch: bool = False,
    patchcore_exact: bool = False,
) -> dict[str, Any]:
    """Export one tensor-input component and return runtime-friendly metadata."""
    graph_format = str(format).strip().lower()
    precision = str(precision).strip().lower()
    if patchcore_exact and (graph_format != "onnx" or dynamic_batch or precision != "fp32"):
        raise ValueError("Exact mode requires static FP32 ONNX.")
    if graph_format not in _FORMATS:
        raise BackendConfigurationError(
            f"Unsupported graph format {format!r}; choose one of {sorted(_FORMATS)}"
        )
    if precision == "int8":
        raise BackendConfigurationError(
            "INT8 export requires an explicit calibration dataset and is not implemented"
        )
    if precision not in _PRECISIONS:
        raise BackendConfigurationError(
            f"Unsupported precision {precision!r}; choose one of {sorted(_PRECISIONS)}"
        )
    if not isinstance(example_inputs, Tensor):
        raise TypeError("example_inputs must be one torch.Tensor")
    if example_inputs.requires_grad:
        raise BackendConfigurationError(
            "Deployment capture rejects requires_grad inputs because the frozen graph "
            "cannot preserve test-time adaptation gradients"
        )
    if graph_format == "paddle" and (
        precision != "fp32" or dynamic_batch or example_inputs.device.type != "cpu"
    ):
        raise BackendConfigurationError("Paddle export currently requires FP32, fixed batch and CPU")
    if graph_format == "coreai" and (
        precision != "fp32" or dynamic_batch or example_inputs.device.type != "cpu"
    ):
        raise BackendConfigurationError("Core AI export currently requires FP32, fixed batch and CPU")
    if graph_format == "torchscript" and dynamic_batch:
        raise BackendConfigurationError("TorchScript tracing currently requires a fixed batch")
    if graph_format == "tensorrt":
        if example_inputs.device.type != "cuda" or example_inputs.device.index is None:
            raise BackendConfigurationError(
                "TensorRT export requires a CUDA example tensor bound to the "
                "requested --device cuda:N"
            )
        if not torch.cuda.is_available():
            raise BackendUnavailableError("TensorRT export requires a real CUDA device")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Never mutate the source module's train/eval state.  Export a frozen copy,
    # and put both the copied component and its public wrapper in eval mode so
    # torch.onnx does not infer training semantics from the outer wrapper.
    export_module = copy.deepcopy(module)
    export_module.eval()
    swish_lowerings = _lower_efficientnet_swish(export_module)
    transpose_lowerings = _lower_coreml_pointwise_transpose(export_module) if graph_format == "coreml" else []
    attention_lowerings = (
        _lower_openvino_dinomaly_attention(export_module) if graph_format == "openvino" else []
    )
    export_input = example_inputs.detach()
    if precision == "fp16":
        export_module = export_module.half()
        if export_input.is_floating_point():
            export_input = export_input.half()
    else:
        export_module = export_module.float()
        if export_input.is_floating_point():
            export_input = export_input.float()

    export_module, operator_lowerings = _lower_exact_integer_upsample_pools(
        export_module,
        export_input,
    )

    wrapper = TensorTreeWrapper(export_module)
    wrapper.eval()
    output_tree = wrapper.capture_tree(export_input)
    leaves = wrapper(export_input)
    if not leaves:
        raise BackendConfigurationError("Component graph must produce at least one tensor")

    input_names = ["input"]
    output_names = [f"output_{index}" for index in range(len(leaves))]
    base = {
        "schema_version": 1,
        "format": graph_format,
        "precision": precision,
        "input_names": input_names,
        "output_names": output_names,
        "output_tree": output_tree,
        "output_shapes": [list(leaf.shape) for leaf in leaves],
        "output_dtypes": [str(leaf.detach().cpu().numpy().dtype) for leaf in leaves],
        "input_shape": list(export_input.shape),
        "input_dtype": str(export_input.detach().cpu().numpy().dtype),
        "dynamic_batch": bool(dynamic_batch),
        "execution_scope": "component_graph",
        "preserves_native_downstream": True,
    }
    if operator_lowerings:
        base["operator_lowerings"] = operator_lowerings
        base["fixed_spatial_shape_contract"] = {
            "dynamic_batch_only": bool(dynamic_batch),
            "operators": [
                {
                    "module_paths": item["module_paths"],
                    "input_spatial_shapes": item["input_spatial_shapes"],
                    "output_spatial_shape": item["output_spatial_shape"],
                }
                for item in operator_lowerings
            ],
        }
    if swish_lowerings:
        base["export_swish_lowering"] = {
            "operator": "x * sigmoid(x)", "module_paths": swish_lowerings,
        }
    if transpose_lowerings:
        base["coreml_pointwise_transpose_lowering"] = {
            "module_paths": transpose_lowerings, "trailing_zero_rows": 1, "trailing_zero_columns": 1,
        }
    if attention_lowerings:
        base["openvino_dinomaly_attention_lowering"] = {
            "module_paths": attention_lowerings,
            "contraction": "(q @ kv) * z.unsqueeze(-1)",
        }

    if graph_format == "torchscript":
        artifact = output_dir / "graph.torchscript"
        with torch.inference_mode():
            traced = torch.jit.trace(wrapper, export_input)
        traced.save(str(artifact))
        return {**base, "artifact": artifact.name, "artifacts": [artifact.name]}
    if graph_format == "onnx":
        artifact = output_dir / "graph.onnx"
        if patchcore_exact:
            from .patchcore_exact import export_exact
            base.update(export_exact(export_module.module, export_input, artifact, output_names))
        else:
            _export_onnx(wrapper, export_input, artifact, output_names, dynamic_batch)
        return {**base, "artifact": artifact.name, "artifacts": [artifact.name]}
    if graph_format == "paddle":
        return _export_paddle(wrapper, export_input, output_dir, output_names, base)
    if graph_format == "coreai":
        return _export_coreai(wrapper, export_input, output_dir, len(output_names), base)
    if graph_format == "tensorrt":
        return _export_tensorrt(
            wrapper, export_input, output_dir, output_names, dynamic_batch, precision, base
        )
    if graph_format == "openvino":
        return _export_openvino(
            wrapper, export_input, output_dir, output_names, dynamic_batch, precision, base
        )
    return _export_coreml(
        wrapper,
        export_input,
        output_dir,
        output_names,
        dynamic_batch,
        precision,
        base,
    )


def _export_onnx(
    wrapper: TensorTreeWrapper,
    example: Tensor,
    path: Path,
    output_names: list[str],
    dynamic_batch: bool,
) -> None:
    require_backend_module("onnx", feature="ONNX graph export")
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}}
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.onnx.export(
            wrapper,
            example,
            os.fspath(temporary),
            input_names=["input"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _export_paddle(
    wrapper: TensorTreeWrapper,
    example: Tensor,
    output_dir: Path,
    output_names: list[str],
    base: dict[str, Any],
) -> dict[str, Any]:
    onnx = require_backend_module("onnx", feature="Paddle graph conversion")
    onnx_path = output_dir / "graph.onnx"
    _export_onnx(wrapper, example, onnx_path, output_names, dynamic_batch=False)
    model = onnx.load(onnx_path)
    map_atan = any(node.op_type == "Atan" and node.domain in ("", "ai.onnx")
                   for node in model.graph.node)
    resize_size_bindings = [
        node.name for node in model.graph.node
        if (node.op_type == "Resize" and node.domain in ("", "ai.onnx")
            and len(node.input) == 4 and node.input[0] and node.input[3]
            and not node.input[1] and not node.input[2])
    ]
    lowered = []
    for node in model.graph.node:
        if node.op_type != "MaxPool" or node.domain not in ("", "ai.onnx"):
            continue
        for index, attribute in enumerate(node.attribute):
            if attribute.name != "dilations":
                continue
            dimensions = onnx.helper.get_attribute_value(attribute)
            if not dimensions or any(value != 1 for value in dimensions):
                raise BackendConfigurationError("Paddle conversion cannot preserve dilated MaxPool")
            del node.attribute[index]
            lowered.append(node.name)
            break

    conversion_source = onnx_path
    if lowered:
        conversion_source = output_dir / "graph.paddle-input.onnx"
        onnx.checker.check_model(model)
        onnx.save(model, conversion_source)

    # X2Paddle imports generated modules by a shared module name. Keep that
    # import state and Paddle static-mode changes outside the BaoIAD process.
    with tempfile.TemporaryDirectory(prefix="paddle-", dir=output_dir) as directory:
        target = Path(directory).resolve()
        command = "import sys\nfrom x2paddle.convert import onnx2paddle\n"
        if resize_size_bindings:
            # The decoder drops the empty ROI and scales inputs, but the mapper
            # still indexes sizes by its position in the original ONNX node.
            command += (
                "from x2paddle.decoder.onnx_decoder import ONNXGraph\n"
                "original_get_input_node = ONNXGraph.get_input_node\n"
                "def get_resize_input(self, node, idx=0, copy=False):\n"
                "    raw = node.layer.input if node.layer_type == 'Resize' else ()\n"
                "    if idx == 3 and len(raw) == 4 and not raw[1] and not raw[2] and len(node.inputs) == 2:\n"
                "        idx = 1\n"
                "    return original_get_input_node(self, node, idx=idx, copy=copy)\n"
                "ONNXGraph.get_input_node = get_resize_input\n"
            )
        if map_atan:
            # This converter falls back to its opset-15 mapper for our opset-17 graph.
            # Register the same elementwise operator in the isolated child only.
            command += (
                "from x2paddle.op_mapper.onnx2paddle.opset15 import OpSet15\n"
                "original_init = OpSet15.__init__\n"
                "def map_atan(self, *args, **kwargs):\n"
                "    original_init(self, *args, **kwargs)\n"
                "    self.directly_map_ops.setdefault('Atan', ['paddle.atan'])\n"
                "OpSet15.__init__ = map_atan\n"
            )
        command += "onnx2paddle(sys.argv[1], sys.argv[2], disable_feedback=True)"
        converter_python = os.environ.get("BAOIAD_PADDLE_CONVERTER_PYTHON")
        python = [sys.executable]
        if converter_python:
            interpreter = Path(converter_python)
            if not interpreter.is_absolute() or not interpreter.is_file():
                raise BackendConfigurationError("BAOIAD_PADDLE_CONVERTER_PYTHON must name an absolute Python executable")
            python = [str(interpreter), "-I"]
        result = subprocess.run(
            [*python, "-c", command, str(conversion_source.resolve()), str(target)],
            capture_output=True, text=True,
        )
        inference = target / "inference_model"
        programs = sorted([*inference.glob("*.json"), *inference.glob("*.pdmodel")])
        weights = list(inference.glob("*.pdiparams"))
        if result.returncode or len(programs) != 1 or len(weights) != 1:
            tail = "\n".join(
                stream[-3000:].strip() for stream in (result.stdout, result.stderr) if stream.strip()
            )
            raise BackendConfigurationError(f"Paddle conversion did not produce an inference model. {tail}")
        artifact = Path(shutil.copy2(programs[0], output_dir))
        parameters = Path(shutil.copy2(weights[0], output_dir))

    cpu_profile = os.environ.get("BAOIAD_PADDLE_CPU_PROFILE", "default")
    if cpu_profile not in ("default", "without_onednn"):
        raise BackendConfigurationError("Unknown Paddle CPU execution profile")
    try:
        predictor = create_paddle_predictor(
            artifact, parameters, disable_onednn=cpu_profile == "without_onednn",
        )
    except (RuntimeError, SystemError) as error:
        if (cpu_profile != "default" or
                "Ctx should have corresponding OpInfo pd_op.fused_transpose" not in str(error)):
            raise
        predictor = create_paddle_predictor(artifact, parameters, disable_onednn=True)
        cpu_profile = "without_onednn"
    paddle_inputs = predictor.get_input_names()
    paddle_outputs = [f"fetch_name_{index}" for index in range(len(output_names))]
    if len(paddle_inputs) != 1 or set(predictor.get_output_names()) != set(paddle_outputs):
        raise BackendConfigurationError("Paddle conversion did not retain the ordered tensor graph interface")
    handle = predictor.get_input_handle(paddle_inputs[0])
    sample = example.detach().cpu().numpy()
    handle.reshape(sample.shape)
    handle.copy_from_cpu(np.ascontiguousarray(sample))
    predictor.run()
    outputs = [predictor.get_output_handle(name).copy_to_cpu() for name in paddle_outputs]
    if any(list(value.shape) != shape or str(value.dtype) != dtype or not np.isfinite(value).all()
           for value, shape, dtype in zip(outputs, base["output_shapes"], base["output_dtypes"], strict=True)):
        raise BackendConfigurationError("Paddle graph output shape, dtype, or values changed")
    artifacts = list(dict.fromkeys([artifact.name, parameters.name, onnx_path.name, conversion_source.name]))
    return {
        **base, "artifact": artifact.name, "artifacts": artifacts,
        "paddle_parameters": parameters.name, "paddle_input": paddle_inputs[0],
        "paddle_outputs": paddle_outputs, "paddle_unit_maxpool_lowerings": lowered,
        "paddle_resize_size_bindings": resize_size_bindings,
        "paddle_cpu_profile": cpu_profile,
        "paddle_extra_operator_mappings": {"Atan": "paddle.atan"} if map_atan else {},
    }


def _export_tensorrt(
    wrapper: TensorTreeWrapper,
    example: Tensor,
    output_dir: Path,
    output_names: list[str],
    dynamic_batch: bool,
    precision: str,
    base: dict[str, Any],
) -> dict[str, Any]:
    if example.device.type != "cuda" or example.device.index is None:
        raise BackendConfigurationError(
            "TensorRT export requires a CUDA example tensor bound to the "
            "requested --device cuda:N"
        )
    if not torch.cuda.is_available():
        raise BackendUnavailableError("TensorRT export requires a real CUDA device")
    trt = require_backend_module("tensorrt", feature="TensorRT export")
    onnx_path = output_dir / "graph.onnx"
    with torch.cuda.device(example.device):
        _export_onnx(wrapper, example, onnx_path, output_names, dynamic_batch)
        serialized = _build_tensorrt_engine(
            trt, onnx_path, example, dynamic_batch, precision
        )
    engine_path = output_dir / "graph.engine"
    temporary = engine_path.with_suffix(".engine.tmp")
    temporary.write_bytes(bytes(serialized))
    os.replace(temporary, engine_path)
    return {
        **base,
        "artifact": engine_path.name,
        "artifacts": [engine_path.name, onnx_path.name],
        "builder": "tensorrt_direct_onnx_parser",
        "build_device": str(example.device),
        "fp32_arithmetic": "tf32_disabled" if precision == "fp32" else None,
    }


def _build_tensorrt_engine(trt, onnx_path, example, dynamic_batch, precision):
    """Build only while the caller holds the selected CUDA device context."""

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    explicit_batch = 0
    network_flags = getattr(trt, "NetworkDefinitionCreationFlag", None)
    if network_flags is not None and hasattr(network_flags, "EXPLICIT_BATCH"):
        explicit_batch = 1 << int(network_flags.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        details = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise BackendConfigurationError(f"TensorRT could not parse the ONNX graph: {details}")
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    else:
        config.max_workspace_size = 1 << 30
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise BackendUnavailableError("The selected TensorRT device has no fast FP16 support")
        config.set_flag(trt.BuilderFlag.FP16)
    elif hasattr(trt.BuilderFlag, "TF32"):
        if not hasattr(config, "clear_flag"):
            raise BackendUnavailableError(
                "TensorRT exposes TF32 but this builder config cannot disable it"
            )
        config.clear_flag(trt.BuilderFlag.TF32)
    if dynamic_batch:
        profile = builder.create_optimization_profile()
        shape = list(example.shape)
        profile.set_shape("input", [1, *shape[1:]], shape, [max(8, shape[0]), *shape[1:]])
        config.add_optimization_profile(profile)

    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
    else:
        engine = builder.build_engine(network, config)
        serialized = None if engine is None else engine.serialize()
    if serialized is None:
        raise BackendConfigurationError("TensorRT failed to build a serialized engine")
    return serialized


def _export_openvino(
    wrapper: TensorTreeWrapper,
    example: Tensor,
    output_dir: Path,
    output_names: list[str],
    dynamic_batch: bool,
    precision: str,
    base: dict[str, Any],
) -> dict[str, Any]:
    ov = require_backend_module("openvino", feature="OpenVINO export")
    onnx_path = output_dir / "graph.onnx"
    _export_onnx(wrapper, example, onnx_path, output_names, dynamic_batch)
    if not hasattr(ov, "convert_model") or not hasattr(ov, "save_model"):
        raise BackendUnavailableError(
            "OpenVINO export requires an OpenVINO release exposing convert_model and save_model"
        )
    model = ov.convert_model(onnx_path)
    xml_path = output_dir / "graph.xml"
    ov.save_model(model, xml_path, compress_to_fp16=precision == "fp16")
    bin_path = xml_path.with_suffix(".bin")
    return {
        **base,
        "artifact": xml_path.name,
        "artifacts": [xml_path.name, bin_path.name, onnx_path.name],
    }


def _export_coreai(wrapper, example, output_dir, output_count, base):
    from .coreai_conversion import convert

    interpreter = os.environ.get("BAOIAD_COREAI_CONVERTER_PYTHON")
    if interpreter is None:
        require_backend_module("coreai_torch", feature="Core AI export")
    with tempfile.TemporaryDirectory(prefix="coreai-", dir=output_dir) as scratch:
        work = Path(scratch)
        asset = work / "graph.aimodel"
        with torch.no_grad():
            program = torch.export.export(wrapper, (example,))
        if interpreter:
            source = work / "graph.pt2"
            torch.export.save(program, source)
            command = [
                interpreter, str(Path(__file__).with_name("coreai_conversion.py")),
                str(source), str(asset), str(output_count),
            ]
            try:
                subprocess.run(command, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise BackendUnavailableError("The isolated Core AI converter failed") from exc
            versions = json.loads(asset.with_name("conversion.json").read_text())
        else:
            versions = convert(program, asset, output_count)
        if not (asset.is_file() or (asset.is_dir() and any(p.is_file() for p in asset.rglob("*")))):
            raise BackendConfigurationError("Core AI converter did not publish an asset")
        artifact = output_dir / asset.name
        os.replace(asset, artifact)
    return {
        **base, "artifact": artifact.name, "artifacts": [artifact.name],
        "minimum_deployment_target": "macOS27", "entry_point": "main",
        "converter_environment": versions,
    }


def _export_coreml(
    wrapper: TensorTreeWrapper,
    example: Tensor,
    output_dir: Path,
    output_names: list[str],
    dynamic_batch: bool,
    precision: str,
    base: dict[str, Any],
) -> dict[str, Any]:
    if dynamic_batch:
        raise BackendConfigurationError(
            "Core ML export currently requires a fixed batch; range constraints "
            "are not yet serialized"
        )
    ct = require_backend_module("coremltools", feature="Core ML export")
    target_name = "macOS13" if precision == "fp16" else "macOS12"
    target = getattr(getattr(ct, "target", None), target_name, None)
    if target is None:
        raise BackendUnavailableError(
            f"Core ML export requires coremltools with {target_name} deployment targets"
        )
    traced = torch.jit.trace(wrapper, example, strict=False)
    dtype = np.float16 if precision == "fp16" else np.float32
    converted = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="input", shape=tuple(example.shape), dtype=dtype)],
        outputs=[ct.TensorType(name=name, dtype=dtype) for name in output_names],
        compute_precision=(ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32),
        minimum_deployment_target=target,
    )
    package_path = output_dir / "graph.mlpackage"
    temporary = output_dir / ".graph-tmp.mlpackage"
    if temporary.exists():
        shutil.rmtree(temporary)
    converted.save(temporary)
    if package_path.exists():
        shutil.rmtree(package_path)
    os.replace(temporary, package_path)
    return {
        **base,
        "artifact": package_path.name,
        "artifacts": [package_path.name],
        "minimum_deployment_target": target_name,
    }


__all__ = [
    "TensorTreeWrapper",
    "export_graph",
    "flatten_tensors",
    "unflatten_tensors",
]
