"""Lossless structured-tensor transport for single-input graph backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from baoiad.deploy.graph import flatten_tensors, unflatten_tensors


_SUPPORTED_DTYPES = frozenset({torch.float16, torch.float32})


def capture_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Tensor, dict[str, Any]]:
    """Capture a module call as one tensor plus JSON-serializable layout."""
    _validate_call_containers(args, kwargs)
    if len(args) == 1 and isinstance(args[0], Tensor) and not kwargs:
        return args[0], {"kind": "tensor"}

    leaves, tree = _flatten_call(args, kwargs)
    batch_size, dtype = _validate_leaves(leaves)
    tails = [list(leaf.shape[1:]) for leaf in leaves]
    leaf_sizes = [leaf.numel() // batch_size for leaf in leaves]
    layout = {
        "kind": "packed",
        "tree": tree,
        "tails": tails,
        "leaf_sizes": leaf_sizes,
        "dtypes": [str(leaf.dtype) for leaf in leaves],
    }
    packed = torch.cat(
        [leaf.reshape(batch_size, leaf_size) for leaf, leaf_size in zip(leaves, leaf_sizes)],
        dim=1,
    )
    if packed.dtype != dtype:
        raise RuntimeError("Structured tensor packing unexpectedly changed dtype")
    return packed, layout


def pack_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    layout: Mapping[str, Any],
) -> Tensor:
    """Pack a runtime call according to a previously captured layout."""
    _validate_call_containers(args, kwargs)
    kind = layout.get("kind") if isinstance(layout, Mapping) else None
    if kind == "tensor":
        if len(args) != 1 or not isinstance(args[0], Tensor) or kwargs:
            raise ValueError(
                "Tensor transport layout requires exactly one Tensor positional "
                "argument and no keyword arguments"
            )
        return args[0]
    if kind != "packed":
        raise ValueError(f"Unknown input transport layout kind: {kind!r}")

    leaves, tree = _flatten_call(args, kwargs)
    if tree != layout.get("tree"):
        raise ValueError("Runtime input structure differs from the captured layout")
    batch_size, dtype = _validate_leaves(leaves)
    tails = _layout_sequence(layout, "tails")
    leaf_sizes = _layout_sequence(layout, "leaf_sizes")
    dtypes = _layout_sequence(layout, "dtypes")
    if not (len(leaves) == len(tails) == len(leaf_sizes) == len(dtypes)):
        raise ValueError("Captured input layout leaf metadata is inconsistent")

    runtime_tails = [list(leaf.shape[1:]) for leaf in leaves]
    if runtime_tails != list(tails):
        raise ValueError(
            "Runtime input tensor shapes differ from the captured fixed-resolution tails"
        )
    runtime_dtypes = [str(leaf.dtype) for leaf in leaves]
    if runtime_dtypes != list(dtypes):
        raise TypeError("Runtime input tensor dtypes differ from the captured layout")
    expected_sizes = [int(size) for size in leaf_sizes]
    actual_sizes = [leaf.numel() // batch_size for leaf in leaves]
    if actual_sizes != expected_sizes:
        raise ValueError("Runtime input tensor sizes differ from the captured layout")

    packed = torch.cat(
        [leaf.reshape(batch_size, size) for leaf, size in zip(leaves, expected_sizes)],
        dim=1,
    )
    if packed.dtype != dtype:
        raise RuntimeError("Structured tensor packing unexpectedly changed dtype")
    return packed


def unpack_inputs(
    packed: Tensor,
    layout: Mapping[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Reconstruct positional and keyword arguments from one packed tensor."""
    if not isinstance(packed, Tensor):
        raise TypeError("Packed graph input must be one torch.Tensor")
    kind = layout.get("kind") if isinstance(layout, Mapping) else None
    if kind == "tensor":
        return (packed,), {}
    if kind != "packed":
        raise ValueError(f"Unknown input transport layout kind: {kind!r}")
    if packed.ndim != 2:
        raise ValueError(
            f"Packed structured input must have rank 2, got rank {packed.ndim}"
        )

    tails = _layout_sequence(layout, "tails")
    leaf_sizes = [int(size) for size in _layout_sequence(layout, "leaf_sizes")]
    dtypes = list(_layout_sequence(layout, "dtypes"))
    if not (len(tails) == len(leaf_sizes) == len(dtypes)) or not leaf_sizes:
        raise ValueError("Captured input layout leaf metadata is inconsistent")
    if packed.shape[1] != sum(leaf_sizes):
        raise ValueError(
            "Packed input width differs from the captured tensor leaf sizes"
        )
    packed_dtype = str(packed.dtype)
    if any(dtype != packed_dtype for dtype in dtypes):
        raise TypeError("Packed input dtype differs from the captured layout")

    batch_size = packed.shape[0]
    sections = torch.split(packed, leaf_sizes, dim=1)
    leaves = [
        section.reshape(batch_size, *[int(dim) for dim in tail])
        for section, tail in zip(sections, tails)
    ]
    call = unflatten_tensors(leaves, layout.get("tree", {}))
    if not isinstance(call, Mapping) or set(call) != {"args", "kwargs"}:
        raise ValueError("Captured input tree is not a module-call layout")
    args = call["args"]
    kwargs = call["kwargs"]
    if not isinstance(args, tuple) or not isinstance(kwargs, dict):
        raise ValueError("Captured input tree reconstructed invalid call containers")
    return args, kwargs


class PackedModule(nn.Module):
    """Expose a structured-input module through one packed Tensor argument."""

    def __init__(self, module: nn.Module, layout: Mapping[str, Any]) -> None:
        super().__init__()
        if not isinstance(module, nn.Module):
            raise TypeError("PackedModule requires one torch.nn.Module")
        self.module = module
        self.layout = dict(layout)

    def forward(self, packed: Tensor) -> Any:
        args, kwargs = unpack_inputs(packed, self.layout)
        return self.module(*args, **kwargs)


def _validate_call_containers(args: Any, kwargs: Any) -> None:
    if not isinstance(args, tuple):
        raise TypeError("Structured transport args must be a tuple")
    if not isinstance(kwargs, dict) or not all(
        isinstance(key, str) for key in kwargs
    ):
        raise TypeError("Structured transport kwargs must be a string-keyed dict")


def _flatten_call(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[list[Tensor], dict[str, Any]]:
    try:
        leaves, tree = flatten_tensors(
            {"args": args, "kwargs": kwargs},
            allow_constants=True,
        )
    except TypeError as exc:
        if "constants must be finite" in str(exc):
            raise
        raise TypeError(
            "Structured deployment inputs may contain only Tensor leaves and "
            "immutable JSON constants; arbitrary objects and callables are unsupported"
        ) from exc
    if not leaves:
        raise ValueError("Structured deployment inputs require at least one Tensor leaf")
    return leaves, tree


def _validate_leaves(leaves: Sequence[Tensor]) -> tuple[int, torch.dtype]:
    first = leaves[0]
    if first.ndim < 1:
        raise ValueError("Structured deployment Tensor leaves must have rank at least 1")
    if first.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("Structured deployment supports only float16 or float32 tensors")
    batch_size = int(first.shape[0])
    if batch_size < 1:
        raise ValueError("Structured deployment requires a non-empty batch dimension")
    dtype = first.dtype
    device = first.device
    for leaf in leaves:
        if leaf.ndim < 1:
            raise ValueError(
                "Structured deployment Tensor leaves must have rank at least 1"
            )
        if int(leaf.shape[0]) != batch_size:
            raise ValueError("Structured deployment Tensor leaves must share batch size")
        if leaf.dtype != dtype:
            raise TypeError("Structured deployment Tensor leaves must share one dtype")
        if leaf.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(
                "Structured deployment supports only float16 or float32 tensors"
            )
        if leaf.device != device:
            raise ValueError("Structured deployment Tensor leaves must share one device")
    return batch_size, dtype


def _layout_sequence(layout: Mapping[str, Any], key: str) -> Sequence[Any]:
    value = layout.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"Captured input layout has invalid {key!r} metadata")
    return value


__all__ = ["PackedModule", "capture_inputs", "pack_inputs", "unpack_inputs"]
