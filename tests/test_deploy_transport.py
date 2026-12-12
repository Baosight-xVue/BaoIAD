"""Structured tensor transport regression tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from baoiad.deploy.backends import load_graph
from baoiad.deploy.graph import export_graph
from baoiad.deploy.transport import (
    PackedModule,
    capture_inputs,
    pack_inputs,
    unpack_inputs,
)


def test_single_tensor_fast_path_preserves_original_object():
    tensor = torch.randn(2, 3)

    packed, layout = capture_inputs((tensor,), {})

    assert packed is tensor
    assert layout == {"kind": "tensor"}
    assert pack_inputs((tensor,), {}, layout) is tensor
    args, kwargs = unpack_inputs(tensor, layout)
    assert args[0] is tensor
    assert kwargs == {}


def test_structured_transport_is_lossless_and_json_serializable():
    first = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    second = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    third = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    args = ([first, second],)
    kwargs = {"features": (third,)}

    packed, layout = capture_inputs(args, kwargs)
    restored_args, restored_kwargs = unpack_inputs(packed, layout)

    json.dumps(layout)
    assert packed.dtype == torch.float32
    assert layout["tails"] == [[3, 4], [5], [2, 2]]
    assert layout["leaf_sizes"] == [12, 5, 4]
    assert layout["dtypes"] == ["torch.float32"] * 3
    assert torch.equal(restored_args[0][0], first)
    assert torch.equal(restored_args[0][1], second)
    assert torch.equal(restored_kwargs["features"][0], third)


def test_structured_transport_freezes_typed_immutable_constants():
    tensor = torch.ones(2, 3)
    constants = ((256, 256), None, True, 7, 1.5, "bilinear")

    packed, layout = capture_inputs((tensor, *constants), {})
    restored_args, restored_kwargs = unpack_inputs(packed, layout)

    json.dumps(layout)
    assert packed.shape == tensor.shape
    assert restored_args[0].shape == tensor.shape
    assert restored_args[1:] == constants
    assert type(restored_args[3]) is bool
    assert type(restored_args[4]) is int
    assert restored_kwargs == {}
    assert pack_inputs((tensor, *constants), {}, layout).shape == tensor.shape
    with pytest.raises(ValueError, match="structure differs"):
        pack_inputs((tensor, (256, 256), None, 1, 7, 1.5, "bilinear"), {}, layout)
    with pytest.raises(ValueError, match="structure differs"):
        pack_inputs((tensor, (224, 224), *constants[1:]), {}, layout)


def test_runtime_pack_supports_dynamic_batch_with_fixed_tensor_tails():
    _, layout = capture_inputs(
        ([torch.zeros(2, 3), torch.ones(2, 4)],),
        {},
    )
    runtime = ([torch.zeros(5, 3), torch.ones(5, 4)],)

    packed = pack_inputs(runtime, {}, layout)
    args, kwargs = unpack_inputs(packed, layout)

    assert packed.shape == (5, 7)
    assert args[0][0].shape == (5, 3)
    assert args[0][1].shape == (5, 4)
    assert kwargs == {}


def test_packed_module_reconstructs_original_call_without_changing_parameters():
    class StructuredModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0))

        def forward(self, features, *, residual):
            return (features[0] + residual) * self.scale

    module = StructuredModule()
    features = [torch.ones(2, 3)]
    residual = torch.full((2, 3), 4.0)
    packed, layout = capture_inputs((features,), {"residual": residual})
    original_keys = list(module.state_dict())

    output = PackedModule(module, layout)(packed)

    assert torch.equal(output, torch.full((2, 3), 10.0))
    assert list(module.state_dict()) == original_keys == ["scale"]


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((), {}, ValueError, "at least one Tensor"),
        ((torch.tensor(1.0), torch.ones(2, 1)), {}, ValueError, "rank at least 1"),
        ((torch.ones(2, 1), torch.ones(3, 1)), {}, ValueError, "share batch size"),
        (
            (torch.ones(2, 1, dtype=torch.float16), torch.ones(2, 1)),
            {},
            TypeError,
            "share one dtype",
        ),
        (
            (torch.ones(2, 1, dtype=torch.float64), torch.ones(2, 1)),
            {},
            TypeError,
            "float16 or float32",
        ),
        ((torch.ones(2, 1), object()), {}, TypeError, "arbitrary objects"),
        (
            (torch.ones(2, 1),),
            {"callback": lambda value: value},
            TypeError,
            "callables are unsupported",
        ),
        ((float("nan"), torch.ones(2, 1)), {}, TypeError, "must be finite"),
    ],
)
def test_capture_rejects_non_transportable_structures(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        capture_inputs(args, kwargs)


def test_capture_rejects_constant_only_calls_without_tensor_leaves():
    with pytest.raises(ValueError, match="at least one Tensor"):
        capture_inputs(((256, 256), None, True), {})


def test_runtime_pack_rejects_structure_tail_and_dtype_changes():
    _, layout = capture_inputs(
        ([torch.zeros(2, 3), torch.ones(2, 4)],),
        {},
    )

    with pytest.raises(ValueError, match="structure differs"):
        pack_inputs((torch.zeros(2, 7),), {}, layout)
    with pytest.raises(ValueError, match="fixed-resolution tails"):
        pack_inputs(
            ([torch.zeros(2, 5), torch.ones(2, 4)],),
            {},
            layout,
        )
    with pytest.raises(TypeError, match="share one dtype"):
        pack_inputs(
            ([torch.zeros(2, 3, dtype=torch.float16), torch.ones(2, 4)],),
            {},
            layout,
        )


def test_unpack_rejects_wrong_width_and_dtype():
    _, layout = capture_inputs(
        ([torch.zeros(2, 3), torch.ones(2, 4)],),
        {},
    )

    with pytest.raises(ValueError, match="width differs"):
        unpack_inputs(torch.zeros(2, 8), layout)
    with pytest.raises(TypeError, match="dtype differs"):
        unpack_inputs(torch.zeros(2, 7, dtype=torch.float16), layout)


def test_real_onnx_structured_transport_supports_dynamic_batch_when_available(
    tmp_path,
):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    class TinyStructured(nn.Module):
        def forward(self, features, *, residual):
            batch_size = features[0].shape[0]
            first = features[0].reshape(batch_size, -1)
            second = features[1].reshape(batch_size, -1)
            return torch.cat(
                (first[:, :2] + residual, second[:, :2] * 2),
                dim=1,
            )

    module = TinyStructured().eval()
    sample_args = (
        [
            torch.arange(6, dtype=torch.float32).reshape(1, 2, 3),
            torch.arange(4, dtype=torch.float32).reshape(1, 4),
        ],
    )
    sample_kwargs = {"residual": torch.ones(1, 2, dtype=torch.float32)}
    sample_packed, layout = capture_inputs(sample_args, sample_kwargs)
    metadata = export_graph(
        PackedModule(module, layout),
        sample_packed,
        tmp_path,
        "onnx",
        dynamic_batch=True,
    )
    infer = load_graph(metadata, tmp_path, "cpu")

    runtime_args = (
        [
            torch.arange(12, dtype=torch.float32).reshape(2, 2, 3),
            torch.arange(8, dtype=torch.float32).reshape(2, 4),
        ],
    )
    runtime_kwargs = {"residual": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    runtime_packed = pack_inputs(runtime_args, runtime_kwargs, layout)
    expected = module(*runtime_args, **runtime_kwargs).detach().numpy()
    actual = infer(runtime_packed.detach().numpy())[0]

    assert metadata["dynamic_batch"] is True
    assert sample_packed.shape[0] == 1
    assert runtime_packed.shape[0] == 2
    assert actual.shape == expected.shape == (2, 4)
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_real_onnx_frozen_resize_constant_supports_dynamic_batch_when_available(
    tmp_path,
):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    class TinyResize(nn.Module):
        def forward(self, inputs, size):
            return torch.nn.functional.interpolate(
                inputs,
                size=size,
                mode="bilinear",
                align_corners=False,
            )

    module = TinyResize().eval()
    sample_args = (torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2), (4, 4))
    sample_packed, layout = capture_inputs(sample_args, {})
    metadata = export_graph(
        PackedModule(module, layout),
        sample_packed,
        tmp_path,
        "onnx",
        dynamic_batch=True,
    )
    infer = load_graph(metadata, tmp_path, "cpu")

    runtime_args = (
        torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2),
        (4, 4),
    )
    runtime_packed = pack_inputs(runtime_args, {}, layout)
    expected = module(*runtime_args).detach().numpy()
    actual = infer(runtime_packed.detach().numpy())[0]

    assert sample_packed.shape == (1, 4)
    assert runtime_packed.shape == (2, 4)
    assert actual.shape == expected.shape == (2, 1, 4, 4)
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
