"""Exact export-only lowering for integer-upsample adaptive pooling."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from baoiad.deploy import graph as graph_module
from baoiad.deploy.backends import load_graph
from baoiad.deploy.graph import export_graph


pytestmark = pytest.mark.offline


class PoolModule(nn.Module):
    def __init__(self, output_size) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(output_size)

    def forward(self, value):
        return self.pool(value)


@pytest.mark.parametrize(
    ("input_shape", "output_size"),
    [
        ((2, 3, 28, 28), 28),
        ((2, 3, 14, 14), (28, 28)),
        ((2, 3, 7, 5), (14, 15)),
    ],
)
def test_exact_integer_pool_lowering_is_bitwise_and_export_copy_only(
    input_shape,
    output_size,
) -> None:
    source = PoolModule(output_size).eval()
    export_copy = copy.deepcopy(source)
    sample = torch.randn(*input_shape)
    expected = source(sample)

    lowered, records = graph_module._lower_exact_integer_upsample_pools(
        export_copy,
        sample,
    )

    assert isinstance(source.pool, nn.AdaptiveAvgPool2d)
    assert source.pool.output_size == output_size
    assert isinstance(
        lowered.pool,
        graph_module._ExactIntegerUpsampleAdaptiveAvgPool2d,
    )
    assert torch.equal(lowered(sample), expected)
    assert records == [
        {
            "operator": "AdaptiveAvgPool2d",
            "module_paths": ["pool"],
            "strategy": "exact_integer_upsample_repeat_interleave",
            "input_spatial_shapes": [list(input_shape[-2:])],
            "output_spatial_shape": [
                output_size if isinstance(output_size, int) else output_size[0],
                output_size if isinstance(output_size, int) else output_size[1],
            ],
            "fallback_spatial_shapes": [],
            "fixed_spatial_shape_contract": True,
        }
    ]


@pytest.mark.parametrize(
    ("input_shape", "output_size"),
    [
        ((1, 3, 28, 28), 14),
        ((1, 3, 14, 14), (27, 28)),
        ((1, 3, 14, 28), (28, 14)),
    ],
)
def test_pool_lowering_falls_back_for_downsampling_or_noninteger_shapes(
    input_shape,
    output_size,
) -> None:
    source = PoolModule(output_size).eval()
    sample = torch.randn(*input_shape)

    lowered, records = graph_module._lower_exact_integer_upsample_pools(
        source,
        sample,
    )

    assert lowered is source
    assert isinstance(lowered.pool, nn.AdaptiveAvgPool2d)
    assert records == []


@pytest.mark.parametrize("graph_format", ["onnx", "openvino"])
def test_real_pool_export_supports_dynamic_batch_and_records_lowering(
    tmp_path: Path,
    graph_format: str,
) -> None:
    pytest.importorskip("onnx")
    if graph_format == "onnx":
        pytest.importorskip("onnxruntime")
    else:
        pytest.importorskip("openvino")

    source = PoolModule((28, 28)).train()
    original_pool = source.pool
    sample = torch.randn(1, 3, 14, 14)
    metadata = export_graph(
        source,
        sample,
        tmp_path,
        graph_format,
        dynamic_batch=True,
    )

    assert source.pool is original_pool
    assert source.training is True
    assert isinstance(source.pool, nn.AdaptiveAvgPool2d)
    assert metadata["operator_lowerings"] == [
        {
            "operator": "AdaptiveAvgPool2d",
            "module_paths": ["pool"],
            "strategy": "exact_integer_upsample_repeat_interleave",
            "input_spatial_shapes": [[14, 14]],
            "output_spatial_shape": [28, 28],
            "fallback_spatial_shapes": [],
            "fixed_spatial_shape_contract": True,
        }
    ]
    assert metadata["fixed_spatial_shape_contract"] == {
        "dynamic_batch_only": True,
        "operators": [
            {
                "module_paths": ["pool"],
                "input_spatial_shapes": [[14, 14]],
                "output_spatial_shape": [28, 28],
            }
        ],
    }

    batch_two = torch.randn(2, 3, 14, 14)
    execute = load_graph(metadata, tmp_path, "cpu")
    outputs = execute(batch_two.numpy())
    assert len(outputs) == 1
    np.testing.assert_array_equal(outputs[0], source(batch_two).numpy())
