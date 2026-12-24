"""Static PaddlePaddle inference graphs for FP32 learned projections.

Compile PaddleProjection.cc with the matching Paddle installation. Use a worker
when the serving application's Python binary and Paddle require different ABIs.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .bridge import checksum


@lru_cache(maxsize=1)
def _extension(path: str):
    import paddle
    from paddle.utils.cpp_extension.extension_utils import _import_module_from_library

    paddle.set_device("cpu")
    library = Path(path).resolve(strict=True)
    if library.name != "baoiad_projection_ops.so":
        raise ValueError("Use the baoiad_projection_ops CPU extension.")
    return _import_module_from_library(library.stem, str(library.parent))


def writer(library):
    """Bind the native custom operator while serializing a static graph."""
    import paddle
    ext = _extension(str(Path(library).resolve(strict=True)))

    class Projection(paddle.nn.Layer):
        def __init__(self, spec, weight, bias):
            super().__init__()
            self.register_buffer("weight", paddle.to_tensor(weight))
            self.register_buffer("bias", paddle.to_tensor(bias))
            self.stride = spec["stride"]
            self.pad = spec["pad"]
            self.has_bias = (spec.get("reduction", 0) | int(spec["bias"]))

        def forward(self, image):
            return ext.baoiad_fp32_projection(
                image, self.weight, self.bias, self.stride, self.pad, self.has_bias)

    def write(path, spec, weight, bias):
        inputs = [paddle.static.InputSpec(shape=spec["input"], dtype="float32", name="image")]
        graph = paddle.jit.to_static(Projection(spec, weight, bias).eval(),
                                     input_spec=inputs, full_graph=True)
        paddle.jit.save(graph, str(path / "image_stem"))
        program = (path / "image_stem.json").read_bytes()
        if b"baoiad_fp32_projection" not in program:
            raise RuntimeError("Missing PaddlePaddle projection operator.")
        if not (path / "image_stem.pdiparams").is_file():
            raise RuntimeError("Missing learned parameters.")

    return write


def load(target, root, spec, plugin):
    import paddle

    if target != "paddle":
        raise ValueError(target)
    library = Path(plugin).resolve(strict=True)
    _extension(str(library))
    if b"baoiad_fp32_projection" not in (root / "image_stem.json").read_bytes():
        raise ValueError("Not a BaoIAD PaddlePaddle projection graph.")
    program = paddle.jit.load(str(root / "image_stem"))
    program.eval()

    def run(x):
        if x.dtype != np.float32 or list(x.shape) != spec["input"]:
            raise ValueError("Invalid projection input.")
        with paddle.no_grad():
            value = program(paddle.to_tensor(x))
        if not value.place.is_cpu_place() or value.dtype != paddle.float32:
            raise RuntimeError("The custom Paddle projection must run in FP32 on CPU.")
        return value.numpy()

    return run, dict(runtime="PaddlePaddle JIT", version=paddle.__version__,
                     device="cpu", extension_sha256=checksum(library))
