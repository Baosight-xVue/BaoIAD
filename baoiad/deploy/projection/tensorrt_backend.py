"""TensorRT FP32 image projection with embedded constants and an ordered CUDA plugin."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bridge import checksum

_P = ct.c_void_p
_Size = ct.c_size_t
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_f32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=4, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def _library(name):
    lib = ct.CDLL(name)
    signatures = {
        "build": ([_i32, _f32, _f32, ct.POINTER(_Size)], _P), "release": ([_P], None),
        "open": ([_i32, ct.c_char_p, _Size], _P), "run": ([_P, _f32, _f32], ct.c_int),
        "close": ([_P], None), "version": ([], ct.c_int), "device": ([], ct.c_char_p)}
    for key, (args, ret) in signatures.items():
        fn = getattr(lib, "baoiad_trt_" + key)
        fn.argtypes = args
        fn.restype = ret
    if not 100000 <= lib.baoiad_trt_version() < 110000:
        raise RuntimeError("This plugin requires TensorRT 10.")
    return lib


def _geometry(spec):
    n, c, h, w = spec["input"]
    _, o, _, _ = spec["output"]
    k, s, p = spec["kernel"], spec["stride"], spec["pad"]
    dims = [c, h, w, k, o, s, p, (spec.get("reduction", 0) | int(spec["bias"]))]
    if n != 1 or any(type(v) is not int or v < 0 or v > 16384 for v in dims) or not s:
        raise ValueError("Invalid TensorRT profile.")
    if spec["output"] != [1, o, (h + 2*p - k) // s + 1, (w + 2*p - k) // s + 1]:
        raise ValueError("Output shape does not match the TensorRT projection.")
    return np.array(dims, dtype=np.int32)


def writer(plugin):
    lib = _library(str(Path(plugin).resolve(strict=True)))

    def write(path, spec, weight, bias):
        dims = _geometry(spec)
        c, _, _, k, o, _, _, _ = dims
        if weight.shape != (k, k, c, o) or bias.shape != (1, 1, 1, o):
            raise ValueError("Invalid TensorRT layer parameters.")
        size = _Size()
        handle = lib.baoiad_trt_build(dims, weight, bias, ct.byref(size))
        if not handle or not size.value:
            raise RuntimeError("TensorRT build failed.")
        try:
            (path / "projection.plan").write_bytes(ct.string_at(handle, size.value))
        finally:
            lib.baoiad_trt_release(handle)
    return write


class _Session:
    def __init__(self, lib, spec, blob):
        self.lib = lib
        self.spec = spec
        self.ptr = lib.baoiad_trt_open(_geometry(spec), blob, len(blob))
        if not self.ptr:
            raise RuntimeError("TensorRT engine deserialization failed.")

    def __call__(self, x):
        if not self.ptr or list(x.shape) != self.spec["input"] or x.dtype != np.float32:
            raise ValueError("Inactive TensorRT session or invalid input.")
        out = np.empty(self.spec["output"], dtype=np.float32)
        if self.lib.baoiad_trt_run(self.ptr, np.ascontiguousarray(x), out):
            raise RuntimeError("TensorRT enqueue failed.")
        return out

    def close(self):
        if self.ptr:
            self.lib.baoiad_trt_close(self.ptr)
            self.ptr = None


def load(target, root, spec, plugin):
    if target != "tensorrt":
        raise ValueError(target)
    path = Path(plugin).resolve(strict=True)
    lib = _library(str(path))
    device = lib.baoiad_trt_device()
    if not device:
        raise RuntimeError("TensorRT requires a CUDA device.")
    session = _Session(lib, spec, (root / "projection.plan").read_bytes())
    return session, dict(runtime="TensorRT", device=device.decode(), version=lib.baoiad_trt_version(),
                         extension_sha256=checksum(path), tensor_format="FP32 LINEAR, TF32 disabled")
