"""Static TensorRT network of ATen/CUDA execution blocks. GPU to GPU edges only."""

import ctypes as ct
import functools
import weakref

import numpy as np
import torch

from ._program import check, sha
from ._runtime import lib

P = ct.c_void_p
I = ct.c_int
S = ct.c_size_t


@functools.lru_cache(None)
def api():
    x = ct.CDLL(str(lib("tensorrt")))
    for name, (args, t) in dict(
        build=([P, I, ct.POINTER(S)], P),
        release=([P], None),
        open=([P, P, S], P),
        run=([P, P, P], I),
        close=([P], None),
        version=([], I),
        device=([], ct.c_char_p),
    ).items():
        fn = getattr(x, "baoiad_trt_" + name)
        fn.argtypes = args
        fn.restype = t
        setattr(x, name, fn)
    x.device_copy.argtypes = [P, P, S, P]
    x.device_copy.restype = I
    return x


def write_trt(path, ops):
    torch.cuda.init()
    x = api()
    v = np.asarray(ops, dtype=np.int32)
    n = S()
    ptr = x.build(v.ctypes.data, len(ops), ct.byref(n))
    check(ptr and n.value, "TensorRT compile")
    try:
        (path / "network.plan").write_bytes(ct.string_at(ptr, n.value))
    finally:
        x.release(ptr)


def gpu_block(p, i, source, dest, a, b, stream):
    check(p.device.startswith("cuda") and stream, "TensorRT block requires CUDA")
    ss = torch.cuda.ExternalStream(stream, device=p.device)
    with torch.inference_mode(), torch.cuda.stream(ss):
        x = torch.empty(a, device=p.device, dtype=torch.float32)
        check(api().device_copy(x.data_ptr(), source, a * 4, stream) == 0, "input CUDA")
        z = p.block(i, x)
        check(
            z.is_cuda
            and z.is_contiguous()
            and z.numel() == b
            and z.dtype == torch.float32,
            "CUDA block output contract",
        )
        check(api().device_copy(dest, z.data_ptr(), b * 4, stream) == 0, "output CUDA")


def runtime(path, ops, info):
    x = api()
    buf = (path / "network.plan").read_bytes()
    spec = np.array([*ops[0][:3], ops[-1][3]], dtype=np.int32)
    s = x.open(spec.ctypes.data, buf, len(buf))
    check(s, "TensorRT engine deserialization")
    info.update(
        runtime="TensorRT",
        version=x.version(),
        device=x.device().decode(),
        stream="non-default CUDA, device-to-device block edges",
        sha=sha(path / "network.plan"),
    )

    def run(a):
        y = np.empty(ops[-1][3], dtype=np.float32)
        check(x.run(s, a.ctypes.data, y.ctypes.data) == 0, "TensorRT execute")
        return y

    weakref.finalize(run, x.close, s)
    return run
