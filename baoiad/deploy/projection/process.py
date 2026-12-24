"""Isolated local projection sessions for optional runtimes with separate ABIs.

The trusted caller chooses the executable, plugin and environment. Only typed
fixed-shape FP32 arrays cross the pipes. No pickle, source code, or requests for
filesystem access are exchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .bridge import _read, checksum


def _read_exact(stream, length):
    buf = bytearray(length)
    view = memoryview(buf)
    while view:
        n = stream.readinto(view)
        if not n:
            raise RuntimeError("Projection worker exited before the end of its output.")
        view = view[n:]
    return buf


def _size(shape):
    import math
    if (not isinstance(shape, list) or len(shape) != 4 or shape[0] != 1
            or any(type(dim) is not int or dim <= 0 or dim > 16384 for dim in shape)
            or math.prod(shape) > (1 << 27)):
        raise ValueError("Unsupported worker geometry.")
    return 4 * math.prod(shape)


def _identity(root, spec):
    doc = _read(root.parent)
    i = int(root.name[1:])
    if root.name != f"p{i}" or i < 0 or spec != doc["profiles"][i]:
        raise ValueError("Worker profile does not match the artifact.")
    return checksum(root.parent / "projection.json"), doc["format"], i


class _Process:
    def __init__(self, command, env, root, spec, target, library):
        self.spec = spec
        self.nin = _size(spec["input"])
        self.nout = _size(spec["output"])
        digest, fmt, index = _identity(root, spec)
        if fmt != target:
            raise ValueError("Projection backend mismatch.")
        self.child = subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, close_fds=True)
        try:
            header = self.child.stdout.readline(8192)
            self.info = json.loads(header)
            if (self.info["artifact"] != digest or self.info["profile_index"] != index
                    or self.info["format"] != target or not self.info["runtime"]
                    or self.info["extension_sha256"] != checksum(library)):
                raise RuntimeError("Projection worker identity check failed.")
        except BaseException:
            self.child.kill()
            self.child.wait()
            self.child.stdin.close()
            self.child.stdout.close()
            raise

    def __call__(self, x):
        if x.dtype != np.float32 or list(x.shape) != self.spec["input"] or x.nbytes != self.nin:
            raise ValueError("Invalid worker input.")
        self.child.stdin.write(x.tobytes())
        self.child.stdin.flush()
        answer = _read_exact(self.child.stdout, self.nout)
        return np.frombuffer(answer, dtype=np.float32).reshape(self.spec["output"])

    def close(self):
        if self.child.stdin.closed:
            return
        self.child.stdin.close()
        try:
            if self.child.wait(timeout=30):
                raise RuntimeError("The projection worker failed.")
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
            raise
        finally:
            self.child.stdout.close()


def isolated_loader(python, *, env=None, prefix=()):
    """Use as the 'loader' option of MountedProjection, passing a trusted plugin."""
    def load(target, root, spec, plugin):
        library = Path(plugin).resolve(strict=True)
        command = [*prefix, str(python), "-m", "baoiad.deploy.projection.process",
                   target, str(root), str(library)]
        session = _Process(command, env, root, spec, target, library)
        return session, session.info
    return load


def main():
    target, path, library = sys.argv[1:]
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # Framework logging cannot corrupt the array stream.
    root = Path(path).resolve(strict=True)
    meta = _read(root.parent)
    spec = meta["profiles"][int(root.name[1:])]
    digest, fmt, index = _identity(root, spec)
    if target != fmt:
        raise ValueError("Unexpected runtime.")
    if target in ("onnx", "openvino"):
        from .cpu import load_cpu as load
    elif target == "paddle":
        from .paddle_backend import load
    elif target == "tensorrt":
        from .tensorrt_backend import load
    else:
        raise ValueError(target)
    execute, info = load(target, root, spec, library)
    meta = dict(info, artifact=digest, format=fmt, profile_index=index)
    output.write(json.dumps(meta, allow_nan=False).encode() + b"\n")
    output.flush()
    nin, nout = _size(spec["input"]), _size(spec["output"])
    stream = sys.stdin.buffer
    try:
        while True:
            head = stream.read(1)
            if not head:
                break
            x = np.frombuffer(head + _read_exact(stream, nin - 1), dtype=np.float32)
            y = execute(x.reshape(spec["input"]))
            if (y.dtype != np.float32 or list(y.shape) != spec["output"] or y.nbytes != nout
                    or not np.isfinite(y).all()):
                raise ValueError("Invalid worker output.")
            output.write(y.tobytes())
            output.flush()
    finally:
        output.close()
        if hasattr(execute, "close"):
            execute.close()


if __name__ == "__main__":
    main()
