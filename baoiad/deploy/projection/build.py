"""Build one projection plugin against a locally installed, trusted runtime."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re
import subprocess


def command(backend, destination, *, include=None, library=None, abi=0, arch="sm_80"):
    """Use an argument vector and explicitly selected local headers and binaries."""
    src = Path(__file__).parent.resolve()
    dest = Path(destination).resolve()
    if backend == "coreml":
        return [
            "xcrun", "clang++", "-O3", "-std=c++17", "-fobjc-arc", "-ffp-contract=off",
            "-dynamiclib", "-framework", "Foundation", "-framework", "CoreML",
            str(src / "CoreMLProjection.mm"), "-o", str(dest),
        ]
    if backend == "tensorrt":
        if not re.fullmatch(r"sm_[0-9]{2,3}[a-z]?", arch):
            raise ValueError("Select a CUDA SM architecture such as sm_80.")
        flags = ["-I" + str(Path(include).resolve(strict=True))] if include else []
        return [
            "nvcc", "--shared", "-O3", "-std=c++17", "-arch=" + arch, "--ftz=false", "--fmad=false",
            "-Xcompiler=-fPIC", "-Xcompiler=-Wno-deprecated-declarations", *flags,
            str(src / "TensorRTProjection.cu"),
            str(Path(library).resolve(strict=True)) if library else "-lnvinfer", "-o", str(dest),
        ]
    if backend not in {"onnx", "openvino"} or include is None or abi not in (0, 1):
        raise ValueError("Specify the ONNX Runtime or OpenVINO include directory and C++ ABI.")
    header = "onnxruntime_c_api.h" if backend == "onnx" else "openvino/core/extension.hpp"
    location = Path(include).resolve(strict=True)
    if not (location / header).is_file():
        raise FileNotFoundError(location / header)
    args = [
        os.environ.get("CXX", "g++"), "-O3", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-fPIC",
        "-shared", "-std=c++17", "-march=native", "-ffp-contract=off", "-I" + str(location),
    ]
    if backend == "onnx":
        args.append(str(src / "OrtProjection.cpp"))
    else:
        if library is None:
            raise ValueError("Select the actual libopenvino shared library.")
        lib = Path(library).resolve(strict=True)
        args.extend([str(src / "OpenVinoProjection.cpp"), str(lib), "-Wl,-rpath," + str(lib.parent)])
    return [*args, "-o", str(dest)]


def build(backend, output, **options):
    """Create a fresh build directory and return the resulting plugin path."""
    if (backend == "coreml") != (platform.system() == "Darwin"):
        raise ValueError("Build Core ML on macOS and the remaining plugins on Linux.")
    if backend != "coreml" and platform.system() != "Linux":
        raise ValueError("The provided CPU and TensorRT build recipes require Linux.")
    folder = Path(output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    if backend == "paddle":
        from paddle.utils.cpp_extension import load

        load(name="baoiad_projection_ops", sources=[str(Path(__file__).with_name("PaddleProjection.cc"))],
             build_directory=str(folder), extra_cxx_cflags=["-O3", "-march=native", "-ffp-contract=off"])
        artifact = folder / "baoiad_projection_ops" / "baoiad_projection_ops.so"
    else:
        artifact = folder / ("baoiad_coreml.dylib" if backend == "coreml" else backend + ".so")
        subprocess.run(command(backend, artifact, **options), check=True)
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise RuntimeError(f"Missing compiled extension at {artifact}.")
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["onnx", "openvino", "paddle", "coreml", "tensorrt"])
    parser.add_argument("--output", type=Path, required=True, help="New directory for this build")
    parser.add_argument("--include", type=Path, help="Header directory of the selected runtime")
    parser.add_argument("--library", type=Path, help="Absolute path to libopenvino or libnvinfer")
    parser.add_argument("--abi", type=int, choices=[0, 1], default=0)
    parser.add_argument("--arch", default="sm_80", help="Target SM for TensorRT")
    print(build(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
