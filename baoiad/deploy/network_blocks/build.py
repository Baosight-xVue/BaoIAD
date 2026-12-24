"""Build one optional adapter against an installed runtime and matching SDK."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("format", choices=["onnx", "paddle", "coreml", "tensorrt"])
    p.add_argument("directory", type=Path)
    p.add_argument("--include", type=Path)
    p.add_argument("--library-path", type=Path)
    p.add_argument("--arch", default="sm_80")
    args = p.parse_args()
    src = Path(__file__).resolve().parent
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.format == "paddle":
        from paddle.utils.cpp_extension import load

        directory = out / "paddle"
        directory.mkdir(exist_ok=True)
        load(
            name="baoiad_aten_ops",
            sources=[str(src / "PaddleBlocks.cc")],
            build_directory=str(directory),
            extra_cxx_cflags=["-O2", "-I" + str(src)],
            verbose=True,
        )
        return
    if args.format == "onnx":
        if not args.include:
            p.error("--include must contain onnxruntime_c_api.h")
        cmd = [
            os.environ.get("CXX", "g++"),
            "-shared",
            "-fPIC",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-I",
            str(args.include),
            str(src / "OrtBlocks.cpp"),
            "-o",
            str(out / "ort.so"),
        ]
    elif args.format == "coreml":
        cmd = [
            "xcrun",
            "clang++",
            "-dynamiclib",
            "-fobjc-arc",
            str(src / "AppleBlocks.mm"),
            "-framework",
            "CoreML",
            "-framework",
            "Foundation",
            "-o",
            str(out / "blocks.dylib"),
        ]
    else:
        cmd = [
            "nvcc",
            "--shared",
            "-arch=" + args.arch,
            "-Xcompiler=-fPIC",
            "-Xcompiler=-Wno-deprecated-declarations",
        ]
        if args.include:
            cmd += ["-I", str(args.include)]
        if args.library_path:
            cmd += ["-L", str(args.library_path)]
        cmd += [str(src / "TrtBlocks.cu"), "-lnvinfer", "-o", str(out / "trt.so")]
    subprocess.run([*cmd, "-O2", "-std=c++17"], check=True)


if __name__ == "__main__":
    main()
