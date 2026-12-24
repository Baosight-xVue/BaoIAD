"""Build the optional Linux CPU PatchCore operator against the local PyTorch ABI."""

import argparse
import os
import platform
from pathlib import Path
import subprocess
import tempfile


def build(include: Path, output: Path) -> None:
    import torch

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("AuthorConvB1 currently targets Linux x86-64.")
    include = include.resolve(strict=True)
    if not (include / "onnxruntime_c_api.h").is_file():
        raise FileNotFoundError(
            "Pass the ONNX Runtime C API header directory via --include."
        )
    root = Path(torch.__file__).resolve().parent
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    source = Path(__file__).with_name("AuthorConvB1.cpp")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        so = Path(tmp) / "author_conv.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-shared",
                "-O2",
                "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                f"-I{include}",
                f"-I{root / 'include'}",
                str(source),
                f"-L{root / 'lib'}",
                f"-Wl,-rpath,{root / 'lib'}",
                "-ltorch_cpu",
                "-lc10",
                "-o",
                str(so),
            ],
            check=True,
        )
        import onnxruntime as ort

        ort.SessionOptions().register_custom_ops_library(str(so))
        os.link(so, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.include, args.output)
