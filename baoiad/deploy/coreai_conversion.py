"""Convert a locally captured, trusted PyTorch export to an Apple Core AI asset."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path


def convert(program, artifact: Path, output_count: int) -> dict[str, str]:
    import coreai_torch

    exported = program.run_decompositions(coreai_torch.get_decomp_table())
    converter = coreai_torch.TorchConverter()
    converter.add_exported_program(
        exported, input_names=["input"],
        output_names=[f"output_{index}" for index in range(output_count)],
    )
    converter.to_coreai().save_asset(artifact)
    return {name: version(name) for name in ("torch", "coreai-torch", "coreai-core")}


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output_count", type=int)
    args = parser.parse_args()
    versions = convert(torch.export.load(args.program), args.artifact, args.output_count)
    args.artifact.with_name("conversion.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    main()
