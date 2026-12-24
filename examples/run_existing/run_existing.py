#!/usr/bin/env python3
"""Run an existing BaoIAD configuration through the public test entry point."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def repository_root() -> Path:
    """Resolve the repository root after this directory is installed in examples/."""
    return Path(__file__).resolve().parents[2]


def build_command(args: argparse.Namespace, root: Path) -> tuple[list[str], dict[str, str]]:
    config = Path(args.config).expanduser().resolve(strict=True)
    checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
    data_root = Path(args.data_root).expanduser().resolve(strict=True)
    work_dir = Path(args.work_dir).expanduser().resolve()
    test_entry = root / "tools" / "test.py"
    if not test_entry.is_file():
        raise FileNotFoundError(f"BaoIAD test entry point not found: {test_entry}")

    command = [
        sys.executable,
        str(test_entry),
        str(config),
        str(checkpoint),
        "--cpu",
        "--offline",
        "--work-dir",
        str(work_dir),
    ]
    if args.trusted_checkpoint:
        command.append("--trusted-checkpoint")
    if args.cfg_options:
        command.extend(["--cfg-options", *args.cfg_options])

    environment = os.environ.copy()
    environment["BAOIAD_DATA_ROOT"] = str(data_root)
    return command, environment


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Run one existing BaoIAD method on CPU with network access disabled. "
            "This delegates to tools/test.py; it does not wrap or replace the model."
        )
    )
    result.add_argument("--config", required=True, help="BaoIAD config file")
    result.add_argument("--checkpoint", required=True, help="trained/fitted checkpoint")
    result.add_argument(
        "--data-root",
        required=True,
        help="top-level dataset directory used as BAOIAD_DATA_ROOT",
    )
    result.add_argument("--work-dir", default="work_dirs/run_existing_cpu")
    result.add_argument(
        "--trusted-checkpoint",
        action="store_true",
        help="allow a legacy pickle checkpoint only after its provenance is verified",
    )
    result.add_argument(
        "--cfg-options",
        nargs="+",
        default=[],
        help="optional MMEngine key=value overrides forwarded unchanged",
    )
    result.add_argument(
        "--dry-run",
        action="store_true",
        help="validate paths and print the exact command without starting inference",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    command, environment = build_command(args, repository_root())
    print(f"BAOIAD_DATA_ROOT={shlex.quote(environment['BAOIAD_DATA_ROOT'])}")
    print(shlex.join(command))
    if args.dry_run:
        return 0
    Path(args.work_dir).expanduser().mkdir(parents=True, exist_ok=True)
    return subprocess.run(command, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
