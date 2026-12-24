#!/usr/bin/env python3
"""Create synthetic data, fit GANomaly briefly, reload it, and run CPU inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _image(seed: int, *, anomalous: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = np.full((32, 32, 3), 96, dtype=np.uint8)
    image += rng.integers(0, 12, image.shape, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    if anomalous:
        image[10:22, 12:20] = np.array([240, 30, 30], dtype=np.uint8)
        mask[10:22, 12:20] = 255
    return image, mask


def make_demo_dataset(root: Path) -> None:
    category = root / "mvtec_ad" / "bottle"
    train = category / "train" / "good"
    test_good = category / "test" / "good"
    test_bad = category / "test" / "crack"
    masks = category / "ground_truth" / "crack"
    for directory in (train, test_good, test_bad, masks):
        directory.mkdir(parents=True, exist_ok=True)
    for index in range(4):
        image, _ = _image(index)
        Image.fromarray(image).save(train / f"{index:03d}.png")
    image, _ = _image(10)
    Image.fromarray(image).save(test_good / "000.png")
    image, mask = _image(11, anomalous=True)
    Image.fromarray(image).save(test_bad / "001.png")
    Image.fromarray(mask).save(masks / "001_mask.png")


def _run(command: list[str], *, environment: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, env=environment, check=True)


def load_predictions(path: Path) -> list[dict]:
    """Load arrays written by the public ``baoiad predict`` command."""
    index = json.loads((path / "predictions.json").read_text())
    records = []
    for row in index["rows"]:
        record = {"input_id": row["input_id"]}
        with np.load(path / row["arrays"], allow_pickle=False) as arrays:
            record.update({name: arrays[name].copy() for name in row["fields"]})
        records.append(record)
    return records


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "No-input CPU smoke: generate six synthetic images, train two GANomaly "
            "updates, reload the MMEngine checkpoint with tools/test.py, then export "
            "and independently reload native and TorchScript BaoIAD bundles."
        )
    )
    result.add_argument(
        "--output-root",
        type=Path,
        default=Path("work_dirs/run_existing_demo"),
        help="parent for a unique run directory",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root = repository_root()
    args.output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="ganomaly-synthetic-", dir=args.output_root)).resolve()
    data_root = run / "data"
    make_demo_dataset(data_root)

    config = Path(__file__).with_name("synthetic_ganomaly_demo.py").resolve()
    train_dir = run / "train"
    test_dir = run / "test"
    checkpoint = train_dir / "epoch_1.pth"
    native_bundle = run / "native-bundle"
    torchscript_bundle = run / "torchscript-bundle"
    native_predictions = run / "native-predictions"
    torchscript_predictions = run / "torchscript-predictions"
    parity = run / "torchscript-parity.json"
    negative_parity = run / "intentional-negative-parity.json"
    sample = data_root / "mvtec_ad" / "bottle" / "test" / "good" / "000.png"
    manifest = run / "test-inputs.json"
    manifest.write_text(
        json.dumps(
            [
                {"img_path": str(sample), "input_id": "synthetic-good"},
                {
                    "img_path": str(
                        data_root / "mvtec_ad" / "bottle" / "test" / "crack" / "001.png"
                    ),
                    "input_id": "synthetic-crack",
                },
            ],
            indent=2,
        )
        + "\n"
    )
    environment = os.environ.copy()
    environment.update(
        BAOIAD_DATA_ROOT=str(data_root),
        CUDA_VISIBLE_DEVICES="",
        PYTORCH_MPS_DISABLE="1",
    )

    _run(
        [
            sys.executable,
            str(root / "tools" / "train.py"),
            str(config),
            "--cpu",
            "--offline",
            "--work-dir",
            str(train_dir),
        ],
        environment=environment,
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"training did not create {checkpoint}")
    _run(
        [
            sys.executable,
            str(root / "tools" / "test.py"),
            str(config),
            str(checkpoint),
            "--cpu",
            "--offline",
            "--trusted-checkpoint",
            "--work-dir",
            str(test_dir),
        ],
        environment=environment,
    )
    _run(
        [
            sys.executable,
            "-m",
            "baoiad",
            "export",
            "--config",
            str(config),
            "--checkpoint",
            str(checkpoint),
            "--method",
            "ganomaly",
            "--output",
            str(native_bundle),
            "--format",
            "torch",
            "--sample",
            str(sample),
            "--device",
            "cpu",
            "--trusted-checkpoint",
        ],
        environment=environment,
    )
    _run(
        [
            sys.executable,
            "-m",
            "baoiad",
            "predict",
            "--model",
            str(native_bundle),
            "--source-manifest",
            str(manifest),
            "--output",
            str(native_predictions),
            "--device",
            "cpu",
            "--trusted-checkpoint",
        ],
        environment=environment,
    )
    _run(
        [
            sys.executable,
            "-m",
            "baoiad",
            "export",
            "--config",
            str(config),
            "--checkpoint",
            str(checkpoint),
            "--method",
            "ganomaly",
            "--output",
            str(torchscript_bundle),
            "--format",
            "torchscript",
            "--sample",
            str(sample),
            "--device",
            "cpu",
            "--trusted-checkpoint",
        ],
        environment=environment,
    )
    _run(
        [
            sys.executable,
            "-m",
            "baoiad",
            "predict",
            "--model",
            str(torchscript_bundle),
            "--source-manifest",
            str(manifest),
            "--output",
            str(torchscript_predictions),
            "--device",
            "cpu",
            "--trusted-checkpoint",
        ],
        environment=environment,
    )
    _run(
        [
            sys.executable,
            "-m",
            "baoiad",
            "val",
            "--reference",
            str(native_bundle),
            "--model",
            str(torchscript_bundle),
            "--source-manifest",
            str(manifest),
            "--output",
            str(parity),
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--atol",
            "1e-6",
            "--rtol",
            "1e-5",
            "--trusted-checkpoint",
        ],
        environment=environment,
    )
    positive = json.loads(parity.read_text())
    if not positive["all_within_tolerance"] or positive["count"] != 2:
        raise RuntimeError("native/TorchScript deployment parity did not pass")

    from baoiad.deploy.evaluation import compare_predictions

    reference = load_predictions(native_predictions)
    candidate = load_predictions(torchscript_predictions)
    if not compare_predictions(reference, candidate)["all_within_tolerance"]:
        raise RuntimeError("saved native/TorchScript predictions did not pass parity")
    candidate[0]["pred_score"] = np.asarray(candidate[0]["pred_score"]).copy()
    candidate[0]["pred_score"].flat[0] += 0.1
    rejected = compare_predictions(reference, candidate, atol=1e-6, rtol=1e-5)
    if rejected["all_within_tolerance"] or rejected["fields"]["pred_score"]["within_tolerance"] == 2:
        raise RuntimeError("intentional pred_score perturbation was not rejected")
    negative_parity.write_text(json.dumps(rejected, indent=2) + "\n")

    print(f"DEMO PASS: {run}")
    print(f"checkpoint: {checkpoint}")
    print(f"native bundle: {native_bundle}")
    print(f"TorchScript bundle: {torchscript_bundle}")
    print(f"positive parity: {parity}")
    print(f"intentional negative rejection: {negative_parity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
