"""Replay the archived AA-CLIP CoreML Bottle map comparison on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def compare(native, candidate, atol, rtol):
    if native.shape != candidate.shape or native.dtype != candidate.dtype:
        raise ValueError("Both maps must have the same shape and dtype")
    if not (np.isfinite(native).all() and np.isfinite(candidate).all()):
        raise ValueError("Both maps must contain only finite values")
    absolute_error = np.abs(candidate - native)
    outside = np.count_nonzero(absolute_error > atol + rtol * np.abs(native))
    return int(outside), float(absolute_error.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, help="Test your 518x518 float32 .npy anomaly map")
    args = parser.parse_args()
    case = json.loads((ROOT / "case.json").read_text())
    maps = ROOT / "bottle_maps.npz"
    if hashlib.sha256(maps.read_bytes()).hexdigest() != case["map_pair_sha256"]:
        raise ValueError("Bundled map pair checksum mismatch")
    with np.load(maps, allow_pickle=False) as bundle:
        native = bundle["native"]
        candidate = bundle["coreml"] if args.candidate is None else np.load(args.candidate, allow_pickle=False)
    outside, max_abs = compare(native, candidate, case["atol"], case["rtol"])
    print(f"{case['row_id']}: {outside}/{native.size} pixels outside tolerance, max_abs={max_abs:.12g}")
    if args.candidate is not None:
        return int(outside > 0)
    expected = case["map_comparison"]["comparison"]
    if (outside, max_abs) != (expected["outside"], expected["max_abs"]):
        raise ValueError("Replay differs from archived comparison")
    print("Reproduced the archived failing comparison.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
