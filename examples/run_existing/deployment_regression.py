#!/usr/bin/env python3
"""Compare identical predictions, then change one value and inspect the result."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from baoiad.deploy.evaluation import compare_predictions


def load_fixture(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text())
    records = []
    for row in payload["records"]:
        record = {"input_id": row["input_id"]}
        for name, value in row["predictions"].items():
            record[name] = np.asarray(value["values"], dtype=value["dtype"])
        records.append(record)
    return payload["provenance"], records


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Use compare_predictions on a small "
            "fixture, then perturb one field to prove the gate fails closed."
        )
    )
    result.add_argument(
        "--fixture",
        type=Path,
        help="Optional JSON file with reference predictions.",
    )
    result.add_argument("--field", default="pred_score")
    result.add_argument("--delta", type=float, default=0.1)
    result.add_argument("--atol", type=float, default=1e-6)
    result.add_argument("--rtol", type=float, default=1e-5)
    result.add_argument("--output-dir", type=Path)
    return result


def run(args: argparse.Namespace) -> dict:
    if args.fixture:
        provenance, reference = load_fixture(args.fixture.resolve(strict=True))
    else:
        provenance = {"source": "synthetic"}
        reference = [dict(input_id="sample", pred_score=np.array(0.25),
                          pred_anomaly_map=np.array([[0.1, 0.25], [0.0, 0.2]]))]
    positive = compare_predictions(
        reference, deepcopy(reference), atol=args.atol, rtol=args.rtol
    )
    if not positive["all_within_tolerance"]:
        raise RuntimeError("unchanged example did not pass the parity gate")

    candidate = deepcopy(reference)
    if args.field not in candidate[0]:
        raise KeyError(f"fixture has no prediction field {args.field!r}")
    candidate[0][args.field] = np.asarray(candidate[0][args.field]).copy()
    candidate[0][args.field].flat[0] += args.delta
    negative = compare_predictions(
        reference, candidate, atol=args.atol, rtol=args.rtol
    )
    failed = negative["fields"][args.field]["within_tolerance"] < negative["count"]
    if negative["all_within_tolerance"] or not failed:
        raise RuntimeError(f"intentional perturbation was not reported for {args.field}")

    result = {
        "status": "passed",
        "mode": "field_comparison",
        "provenance": provenance,
        "positive": positive,
        "intentional_negative": {
            "altered_field": args.field,
            "delta": args.delta,
            "comparison": negative,
        },
    }
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "deployment-regression.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = run(args)
    field = result["intentional_negative"]["altered_field"]
    stats = result["intentional_negative"]["comparison"]["fields"][field]
    print("positive: PASS")
    print(
        f"intentional negative: PASS (gate rejected {field}; "
        f"max_abs={stats['max_abs']:.8g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
