"""Verify the custom-method demo's per-sample artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def verify(output_dir: Path) -> None:
    score_path = output_dir / "scores.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    if payload.get("artifact_type") != "synthetic_interface_demo":
        raise AssertionError("scores.json is not marked as a synthetic interface demo")
    if payload.get("scientific_result") is not False:
        raise AssertionError("demo outputs must not be labelled as scientific results")

    rows = payload.get("rows", [])
    if len(rows) != 4 or payload.get("count") != 4:
        raise AssertionError(f"expected four per-sample rows, got {len(rows)}")
    if len({row["sample"] for row in rows}) != 4:
        raise AssertionError("sample identifiers are not unique")

    normal_scores = []
    anomaly_scores = []
    for row in rows:
        score = float(row["pred_score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise AssertionError(f"invalid score for {row['sample']}: {score}")
        map_path = output_dir / row["anomaly_map"]
        visualization_path = output_dir / row["visualization"]
        if not map_path.is_file() or map_path.stat().st_size == 0:
            raise AssertionError(f"missing anomaly map: {map_path}")
        if not visualization_path.is_file() or visualization_path.stat().st_size == 0:
            raise AssertionError(f"missing visualization: {visualization_path}")
        (anomaly_scores if int(row["gt_label"]) else normal_scores).append(score)

    if len(normal_scores) != 2 or len(anomaly_scores) != 2:
        raise AssertionError("expected two normal and two anomalous samples")
    if min(anomaly_scores) <= max(normal_scores):
        raise AssertionError("synthetic sanity check failed: anomaly scores do not exceed normal scores")

    print(
        "Verified 4 per-sample scores, 4 anomaly maps, and 4 visualizations; "
        "artifacts remain labelled as non-scientific demo output."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work_dirs/custom_method_demo/predictions"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    verify(parse_args().output_dir)
