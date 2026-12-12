"""Classification-only metric for VLM-AD's categorical judgments."""

from __future__ import annotations

from collections.abc import Sequence

from mmengine.evaluator import BaseMetric

from baoiad.registry import METRICS


@METRICS.register_module(force=True)
class VLMClassificationMetric(BaseMetric):
    """Binary accuracy, precision, recall and F1 without invented probabilities."""

    default_prefix = "vlm_ad"

    def process(self, data_batch: dict, data_samples: Sequence) -> None:
        del data_batch
        for sample in data_samples:
            self.results.append({
                "gt": int(sample.gt_label),
                "pred": int(sample.pred_label),
            })

    def compute_metrics(self, results: list[dict]) -> dict[str, float]:
        tp = sum(item["gt"] == 1 and item["pred"] == 1 for item in results)
        fp = sum(item["gt"] == 0 and item["pred"] == 1 for item in results)
        fn = sum(item["gt"] == 1 and item["pred"] == 0 for item in results)
        correct = sum(item["gt"] == item["pred"] for item in results)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "accuracy": correct / len(results) if results else 0.0,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


__all__ = ["VLMClassificationMetric"]
