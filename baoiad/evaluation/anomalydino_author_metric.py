"""The six metrics reported by the pinned AnomalyDINO post-evaluator."""
from collections.abc import Sequence

from mmengine.evaluator import BaseMetric
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch

from baoiad.registry import METRICS


def _max_f1(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(labels, scores)
    valid = (precision + recall) > 0
    return float(np.max(2 * precision[valid] * recall[valid] / (precision[valid] + recall[valid])))

def _as_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _image_plane(value: torch.Tensor | np.ndarray) -> np.ndarray:
    array = _as_numpy(value)
    return array[0] if array.ndim == 3 and array.shape[0] == 1 else array


@METRICS.register_module()
class AnomalyDINOAuthorMetric(BaseMetric):
    """Score one MVTec category from its native patch distances and heatmaps."""

    default_prefix = 'ad'

    def __init__(self, author_source: str, **kwargs) -> None:
        super().__init__(**kwargs)
        from baoiad.models.detectors.anomalydino_author import _author_module

        self.author_evaluator = _author_module(author_source, 'post_eval')

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        for sample in data_samples:
            mask = _image_plane(sample['gt_mask'])
            heatmap = _image_plane(sample['pred_anomaly_map'])
            if mask.ndim != 2 or heatmap.shape != mask.shape:
                raise ValueError('AnomalyDINO requires masks at the native heatmap resolution.')
            patch = _as_numpy(sample['pred_patch_distances'])
            score = self.author_evaluator.mean_top1p(patch.ravel())
            self.results.append((sample['cls_name'], mask > 0, heatmap, score))

    def compute_metrics(self, results: list) -> dict[str, float]:
        categories, masks, heatmaps, scores = zip(*results, strict=True)
        if len(set(categories)) != 1:
            raise ValueError('AnomalyDINO author scoring requires one category per invocation.')
        masks = np.stack(masks)
        heatmaps = np.stack(heatmaps)
        labels = masks.any(axis=(1, 2))
        scores = np.asarray(scores)
        fprs, overlaps = self.author_evaluator.compute_pro(heatmaps, masks)
        aupro = self.author_evaluator.trapezoid(fprs, overlaps, x_max=0.3) / 0.3
        return dict(
            image_auroc=float(roc_auc_score(labels, scores)),
            image_ap=float(average_precision_score(labels, scores)),
            image_f1max=_max_f1(labels, scores),
            pixel_auroc=float(roc_auc_score(masks.ravel(), heatmaps.ravel())),
            pixel_f1max=_max_f1(masks.ravel(), heatmaps.ravel()),
            aupro=float(aupro),
        )
