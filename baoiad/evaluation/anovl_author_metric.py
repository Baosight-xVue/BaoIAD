"""Category metrics from the pinned AnoVL release evaluator."""
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
import torch

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.evaluation.aupro import compute_ascending_rescaled_pro
from baoiad.registry import METRICS


def _plane(value: np.ndarray | torch.Tensor) -> np.ndarray:
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return array[0] if array.ndim == 3 and array.shape[0] == 1 else array


def _max_f1(precision: np.ndarray, recall: np.ndarray) -> float:
    denom = precision + recall
    valid = denom > 0
    return float(np.max(2 * precision[valid] * recall[valid] / denom[valid]))


@METRICS.register_module()
class AnoVLAuthorMetric(AnomalyDetectionMetric):
    """Report the release metrics for each category and their macro means."""

    SUPPORTED_METRICS = (
        'image_auroc', 'image_f1max', 'image_aupr',
        'pixel_auroc', 'pixel_f1max', 'pixel_ap', 'aupro',
    )

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        for sample in data_samples:
            mask = _plane(sample['gt_mask'])
            heatmap = _plane(sample['pred_anomaly_map'])
            if mask.ndim != 2 or heatmap.shape != mask.shape:
                raise ValueError('AnoVL requires a matching mask and heatmap for each image.')
            self.results.append(dict(
                cls_name=sample['cls_name'], gt_label=int(sample['gt_label']),
                pred_score=float(sample['pred_score']), mask=mask, heatmap=heatmap,
            ))

    def _compute_single_class(self, samples: Sequence[dict]) -> dict[str, float]:
        labels = np.asarray([item['gt_label'] for item in samples])
        scores = np.asarray([item['pred_score'] for item in samples])
        masks = np.stack([item['mask'] for item in samples])
        heatmaps = np.stack([item['heatmap'] for item in samples])
        # The release sums the numeric masks in their original dtype.
        background_count = (1 - masks).sum()
        image_precision, image_recall, _ = precision_recall_curve(labels, scores)
        pixel_precision, pixel_recall, _ = precision_recall_curve(masks.ravel(), heatmaps.ravel())
        return dict(
            image_auroc=float(roc_auc_score(labels, scores)),
            image_f1max=_max_f1(image_precision, image_recall),
            image_aupr=float(auc(image_recall, image_precision)),
            pixel_auroc=float(roc_auc_score(masks.ravel(), heatmaps.ravel())),
            pixel_f1max=_max_f1(pixel_precision, pixel_recall),
            pixel_ap=float(average_precision_score(masks.ravel(), heatmaps.ravel())),
            aupro=compute_ascending_rescaled_pro(
                masks.astype(bool), heatmaps, steps=200,
                background_count=background_count,
            ),
        )
