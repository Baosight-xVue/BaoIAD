"""Metrics for the pinned UniNet industrial anomaly-detection evaluator."""
import numpy as np
from sklearn.metrics import roc_auc_score

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.evaluation.aupro import compute_ascending_rescaled_pro
from baoiad.registry import METRICS


def compute_uninet_pro(masks, maps):
    return compute_ascending_rescaled_pro(masks, maps, steps=800)


@METRICS.register_module()
class UniNetAuthorMetric(AnomalyDetectionMetric):
    """Report the author's three rounded measures on the usual 0–1 scale."""

    def __init__(self, **kwargs):
        super().__init__(metrics=('image_auroc', 'pixel_auroc', 'aupro'), **kwargs)

    def _compute_single_class(self, samples):
        labels = np.asarray([item['gt_label'] for item in samples], dtype=bool)
        scores = np.asarray([item['pred_score'] for item in samples])
        masks = np.stack([item['gt_mask'].reshape(item['gt_mask_shape']) for item in samples]).astype(bool)
        maps = np.stack([item['pred_anomaly_map'].reshape(item['gt_mask_shape']) for item in samples])
        values = dict(
            image_auroc=roc_auc_score(labels, scores) if labels.min() != labels.max() else float('nan'),
            pixel_auroc=roc_auc_score(masks.ravel(), maps.ravel()) if masks.min() != masks.max() else float('nan'),
            aupro=compute_uninet_pro(masks, maps),
        )
        return {metric: round(value * 100, 1) / 100 for metric, value in values.items()}
