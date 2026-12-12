"""Metrics for the CFA WRN50-2 author evaluation protocol."""
import numpy as np
from sklearn.metrics import auc, roc_auc_score

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.registry import METRICS


def compute_cfa_author_pro(masks, maps):
    """Calculate the author's 200-threshold PRO with both axes rescaled."""
    from skimage.measure import label, regionprops

    upper, lower = maps.max(), maps.min()
    delta = (upper - lower) / 200
    thresholds = np.asarray([upper - step * delta for step in range(200)], dtype=maps.dtype)
    background_hits = np.zeros(thresholds.size, dtype=np.int64)
    background_size = 0
    overlaps = []
    for mask, scores in zip(masks, maps, strict=True):
        mask = mask > 0.5
        background = np.sort(scores[~mask])
        background_size += background.size
        background_hits += background.size - np.searchsorted(background, thresholds, side='right')
        for region in regionprops(label(mask, connectivity=2)):
            y, x = region.coords.T
            region_scores = np.sort(scores[y, x])
            hits = region_scores.size - np.searchsorted(region_scores, thresholds, side='right')
            overlaps.append(hits / region.area)

    if not background_size or not overlaps:
        return float('nan')
    fpr = background_hits / background_size
    keep = fpr <= 0.3
    fpr = fpr[keep]
    pro = np.ascontiguousarray(np.asarray(overlaps).T).mean(axis=1)[keep]
    if fpr.size < 2 or np.ptp(fpr) == 0 or np.ptp(pro) == 0:
        return float('nan')
    return float(auc((fpr - fpr.min()) / np.ptp(fpr), (pro - pro.min()) / np.ptp(pro)))


@METRICS.register_module()
class CFAAuthorMetric(AnomalyDetectionMetric):
    """Apply the author metrics to the normalized category heatmaps."""

    def __init__(self, **kwargs):
        super().__init__(metrics=('image_auroc', 'pixel_auroc', 'aupro'), **kwargs)

    def _compute_single_class(self, samples):
        labels = np.asarray([item['gt_label'] for item in samples])
        masks = np.stack([item['gt_mask'].reshape(item['gt_mask_shape']) for item in samples])
        maps = np.stack([item['pred_anomaly_map'].reshape(item['gt_mask_shape']) for item in samples])
        image_scores = maps.max(axis=(1, 2))
        return dict(
            image_auroc=roc_auc_score(labels, image_scores) if labels.min() != labels.max() else float('nan'),
            pixel_auroc=roc_auc_score(masks.ravel(), maps.ravel()) if masks.min() != masks.max() else float('nan'),
            aupro=compute_cfa_author_pro(masks, maps),
        )
