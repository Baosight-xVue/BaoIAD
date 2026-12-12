"""The RD4AD author evaluator for fixed-state MVTec predictions."""
from statistics import mean

import numpy as np
from sklearn.metrics import auc, roc_auc_score

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.registry import METRICS


def compute_rd4ad_image_pro(mask, scores):
    """Calculate RD4AD's per-image 200-threshold PRO."""
    from skimage.measure import label, regionprops

    lo, hi = scores.min(), scores.max()
    if lo == hi or not mask.any() or mask.all():
        return float('nan')
    thresholds = np.arange(lo, hi, (hi - lo) / 200).astype(scores.dtype)
    background = np.sort(scores[~mask])
    fpr = (background.size - np.searchsorted(background, thresholds, side='right')) / background.size
    keep = fpr < 0.3
    fpr, thresholds = fpr[keep], thresholds[keep]
    if fpr.size < 2 or fpr.max() == 0:
        return float('nan')

    overlaps = []
    for region in regionprops(label(mask)):
        y, x = region.coords.T
        region_scores = np.sort(scores[y, x])
        hits = region_scores.size - np.searchsorted(region_scores, thresholds, side='right')
        overlaps.append(hits / region.area)
    # The source uses statistics.mean for the region average at each threshold.
    pro = [mean(column) for column in zip(*overlaps, strict=True)]
    return float(auc(fpr / fpr.max(), pro))


@METRICS.register_module()
class RD4ADAuthorMetric(AnomalyDetectionMetric):
    """Report native mask-derived AUROCs and the mean of anomalous-image PRO."""

    def __init__(self, **kwargs):
        super().__init__(metrics=('image_auroc', 'pixel_auroc', 'aupro'), **kwargs)

    def process(self, data_batch, data_samples):
        start = len(self.results)
        super().process(data_batch, data_samples)
        for sample, result in zip(data_samples, self.results[start:], strict=True):
            defect = sample.get('defect_type', '')
            result['include_in_pro'] = defect != 'good' if defect else result['gt_label'] != 0

    def _compute_single_class(self, samples):
        masks = np.stack([item['gt_mask'].reshape(item['gt_mask_shape']) > 0.5 for item in samples])
        maps = np.stack([item['pred_anomaly_map'].reshape(item['gt_mask_shape']) for item in samples])
        image_labels = masks.any(axis=(1, 2))
        image_scores = maps.max(axis=(1, 2))
        pro = [compute_rd4ad_image_pro(mask, score)
               for item, mask, score in zip(samples, masks, maps, strict=True) if item.get('include_in_pro', item['gt_label'] != 0)]
        image = roc_auc_score(image_labels, image_scores) if image_labels.min() != image_labels.max() else float('nan')
        pixel = roc_auc_score(masks.ravel(), maps.ravel()) if masks.min() != masks.max() else float('nan')
        return dict(image_auroc=round(image, 3), pixel_auroc=round(pixel, 3),
                    aupro=float(round(np.mean(pro), 3)) if pro else float('nan'))
