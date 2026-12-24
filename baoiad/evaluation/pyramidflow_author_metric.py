"""Metrics from the recovered PyramidFlow MVTec release."""

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from sklearn.metrics import auc, roc_auc_score

from baoiad.registry import METRICS


def compute_pyramidflow_pro(maps: torch.Tensor, masks: torch.Tensor) -> float:
    """Integrate region overlap over the release's full FPR range."""
    from skimage.measure import label

    low, high = maps.min(), maps.max()
    if not torch.isfinite(low) or not torch.isfinite(high) or high <= low:
        raise ValueError('PyramidFlow PRO requires finite, nonconstant anomaly maps.')
    scores = ((maps - low) / (high - low)).cpu().numpy()
    masks = masks.cpu().numpy()
    inverse = ~masks
    weights = []
    regions = 0
    for mask in masks:
        labels = label(mask, background=0)
        count = labels.max()
        weight = np.zeros_like(labels, dtype=np.float32)
        for index in range(1, count + 1):
            region = labels == index
            weight[region] = 1 / region.sum()
        regions += count
        weights.append(weight)
    background = inverse.sum()
    if not regions or not background:
        raise ValueError('PyramidFlow PRO requires both anomaly regions and background pixels.')

    weights = np.stack(weights) / regions
    lower, upper = scores.min(), scores.max()
    overlaps, fprs = [], []
    for threshold in np.arange(lower, upper, (upper - lower) / 200):
        active = np.where(scores > threshold, 1, 0)
        overlaps.append((active * weights).sum())
        fprs.append(np.logical_and(inverse, active).sum() / background)
    return float(auc(fprs, overlaps))


@METRICS.register_module()
class PyramidFlowAuthorMetric(BaseMetric):
    """Score the single-category, native-resolution localization maps."""

    default_prefix = 'ad'

    def process(self, data_batch, data_samples) -> None:
        for sample in data_samples:
            mask = torch.as_tensor(sample['gt_mask']).detach().cpu()
            anomaly_map = torch.as_tensor(sample['pred_anomaly_map']).detach().cpu()
            if mask.ndim == 3:
                mask = mask.squeeze(0)
            if anomaly_map.ndim == 3:
                anomaly_map = anomaly_map.squeeze(0)
            if anomaly_map.ndim != 2 or mask.shape != anomaly_map.shape:
                raise ValueError('PyramidFlow maps and masks must share the native output shape.')
            self.results.append((anomaly_map, mask == 1))

    def compute_metrics(self, results) -> dict[str, float]:
        maps, masks = (torch.stack(fields) for fields in zip(*results))
        return dict(
            image_auroc=float(roc_auc_score(masks.amax((-1, -2)), maps.amax((-1, -2)))),
            pixel_auroc=float(roc_auc_score(masks.flatten(), maps.flatten())),
            pyramidflow_pro=compute_pyramidflow_pro(maps, masks),
        )
