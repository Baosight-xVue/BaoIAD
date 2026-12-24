"""Single-model retrieval metrics from the pinned Amazon PatchCore release."""

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from sklearn.metrics import roc_auc_score

from baoiad.registry import METRICS


def normalize_amazon_predictions(scores, maps):
    """Scale image scores and pixel maps independently across the full category."""

    def normalize(values):
        values = np.asarray(values, dtype=np.float32)
        low, high = values.min(), values.max()
        if not np.isfinite(low) or not np.isfinite(high) or high == low:
            raise ValueError('Amazon PatchCore normalization requires finite and nonconstant predictions.')
        return (values - low) / (high - low)

    return normalize(scores), normalize(maps)


@METRICS.register_module()
class PatchCoreAmazonMetric(BaseMetric):
    """Report instance, full pixel, and anomalous-image pixel AUROC."""

    default_prefix = 'ad'

    def process(self, data_batch, data_samples) -> None:
        for sample in data_samples:
            mask = torch.as_tensor(sample['gt_mask']).detach().cpu().numpy()
            anomaly_map = torch.as_tensor(sample['pred_anomaly_map']).detach().cpu().numpy()
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask[0]
            if anomaly_map.ndim == 3 and anomaly_map.shape[0] == 1:
                anomaly_map = anomaly_map[0]
            if mask.ndim != 2 or anomaly_map.shape != mask.shape:
                raise ValueError('Amazon PatchCore requires aligned two-dimensional maps and masks.')
            self.results.append((sample['pred_score'], anomaly_map, mask, sample['gt_label'], sample['cls_name']))

    def compute_metrics(self, results) -> dict[str, float]:
        scores, maps, masks, labels, categories = zip(*results)
        if len(set(categories)) != 1:
            raise ValueError('Amazon PatchCore evaluation requires one category per run.')
        scores, maps = normalize_amazon_predictions(scores, maps)
        masks = np.stack(masks)
        anomalous = masks.sum(axis=(1, 2)) > 0
        # The author selects images using the original masks, then truncates
        # fractional mask values to integers for the ROC computation.
        binary_masks = masks.astype(int)
        return {
            'image_auroc': float(roc_auc_score(labels, scores)),
            'pixel_auroc': float(roc_auc_score(binary_masks.ravel(), maps.ravel())),
            'anomaly_pixel_auroc': float(roc_auc_score(binary_masks[anomalous].ravel(), maps[anomalous].ravel())),
        }
