"""The image and pixel metrics reported by the published MuSc evaluator."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.evaluation.aupro import compute_ascending_rescaled_pro
from baoiad.registry import METRICS


def _classification_metrics(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    denom = precision + recall
    valid = denom > 0
    f1 = np.max(2 * precision[valid] * recall[valid] / denom[valid])
    return roc_auc_score(labels, scores), float(f1), average_precision_score(labels, scores)


@METRICS.register_module()
class MuScAuthorMetric(AnomalyDetectionMetric):
    """Apply the original seven MuSc indicators to a category's cohort."""

    def __init__(self, **kwargs):
        super().__init__(metrics=('image_auroc', 'image_f1max', 'image_ap',
                                  'pixel_auroc', 'pixel_f1max', 'pixel_ap', 'aupro'), **kwargs)

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            mask = torch.as_tensor(sample['gt_mask']).detach().cpu().numpy()
            scores = torch.as_tensor(sample['pred_anomaly_map']).detach().cpu().numpy()
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask[0]
            if scores.ndim == 3 and scores.shape[0] == 1:
                scores = scores[0]
            if mask.ndim != 2 or scores.shape != mask.shape:
                raise ValueError('MuSc requires matching two-dimensional masks and score maps.')
            self.results.append(dict(
                cls_name=sample['cls_name'],
                gt_label=int(sample['gt_label']),
                pred_score=float(sample['pred_score']),
                gt_mask=mask.ravel(),
                gt_mask_shape=mask.shape,
                pred_anomaly_map=scores.ravel(),
            ))

    def _compute_single_class(self, samples):
        labels = np.asarray([item['gt_label'] for item in samples])
        scores = np.asarray([item['pred_score'] for item in samples])
        masks = np.stack([item['gt_mask'].reshape(item['gt_mask_shape']).astype(bool) for item in samples])
        maps = np.stack([item['pred_anomaly_map'].reshape(item['gt_mask_shape']) for item in samples])
        image = _classification_metrics(labels, scores) if labels.min() != labels.max() else (0., 0., 0.)
        pixel = (*_classification_metrics(masks.ravel(), maps.ravel()),
                 compute_ascending_rescaled_pro(masks, maps, steps=200)) if masks.any() else (0., 0., 0., 0.)
        return dict(zip(self.metric_names, image + pixel, strict=True))
