"""CS-Flow release image AUROC and per-defect ROC areas."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import auc, roc_curve

from baoiad.evaluation.ad_metric import AnomalyDetectionMetric
from baoiad.registry import METRICS


@METRICS.register_module()
class CSFlowAuthorMetric(AnomalyDetectionMetric):
    """Report the release's overall and normal-versus-defect image scores."""

    def __init__(self, **kwargs):
        super().__init__(metrics=('image_auroc',), **kwargs)

    def process(self, data_batch, data_samples):
        start = len(self.results)
        super().process(data_batch, data_samples)
        for sample, result in zip(data_samples, self.results[start:], strict=True):
            result['defect_type'] = sample.get('defect_type', '')

    def compute_metrics(self, results):
        output = super().compute_metrics(results)
        grouped = defaultdict(list)
        for row in results:
            grouped[row['cls_name']].append(row)
        for category, rows in grouped.items():
            normal = [row['pred_score'] for row in rows if row['gt_label'] == 0]
            if not normal:
                continue
            defects = defaultdict(list)
            for row in rows:
                if row['gt_label'] != 0 and row['defect_type']:
                    defects[row['defect_type']].append(row['pred_score'])
            for defect, scores in defects.items():
                labels = np.r_[np.zeros(len(normal)), np.ones(len(scores))]
                fpr, tpr, _ = roc_curve(labels, normal + scores)
                output[f'{category}/defect/{defect}/image_auroc'] = float(auc(fpr, tpr))
        return output
