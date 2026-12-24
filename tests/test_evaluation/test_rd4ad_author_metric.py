"""Check source label handling and per-anomaly PRO in the RD4AD evaluator."""
import numpy as np

from baoiad.evaluation.rd4ad_author_metric import RD4ADAuthorMetric


def test_rd4ad_uses_mask_labels_for_auroc_and_defect_type_for_pro():
    normal = np.linspace(0.0, 0.4, 16).reshape(4, 4)
    defect_mask = np.zeros((4, 4))
    defect_mask[1:3, 1:3] = 1
    anomaly = normal.copy()
    anomaly[defect_mask.astype(bool)] = 0.9

    metric = RD4ADAuthorMetric()
    metric.process({}, [
        dict(cls_name='bottle', defect_type='good', gt_label=1,
             gt_mask=np.zeros_like(normal), pred_anomaly_map=normal, pred_score=0.4),
        dict(cls_name='bottle', defect_type='defect', gt_label=0,
             gt_mask=defect_mask, pred_anomaly_map=anomaly, pred_score=0.9),
    ])
    values = metric.compute_metrics(metric.results)

    assert {k: values[k] for k in ('image_auroc', 'pixel_auroc', 'aupro')} == {
        'image_auroc': 1.0, 'pixel_auroc': 1.0, 'aupro': 1.0,
    }
