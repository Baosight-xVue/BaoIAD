"""Verify source-style defect ROC alongside pooled image AUROC."""
from baoiad.evaluation.csflow_author_metric import CSFlowAuthorMetric


def test_csflow_defect_auc_compares_each_defect_to_the_same_normal_pool():
    samples = [dict(cls_name='bottle', defect_type=defect, gt_label=label, pred_score=score)
               for defect, label, score in (
                   ('good', 0, 0.2), ('good', 0, 0.4),
                   ('defect_a', 1, 0.4), ('defect_b', 1, 0.1),
               )]
    metric = CSFlowAuthorMetric()
    metric.process({}, samples)

    assert metric.compute_metrics(metric.results) == {
        'image_auroc': 0.375, 'bottle/image_auroc': 0.375,
        'bottle/defect/defect_a/image_auroc': 0.75,
        'bottle/defect/defect_b/image_auroc': 0.0,
    }
