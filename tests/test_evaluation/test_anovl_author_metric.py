"""Freeze the seven measurements emitted by the AnoVL release."""
import numpy as np
import pytest

from baoiad.evaluation.anovl_author_metric import AnoVLAuthorMetric


def test_anovl_author_metrics_preserve_pr_auc_and_threshold_pro():
    masks = np.zeros((4, 11, 10), dtype=np.float32)
    masks[0, 1:4, 1:4] = 1
    masks[0, 2, 2] = 0
    masks[0, 4, 4] = 1
    masks[2, 3:5, 6:9] = 1
    heatmaps = np.random.default_rng(72).random(masks.shape)
    metric = AnoVLAuthorMetric()
    metric.process({}, [
        dict(cls_name='bottle', gt_label=label, pred_score=score,
             gt_mask=mask, pred_anomaly_map=heatmap[None])
        for mask, heatmap, label, score in zip(
            masks, heatmaps, (1, 0, 1, 0), (.6, .8, .5, .2), strict=True,
        )
    ])
    assert metric.results[0]['heatmap'].dtype == np.float64
    result = metric.compute_metrics(metric.results)
    assert 'image_ap' not in result
    assert {name: result[name] for name in metric.metric_names} == pytest.approx(dict(
        pixel_auroc=0.5074509803921569,
        pixel_f1max=0.08722741433021806,
        pixel_ap=0.03442394327322653,
        aupro=0.08209123757904246,
        image_auroc=0.5,
        image_f1max=0.8,
        image_aupr=0.41666666666666663,
    ), abs=1e-12)
