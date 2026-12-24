"""Regression against the published MuSc evaluator."""
import numpy as np
import pytest

from baoiad.evaluation.musc_author_metric import MuScAuthorMetric


def test_musc_author_metrics_match_published_evaluator():
    masks = np.zeros((3, 11, 10), dtype=np.int32)
    masks[0, 1:4, 1:4] = 1
    masks[0, 2, 2] = 0
    masks[0, 4, 4] = 1
    masks[1, 3:5, 6:9] = 1
    maps = np.random.default_rng(72).random(masks.shape)
    samples = [
        dict(cls_name='fixture', gt_label=label, pred_score=score,
             gt_mask=mask, pred_anomaly_map=heatmap[None])
        for label, score, mask, heatmap in zip((1, 1, 0), (.9, .3, .5), masks, maps, strict=True)
    ]

    evaluator = MuScAuthorMetric()
    evaluator.process({}, samples)
    for sample, entry in zip(samples, evaluator.results, strict=True):
        assert entry['pred_anomaly_map'].dtype == np.float64
        np.testing.assert_array_equal(entry['pred_anomaly_map'], sample['pred_anomaly_map'].ravel())
    result = evaluator.compute_metrics(evaluator.results)
    assert {name: result[name] for name in evaluator.metric_names} == pytest.approx({
        'image_auroc': 0.5,
        'image_f1max': 0.8,
        'image_ap': 0.8333333333333333,
        'pixel_auroc': 0.4560846560846561,
        'pixel_f1max': 0.10400000000000001,
        'pixel_ap': 0.04125465562817721,
        'aupro': 0.03630050505050504,
    }, abs=1e-12)

    normal = evaluator.compute_metrics(evaluator.results[-1:])
    assert {name: normal[name] for name in evaluator.metric_names} == dict.fromkeys(evaluator.metric_names, 0.)
