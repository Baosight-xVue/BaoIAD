"""Tests for the single-model Amazon PatchCore evaluation protocol."""

import pytest
import torch

from baoiad.evaluation.patchcore_amazon_metric import PatchCoreAmazonMetric


def test_amazon_pixel_subset_uses_mask_before_fractional_truncation():
    metric = PatchCoreAmazonMetric()
    cases = [
        (0., [0.9, 0.8], [0., 0.], 0),
        (1., [0.5, 0.1], [1., 0.], 1),
        (2., [0.7, 0.6], [0.4, 0.], 1),
    ]
    for score, heatmap, mask, label in cases:
        metric.process(None, [dict(
            pred_score=score, pred_anomaly_map=torch.tensor([[heatmap]]),
            gt_mask=torch.tensor([mask]), gt_label=label, cls_name='carpet',
        )])
    assert metric.evaluate(3) == pytest.approx({
        'ad/image_auroc': 1.0,
        'ad/pixel_auroc': 0.2,
        'ad/anomaly_pixel_auroc': 1.0 / 3,
    })
