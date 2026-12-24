"""The AnomalyDINO author adapter preserves the two native score channels."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baoiad.evaluation.anomalydino_author_metric import AnomalyDINOAuthorMetric


def test_author_metric_uses_patch_distances_and_original_resolution(monkeypatch):
    from baoiad.models.detectors import anomalydino_author

    def compute_pro(heatmaps, masks):
        assert heatmaps.shape == masks.shape == (2, 1, 4)
        assert heatmaps.dtype == np.float64
        assert heatmaps[1, 0, 2] > heatmaps[1, 0, 1]
        assert masks[1, 0].tolist() == [False, False, True, True]
        return np.array([0., 0.3, 1.]), np.array([0., 0.8, 1.])

    def trapezoid(fprs, overlaps, x_max):
        assert x_max == 0.3
        assert fprs[1] == 0.3 and overlaps[1] == 0.8
        return 0.12

    author = SimpleNamespace(mean_top1p=np.max, compute_pro=compute_pro, trapezoid=trapezoid)
    monkeypatch.setattr(anomalydino_author, '_author_module', lambda root, name: author)
    metric = AnomalyDINOAuthorMetric('reference')
    near_tie = np.nextafter(0.7, 1.)
    metric.process({}, [
        dict(cls_name='bottle', gt_mask=torch.zeros((1, 4)), gt_label=1, pred_score=10.,
             pred_anomaly_map=torch.tensor([[[0.1, 0.2, 0.3, 0.4]]], dtype=torch.float64),
             pred_patch_distances=torch.tensor([[0.4, 0.2]])),
        dict(cls_name='bottle', gt_mask=torch.tensor([[0, 0, 1, 128]]), gt_label=0, pred_score=-10.,
             pred_anomaly_map=torch.tensor([[[0.5, 0.7, near_tie, 0.9]]], dtype=torch.float64),
             pred_patch_distances=torch.tensor([[0.5, 0.3]])),
    ])

    assert metric.compute_metrics(metric.results) == dict(
        image_auroc=1., image_ap=1., image_f1max=1.,
        pixel_auroc=1., pixel_f1max=1., aupro=0.4,
    )


def test_author_metric_reports_native_resolution_mismatch(monkeypatch):
    from baoiad.models.detectors import anomalydino_author

    monkeypatch.setattr(anomalydino_author, '_author_module', lambda root, name: object())
    metric = AnomalyDINOAuthorMetric('reference')
    with pytest.raises(ValueError, match='native heatmap resolution'):
        metric.process({}, [dict(gt_mask=np.zeros((2, 3)), pred_anomaly_map=np.zeros((2, 4)))])
