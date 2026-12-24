"""Cohort metrics for the pinned ICPR and JIMS SuperSimpleNet releases."""

from importlib.metadata import PackageNotFoundError, version

import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from baoiad.registry import METRICS


def normalize_release_predictions(
    maps: torch.Tensor, class_scores: torch.Tensor, segmentation_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the author's independent float32 min-max scaling to each field."""

    def minmax(values: torch.Tensor) -> torch.Tensor:
        values = values.to(dtype=torch.float32)
        lower = values.min()
        return (values - lower) / (values.max() - lower)

    return minmax(maps), minmax(class_scores), minmax(segmentation_scores)


@METRICS.register_module()
class SuperSimpleNetAuthorMetric(BaseMetric):
    """Use the release's original metric libraries in a pinned reference environment."""

    default_prefix = 'ad'

    def __init__(self, device='cpu', **kwargs):
        super().__init__(**kwargs)
        for package, expected in (('anomalib', '0.7.0'), ('torchmetrics', '0.10.3')):
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = None
            if installed != expected:
                raise RuntimeError(f'SuperSimpleNet author evaluation requires {package}=={expected}.')
        self.device = torch.device(device)

    def process(self, data_batch, data_samples) -> None:
        for sample in data_samples:
            self.results.append((
                torch.as_tensor(sample['pred_anomaly_map'], dtype=torch.float32).detach().cpu(),
                torch.as_tensor(sample['gt_mask'], dtype=torch.float32).detach().cpu(),
                sample['pred_score'], sample['pred_score_max'], sample['gt_label'], sample['cls_name'],
            ))

    def compute_metrics(self, results) -> dict[str, float]:
        from anomalib.utils.metrics import AUPRO, AUROC
        from torchmetrics import AveragePrecision

        maps, masks, class_scores, segmentation_scores, labels, categories = zip(*results)
        if len(set(categories)) != 1:
            raise ValueError('SuperSimpleNet author evaluation expects one category at a time.')
        maps, class_scores, segmentation_scores = normalize_release_predictions(
            torch.stack(maps),
            torch.tensor(class_scores, dtype=torch.float32),
            torch.tensor(segmentation_scores, dtype=torch.float32),
        )
        labels = torch.tensor(labels, dtype=torch.long)
        masks = torch.stack(masks)
        maps = maps.masked_fill(torch.isnan(maps), 0)
        metrics = {}
        for series, prefix in ((class_scores, 'image'), (segmentation_scores, 'seg_image')):
            for name, metric in (('auroc', AUROC()), ('ap', AveragePrecision(num_classes=1))):
                metric.update(series, labels)
                metrics[f'{prefix}_{name}'] = metric.to(self.device).compute().item()
        for name, metric in (('pixel_auroc', AUROC()), ('pixel_ap', AveragePrecision(num_classes=1)),
                             ('aupro', AUPRO())):
            try:
                metric.update(maps, masks)
                metrics[name] = metric.to(self.device).compute().item()
            except RuntimeError as error:
                MMLogger.get_current_instance().warning('SuperSimpleNet author metric %s failed: %s', name, error)
                metrics[name] = 0.0
        return metrics
