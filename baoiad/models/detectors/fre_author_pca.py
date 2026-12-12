"""Published IntelLabs FRE B5-PCA inference using a saved normal-class bank."""

from itertools import groupby, islice
from pathlib import Path

from mmengine.dist import get_world_size
from mmengine.evaluator import BaseMetric
from mmengine.model import BaseModel
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import BatchSampler
from torchvision import transforms as T
from torchvision.models import efficientnet_b5
from torchvision.models.feature_extraction import create_feature_extractor

from baoiad.checkpoint import load_checkpoint
from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import DATASETS, DATA_SAMPLERS, METRICS, MODELS, TRANSFORMS


SOURCE_REVISION = '8c64c857225a5d29a69db503f62e2dd30d8d9e8b'


@TRANSFORMS.register_module()
class FREAuthorPCAInput:
    """Apply Lanczos before normalizing RGB or thresholding a mask."""

    def __init__(self):
        size = (456, 456)
        resize = T.Resize(size, interpolation=T.InterpolationMode.LANCZOS)
        self.image_transform = T.Compose([
            resize, T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([resize, T.ToTensor()])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image_transform(image.convert('RGB'))
        if row['gt_label']:
            with Image.open(row['gt_mask_path']) as mask:
                gt = (self.mask_transform(mask)[0] > 0.5).float()
        else:
            gt = torch.zeros((456, 456))
        row['gt_mask'] = gt
        row['img_shape'] = (456, 456)
        return row


@DATASETS.register_module()
class FREAuthorPCADataset(MVTecADDataset):
    """Visit normals first and preserve the author's defect-directory order."""

    def load_data_list(self):
        rows = super().load_data_list()
        if len(self.cls_names) != 1:
            raise ValueError('FRE author inference requires one category.')
        rows = [row for row in rows if Path(row['img_path']).suffix == '.png']
        if self.split != 'test':
            return rows
        category, = self.cls_names
        defect_dir = Path(self.data_root) / category / 'test'
        ordered = ['good'] + [d.name for d in defect_dir.iterdir() if d.is_dir() and d.name != 'good']
        rank = {name: index for index, name in enumerate(ordered)}
        return sorted(rows, key=lambda row: (rank[row['defect_type']], row['img_path']))


@DATA_SAMPLERS.register_module()
class FREAuthorPCABatchSampler(BatchSampler):
    """Keep native normal and defect batches separate."""

    def __init__(self, sampler, batch_size, drop_last=False):
        super().__init__(sampler, batch_size, drop_last)

    def _group(self, index):
        return self.sampler.dataset.get_data_info(index)['gt_label']

    def __iter__(self):
        for _, group in groupby(self.sampler, key=self._group):
            batch = list(islice(group, self.batch_size))
            while batch:
                if not self.drop_last or len(batch) == self.batch_size:
                    yield batch
                batch = list(islice(group, self.batch_size))

    def __len__(self):
        return sum(1 for _ in self)


@MODELS.register_module()
class FREAuthorPCADetector(BaseModel):
    """Score a category using the published B5 graph and author-layout PCA."""

    def __init__(self, category, backbone_weights, pca_checkpoint):
        super().__init__()
        if not category or not backbone_weights or not pca_checkpoint:
            raise ValueError('Specify one FRE category, its PCA file and the B5 weights.')
        state = load_checkpoint(pca_checkpoint, trusted=False)
        if state['source_revision'] != SOURCE_REVISION or state['pca_threshold'] != 0.97:
            raise ValueError('Expected PCA state from the fixed IntelLabs B5-PCA release.')
        weight, mean = state['weight'], state['mean']
        if weight.shape != (state['projected_size'], state['full_size']) or mean.shape != (state['full_size'],):
            raise ValueError('PCA weight and mean disagree with the author state dimensions.')
        net = efficientnet_b5(weights=None)
        net.load_state_dict(load_checkpoint(backbone_weights, trusted=False), strict=True)
        self.feature_extractor = create_feature_extractor(net.eval(), return_nodes={'features.6': 'features'})
        self.feature_extractor.eval().requires_grad_(False)
        self.register_buffer('pca_weight', weight)
        self.register_buffer('pca_mean', mean)
        self.category = category

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training or get_world_size() != 1:
            raise ValueError('FRE author inference requires single-process eval mode.')
        if not data_samples or any(s.cls_name != self.category for s in data_samples):
            raise ValueError('FRE samples must belong to the category bound to the PCA state.')
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.stack(inputs)
        if tuple(inputs.shape[-2:]) != (456, 456):
            raise ValueError('The published B5-PCA preprocessing uses 456 × 456.')
        features = F.avg_pool2d(self.feature_extractor(inputs)['features'], 2)
        flat = features.flatten(1)
        code = F.linear(flat, self.pca_weight, (-self.pca_weight) @ self.pca_mean)
        reconstruction = F.linear(code, self.pca_weight.T, self.pca_mean)
        heat = (flat - reconstruction).square().reshape_as(features).sum(dim=1)
        scores = heat.sum(dim=(1, 2))
        maps = T.functional.resize(heat, (456, 456), interpolation=T.InterpolationMode.BILINEAR,
                                   antialias=True)
        return build_predict_results(data_samples, scores, maps)


@METRICS.register_module()
class FREAuthorPCAMetric(BaseMetric):
    """Published image AUROC/AUPR and pixel AUROC."""

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            self.results.append((sample['gt_label'], sample['pred_score'],
                                 sample['gt_mask'].reshape(-1), sample['pred_anomaly_map'].reshape(-1)))

    def compute_metrics(self, results):
        from sklearn.metrics import auc, precision_recall_curve, roc_curve

        labels, scores, masks, maps = zip(*results, strict=True)
        if len(set(labels)) != 2:
            return {}
        image_fpr, image_tpr, _ = roc_curve(labels, np.asarray(scores, dtype=np.float32))
        precision, recall, _ = precision_recall_curve(labels, np.asarray(scores, dtype=np.float32))
        pixel_fpr, pixel_tpr, _ = roc_curve(torch.cat(masks), torch.cat(maps))
        return dict(image_auroc=auc(image_fpr, image_tpr), image_aupr=auc(recall, precision),
                    pixel_auroc=auc(pixel_fpr, pixel_tpr))
