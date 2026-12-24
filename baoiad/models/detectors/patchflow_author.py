"""Evaluation of a fitted PatchFlow model using the original author graph."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from mmcv.transforms import BaseTransform
from mmengine.dist import get_world_size
from mmengine.evaluator import BaseMetric
from mmengine.model import BaseModel, ImgDataPreprocessor
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

from baoiad.checkpoint import load_checkpoint
from baoiad.datasets.anomalib14_fewshot import file_sha256
from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.datasets.transforms.formatting import PackADInputs
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import DATASETS, METRICS, MODELS, TRANSFORMS


_SOURCE_MANIFEST_SHA256 = 'e90588c13945b5d89f70a418100bd5bedbfb07030af318ee7eec4724341b0dd6'
_BACKBONE_SHA256 = 'b641769706a245cea68d309c3d35a864b6317e686e315fe79ed3d81e78c6f51c'
_METRIC_DEVICE = 'patchflow_metric_device'
_BRANCH_FIELD = 'patchflow_branch'


def _author_model(source):
    manifest = (source / 'AUTHOR_SOURCE_MANIFEST.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != _SOURCE_MANIFEST_SHA256:
        raise ValueError('PatchFlow author source manifest mismatch')
    hashes = {entry['path']: entry['sha256'] for entry in json.loads(manifest)['files']}
    # The author imports two sibling modules using unqualified names.
    names = ('anomaly_map', 'loss', 'model')
    prior_modules = {name: sys.modules[name] for name in names if name in sys.modules}
    try:
        for name in names:
            path = source / f'{name}.py'
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != hashes[path.name]:
                raise ValueError(f'PatchFlow author source mismatch for {path}')
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            exec(compile(content, path, 'exec'), module.__dict__)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(prior_modules)
    return module.PatchflowModel


@DATASETS.register_module()
class PatchFlowAuthorDataset(MVTecADDataset):
    """Keep the original all-image or anomaly-only query population."""

    def __init__(self, *args, pixel_only=False, **kwargs):
        self.pixel_only = pixel_only
        super().__init__(*args, **kwargs)
        if len(self.cls_names) != 1:
            raise ValueError('PatchFlow author evaluation requires one category')

    def load_data_list(self):
        rows = super().load_data_list()
        if not self.pixel_only:
            return rows
        rows = [row for row in rows if row['gt_label'] == 1]
        if any(not row['gt_mask_path'] for row in rows):
            raise ValueError('PatchFlow pixel evaluation requires a mask for each anomaly')
        return rows


@TRANSFORMS.register_module()
class PatchFlowAuthorInput(BaseTransform):
    def __init__(self, pixel_only=False):
        self.pixel_only = pixel_only
        self.image_transform = transforms.Compose([
            transforms.Resize((768, 768)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.mask_transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])

    def transform(self, results):
        with Image.open(results['img_path']) as image:
            results['img'] = self.image_transform(image.convert('RGB'))
        if self.pixel_only:
            with Image.open(results['gt_mask_path']) as mask:
                results['gt_mask'] = self.mask_transform(mask.convert('RGB'))
        return results


@TRANSFORMS.register_module()
class PatchFlowAuthorDeployInput(BaseTransform):
    """Prepare one explicitly declared author branch for a shared graph bundle."""

    def __init__(self):
        self.image = PatchFlowAuthorInput()
        self.pixel = PatchFlowAuthorInput(pixel_only=True)
        self.pack = PackADInputs()

    def transform(self, results):
        branch = results.get(_BRANCH_FIELD)
        if branch == 'image':
            transformed = self.image(results)
        elif branch == 'pixel':
            if results.get('gt_label') != 1 or not results.get('gt_mask_path'):
                raise ValueError('PatchFlow pixel queries require a labeled anomaly and its mask')
            transformed = self.pixel(results)
        else:
            raise ValueError("PatchFlow deployment input must declare patchflow_branch 'image' or 'pixel'")
        packed = self.pack(transformed)
        packed['data_samples'].set_metainfo({_BRANCH_FIELD: branch})
        return packed


@MODELS.register_module()
class PatchFlowAuthorDetector(BaseModel):
    """Load the author-format task state independently of the community graph."""

    def __init__(self, author_source, backbone_weights, task_checkpoint, category, branch='image'):
        super().__init__(data_preprocessor=ImgDataPreprocessor())
        if branch not in ('image', 'pixel') or get_world_size() != 1:
            raise ValueError('PatchFlow author evaluation requires one branch on a single process')
        import efficientnet_pytorch

        if efficientnet_pytorch.__version__ != '0.7.1':
            raise ValueError('PatchFlow author evaluation requires efficientnet_pytorch==0.7.1')
        backbone_weights = Path(backbone_weights).expanduser()
        if file_sha256(backbone_weights) != _BACKBONE_SHA256:
            raise ValueError('PatchFlow author EfficientNet-B5 weight mismatch')
        model_class = _author_model(Path(author_source).expanduser().resolve())
        efficientnet = efficientnet_pytorch.EfficientNet
        from_pretrained = efficientnet.from_pretrained
        with patch.object(efficientnet, 'from_pretrained', side_effect=lambda name: from_pretrained(
                name, weights_path=str(backbone_weights))):
            self.detector = model_class((768, 768), flow_steps=1, flow_feature_dim=128, scale=3)
        self.detector.load_state_dict(load_checkpoint(task_checkpoint, trusted=False), strict=True)
        self.category = category
        self.branch = branch

    def _batch_branch(self, data_samples):
        return self.branch

    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training:
            raise ValueError('PatchFlow author entry point is for fitted-state evaluation')
        if not data_samples or any(sample.cls_name != self.category for sample in data_samples):
            raise ValueError('PatchFlow queries must match the task checkpoint category')
        branch = self._batch_branch(data_samples)
        if branch == 'pixel' and any(sample.gt_label != 1 for sample in data_samples):
            raise ValueError('PatchFlow pixel batches must contain only anomalies')

        maps = self.detector(inputs)
        device = str(maps.device)
        if branch == 'image':
            predictions = build_predict_results(data_samples, maps.flatten(1).max(dim=1).values, maps)
        else:
            # Author mask loading stacks the batch before scoring at original resolution.
            masks = torch.stack([sample.gt_mask for sample in data_samples])
            maps = F.interpolate(maps, size=masks.shape[-2:], mode='bilinear', align_corners=False)
            for sample, anomaly_map in zip(data_samples, maps.detach().cpu(), strict=True):
                sample.pred_anomaly_map = anomaly_map
            predictions = data_samples
        for sample in predictions:
            sample.set_metainfo({_METRIC_DEVICE: device})
        return predictions


@MODELS.register_module()
class PatchFlowAuthorDeployDetector(PatchFlowAuthorDetector):
    """Keep the author graph shared while preserving the two scoring contracts."""

    def _batch_branch(self, data_samples):
        branches = {sample.get(_BRANCH_FIELD) for sample in data_samples}
        if branches == {'image'}:
            return 'image'
        if branches == {'pixel'}:
            return 'pixel'
        raise ValueError('PatchFlow deployment requires one explicit branch per batch')


@METRICS.register_module()
class PatchFlowAuthorMetric(BaseMetric):
    def __init__(self, branch='image', **kwargs):
        super().__init__(**kwargs)
        if branch not in ('image', 'pixel') or get_world_size() != 1:
            raise ValueError('PatchFlow author metrics require one branch on a single process')
        self.branch = branch

    def process(self, data_batch, data_samples):
        if not data_samples:
            return
        devices = {sample.get(_METRIC_DEVICE, 'cpu') for sample in data_samples}
        if len(devices) != 1:
            raise ValueError('PatchFlow author metrics require one prediction device')
        if self.branch == 'image':
            pred = torch.tensor([sample['pred_score'] for sample in data_samples])
            target = torch.tensor([sample['gt_label'] for sample in data_samples])
        else:
            pred = torch.stack([sample['pred_anomaly_map'] for sample in data_samples])
            target = torch.stack([sample['gt_mask'] for sample in data_samples])
        # BaseMetric counts one result per query. Keep original TorchMetrics update boundaries.
        self.results.append((pred, target, devices.pop()))
        self.results.extend([None] * (len(data_samples) - 1))

    def compute_metrics(self, results):
        from torchmetrics import AUROC

        metric = AUROC(task='binary')
        device = None
        for batch in results:
            if batch is None:
                continue
            pred, target, *prediction_device = batch
            batch_device = torch.device(prediction_device[0] if prediction_device else 'cpu')
            if device is None:
                device = batch_device
                metric = metric.to(device)
            elif device != batch_device:
                raise ValueError('PatchFlow author metrics require one prediction device')
            # MMEngine collects result tensors on CPU. The author accumulates
            # AUROC on the device that produced the predictions.
            metric.update(pred.to(device), target.to(device))
        return {f'{self.branch}_auroc': float(metric.compute())}
