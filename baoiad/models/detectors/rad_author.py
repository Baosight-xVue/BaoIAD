"""RAD evaluation with the author's full MVTec bank and native retrieval."""

from hashlib import sha256
from importlib import import_module
from math import isqrt
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

from mmengine.dist import get_world_size
from mmengine.evaluator import BaseMetric
from mmengine.model import BaseModel
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from baoiad.checkpoint import load_checkpoint
from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import DATASETS, METRICS, MODELS, TRANSFORMS


def _source_module(source_root, name):
    root = Path(source_root).resolve()
    if not (root / 'rad_bank.py').is_file():
        raise FileNotFoundError(f'RAD author checkout is missing at {root}.')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ImportError(f'RAD loaded an unexpected {name} module.')
    return module


def _file_sha(path):
    digest = sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_bank(bank_path, receipt_path, receipt_sha256):
    bank = Path(bank_path).resolve(strict=True)
    if _file_sha(receipt_path) != receipt_sha256:
        raise ValueError('RAD bank verification receipt changed.')
    receipt = json.loads(Path(receipt_path).read_bytes())
    if receipt['status'] != 'RAD_EXISTING_BANK_CURRENT_INTEGRITY_VERIFIED' or not receipt['completed']:
        raise ValueError('RAD requires a completed verification of the shared bank.')
    files = receipt['files']
    if {entry.name for entry in bank.iterdir() if entry.is_file()} != {f['name'] for f in files}:
        raise ValueError('RAD bank files differ from the verified inventory.')
    for entry in files:
        path = bank / entry['name']
        stat = path.stat()
        if (path != Path(entry['path']) or (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                != (entry['dev'], entry['ino'], entry['bytes'], entry['mtime_ns'])):
            raise ValueError(f'RAD bank file changed since verification: {path}')
    manifest = next(entry for entry in files if entry['name'] == 'manifest.json')
    if _file_sha(bank / 'manifest.json') != manifest['sha256']:
        raise ValueError('RAD bank manifest changed since verification.')
    return bank


@TRANSFORMS.register_module()
class RADAuthorInput:
    """Prepare the source 512 resize and 448 crop for images and masks."""

    def __init__(self):
        resize = T.Resize((512, 512), interpolation=T.InterpolationMode.BILINEAR)
        crop = T.CenterCrop(448)
        self.image_transform = T.Compose([
            resize, T.ToTensor(), crop,
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([resize, crop, T.ToTensor()])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image_transform(image.convert('RGB'))
        if row['gt_label']:
            with Image.open(row['gt_mask_path']) as mask:
                row['gt_mask'] = self.mask_transform(mask)
        else:
            row['gt_mask'] = torch.zeros((1, 448, 448))
        row['img_shape'] = (448, 448)
        return row


@DATASETS.register_module()
class RADAuthorDataset(MVTecADDataset):
    """Use the native path and mask enumeration to preserve group order."""

    def __init__(self, author_source, **kwargs):
        self.author_source = author_source
        super().__init__(**kwargs)

    def load_data_list(self):
        category, = self.cls_names
        native = _source_module(self.author_source, 'dataset')
        source = native.MVTecDataset(str(Path(self.data_root) / category),
                                      transform=None, gt_transform=None, phase=self.split)
        return [dict(img_path=str(path), gt_mask_path=str(mask) if label else '',
                     gt_label=int(label), cls_name=category, defect_type=str(defect))
                for path, mask, label, defect in zip(source.img_paths, source.gt_paths,
                                                     source.labels, source.types, strict=True)]


@MODELS.register_module()
class RADAuthorDetector(BaseModel):
    """Read the frozen float32 shared bank using the release's retrieval code."""

    def __init__(self, author_source, backbone_weights, bank_path,
                 bank_receipt, bank_receipt_sha256):
        super().__init__()
        bank_path = _verified_bank(bank_path, bank_receipt, bank_receipt_sha256)
        bank_module = _source_module(author_source, 'rad_bank')
        ops = _source_module(author_source, 'rad_evaluation')
        encoder = _source_module(author_source, 'dinov3.hub.backbones')
        self._retriever = ops.ChunkedRetriever
        self._bank = bank_module.BankReader(bank_path, expected_provenance=dict(
            encoder=dict(name='dinov3_vitb16', checkpoint_sha256=_file_sha(backbone_weights)),
            reference_count=3629, seed=1,
            preprocessing=dict(image_size=512, crop_size=448, resize='square',
                               interpolation='bilinear',
                               order=['Resize', 'ToTensor', 'CenterCrop', 'Normalize'],
                               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ))
        if self._bank.n_samples != 3629 or self._bank.layers != [3, 6, 9, 11]:
            raise ValueError('Expected the full MVTec RAD bank with all four layers.')
        self.backbone = encoder.load_dinov3_model('dinov3_vitb16')
        self.backbone.load_state_dict(load_checkpoint(backbone_weights, trusted=False), strict=True)
        self.backbone.eval().requires_grad_(False)
        self.register_buffer('smoothing', ops.gaussian_kernel('cpu'), persistent=False)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training or get_world_size() != 1:
            raise ValueError('The author RAD path requires single-process eval mode.')
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.stack(inputs)
        features = self.backbone.get_intermediate_layers(
            inputs, n=self._bank.layers, return_class_token=True, reshape=False, norm=True,
        )
        patches, cls = zip(*features, strict=True)
        scores, _ = self._retriever(self._bank, inputs.device).score_batch(patches, cls, 150, True, 1)
        batch, length = scores.shape
        grid = isqrt(length)
        maps = F.interpolate(scores.view(batch, 1, grid, grid), size=256,
                             mode='bilinear', align_corners=False)
        maps = F.conv2d(maps, self.smoothing, padding=2)
        flat = maps.flatten(1)
        img_scores = flat.sort(dim=1, descending=True).values[:, :int(256 * 256 * 0.01)].mean(dim=1)
        gt = torch.stack([sample.gt_mask for sample in data_samples])
        gt = F.interpolate(gt, size=256, mode='nearest').bool().any(dim=1)
        for sample, mask in zip(data_samples, gt, strict=True):
            sample.gt_mask = mask.cpu()
        return build_predict_results(data_samples, img_scores, maps)


@METRICS.register_module()
class RADAuthorMetric(BaseMetric):
    """Replay the release's metric accumulator on BaoIAD prediction samples."""

    def __init__(self, author_source):
        super().__init__()
        self._accumulator = _source_module(author_source, 'rad_metrics').MetricAccumulator

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            self.results.append((sample['gt_mask'].numpy(), sample['pred_anomaly_map'][0].numpy(),
                                 sample['gt_label'], sample['pred_score']))

    def compute_metrics(self, results):
        if len({r[2] for r in results}) != 2:
            return {}
        with TemporaryDirectory() as directory:
            with self._accumulator(Path(directory) / 'spool', len(results), 256, 256) as metric:
                for gt, amap, label, score in results:
                    metric.append(gt[None], amap[None], np.asarray([label]), np.asarray([score], dtype=np.float32))
                values = metric.compute()
        names = ('I-AUROC', 'I-AP', 'I-F1', 'P-AUROC', 'P-AP', 'P-F1', 'P-AUPRO')
        return dict(zip(names, values, strict=True))
