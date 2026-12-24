"""AnoVL release inference using the upstream modules at revision 3a70bfdae."""
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from mmengine.dataset import BaseDataset
from mmengine.model import BaseModel
from mmengine.runner import TestLoop
from torchvision import transforms as T

from baoiad.registry import DATASETS, LOOPS, MODELS, TRANSFORMS


@DATASETS.register_module()
class AnoVLReleaseDataset(BaseDataset):
    """Read the author's category and sample order from meta.json."""

    METAINFO = dict(task='anomaly_detection')

    def __init__(self, split='test', cls_names=None, ann_file='meta.json', **kwargs):
        self.split = split
        self.cls_names = cls_names
        super().__init__(ann_file=ann_file, **kwargs)

    def load_data_list(self):
        with open(self.ann_file, encoding='utf-8') as stream:
            groups = json.load(stream)[self.split]
        self.class_order = list(groups) if self.cls_names is None else [
            name for name in groups if name in self.cls_names
        ]
        if not self.class_order or (
            self.cls_names is not None and set(self.class_order) != set(self.cls_names)
        ):
            raise ValueError('Requested AnoVL categories must exist in the release metadata.')
        return [
            dict(
                img_path=str(Path(self.data_root) / row['img_path']),
                gt_mask_path=(str(Path(self.data_root) / row['mask_path'])
                              if row['anomaly'] else None),
                gt_label=row['anomaly'],
                cls_name=category,
                defect_type=row['specie_name'],
            )
            for category in self.class_order
            for row in groups[category]
        ]


@TRANSFORMS.register_module()
class AnoVLReleaseInput:
    """Build CLIP inputs and ground truth on the dataset-specific image grid."""

    def __init__(self, dataset):
        resize = T.Resize((240, 240)) if dataset == 'mvtec' else T.Resize(240)
        self.geometry = T.Compose(
            [resize, T.CenterCrop(240)] if dataset == 'mvtec' else [resize])
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(
            (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['img'] = self.normalize(
                self.to_tensor(self.geometry(image).convert('RGB')))
            size = image.size
        if row['gt_mask_path']:
            with Image.open(row['gt_mask_path']) as mask:
                mask = Image.fromarray((np.asarray(mask.convert('L')) > 0).astype(np.uint8) * 255)
        else:
            mask = Image.new('L', size)
        row['gt_mask'] = (self.to_tensor(self.geometry(mask)) > 0.5).float()
        return row


@MODELS.register_module()
class AnoVLAuthorDetector(BaseModel):
    """One adapter and AdamW state per category, with reset parameters per image."""

    WEIGHT_SHA256 = '699c4b843885d82733517f36f0911d7e1b360bcc1314dda81d8c56c76fe9524d'

    def __init__(self, dataset, weights, seed, deterministic=False):
        super().__init__()
        if dataset not in ('mvtec', 'visa'):
            raise ValueError(f'Unsupported AnoVL release dataset: {dataset}')
        self.dataset = dataset
        self.weights = weights
        self.seed = seed
        self.deterministic = deterministic
        self.register_buffer('_device_anchor', torch.empty(0), persistent=False)
        self.layers = [3, 6, 9, 12]
        self.optimizers = {}

    def prepare_release(self, categories):
        source = importlib.import_module('vl_test' if self.dataset == 'mvtec' else 'vis_test')
        source_root = Path(source.__file__).resolve().parent
        if (source_root / 'open_clip').resolve() != Path(source.open_clip.__file__).resolve().parent:
            raise ImportError('Use the pinned AnoVL checkout and its bundled open_clip on PYTHONPATH.')
        digest = hashlib.sha256()
        with open(self.weights, 'rb') as stream:
            for block in iter(lambda: stream.read(4 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != self.WEIGHT_SHA256:
            raise ValueError('AnoVL requires the original laion400m_e32 release weights.')

        self.source = source
        device = self._device_anchor.device
        source.setup_seed(self.seed)
        model_name = 'ViT-B-16-plus-240'
        self.clip, _, _ = source.open_clip.create_model_and_transforms(
            model_name, 240, pretrained=self.weights)
        self.clip.to(device)
        config = source.open_clip.get_model_config(model_name)
        self.projection = source.LinearLayer(
            config['vision_cfg']['width'], config['embed_dim'], len(self.layers),
            model_name, self.clip).to(device)
        with torch.no_grad():
            self.text, prompts = source.encode_text_with_prompt_ensemble(
                self.clip, categories, source.open_clip.get_tokenizer(model_name), device)
        adapter_type = source.TextAdapter if self.dataset == 'mvtec' else source.Adapter
        self.adapters = torch.nn.ModuleDict({
            name: adapter_type(prompts[name]).to(device) for name in categories
        })
        self.optimizers = {
            name: torch.optim.AdamW(adapter.parameters(), lr=1e-3)
            for name, adapter in self.adapters.items()
        }

    def test_step(self, data):
        # The release augments and tiles while inputs are still on CPU.
        return self(**data, mode='predict')

    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or len(inputs) != 1 or not self.optimizers:
            raise ValueError('AnoVL release prediction requires an initialized, ordered batch of one.')
        sample, = data_samples
        source = self.source
        image = (inputs if isinstance(inputs, torch.Tensor) else torch.stack(inputs)).cpu()
        if self.dataset == 'visa':
            image, overlap = source.image_tiling(image)
            views = image
        else:
            views = source.aug(image)
        category = sample.cls_name
        adapter = self.adapters[category]
        optimizer = self.optimizers[category]
        adapter.apply(source.weight_reset)
        text = self.text[category][None]

        with torch.no_grad():
            device = self._device_anchor.device
            features, patches = self.clip.encode_image(views.to(device), self.layers)
            features /= features.norm(dim=-1, keepdim=True)
            score = (features @ text[0]).softmax(dim=-1).mean(dim=0)[0, 1].item()
            if self.dataset == 'mvtec':
                _, patches = self.clip.encode_image(image.to(device), self.layers)
            tokens = source.resize_tokens(self.projection(patches)[6])

        with torch.enable_grad():
            for _ in range(5):
                adapted = adapter(tokens)
                adapted = adapted / adapted.norm(dim=-1, keepdim=True)
                logits = adapted @ text
                if self.dataset == 'visa':
                    maps = F.interpolate(
                        logits.permute(0, 3, 1, 2), size=240, mode='bilinear', align_corners=True)
                    logits = torch.cat((
                        source.image_recover(maps[:2], overlap),
                        source.image_recover(maps[2:], overlap),
                    )).permute(0, 2, 3, 1)
                loss = source.loss_func(logits.softmax(dim=-1))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            adapted = adapter(tokens, is_test=True)
            adapted /= adapted.norm(dim=-1, keepdim=True)
            anomaly_map = (adapted @ text).softmax(dim=-1)[:, :, :, 1].unsqueeze(1)
            anomaly_map = F.avg_pool2d(
                F.pad(anomaly_map, (1, 1, 1, 1), 'replicate'),
                3, stride=1, count_include_pad=False)
            anomaly_map = F.interpolate(anomaly_map, size=240, mode='bilinear', align_corners=True)
            if self.dataset == 'visa':
                anomaly_map = source.image_recover(anomaly_map, overlap)
        sample.pred_score = score
        sample.pred_anomaly_map = anomaly_map[0].cpu()
        return data_samples


@LOOPS.register_module()
class AnoVLReleaseTestLoop(TestLoop):
    """Initialize RNG and category state before the first ordered loader iteration."""

    def run(self):
        model = self.runner.model
        dataset = self.dataloader.dataset
        if (
            self.runner.world_size != 1
            or self.dataloader.batch_size != 1
            or self.dataloader.num_workers != 0
            or getattr(self.dataloader.sampler, 'shuffle', True)
        ):
            raise ValueError('AnoVL release requires an unshuffled single-process loader.')
        if model.deterministic and model._device_anchor.is_cuda:
            if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
                raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting CUDA.')
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(model.deterministic)
            model.prepare_release(dataset.class_order)
            return super().run()
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)
