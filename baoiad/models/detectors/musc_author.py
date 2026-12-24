"""MuSc category-level inference with the fixed author operators."""

from importlib import import_module
from math import isqrt
from pathlib import Path

from mmengine.dist import get_world_size
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from baoiad.models.detectors.musc import MuScDetector
from baoiad.registry import MODELS, TRANSFORMS


@TRANSFORMS.register_module()
class MuScAuthorInput:
    """Read author CLIP input and the integer metric mask from raw files."""

    def __init__(self):
        crop = T.CenterCrop(518)
        self.image_transform = T.Compose([
            T.Resize((518, 518), interpolation=T.InterpolationMode.BICUBIC),
            crop, T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073),
                        (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.mask_transform = T.Compose([T.Resize((518, 518)), crop, T.ToTensor()])

    def __call__(self, row):
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.image_transform(image.convert('RGB'))
        if row.get('gt_mask_path'):
            with Image.open(row['gt_mask_path']) as mask:
                gt = self.mask_transform(mask)[0].to(torch.int32)
        else:
            gt = torch.zeros((518, 518), dtype=torch.int32)
        row['gt_mask'] = gt
        row['img_shape'] = (518, 518)
        return row


@MODELS.register_module()
class MuScAuthorDetector(MuScDetector):
    """Run the author aggregation and rescoring on one ordered category."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lnamd, self._msm, self._rescore = self._load_author_ops()

    def _load_author_ops(self):
        ref = Path(self.backbone.reference_repo_path).resolve()
        ops = {}
        for name in ('LNAMD', 'MSM', 'RsCIN'):
            module = import_module(f'models.modules._{name}')
            if not Path(module.__file__).resolve().is_relative_to(ref):
                raise ImportError(f'MuSc {name} was imported outside {ref}.')
            ops[name] = getattr(module, name)
        return tuple(ops[name] for name in ('LNAMD', 'MSM', 'RsCIN'))

    @torch.no_grad()
    def extract_features(self, x):
        x = x.float()
        with torch.autocast('cuda', enabled=x.is_cuda):
            return super().extract_features(x)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'predict':
            if get_world_size() != 1:
                raise ValueError('MuSc author scoring requires one process for the entire category.')
            if self.training or not data_samples:
                raise ValueError('MuSc author scoring requires eval mode and identified samples.')
        return super().forward(inputs, data_samples, mode)

    @torch.no_grad()
    def score_all(self):
        batches, cls_batches, samples = (
            self._pending_patch_tokens, self._pending_cls_tokens, self._pending_samples,
        )
        self._pending_patch_tokens, self._pending_cls_tokens, self._pending_samples = [], [], []
        if len(samples) < 5:
            raise ValueError('MuSc author top-min scoring requires at least five images.')
        if len({sample.cls_name for sample in samples}) != 1:
            raise ValueError('MuSc author scoring requires all images to belong to one category.')
        if len({sample.img_path for sample in samples}) != len(samples):
            raise ValueError('MuSc author scoring requires unique image paths.')

        device = next(self.backbone.parameters()).device
        layers = self.resolved_feature_layers
        dim = batches[0][0].shape[-1]
        by_scale = []
        for radius in self.r_list:
            aggregate = self._lnamd(device=device, r=radius, feature_dim=dim, feature_layer=layers)
            by_layer = [[] for _ in layers]
            for batch in batches:
                with torch.autocast('cuda', enabled=device.type == 'cuda'):
                    features = aggregate._embed([tensor.to(device) for tensor in batch])
                    features /= features.norm(dim=-1, keepdim=True)
                for index, chunks in enumerate(by_layer):
                    chunks.append(features[:, :, index, :].cpu())
            results = []
            for chunks in by_layer:
                z = torch.cat(chunks).to(device)
                results.append(self._msm(z, device, self.topmin_min, self.topmin_max).cpu())
                del z
            by_scale.append(torch.stack(results).mean(0))

        scores = torch.stack(by_scale).mean(0).to(device)
        count, patch_count = scores.shape
        side = isqrt(patch_count)
        heat = F.interpolate(scores.view(count, 1, side, side), size=self.image_size,
                             mode='bilinear', align_corners=True).cpu()
        initial_scores = heat.numpy().reshape(count, -1).max(-1)
        cls_tokens = [token.squeeze().numpy() for batch in cls_batches for token in batch]
        refined = self._rescore(initial_scores, cls_tokens, k_list=self.k_list)
        for sample, amap, score in zip(samples, heat, refined, strict=True):
            sample.pred_score = float(score)
            sample.pred_anomaly_map = amap
        return samples
