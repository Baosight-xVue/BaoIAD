"""Inference adapter for the authored Dinomaly-B release state."""

from contextlib import contextmanager
from functools import partial
from importlib import import_module
from pathlib import Path
import sys
from threading import RLock

import torch
from torch import nn
from torch.nn import functional as F

from baoiad.models.base_ad_model import BaseADModel
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS

_AUTHOR_IMPORT_LOCK = RLock()


@contextmanager
def _author_imports(root):
    """Bind the reference's absolute imports to this bundle's source snapshot."""
    root = Path(root).resolve(strict=True)
    path = str(root)
    namespaces = {'models', 'dinov2', 'dataset', 'utils'}
    with _AUTHOR_IMPORT_LOCK:
        previous = {name: module for name, module in sys.modules.copy().items()
                    if name.partition('.')[0] in namespaces}
        for name in previous:
            del sys.modules[name]
        sys.path.insert(0, path)
        try:
            yield root
        finally:
            sys.path.remove(path)
            for name in tuple(sys.modules):
                if name.partition('.')[0] in namespaces:
                    del sys.modules[name]
            sys.modules.update(previous)


@MODELS.register_module()
class DinomalyAuthorReleaseDetector(BaseADModel):
    """Dinomaly-B inference for either complete released state."""

    def __init__(self, reference_root, data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        with _author_imports(reference_root) as root:
            encoder_module = import_module('dinov2.models.vision_transformer')
            decoder_module = import_module('models.vision_transformer')
            uad = import_module('models.uad')
            utils = import_module('utils')
            if any(not Path(module.__file__).resolve().is_relative_to(root)
                   for module in (encoder_module, decoder_module, uad, utils)):
                raise ImportError('Dinomaly source imports resolved outside the packaged reference.')
            encoder = encoder_module.vit_base(
                patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
                num_register_tokens=4, interpolate_antialias=False, interpolate_offset=0.1,
            )
            bottleneck = nn.ModuleList([decoder_module.bMlp(768, 3072, 768, drop=0.2)])
            decoder = nn.ModuleList([
                decoder_module.Block(
                    dim=768, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.0,
                    attn=decoder_module.LinearAttention2,
                )
                for _ in range(8)
            ])
            self.net = uad.ViTill(
                encoder=encoder, bottleneck=bottleneck, decoder=decoder,
                target_layers=list(range(2, 10)), mask_neighbor_size=0,
                fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
                fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
            )
            self.kernel = utils.get_gaussian_kernel(kernel_size=5, sigma=4)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in {'tensor', 'predict'}:
            raise ValueError('The Dinomaly author release adapter supports inference only.')
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)
        encoder, decoder = self.net(inputs)
        if mode == 'tensor':
            return encoder, decoder
        levels = [
            F.interpolate(
                (1 - F.cosine_similarity(encoded, decoded))[:, None],
                size=inputs.shape[-2:], mode='bilinear', align_corners=True,
            )
            for encoded, decoded in zip(encoder, decoder, strict=True)
        ]
        combined = torch.cat(levels, dim=1).mean(dim=1, keepdim=True)
        resized = F.interpolate(combined, size=256, mode='bilinear', align_corners=False)
        maps = self.kernel(resized)
        flat = maps.flatten(1)
        scores = torch.sort(flat, dim=1, descending=True).values[:, :int(flat.shape[1] * 0.01)].mean(1)
        return build_predict_results(data_samples, scores, maps)
