"""GeneralAD author architecture and host scoring for the selected I/P states."""

import ast
from contextlib import nullcontext
from functools import lru_cache
import math
from pathlib import Path
import re
from types import MethodType, SimpleNamespace
from typing import Mapping

from mmengine.model import BaseModel
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torchvision.transforms as T

from baoiad.deploy.bundle import file_sha256
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


SOURCE_SHA = '1f8fc099cd93ed11f65cf17eddce87bc9ffe84987f47b185a3d046c337f4abf1'
INPUT_SIZE, PATCH_SIDE = 518, 37
MODEL_NAME = 'vit_large_patch14_dinov2.lvd142m'


def _build_offline_timm(model_name: str, *, pretrained: bool, num_classes: int, img_size: int):
    import timm

    if (model_name, pretrained, num_classes, img_size) != (MODEL_NAME, True, 0, INPUT_SIZE):
        raise ValueError('Unexpected GeneralAD author backbone construction.')
    if timm.__version__ != '1.0.22':
        raise RuntimeError('GeneralAD author deployment requires the accepted timm 1.0.22.')
    return timm.create_model(model_name, pretrained=False, num_classes=0, img_size=img_size)


@lru_cache(maxsize=None)
def source_operators(path: str) -> dict:
    """Load the pinned source's inference definitions without training imports."""
    file = Path(path).resolve(strict=True)
    if file_sha256(file) != SOURCE_SHA:
        raise ValueError('GeneralAD source does not have its frozen byte identity.')
    tree = ast.parse(file.read_text(), filename=str(file))
    requested = {'my_forward_wrapper', 'FeatureExtractor_ViT', 'AttentionBlock', 'PPT_Discriminator'}
    retained = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in requested]
    if {node.name for node in retained} != requested:
        raise ValueError('GeneralAD graph source definitions are incomplete.')
    wrapper = next(node for node in retained if node.name == 'my_forward_wrapper')
    attention = next(node for node in wrapper.body if isinstance(node, ast.FunctionDef) and node.name == 'my_forward')
    # Bind the same function body as a method so graph deepcopy rebinds the owner.
    # The author's closure would otherwise continue to point at the original module.
    attention.name = 'bound_author_attention'
    attention.args.args.insert(0, ast.arg(arg='attn_obj'))
    module = ast.Module(body=[node for node in retained if node is not wrapper] + [attention], type_ignores=[])
    # The feature constructor invokes the source wrapper before the bound method
    # is installed. This factory uses that exact same function body.
    operators = dict(__name__=__name__, nn=nn, torch=torch, np=np, F=F, math=math, re=re,
                     timm=SimpleNamespace(create_model=_build_offline_timm))
    def unmasked_attention(owner, x, *, attn_mask=None):
        if attn_mask is not None:
            raise ValueError("GeneralAD's frozen author attention does not support a mask.")
        return operators['bound_author_attention'](owner, x)

    operators['my_forward_wrapper'] = lambda owner: MethodType(unmasked_attention, owner)
    exec(compile(ast.fix_missing_locations(module), str(file), 'exec'), operators)
    pro = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'General_AD')
    method = next(node for node in pro.body if isinstance(node, ast.FunctionDef) and node.name == '_compute_pro')
    from cv2 import MORPH_RECT, dilate, getStructuringElement
    from sklearn.metrics import auc
    from skimage.measure import label, regionprops
    operators.update(MORPH_RECT=MORPH_RECT, dilate=dilate, getStructuringElement=getStructuringElement,
                     label=label, regionprops=regionprops, auc=auc)
    exec(compile(ast.Module(body=[method], type_ignores=[]),str(file),'exec'), operators)
    return operators


@TRANSFORMS.register_module()
class GeneralADAuthorDeployInput:
    """Reproduce the frozen RGB Lanczos input and source nonzero RGB mask."""

    def __init__(self):
        self.resize = T.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=T.InterpolationMode.LANCZOS)
        self.tensor = T.ToTensor()
        self.normalize = T.Normalize((.485, .456, .406), (.229, .224, .225))

    def __call__(self, row: dict) -> dict:
        with Image.open(row['img_path']) as image:
            row['ori_shape'] = (image.height, image.width)
            row['img'] = self.normalize(self.tensor(self.resize(image.convert('RGB'))))
        if row.get('gt_mask_path'):
            with Image.open(row['gt_mask_path']) as mask:
                channels = self.tensor(self.resize(mask.convert('RGB')))
            row['gt_mask'] = 1.0 - torch.all(channels == 0, dim=0).float()
        else:
            row['gt_mask'] = torch.zeros((INPUT_SIZE, INPUT_SIZE))
        row['img_shape'] = (INPUT_SIZE, INPUT_SIZE)
        return row


class GeneralADAuthorGraph(nn.Module):
    def __init__(self, operators: dict) -> None:
        super().__init__()
        self.feature_extractor = operators['FeatureExtractor_ViT'](MODEL_NAME, [24], INPUT_SIZE, 'cpu')
        self.discriminator = operators['PPT_Discriminator'](
            self.feature_extractor.embed_dim, 2048, PATCH_SIDE**2, num_layers=1, num_heads=4, dropout_rate=.1,
        )
        if self.feature_extractor.patch_size != 14 or self.feature_extractor.num_patches != PATCH_SIDE**2:
            raise ValueError('GeneralAD author patch geometry changed.')

    def forward(self, images: Tensor) -> Tensor:
        cudnn = torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False, deterministic=True, allow_tf32=True)
        with cudnn if images.is_cuda else nullcontext():
            features = self.feature_extractor(images)
            # Source captures attention for training; eval consumes only the patch features.
            self.feature_extractor.pretrained_model.blocks[-1].attn.attn_map = None
            return self.discriminator(features)


def project_scores(scores: Tensor, top_k: int, sigma: float, radius: int) -> tuple[Tensor, Tensor]:
    """Apply the archived author CPU postprocessing to raw patch logits."""
    scores = scores.detach().cpu()
    if scores.ndim != 2 or scores.shape[1] != PATCH_SIDE**2:
        raise ValueError('GeneralAD patch logits have the wrong dimensions.')
    image = torch.topk(scores, top_k, dim=1).values.mean(dim=1)
    patches = scores.reshape(-1, 1, PATCH_SIDE, PATCH_SIDE)
    pixels = F.interpolate(patches, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)
    masks = gaussian_filter(pixels.squeeze(1).numpy(), sigma=sigma, radius=radius, axes=(1, 2))
    return image, torch.from_numpy(masks)


@MODELS.register_module()
class GeneralADAuthorDeployDetector(BaseModel):
    def __init__(self, author_network_source: str, class_name: str, arm: str,
                 top_k: int, smoothing_sigma: float, smoothing_radius: int,
                 data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if arm not in ('I','P') or not class_name or not 1 <= top_k <= PATCH_SIDE**2:
            raise ValueError('GeneralAD requires a named category/arm and a valid frozen top-k.')
        self.category = class_name
        self.arm = arm
        self.core = GeneralADAuthorGraph(source_operators(author_network_source))
        self.top_k, self.sigma, self.radius = top_k, smoothing_sigma, smoothing_radius

    def load_state_dict(self, state_dict: Mapping, strict: bool = True, assign: bool = False):
        """Bind the original Lightning state names to the tensor graph wrapper."""
        if any(name.startswith(('feature_extractor.', 'discriminator.')) for name in state_dict):
            state_dict = {f'core.{name}': value for name, value in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)
        if mode == 'tensor':
            return self.core(inputs)
        if mode != 'predict':
            raise ValueError('GeneralAD author deployment only supports inference.')
        if any(sample.cls_name != self.category for sample in (data_samples or [])):
            raise ValueError(f'GeneralAD selected weight is bound to {self.category}.')
        raw = self.core(inputs).detach().cpu()
        scores, maps = project_scores(raw, self.top_k, self.sigma, self.radius)
        result = build_predict_results(data_samples, scores, maps.unsqueeze(1))
        for index, sample in enumerate(result):
            sample.pred_patch_scores = raw[index]
        return result
