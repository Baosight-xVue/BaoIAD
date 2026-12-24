"""Package complete, selected PyramidFlow states and their original templates."""

from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from baoiad.datasets.transforms.augmentation import PyramidFlowAuthorInput
from baoiad.deploy.bundle import file_sha256
from baoiad.models.detectors.pyramidflow import PyramidFlowDetector
from baoiad.registry import MODELS, TRANSFORMS


def _resize_author_mask(resize, image):
    return resize(to_pil_image(np.asarray(image)))


@TRANSFORMS.register_module()
class PyramidFlowAuthorDeployInput(PyramidFlowAuthorInput):
    """Reuse the frozen MVTec PIL mask correction from whole-class acceptance."""

    def __init__(self, image_size: int) -> None:
        super().__init__(image_size=image_size, train=False)
        self.mask_resize = partial(_resize_author_mask, self.mask_resize)


@MODELS.register_module()
class PyramidFlowAuthorDeployDetector(PyramidFlowDetector):
    """Restore and use a per-state Train-only template without a fit hook."""

    def __init__(self, template_path: str, template_sha256: str,
                 template_tensor_sha256: Sequence[str], encoder, channel: int,
                 num_level: int, vn_dims: Sequence[int], data_preprocessor=None) -> None:
        super().__init__(
            encoder=encoder, channel=channel, num_level=num_level, num_stack=4, ksize=7,
            vn_dims=tuple(vn_dims), save_memory=False, pretrained_encoder=False,
            pyramid_downsample_mode='maxpool', predict_resize_to_input=False,
            image_score_mode='max', data_preprocessor=data_preprocessor,
        )
        path = Path(template_path)
        if file_sha256(path) != template_sha256:
            raise ValueError(f'PyramidFlow template archive cannot be authenticated: {path}')
        archive = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(archive, dict) or set(archive) != {'template'}:
            raise ValueError('Expected a frozen PyramidFlow template archive.')
        template = archive['template']
        if not isinstance(template, tuple) or len(template) != num_level or len(template_tensor_sha256) != num_level:
            raise ValueError('PyramidFlow template has the wrong number of levels.')
        names = []
        for index, (tensor, expected_hash) in enumerate(zip(template, template_tensor_sha256, strict=True)):
            size = 256 // 2**index
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != (1, channel, size, size)
                    or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
                    or sha256(tensor.contiguous().numpy().tobytes()).hexdigest() != expected_hash):
                raise ValueError(f'PyramidFlow fitted template level {index} differs from its receipt.')
            name = f'_author_template_{index}'
            self.register_buffer(name, tensor, persistent=False)
            names.append(name)
        self._template_names = tuple(names)
        self.template = tuple(getattr(self, name) for name in self._template_names)
        self._template_built = True

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self.template = tuple(getattr(self, name) for name in self._template_names)
        return result
