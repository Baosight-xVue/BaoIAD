"""Strict official preprocessing helpers for CFlow."""

from __future__ import annotations

from typing import Dict

import numpy as np
from mmcv.transforms import BaseTransform
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Normalize, RandomRotation, Resize, ToTensor

from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module(force=True)
class CFlowOfficialTransform(BaseTransform):
    """Apply the official CFlow resize / rotate / crop policy."""

    def __init__(
        self,
        size_map: Dict[str, int],
        default_size: int = 256,
        train: bool = False,
        author_mvtec: bool = False,
    ) -> None:
        self.size_map = {str(key): int(value) for key, value in size_map.items()}
        self.default_size = int(default_size)
        self.train = bool(train)
        self.author_mvtec = author_mvtec
        if author_mvtec:
            self.to_tensor = ToTensor()
            self.normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self._image_ops: dict[int, list] = {}
        self._mask_ops: dict[int, list] = {}

    def _resolve_size(self, results: Dict) -> int:
        cls_name = str(results.get('cls_name', ''))
        return int(self.size_map.get(cls_name, self.default_size))

    def _build_image_ops(self, size: int) -> list:
        resize_size = (size, size) if self.author_mvtec else size
        interpolation = InterpolationMode.LANCZOS if self.author_mvtec else InterpolationMode.BILINEAR
        ops = [Resize(resize_size, interpolation=interpolation)]
        if self.train:
            ops.append(RandomRotation(5))
        ops.append(CenterCrop(size))
        return ops

    def _build_mask_ops(self, size: int) -> list:
        resize_size = (size, size) if self.author_mvtec else size
        ops = [Resize(resize_size, interpolation=InterpolationMode.NEAREST, antialias=False)]
        if self.train and not self.author_mvtec:
            ops.append(
                RandomRotation(
                    5,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )
            )
        ops.append(CenterCrop(size))
        return ops

    def _apply_ops(self, image: Image.Image, ops: list) -> Image.Image:
        output = image
        for op in ops:
            output = op(output)
        return output

    def _get_image_ops(self, size: int) -> list:
        if size not in self._image_ops:
            self._image_ops[size] = self._build_image_ops(size)
        return self._image_ops[size]

    def _get_mask_ops(self, size: int) -> list:
        if size not in self._mask_ops:
            self._mask_ops[size] = self._build_mask_ops(size)
        return self._mask_ops[size]

    def transform(self, results: Dict) -> Dict:
        size = self._resolve_size(results)

        img = results['img']
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img)
        pil_img = self._apply_ops(pil_img, self._get_image_ops(size))
        if self.author_mvtec:
            results['img'] = self.normalize(self.to_tensor(pil_img))
        else:
            results['img'] = np.asarray(pil_img, dtype=np.float32)
        results['img_shape'] = (pil_img.height, pil_img.width)

        if 'gt_mask' in results:
            mask = results['gt_mask']
            if self.author_mvtec:
                mask = np.rint(mask * 255).astype(np.uint8)
            else:
                mask = (mask > 0).astype(np.uint8) * 255
            pil_mask = self._apply_ops(Image.fromarray(mask), self._get_mask_ops(size))
            results['gt_mask'] = np.asarray(pil_mask, dtype=np.float32) / 255

        return results
