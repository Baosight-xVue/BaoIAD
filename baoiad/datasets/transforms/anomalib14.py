# SPDX-License-Identifier: Apache-2.0
"""Exact array adapters for pinned Anomalib14 preprocessing protocols."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from anomalib.data.transforms import SquarePad
from mmcv.transforms import BaseTransform
from torchvision.transforms import InterpolationMode, v2

from baoiad.registry import TRANSFORMS


@TRANSFORMS.register_module(force=True)
class Anomalib14Preprocess(BaseTransform):
    """Apply an exact source preprocessing pipeline to Bao array records.

    Supported methods are intentionally explicit. Images enter as HWC NumPy
    arrays (or CHW tensors) and leave as normalized HWC float32 NumPy arrays so
    the existing :class:`PackADInputs` transform can perform the final packing.
    Masks, when present, follow the same geometry with nearest-neighbor resize.

    Args:
        method: Either ``"generalad"`` or ``"l2bt"``.
    """

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    SUPPORTED = frozenset({"generalad", "l2bt"})

    def __init__(self, method: str) -> None:
        method = method.lower()
        if method not in self.SUPPORTED:
            raise ValueError(
                f"method must be one of {sorted(self.SUPPORTED)}, got {method!r}."
            )
        self.method = method
        size = (518, 518) if method == "generalad" else (224, 224)
        image_ops: list[Any] = []
        if method == "l2bt":
            image_ops.append(SquarePad())
        image_ops.extend(
            [
                v2.Resize(size, interpolation=InterpolationMode.BICUBIC, antialias=True),
                v2.Normalize(mean=self.MEAN, std=self.STD),
            ]
        )
        self.image_transform = v2.Compose(image_ops)
        self.mask_size = size
        self.square_pad = SquarePad() if method == "l2bt" else None

    @staticmethod
    def _image_tensor(value: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(value)
        if tensor.ndim != 3:
            raise ValueError(f"Expected a three-dimensional image, got {tuple(tensor.shape)}.")
        if isinstance(value, np.ndarray) and tensor.shape[-1] in {1, 3, 4}:
            tensor = tensor.permute(2, 0, 1)
        elif isinstance(value, torch.Tensor) and tensor.shape[0] in {1, 3, 4}:
            pass
        elif tensor.shape[-1] in {1, 3, 4}:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.shape[0] not in {1, 3, 4}:
            raise ValueError(f"Cannot identify image channel axis in shape {tuple(tensor.shape)}.")
        tensor = tensor.contiguous()
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(torch.float32).div_(255.0)
        else:
            tensor = tensor.to(torch.float32)
            if tensor.numel() and float(tensor.max()) > 1.0:
                tensor = tensor.div(255.0)
        if tensor.shape[0] != 3:
            raise ValueError(f"Expected an RGB image, got {tensor.shape[0]} channels.")
        return tensor

    @staticmethod
    def _mask_tensor(value: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(value)
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        elif tensor.ndim == 3 and tensor.shape[-1] == 1:
            tensor = tensor.squeeze(-1)
        if tensor.ndim != 2:
            raise ValueError(f"Expected a two-dimensional mask, got {tuple(tensor.shape)}.")
        return tensor > 0

    def _transform_mask(self, value: np.ndarray | torch.Tensor) -> np.ndarray:
        mask = self._mask_tensor(value).unsqueeze(0)
        if self.square_pad is not None:
            mask = self.square_pad(mask)
        mask = mask.to(torch.float32)
        mask = v2.functional.resize(
            mask,
            self.mask_size,
            interpolation=InterpolationMode.NEAREST,
            antialias=False,
        )
        return mask.squeeze(0).to(torch.float32).cpu().numpy()

    def transform(self, results: dict) -> dict:
        if "img" not in results:
            raise KeyError("Anomalib14Preprocess requires `img` in results.")
        image = self.image_transform(self._image_tensor(results["img"]))
        results["img"] = image.permute(1, 2, 0).contiguous().cpu().numpy()
        results["img_shape"] = results["img"].shape[:2]
        if "gt_mask" in results:
            results["gt_mask"] = self._transform_mask(results["gt_mask"])
        return results


__all__ = ["Anomalib14Preprocess"]
