# SPDX-License-Identifier: Apache-2.0
"""Native MMEngine input pipeline for paired MVTec 3D-AD RGB/XYZ data.

The pinned Anomalib CFM core consumes RGB plus an organized three-channel XYZ
tensor.  XYZ values remain in the physical units stored in the TIFF; no depth
conversion, min/max scaling, or RGB-derived substitute is permitted here.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmengine.dataset import BaseDataset
from mmengine.model import BaseDataPreprocessor
from mmengine.optim import OptimWrapper
from PIL import Image
from tifffile import imread as read_tiff
from torch import Tensor
from torch.nn import functional

from baoiad.registry import DATASETS, MODELS, OPTIM_WRAPPER_CONSTRUCTORS, TRANSFORMS
from baoiad.structures import ADDataSample

_RGB_SUFFIXES = frozenset({".png"})
_XYZ_SUFFIXES = frozenset({".tif", ".tiff"})


def _files_by_stem(directory: Path, suffixes: frozenset[str]) -> dict[str, Path]:
    """Return a strict one-file-per-stem index for one modality directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Required CFM modality directory is missing: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.stem in indexed:
            raise ValueError(f"Duplicate CFM sample stem {path.stem!r} in {directory}")
        indexed[path.stem] = path
    if not indexed:
        raise RuntimeError(f"No supported CFM files found in {directory}")
    return indexed


@DATASETS.register_module(force=True)
class CFMOrganizedRGBXYZDataset(BaseDataset):
    """Strict single-category MVTec 3D-AD RGB/organized-XYZ dataset."""

    METAINFO = {"task": "anomaly_detection", "modalities": ("rgb", "organized_xyz")}
    CATEGORIES = (
        "bagel",
        "cable_gland",
        "carrot",
        "cookie",
        "dowel",
        "foam",
        "peach",
        "potato",
        "rope",
        "tire",
    )

    def __init__(
        self,
        data_root: str,
        split: str,
        category: str = "bagel",
        pipeline: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"CFM split must be 'train' or 'test', got {split!r}.")
        if category not in self.CATEGORIES:
            raise ValueError(f"Unknown MVTec 3D-AD category {category!r}.")
        self.split = split
        self.category = category
        super().__init__(data_root=data_root, pipeline=pipeline or [], **kwargs)

    def load_data_list(self) -> list[dict[str, Any]]:
        split_root = Path(self.data_root) / self.category / self.split
        if not split_root.is_dir():
            raise FileNotFoundError(f"MVTec 3D-AD split directory is missing: {split_root}")

        defect_dirs = sorted(path for path in split_root.iterdir() if path.is_dir())
        if self.split == "train" and [path.name for path in defect_dirs] != ["good"]:
            raise ValueError("CFM training accepts only the canonical train/good directory.")

        samples: list[dict[str, Any]] = []
        for defect_dir in defect_dirs:
            defect_type = defect_dir.name
            is_normal = defect_type == "good"
            rgb = _files_by_stem(defect_dir / "rgb", _RGB_SUFFIXES)
            xyz = _files_by_stem(defect_dir / "xyz", _XYZ_SUFFIXES)
            if rgb.keys() != xyz.keys():
                missing_xyz = sorted(rgb.keys() - xyz.keys())
                orphan_xyz = sorted(xyz.keys() - rgb.keys())
                raise ValueError(
                    "CFM RGB/XYZ stems differ in "
                    f"{defect_dir}: missing_xyz={missing_xyz}, orphan_xyz={orphan_xyz}"
                )

            masks: dict[str, Path] = {}
            if self.split == "test" and not is_normal:
                masks = _files_by_stem(defect_dir / "gt", _RGB_SUFFIXES)
                if rgb.keys() != masks.keys():
                    missing_gt = sorted(rgb.keys() - masks.keys())
                    orphan_gt = sorted(masks.keys() - rgb.keys())
                    raise ValueError(
                        "CFM RGB/GT stems differ in "
                        f"{defect_dir}: missing_gt={missing_gt}, orphan_gt={orphan_gt}"
                    )

            for stem in sorted(rgb):
                samples.append(
                    {
                        "img_path": str(rgb[stem]),
                        "xyz_path": str(xyz[stem]),
                        "gt_mask_path": str(masks[stem]) if stem in masks else "",
                        "gt_label": 0 if is_normal else 1,
                        "cls_name": self.category,
                        "defect_type": defect_type,
                        "sample_stem": stem,
                    }
                )
        if not samples:
            raise RuntimeError(f"Found no CFM samples under {split_root}")
        return samples


@TRANSFORMS.register_module(force=True)
class LoadCFMOrganizedRGBXYZ(BaseTransform):
    """Load same-geometry RGB, float XYZ TIFF, and optional segmentation mask."""

    def transform(self, results: dict[str, Any]) -> dict[str, Any]:
        rgb_path = Path(results["img_path"])
        xyz_path = Path(results["xyz_path"])
        if rgb_path.stem != xyz_path.stem:
            raise ValueError(f"CFM sample stems differ: {rgb_path.name} versus {xyz_path.name}")

        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        xyz_raw = read_tiff(xyz_path)
        if xyz_raw.ndim != 3 or xyz_raw.shape[-1] != 3:
            raise ValueError(
                f"CFM organized XYZ TIFF must have shape (H, W, 3), got {xyz_raw.shape}."
            )
        if not np.issubdtype(xyz_raw.dtype, np.floating):
            raise TypeError(f"CFM organized XYZ TIFF must be floating point, got {xyz_raw.dtype}.")
        xyz = np.asarray(xyz_raw, dtype=np.float32)
        if rgb.shape[:2] != xyz.shape[:2]:
            raise ValueError(f"CFM RGB/XYZ geometry differs: {rgb.shape[:2]} versus {xyz.shape[:2]}.")
        if not np.isfinite(xyz).all():
            raise ValueError(f"CFM organized XYZ contains non-finite values: {xyz_path}")
        valid_xyz = np.any(xyz != 0, axis=-1)
        if not valid_xyz.any():
            raise ValueError(f"CFM organized XYZ is entirely invalid (all zero triplets): {xyz_path}")

        mask_path = results.get("gt_mask_path", "")
        if mask_path:
            mask_file = Path(mask_path)
            if mask_file.stem != rgb_path.stem:
                raise ValueError(f"CFM RGB/GT stems differ: {rgb_path.name} versus {mask_file.name}")
            with Image.open(mask_file) as image:
                gt_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 0
            if gt_mask.shape != rgb.shape[:2]:
                raise ValueError(f"CFM RGB/GT geometry differs: {rgb.shape[:2]} versus {gt_mask.shape}.")
        else:
            gt_mask = np.zeros(rgb.shape[:2], dtype=bool)

        results["img"] = torch.from_numpy(rgb.transpose(2, 0, 1)).contiguous()
        results["point_cloud"] = torch.from_numpy(xyz.transpose(2, 0, 1)).contiguous()
        results["xyz_valid_mask"] = torch.from_numpy(valid_xyz)
        results["gt_mask"] = torch.from_numpy(gt_mask)
        results["ori_shape"] = tuple(rgb.shape[:2])
        return results


@TRANSFORMS.register_module(force=True)
class ResizeCFMOrganizedRGBXYZ(BaseTransform):
    """Resize all modalities together while retaining all-zero XYZ background."""

    def __init__(self, size: tuple[int, int] = (224, 224)) -> None:
        if len(size) != 2 or min(size) <= 0:
            raise ValueError(f"CFM resize size must be two positive integers, got {size!r}.")
        self.size = (int(size[0]), int(size[1]))

    def transform(self, results: dict[str, Any]) -> dict[str, Any]:
        image = results["img"].unsqueeze(0)
        xyz = results["point_cloud"].unsqueeze(0)
        valid = results["xyz_valid_mask"].to(dtype=torch.float32)[None, None]
        mask = results["gt_mask"].to(dtype=torch.float32)[None, None]

        image = functional.interpolate(
            image, size=self.size, mode="bilinear", align_corners=False, antialias=True
        ).squeeze(0)
        xyz = functional.interpolate(xyz, size=self.size, mode="bilinear", align_corners=False)
        valid = functional.interpolate(valid, size=self.size, mode="nearest").to(dtype=torch.bool)
        xyz = xyz.masked_fill(~valid.expand_as(xyz), 0).squeeze(0)
        mask = functional.interpolate(mask, size=self.size, mode="nearest").squeeze(0).squeeze(0).bool()

        if not torch.any(torch.any(xyz != 0, dim=0)):
            raise ValueError("CFM organized XYZ became entirely invalid after aligned resize.")
        results["img"] = image.contiguous().to(dtype=torch.float32)
        results["point_cloud"] = xyz.contiguous().to(dtype=torch.float32)
        results["xyz_valid_mask"] = valid.squeeze(0).squeeze(0)
        results["gt_mask"] = mask
        results["img_shape"] = self.size
        return results


@TRANSFORMS.register_module(force=True)
class PackCFMOrganizedRGBXYZInputs(BaseTransform):
    """Pack the exact paired mapping accepted by :class:`CFMDetector`."""

    def transform(self, results: dict[str, Any]) -> dict[str, Any]:
        image = results["img"]
        xyz = results["point_cloud"]
        if image.shape != xyz.shape or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(
                "Packed CFM RGB and XYZ must both have shape (3, H, W), got "
                f"{tuple(image.shape)} and {tuple(xyz.shape)}."
            )
        sample = ADDataSample()
        sample.set_metainfo(
            {
                "cls_name": results["cls_name"],
                "defect_type": results["defect_type"],
                "img_path": results["img_path"],
                "xyz_path": results["xyz_path"],
                "sample_stem": results["sample_stem"],
                "ori_shape": results["ori_shape"],
                "img_shape": results.get("img_shape", tuple(image.shape[-2:])),
            }
        )
        sample.gt_label = int(results["gt_label"])
        sample.gt_mask = results["gt_mask"].to(dtype=torch.float32)
        return {
            "inputs": {"image": image, "point_cloud": xyz},
            "data_samples": sample,
        }


@MODELS.register_module(force=True)
class CFMPairedDataPreprocessor(BaseDataPreprocessor):
    """Stack pseudo-collated paired modalities without changing their values."""

    def __init__(self, require_batch_size_one: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.require_batch_size_one = require_batch_size_one

    @staticmethod
    def _stack(value: Tensor | list[Tensor], name: str) -> Tensor:
        if isinstance(value, list):
            if not value or not all(isinstance(item, Tensor) for item in value):
                raise TypeError(f"CFM {name} must be a non-empty tensor list.")
            value = torch.stack(value)
        if not isinstance(value, Tensor) or value.ndim != 4 or value.shape[1] != 3:
            shape = tuple(value.shape) if isinstance(value, Tensor) else type(value).__name__
            raise TypeError(f"CFM {name} batch must have shape (B, 3, H, W), got {shape}.")
        return value

    def forward(self, data: dict[str, Any], training: bool = False) -> dict[str, Any]:
        del training
        data = self.cast_data(data)
        inputs = data.get("inputs")
        if not isinstance(inputs, dict):
            raise TypeError("CFM data batch requires an 'inputs' modality mapping.")
        image = self._stack(inputs.get("image"), "RGB")
        xyz = self._stack(inputs.get("point_cloud"), "XYZ")
        if image.shape != xyz.shape:
            raise ValueError(f"CFM RGB/XYZ batch geometry differs: {image.shape} versus {xyz.shape}.")
        if self.require_batch_size_one and image.shape[0] != 1:
            raise ValueError(
                "Pinned CFM derives the valid-point mask from sample 0; this protocol requires batch_size=1."
            )
        if not torch.isfinite(xyz).all():
            raise ValueError("CFM XYZ batch contains non-finite values.")
        if not torch.any(torch.any(xyz != 0, dim=1).flatten(1), dim=1).all():
            raise ValueError("CFM XYZ batch contains an entirely invalid sample.")
        return {
            "inputs": {"image": image, "point_cloud": xyz},
            "data_samples": data.get("data_samples"),
        }


@OPTIM_WRAPPER_CONSTRUCTORS.register_module(force=True)
class CFMMapperOptimWrapperConstructor:
    """Use CFMDetector's native Adam over the two mapper modules only."""

    def __init__(self, optim_wrapper_cfg: dict[str, Any], paramwise_cfg: dict | None = None) -> None:
        if paramwise_cfg:
            raise ValueError("CFM mapper optimizer does not support paramwise_cfg.")
        self.cfg = deepcopy(optim_wrapper_cfg)

    def __call__(self, model: Any) -> OptimWrapper:
        model = model.module if hasattr(model, "module") else model
        optimizer = model.configure_optimizers()
        expected = self.cfg.get("optimizer", {})
        if expected.get("type", "Adam") != optimizer.__class__.__name__:
            raise ValueError("CFM optimizer must be the detector's native Adam instance.")
        if "lr" in expected and float(expected["lr"]) != float(optimizer.defaults["lr"]):
            raise ValueError("Configured CFM learning rate differs from the detector's native learning rate.")
        options = {
            key: value
            for key, value in self.cfg.items()
            if key not in {"optimizer", "type", "constructor", "paramwise_cfg"}
        }
        if self.cfg.get("type", "OptimWrapper") != "OptimWrapper":
            raise ValueError("CFM protocol supports only the verified FP32 OptimWrapper.")
        return OptimWrapper(optimizer=optimizer, **options)


__all__ = [
    "CFMMapperOptimWrapperConstructor",
    "CFMOrganizedRGBXYZDataset",
    "CFMPairedDataPreprocessor",
    "LoadCFMOrganizedRGBXYZ",
    "PackCFMOrganizedRGBXYZInputs",
    "ResizeCFMOrganizedRGBXYZ",
]
