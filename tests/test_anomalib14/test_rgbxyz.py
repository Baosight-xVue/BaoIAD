"""CPU contract tests for the native paired RGB/organized-XYZ CFM pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.dataset import pseudo_collate
from PIL import Image
from tifffile import imwrite

from baoiad.datasets.anomalib14_rgbxyz import (
    CFMOrganizedRGBXYZDataset,
    CFMPairedDataPreprocessor,
)
from baoiad.registry import DATASETS, MODELS, TRANSFORMS


def _write_sample(
    root: Path,
    *,
    split: str,
    defect: str,
    stem: str,
    xyz: np.ndarray | None = None,
    xyz_shape: tuple[int, int] | None = None,
) -> None:
    sample_root = root / "bagel" / split / defect
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[1:5, 2:7] = (32, 128, 255)
    (sample_root / "rgb").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(sample_root / "rgb" / f"{stem}.png")
    if xyz is None:
        height, width = xyz_shape or (6, 8)
        xyz = np.zeros((height, width, 3), dtype=np.float32)
        xyz[1:-1, 1:-1, 0] = 0.25
        xyz[1:-1, 1:-1, 1] = 1.5
        xyz[1:-1, 1:-1, 2] = 12.0
    (sample_root / "xyz").mkdir(parents=True, exist_ok=True)
    imwrite(sample_root / "xyz" / f"{stem}.tiff", xyz)
    if split == "test" and defect != "good":
        mask = np.zeros((6, 8), dtype=np.uint8)
        mask[2:4, 3:6] = 255
        (sample_root / "gt").mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(sample_root / "gt" / f"{stem}.png")


def _pipeline() -> list[dict]:
    return [
        dict(type="LoadCFMOrganizedRGBXYZ"),
        dict(type="ResizeCFMOrganizedRGBXYZ", size=(10, 12)),
        dict(type="PackCFMOrganizedRGBXYZInputs"),
    ]


@pytest.mark.offline
def test_dataset_alignment_dtype_geometry_gt_and_batch_contract(tmp_path: Path) -> None:
    _write_sample(tmp_path, split="test", defect="crack", stem="007")
    dataset = CFMOrganizedRGBXYZDataset(
        data_root=str(tmp_path), split="test", category="bagel", pipeline=_pipeline()
    )
    item = dataset[0]
    assert set(item["inputs"]) == {"image", "point_cloud"}
    assert item["inputs"]["image"].shape == (3, 10, 12)
    assert item["inputs"]["point_cloud"].shape == (3, 10, 12)
    assert item["inputs"]["image"].dtype == torch.float32
    assert item["inputs"]["point_cloud"].dtype == torch.float32
    assert item["data_samples"].gt_label == 1
    assert item["data_samples"].gt_mask.shape == (10, 12)
    assert item["data_samples"].sample_stem == "007"
    assert item["data_samples"].img_path.endswith("007.png")
    assert item["data_samples"].xyz_path.endswith("007.tiff")

    batch = pseudo_collate([item])
    packed = CFMPairedDataPreprocessor()(batch, training=True)
    assert packed["inputs"]["image"].shape == (1, 3, 10, 12)
    assert packed["inputs"]["point_cloud"].shape == (1, 3, 10, 12)
    assert torch.isfinite(packed["inputs"]["point_cloud"]).all()
    # Resizing does not turn invalid all-zero background into invented points.
    assert torch.count_nonzero(packed["inputs"]["point_cloud"][0, :, 0, 0]) == 0
    # Physical XYZ values are not normalized or replaced with RGB.
    assert packed["inputs"]["point_cloud"].amax() > 1.0


@pytest.mark.offline
def test_native_registries_build_dataset_transforms_and_preprocessor(tmp_path: Path) -> None:
    _write_sample(tmp_path, split="train", defect="good", stem="001")
    dataset = DATASETS.build(
        dict(
            type="CFMOrganizedRGBXYZDataset",
            data_root=str(tmp_path),
            split="train",
            category="bagel",
            pipeline=_pipeline(),
        )
    )
    assert isinstance(dataset, CFMOrganizedRGBXYZDataset)
    assert TRANSFORMS.get("LoadCFMOrganizedRGBXYZ") is not None
    assert TRANSFORMS.get("ResizeCFMOrganizedRGBXYZ") is not None
    assert TRANSFORMS.get("PackCFMOrganizedRGBXYZInputs") is not None
    preprocessor = MODELS.build(dict(type="CFMPairedDataPreprocessor"))
    assert isinstance(preprocessor, CFMPairedDataPreprocessor)


@pytest.mark.offline
def test_missing_or_orphan_xyz_fails_closed(tmp_path: Path) -> None:
    sample_root = tmp_path / "bagel" / "train" / "good"
    (sample_root / "rgb").mkdir(parents=True)
    (sample_root / "xyz").mkdir()
    Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(sample_root / "rgb" / "001.png")
    imwrite(sample_root / "xyz" / "002.tiff", np.ones((4, 5, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="RGB/XYZ stems differ"):
        CFMOrganizedRGBXYZDataset(data_root=str(tmp_path), split="train", category="bagel")


@pytest.mark.offline
def test_geometry_mismatch_fails_closed(tmp_path: Path) -> None:
    _write_sample(tmp_path, split="train", defect="good", stem="001", xyz_shape=(5, 8))
    dataset = CFMOrganizedRGBXYZDataset(
        data_root=str(tmp_path), split="train", category="bagel", pipeline=_pipeline()
    )
    with pytest.raises(ValueError, match="RGB/XYZ geometry differs"):
        _ = dataset[0]


@pytest.mark.offline
def test_entirely_invalid_or_nonfloat_xyz_fails_closed(tmp_path: Path) -> None:
    _write_sample(
        tmp_path,
        split="train",
        defect="good",
        stem="zero",
        xyz=np.zeros((6, 8, 3), dtype=np.float32),
    )
    dataset = CFMOrganizedRGBXYZDataset(
        data_root=str(tmp_path), split="train", category="bagel", pipeline=_pipeline()
    )
    with pytest.raises(ValueError, match="entirely invalid"):
        _ = dataset[0]

    other_root = tmp_path / "other"
    _write_sample(
        other_root,
        split="train",
        defect="good",
        stem="integer",
        xyz=np.ones((6, 8, 3), dtype=np.uint16),
    )
    other = CFMOrganizedRGBXYZDataset(
        data_root=str(other_root), split="train", category="bagel", pipeline=_pipeline()
    )
    with pytest.raises(TypeError, match="floating point"):
        _ = other[0]


@pytest.mark.offline
def test_anomalous_test_sample_requires_same_stem_gt(tmp_path: Path) -> None:
    _write_sample(tmp_path, split="test", defect="crack", stem="003")
    mask = tmp_path / "bagel" / "test" / "crack" / "gt" / "003.png"
    mask.rename(mask.with_name("wrong.png"))
    with pytest.raises(ValueError, match="RGB/GT stems differ"):
        CFMOrganizedRGBXYZDataset(data_root=str(tmp_path), split="test", category="bagel")


@pytest.mark.offline
def test_preprocessor_rejects_unsafe_multi_sample_batch(tmp_path: Path) -> None:
    _write_sample(tmp_path, split="train", defect="good", stem="001")
    _write_sample(tmp_path, split="train", defect="good", stem="002")
    dataset = CFMOrganizedRGBXYZDataset(
        data_root=str(tmp_path), split="train", category="bagel", pipeline=_pipeline()
    )
    with pytest.raises(ValueError, match="requires batch_size=1"):
        CFMPairedDataPreprocessor()(pseudo_collate([dataset[0], dataset[1]]), training=True)
