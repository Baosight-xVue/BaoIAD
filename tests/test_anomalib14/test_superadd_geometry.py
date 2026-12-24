"""SuperADD must retain MVTec's native geometry and 0..255 normalization path."""

from __future__ import annotations

from pathlib import Path

from mmengine import Config
import numpy as np
import torch

from baoiad.datasets.transforms.augmentation import NormalizeAD
from baoiad.datasets.transforms.formatting import PackADInputs
from baoiad.datasets.transforms.loading import LoadMask


CONFIG = Path(__file__).resolve().parents[2] / "configs/anomalib14/superadd.py"
EXPECTED_PIPELINE = [
    {"type": "LoadImage", "to_rgb": True},
    {"type": "LoadMask"},
    {"type": "NormalizeAD"},
    {"type": "PackADInputs"},
]


def test_superadd_resolved_config_preserves_original_geometry():
    cfg = Config.fromfile(CONFIG)
    assert cfg.source_variant == "anomalib-0cc8e633-super-add"
    assert [dict(step) for step in cfg.train_dataloader.dataset.pipeline] == EXPECTED_PIPELINE
    assert [dict(step) for step in cfg.test_dataloader.dataset.pipeline] == EXPECTED_PIPELINE
    assert dict(cfg.model) == {
        "type": "SuperADDDetector",
        "backbone": "vit_huge_plus_patch16_dinov3",
        "layers": [7, 15, 23, 31],
        "patch_size": 448,
        "patch_overlap": 16,
        "max_database_size": 100000,
        "subsampling_iterations": 100,
        "gaussian_blur_sigma": 4.0,
        "score_quantile": 1e-3,
    }
    assert cfg.runner_type == "Anomalib14FitRunner"
    assert dict(cfg.train_cfg) == {"type": "Anomalib14FitLoop"}
    assert cfg.optim_wrapper is None
    assert cfg.param_scheduler is None


def test_superadd_normalization_and_mask_keep_1024_geometry():
    image = np.zeros((1024, 1024, 3), dtype=np.uint8)
    image[..., 0] = 255
    normalized = NormalizeAD()(dict(img=image.copy(), img_shape=(1024, 1024)))
    expected = (image.astype(np.float32) - np.array(NormalizeAD.IMAGENET_MEAN, dtype=np.float32)) / np.array(
        NormalizeAD.IMAGENET_STD, dtype=np.float32
    )
    assert normalized["img"].shape == (1024, 1024, 3)
    np.testing.assert_array_equal(normalized["img"], expected)

    loaded = LoadMask()(dict(**normalized, gt_mask_path=""))
    packed = PackADInputs()(dict(**loaded, gt_label=0, img_path="synthetic.png"))
    assert packed["inputs"].shape == (3, 1024, 1024)
    assert packed["data_samples"].gt_mask.shape == (1024, 1024)
    assert torch.count_nonzero(packed["data_samples"].gt_mask) == 0
