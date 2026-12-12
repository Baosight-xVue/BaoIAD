"""Backward-compatible author-reference interpolation tests for ResizeAD."""

import pytest
from torchvision.transforms import InterpolationMode

from baoiad.datasets.transforms.augmentation import ResizeAD


def test_resize_ad_default_pillow_interpolation_remains_bilinear():
    resize = ResizeAD(size=224, backend="pillow")

    assert resize.pil_interpolation == "bilinear"
    assert resize._tv_resize.interpolation == InterpolationMode.BILINEAR


def test_resize_ad_accepts_historical_bicubic_author_protocol():
    resize = ResizeAD(
        size=224,
        backend="pillow",
        pil_interpolation="bicubic",
    )

    assert resize.pil_interpolation == "bicubic"
    assert resize._tv_resize.interpolation == InterpolationMode.BICUBIC


def test_resize_ad_preserves_existing_positional_arguments():
    resize = ResizeAD(224, 1, "pillow", "bilinear", True, True)
    assert resize.mask_interpolation == "bilinear"
    assert resize.keep_ratio is True
    assert resize.official_pil is True
    assert resize.pil_interpolation == "bilinear"


def test_resize_ad_rejects_unknown_pillow_interpolation():
    with pytest.raises(
        ValueError,
        match="pil_interpolation must be 'bilinear', 'bicubic', or 'lanczos'",
    ):
        ResizeAD(size=224, pil_interpolation="nearest")
