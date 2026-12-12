"""Exact preprocessing contracts for the pinned GeneralAD and L2BT variants."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torchvision.transforms import InterpolationMode, v2

from baoiad.datasets.transforms.feature_preprocess import FeaturePreprocess
from baoiad.registry import TRANSFORMS

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _image(height: int = 5, width: int = 9) -> np.ndarray:
    values = np.arange(height * width * 3, dtype=np.uint8)
    return values.reshape(height, width, 3)


def _tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


def test_generalad_matches_pinned_bicubic_pipeline_and_aligns_mask():
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=np.float32)
    mask[1:4, 3:7] = 1
    transform = FeaturePreprocess(method="generalad")
    output = transform(dict(img=image.copy(), gt_mask=mask.copy()))

    expected = v2.Compose(
        [
            v2.Resize((518, 518), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.Normalize(MEAN, STD),
        ]
    )(_tensor(image))
    torch.testing.assert_close(
        torch.from_numpy(output["img"]).permute(2, 0, 1),
        expected,
        atol=0,
        rtol=0,
    )
    expected_mask = v2.functional.resize(
        torch.from_numpy(mask > 0).unsqueeze(0).float(),
        (518, 518),
        interpolation=InterpolationMode.NEAREST,
        antialias=False,
    ).squeeze(0)
    assert np.array_equal(output["gt_mask"], expected_mask.float().numpy())
    assert output["img_shape"] == (518, 518)


def test_l2bt_matches_upstream_squarepad_bicubic_pipeline_and_mask_padding():
    image = _image(height=4, width=8)
    mask = np.ones(image.shape[:2], dtype=np.float32)
    SquarePad = pytest.importorskip("anomalib.data.transforms").SquarePad
    transform = FeaturePreprocess(method="l2bt")
    output = transform(dict(img=image.copy(), gt_mask=mask.copy()))

    expected = v2.Compose(
        [
            SquarePad(),
            v2.Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.Normalize(MEAN, STD),
        ]
    )(_tensor(image))
    torch.testing.assert_close(
        torch.from_numpy(output["img"]).permute(2, 0, 1),
        expected,
        atol=0,
        rtol=0,
    )
    expected_mask = SquarePad()(torch.from_numpy(mask > 0).unsqueeze(0))
    expected_mask = v2.functional.resize(
        expected_mask.float(),
        (224, 224),
        interpolation=InterpolationMode.NEAREST,
        antialias=False,
    ).squeeze(0)
    assert np.array_equal(output["gt_mask"], expected_mask.float().numpy())
    assert output["gt_mask"][0, 0] == 0
    assert output["gt_mask"][112, 112] == 1


def test_preprocess_handles_train_record_without_mask_and_float_input():
    image = _image().astype(np.float32)
    output = FeaturePreprocess(method="generalad")(dict(img=image))
    assert output["img"].dtype == np.float32
    assert output["img"].shape == (518, 518, 3)
    assert "gt_mask" not in output

    tensor_output = FeaturePreprocess(method="generalad")(dict(img=_tensor(_image())))
    assert isinstance(tensor_output["img"], np.ndarray)
    assert tensor_output["img"].shape == (518, 518, 3)


def test_preprocess_is_available_from_native_registry():
    transform = TRANSFORMS.build(dict(type="FeaturePreprocess", method="generalad"))
    assert isinstance(transform, FeaturePreprocess)


def test_preprocess_rejects_unknown_method():
    with pytest.raises(ValueError, match="method must be one of"):
        FeaturePreprocess(method="foundad")
