"""Boundary conditions and input ownership for anomaly-map smoothing."""

import pytest
import torch
from scipy.ndimage import gaussian_filter

from baoiad.models.detectors import rdpp, vitad


@pytest.mark.parametrize('detector', [rdpp, vitad])
def test_spatial_blur_preserves_input_and_separates_samples_and_channels(detector):
    maps = torch.zeros(2, 3, 9, 9)
    maps[1, 2, 0, 0] = 1.
    original = maps.clone()
    expected = torch.zeros_like(maps)
    expected[1, 2] = torch.from_numpy(gaussian_filter(maps[1, 2].numpy(), sigma=1.5))

    blurred = detector._gaussian_blur_bchw(maps, 1.5)

    assert torch.equal(blurred, expected)
    assert torch.equal(maps, original)
