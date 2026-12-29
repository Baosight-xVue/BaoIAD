"""Utilities for building prediction results."""

from contextvars import ContextVar
from typing import Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from baoiad.structures import ADDataSample


# Keep the public float API outside deployment validation.
preserve_score_dtype = ContextVar("preserve_score_dtype", default=False)


def gaussian_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth each anomaly map with a zero-padded Gaussian kernel."""
    if sigma <= 0:
        return x
    radius = max(int(round(4 * sigma)), 1)
    kernel_size = 2 * radius + 1
    coord = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - radius
    kernel_1d = torch.exp(-(coord ** 2) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(
        x.shape[1], 1, 1, 1)
    return F.conv2d(x, kernel, padding=radius, groups=x.shape[1])


def scipy_gaussian_blur_bchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth each spatial map with SciPy's reflected boundaries in FP32."""
    if sigma <= 0:
        return x
    from scipy.ndimage import gaussian_filter

    maps = x.detach().float().cpu().numpy()
    blurred = gaussian_filter(maps, sigma=(0, 0, sigma, sigma))
    return torch.from_numpy(blurred).to(device=x.device, dtype=x.dtype)


def _scalar(value):
    return value.numpy()[()] if preserve_score_dtype.get() else float(value.item())


def _normalize_scores(img_scores) -> torch.Tensor:
    if isinstance(img_scores, torch.Tensor):
        return img_scores.reshape(-1).detach().cpu()
    if isinstance(img_scores, np.ndarray):
        return torch.from_numpy(img_scores.reshape(-1))
    return torch.tensor(list(img_scores), dtype=torch.float32)


def _extract_score_map(score_maps, index: int) -> Optional[torch.Tensor]:
    if score_maps is None:
        return None

    if isinstance(score_maps, torch.Tensor):
        if score_maps.ndim == 2:
            score_map = score_maps
        elif score_maps.ndim == 3:
            score_map = score_maps[index]
        elif score_maps.ndim == 4:
            score_map = score_maps[index]
        else:
            raise ValueError(f'Unsupported score_maps tensor shape: {tuple(score_maps.shape)}')
    else:
        score_map = score_maps[index]

    if isinstance(score_map, np.ndarray):
        score_map = torch.from_numpy(score_map)
    if not isinstance(score_map, torch.Tensor):
        score_map = torch.tensor(score_map)

    score_map = score_map.detach().cpu()
    if score_map.ndim == 2:
        score_map = score_map.unsqueeze(0)
    elif score_map.ndim == 3 and score_map.shape[0] != 1:
        # Keep [C, H, W] format if multi-channel maps are used.
        pass
    elif score_map.ndim != 3:
        raise ValueError(f'Unsupported per-sample anomaly map shape: {tuple(score_map.shape)}')
    return score_map


def build_predict_results(
    data_samples: Optional[Sequence[ADDataSample]],
    img_scores,
    score_maps=None,
    extra_scores: Optional[Mapping[str, object]] = None,
):
    """Build :class:`ADDataSample` predictions from scores and maps."""
    scores = _normalize_scores(img_scores)
    num_samples = int(scores.shape[0])
    if data_samples is not None and len(data_samples) != num_samples:
        raise ValueError("Prediction count differs from the input batch.")
    if score_maps is not None:
        single = isinstance(score_maps, (torch.Tensor, np.ndarray)) and score_maps.ndim == 2
        if (1 if single else len(score_maps)) != num_samples:
            raise ValueError("Expected one anomaly map per score.")
        if single and isinstance(score_maps, np.ndarray):
            score_maps = [score_maps]
    results = []
    normalized_extra_scores = {
        key: _normalize_scores(value)
        for key, value in (extra_scores or {}).items()
    }

    for i in range(num_samples):
        if data_samples is not None and i < len(data_samples) and data_samples[i] is not None:
            sample = data_samples[i]
        else:
            sample = ADDataSample()

        sample.pred_score = _scalar(scores[i])
        for key, value in normalized_extra_scores.items():
            if value.shape[0] != num_samples:
                raise ValueError(
                    f'Extra score field {key!r} has length {value.shape[0]}, '
                    f'expected {num_samples}.')
            setattr(sample, key, _scalar(value[i]))
        score_map = _extract_score_map(score_maps, i)
        if score_map is not None:
            sample.pred_anomaly_map = score_map
        results.append(sample)

    return results
