"""Seed control and device transfer for standalone training loops."""
from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set Python / NumPy / Torch RNG state for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_inputs_to_device(inputs: Any, device: torch.device) -> Any:
    if torch.is_tensor(inputs):
        return inputs.to(device)
    if isinstance(inputs, list):
        return [item.to(device) if torch.is_tensor(item) else item for item in inputs]
    if isinstance(inputs, tuple):
        return tuple(item.to(device) if torch.is_tensor(item) else item for item in inputs)
    return inputs


def move_data_samples_to_device(data_samples: Sequence[Any], device: torch.device) -> list[Any]:
    moved = []
    for sample in data_samples:
        if hasattr(sample, 'to'):
            moved.append(sample.to(device))
        else:
            moved.append(sample)
    return moved
