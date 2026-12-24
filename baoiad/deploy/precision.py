"""Scoped arithmetic policy for reproducible native deployment inference."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock
from typing import Any


_CUDA_MATH_LOCK = RLock()


def _is_cuda_device(device: str) -> bool:
    return str(device).partition(":")[0].lower() == "cuda"


def deployment_math_policy(device: str, *, cudnn_allow_tf32: bool = False) -> dict[str, bool | None | str]:
    """Describe the arithmetic contract applied by native inference."""
    if _is_cuda_device(device):
        if cudnn_allow_tf32:
            return {
                "fp32_tf32_enabled": True,
                "cuda_matmul_tf32_enabled": False,
                "cudnn_tf32_enabled": True,
                "scope": "CUDA deployment inference",
            }
        return {
            "fp32_tf32_enabled": False,
            "scope": "CUDA deployment inference",
        }
    return {
        "fp32_tf32_enabled": None,
        "scope": "CPU deployment inference",
    }


@contextmanager
def deployment_precision(
    device: str, torch_module: Any, *, cudnn_allow_tf32: bool = False
) -> Iterator[None]:
    """Apply CUDA arithmetic flags for one native deployment prediction scope.

    PyTorch exposes the TF32 controls as process-global backend flags. The
    re-entrant lock prevents BaoIAD deployment calls from racing each other,
    while ``finally`` restores the exact flags observed by the caller.
    """
    if not _is_cuda_device(device):
        yield
        return

    with _CUDA_MATH_LOCK:
        matmul_backend = torch_module.backends.cuda.matmul
        cudnn_backend = torch_module.backends.cudnn
        previous_matmul = matmul_backend.allow_tf32
        previous_cudnn = cudnn_backend.allow_tf32
        try:
            matmul_backend.allow_tf32 = False
            cudnn_backend.allow_tf32 = cudnn_allow_tf32
            yield
        finally:
            matmul_backend.allow_tf32 = previous_matmul
            cudnn_backend.allow_tf32 = previous_cudnn


__all__ = ["deployment_math_policy", "deployment_precision"]
