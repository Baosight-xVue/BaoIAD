# SPDX-License-Identifier: Apache-2.0
"""Declared paper-shaped PCA FRE variant.

This is separate from the Anomalib tied-autoencoder FRE adapter.  The paper
does not disclose enough information to claim an exact numerical
reproduction, so the omitted choices are explicit in the accompanying
protocol record and config.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from baoiad.models.detectors.anomalib14_memory import _FitDetector
from baoiad.registry import MODELS


def fit_full_image_pca(samples: Tensor, retained_variance: float) -> tuple[Tensor, Tensor]:
    """Fit deterministic economy-SVD PCA to one flattened vector per image."""
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("PCA requires at least two full-image feature vectors.")
    if not 0.0 < retained_variance <= 1.0:
        raise ValueError("retained_variance must be in (0, 1].")
    values = samples.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise FloatingPointError("PCA input contains non-finite features.")
    mean = values.mean(dim=0)
    centered = values - mean
    _, singular_values, components = torch.linalg.svd(centered, full_matrices=False)
    variance = singular_values.square()
    total = variance.sum()
    if not bool(total > 0):
        raise ValueError("PCA cannot fit a constant normal-feature matrix.")
    count = (
        int(torch.searchsorted(variance.cumsum(0) / total, retained_variance).item()) + 1
    )
    components = components[:count]

    # Canonicalize the otherwise arbitrary SVD signs. Reconstruction is sign
    # invariant, but stable signs make independent fit receipts comparable.
    pivots = components.abs().argmax(dim=1)
    signs = components[torch.arange(count), pivots].sign()
    signs[signs == 0] = 1
    components = components * signs[:, None]
    return mean.to(samples.dtype), components.to(samples.dtype)


class PaperShapedFRECore(nn.Module):
    """Frozen feature extraction plus one full-dataset PCA reconstruction."""

    def __init__(self, feature_extractor: nn.Module, retained_variance: float = 0.995) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor.requires_grad_(False).eval()
        self.retained_variance = float(retained_variance)
        if not 0.0 < self.retained_variance <= 1.0:
            raise ValueError("retained_variance must be in (0, 1].")
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("components", torch.empty(0, 0))
        self.register_buffer("feature_shape", torch.empty(0, dtype=torch.int64))

    @property
    def is_fitted(self) -> bool:
        return self.mean.numel() > 0 and self.components.numel() > 0

    def train(self, mode: bool = True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    @torch.no_grad()
    def extract(self, inputs: Tensor) -> Tensor:
        features = self.feature_extractor(inputs)
        if isinstance(features, (list, tuple)):
            if len(features) != 1:
                raise RuntimeError("FRE PCA requires exactly one declared feature layer.")
            features = features[0]
        if not isinstance(features, Tensor) or features.ndim != 4:
            raise ValueError("Expected one BCHW Layer2 feature tensor without pooling.")
        return features

    def forward(self, inputs: Tensor):
        features = self.extract(inputs)
        if not self.is_fitted:
            return features
        shape = tuple(int(value) for value in self.feature_shape.tolist())
        if tuple(features.shape[1:]) != shape:
            raise ValueError(
                f"Feature geometry drift: expected {shape}, got {tuple(features.shape[1:])}."
            )
        vectors = features.flatten(1)
        centered = vectors - self.mean
        reconstruction = (centered @ self.components.T) @ self.components + self.mean
        residual = vectors - reconstruction
        score = torch.linalg.vector_norm(residual, dim=1)
        anomaly_map = residual.reshape(features.shape).mean(dim=1, keepdim=True)
        anomaly_map = F.interpolate(
            anomaly_map, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
        return score, anomaly_map


@MODELS.register_module()
class PaperShapedFREPCADetector(_FitDetector):
    """One-pass, zero-gradient PCA FRE under Bao's statistical fit runner."""

    fit_passes = 1

    def __init__(
        self,
        backbone: str = "resnet50.a1_in1k",
        layer: str = "layer2",
        retained_variance: float = 0.995,
        pretrained: bool = True,
        pretrained_weight_file: str | None = None,
        feature_extractor: nn.Module | None = None,
        data_preprocessor=None,
        init_cfg=None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if layer != "layer2":
            raise ValueError(
                "The declared paper-shaped protocol is frozen to ResNet50 Layer2."
            )
        if pretrained_weight_file is not None and (not pretrained or feature_extractor is not None):
            raise ValueError("A bound pretrained file requires pretrained=True and native timm construction.")
        if feature_extractor is None:
            import timm

            feature_extractor = timm.create_model(
                backbone,
                pretrained=pretrained,
                features_only=True,
                out_indices=(2,),
                pretrained_cfg_overlay=({"file":pretrained_weight_file} if pretrained_weight_file is not None else None),
            )
        self.backbone_identity = backbone
        self.layer_identity = layer
        self.core = PaperShapedFRECore(
            feature_extractor, retained_variance=retained_variance
        )
        self._full_image_vectors: list[Tensor] = []
        self._observed_feature_shape: tuple[int, int, int] | None = None

    def _collect(self, embeddings: Tensor) -> None:
        shape = tuple(embeddings.shape[1:])
        if self._observed_feature_shape is None:
            self._observed_feature_shape = shape
        elif shape != self._observed_feature_shape:
            raise ValueError("All normal images must have identical unpooled feature geometry.")
        # Each row remains one whole CxHxW image tensor. Spatial locations are
        # never reinterpreted as independent PCA observations.
        self._full_image_vectors.append(embeddings.flatten(1).detach().cpu())

    def _finalize(self) -> None:
        if not self._full_image_vectors or self._observed_feature_shape is None:
            raise RuntimeError("No full-image feature vectors were collected.")
        vectors = torch.cat(self._full_image_vectors, dim=0)
        mean, components = fit_full_image_pca(vectors, self.core.retained_variance)
        device = next(self.core.feature_extractor.parameters(), self.fit_stage).device
        self.core.mean = mean.to(device)
        self.core.components = components.to(device)
        self.core.feature_shape = torch.tensor(
            self._observed_feature_shape, device=device, dtype=torch.int64
        )
        self._full_image_vectors.clear()
        self._observed_feature_shape = None


__all__ = ["PaperShapedFRECore", "PaperShapedFREPCADetector", "fit_full_image_pca"]
