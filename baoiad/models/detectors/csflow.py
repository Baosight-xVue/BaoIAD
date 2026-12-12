# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import ModuleType
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import (
    ANOMALIB_COMMIT,
    TrainableCoreDetector,
)
from baoiad.registry import MODELS


def _build_csflow_core(
    model_module: ModuleType,
    *,
    input_size: tuple[int, int],
    cross_conv_hidden_channels: int,
    n_coupling_blocks: int,
    clamp: int,
    num_channels: int,
    pre_trained: bool,
) -> nn.Module:
    """Build pinned CS-Flow without an EfficientNet download when requested.

    The compatibility subclasses mirror only the two constructors that trigger
    torchvision pretrained-weight loading in Anomalib commit
    ``ANOMALIB_COMMIT``. Feature extraction, invertible flow execution, anomaly
    scoring, and every forward method remain inherited from the pinned source.
    """
    if pre_trained:
        return model_module.CsFlowModel(
            input_size=input_size,
            cross_conv_hidden_channels=cross_conv_hidden_channels,
            n_coupling_blocks=n_coupling_blocks,
            clamp=clamp,
            num_channels=num_channels,
        )

    class _OfflineCsFlowMultiScaleFeatureExtractor(model_module.CsFlowMultiScaleFeatureExtractor):
        """Pinned multi-scale extractor with random offline EfficientNet init."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.n_scales = 3
            self.input_size = input_size
            self.feature_extractor = model_module.TimmFeatureExtractor(
                backbone=model_module.efficientnet_b5(weights=None),
                layers=["features.6.8"],
            )

    class _OfflineCsFlowModel(model_module.CsFlowModel):
        """Pinned CS-Flow layout for immediate strict checkpoint restoration."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.input_dims = (num_channels, *input_size)
            self.clamp = clamp
            self.cross_conv_hidden_channels = cross_conv_hidden_channels
            self.feature_extractor = _OfflineCsFlowMultiScaleFeatureExtractor().eval()
            self.graph = model_module.CrossScaleFlow(
                input_dims=self.input_dims,
                n_coupling_blocks=n_coupling_blocks,
                clamp=clamp,
                cross_conv_hidden_channels=cross_conv_hidden_channels,
            )
            self.anomaly_map_generator = model_module.AnomalyMapGenerator(
                input_dims=self.input_dims,
                mode=model_module.AnomalyMapMode.ALL,
            )

    _OfflineCsFlowModel.__doc__ = (
        "Offline constructor compatibility for anomalib commit "
        f"{ANOMALIB_COMMIT}; forward is inherited unchanged."
    )
    return _OfflineCsFlowModel()


class _CSFlowAuthorFeatureExtractor(nn.Module):
    def __init__(self, input_size: tuple[int, int], weight_path: str) -> None:
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        from baoiad.checkpoint import load_checkpoint

        self.input_size = input_size
        self.backbone = EfficientNet.from_name("efficientnet-b5")
        self.backbone.load_state_dict(load_checkpoint(weight_path, trusted=False), strict=True)

    def forward(self, images: Tensor) -> list[Tensor]:
        features = []
        for scale in range(3):
            size = tuple(dimension // (2**scale) for dimension in self.input_size)
            value = images if scale == 0 else F.interpolate(images, size=size, mode="nearest")
            value = self.backbone._swish(self.backbone._bn0(self.backbone._conv_stem(value)))
            for index, block in enumerate(self.backbone._blocks):
                rate = self.backbone._global_params.drop_connect_rate * index / len(self.backbone._blocks)
                value = block(value, drop_connect_rate=rate)
                if index == 35:
                    break
            features.append(value)
        return features


@MODELS.register_module(force=True)
class CSFlowDetector(TrainableCoreDetector):
    """Cross-Scale Flow using Anomalib's multi-scale invertible graph."""

    def __init__(
        self,
        input_size: tuple[int, int] = (256, 256),
        cross_conv_hidden_channels: int = 1024,
        n_coupling_blocks: int = 4,
        clamp: int = 3,
        num_channels: int = 3,
        anomaly_map_mode: str = "all",
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
        *,
        pre_trained: bool = True,
        author_permutations: bool = False,
        author_backbone_weights: Optional[str] = None,
        author_score_reduction: bool = False,
    ) -> None:
        if anomaly_map_mode not in {"all", "max"}:
            raise ValueError(f"anomaly_map_mode must be exactly 'all' or 'max', got {anomaly_map_mode!r}.")
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.author_score_reduction = author_score_reduction
        model_module = anomalib_core.require_module("anomalib.models.image.csflow.torch_model", "CS-Flow")
        loss_module = anomalib_core.require_module("anomalib.models.image.csflow.loss", "CS-Flow")
        self.core = _build_csflow_core(
            model_module,
            input_size=input_size,
            cross_conv_hidden_channels=cross_conv_hidden_channels,
            n_coupling_blocks=n_coupling_blocks,
            clamp=clamp,
            num_channels=num_channels,
            pre_trained=bool(pre_trained and author_backbone_weights is None),
        )
        if author_backbone_weights is not None:
            self.core.feature_extractor = _CSFlowAuthorFeatureExtractor(input_size, author_backbone_weights)
        if author_permutations:
            for layer in self.core.graph.graph.module_list:
                if not hasattr(layer, "perm"):
                    continue
                rng = np.random.RandomState(layer.seed)
                layer.perm = [torch.from_numpy(rng.permutation(channels)) for channels in layer.in_channels]
                layer.perm_inv = [permutation.argsort() for permutation in layer.perm]
        if anomaly_map_mode == "max":
            anomaly_map_module = anomalib_core.require_module(
                "anomalib.models.image.csflow.anomaly_map", "CS-Flow"
            )
            self.core.anomaly_map_generator.mode = anomaly_map_module.AnomalyMapMode.MAX
        self.core.feature_extractor.requires_grad_(False).eval()
        self.loss_fn = loss_module.CsFlowLoss()

    @torch.no_grad()
    def _predict(self, inputs: Tensor, data_samples=None):
        if not self.author_score_reduction:
            return super()._predict(inputs, data_samples)

        was_training = self.training
        self.eval()
        try:
            latents, _ = self.core.graph(self.core.feature_extractor(inputs))
            flattened = torch.cat([value.flatten(1) for value in latents], dim=1)
            values = flattened.cpu().numpy()[..., None]
            scores = torch.from_numpy(np.mean(values**2 / 2, axis=(1, 2))).to(inputs.device)
            return self._pack_predictions((scores, self.core.anomaly_map_generator(latents)), data_samples)
        finally:
            self.train(was_training)

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        z_dist, jacobians = self.core(inputs)
        return {"loss": self.loss_fn(z_dist, jacobians)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return the exact Adam settings from Anomalib CS-Flow."""
        return torch.optim.Adam(
            self.core.parameters(),
            lr=2e-4,
            eps=1e-4,
            weight_decay=1e-5,
            betas=(0.5, 0.9),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractor.eval()
        return self
