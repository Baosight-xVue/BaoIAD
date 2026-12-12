# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class FREDetector(TrainableCoreDetector):
    """Feature Reconstruction Error with Anomalib's tied-autoencoder core."""

    def __init__(
        self,
        backbone: str = "resnet50",
        layer: str = "layer3",
        input_dim: int = 65536,
        latent_dim: int = 220,
        pre_trained: bool = True,
        pooling_kernel_size: int = 2,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        module = anomalib_core.require_module("anomalib.models.image.fre.torch_model", "FRE")
        self.core = module.FREModel(
            backbone=backbone,
            layer=layer,
            input_dim=input_dim,
            latent_dim=latent_dim,
            pre_trained=pre_trained,
            pooling_kernel_size=pooling_kernel_size,
        )
        self.core.feature_extractor.requires_grad_(False).eval()
        self.loss_fn = nn.MSELoss()

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        features_in, features_out, _ = self.core.get_features(inputs)
        return {"loss": self.loss_fn(features_in, features_out)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return the optimizer used by the pinned Anomalib implementation."""
        return torch.optim.Adam(self.core.fre_model.parameters(), lr=1e-3)

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractor.eval()
        return self
