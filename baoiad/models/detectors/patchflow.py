# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class PatchFlowDetector(TrainableCoreDetector):
    """PatchFlow over frozen multi-scale features."""

    def __init__(
        self,
        input_size: tuple[int, int] = (768, 768),
        backbone: str = "tf_efficientnet_b5",
        pre_trained: bool = True,
        flow_steps: int = 1,
        flow_feature_dim: int = 128,
        num_scales: int = 3,
        patch_size: int = 3,
        flow_hidden_dim: int = 128,
        crop_size: Optional[tuple[int, int]] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        model_module = anomalib_core.require_module(
            "anomalib.models.image.patchflow.torch_model", "PatchFlow"
        )
        loss_module = anomalib_core.require_module("anomalib.models.image.patchflow.loss", "PatchFlow")
        self.core = model_module.PatchflowModel(
            input_size=input_size,
            backbone=backbone,
            pre_trained=pre_trained,
            flow_steps=flow_steps,
            flow_feature_dim=flow_feature_dim,
            num_scales=num_scales,
            patch_size=patch_size,
            flow_hidden_dim=flow_hidden_dim,
            crop_size=crop_size,
        )
        self.core.feature_extractor.requires_grad_(False).eval()
        self.loss_fn = loss_module.PatchflowLoss()
        self.lr = lr
        self.weight_decay = weight_decay

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        hidden_variables, jacobians = self.core(inputs)
        return {"loss": self.loss_fn(hidden_variables, jacobians)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.core.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractor.eval()
        return self
