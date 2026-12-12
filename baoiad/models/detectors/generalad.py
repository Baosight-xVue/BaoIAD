# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class GeneralADDetector(TrainableCoreDetector):
    """GeneralAD discriminator over frozen transformer patch features."""

    def __init__(
        self,
        backbone: str = "vit_large_patch14_dinov2.lvd142m",
        layers: Sequence[int] = (24,),
        hidden_dim: int = 2048,
        noise_std: float = 0.25,
        dsc_layers: int = 1,
        dsc_heads: int = 4,
        dsc_dropout: float = 0.1,
        image_size: tuple[int, int] = (518, 518),
        num_fake_patches: int = -1,
        fake_feature_type: str = "random",
        top_k: int = 10,
        pre_trained: bool = True,
        lr: float = 5e-4,
        weight_decay: float = 1e-5,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        module = anomalib_core.require_module("anomalib.models.image.general_ad.torch_model", "GeneralAD")
        self.core = module.GeneralADModel(
            backbone=backbone,
            layers=layers,
            hidden_dim=hidden_dim,
            noise_std=noise_std,
            dsc_layers=dsc_layers,
            dsc_heads=dsc_heads,
            dsc_dropout=dsc_dropout,
            image_size=image_size,
            num_fake_patches=num_fake_patches,
            fake_feature_type=fake_feature_type,
            top_k=top_k,
            pre_trained=pre_trained,
        )
        self.core.feature_extractor.requires_grad_(False).eval()
        self.lr = lr
        self.weight_decay = weight_decay

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        return {"loss": self.core.compute_loss(inputs)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.core.discriminator.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractor.eval()
        return self
