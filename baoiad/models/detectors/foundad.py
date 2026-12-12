# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class FoundADDetector(TrainableCoreDetector):
    """FoundAD few-shot manifold projector with its staged and CutPaste augmentations."""

    def __init__(
        self,
        encoder_name: str = "dinov2_vit_base_14",
        pred_depth: int = 6,
        pred_emb_dim: int = 384,
        n_layer: int = 3,
        top_k: int = 10,
        dropout: float = 0.2,
        feat_normed: bool = False,
        use_pos_embed: bool = False,
        image_size: int = 518,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        color_jitter: float = 0.5,
        use_few_shot_augmentation: bool = True,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        model_module = anomalib_core.require_module("anomalib.models.image.foundad.torch_model", "FoundAD")
        cutpaste_module = anomalib_core.require_module(
            "anomalib.models.image.foundad.components.cutpaste", "FoundAD"
        )
        augmentation_module = anomalib_core.require_module(
            "anomalib.models.image.foundad.components.augmentation", "FoundAD"
        )
        self.core = model_module.FoundADModel(
            encoder_name=encoder_name,
            pred_depth=pred_depth,
            pred_emb_dim=pred_emb_dim,
            n_layer=n_layer,
            top_k=top_k,
            dropout=dropout,
            feat_normed=feat_normed,
            use_pos_embed=use_pos_embed,
            image_size=image_size,
        )
        self.cutpaste = cutpaste_module.CutPasteUnion(color_jitter=color_jitter)
        self.few_shot_augment = (
            augmentation_module.FewShotAugmentation() if use_few_shot_augmentation else None
        )
        self.lr = lr
        self.weight_decay = weight_decay

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        images = self.few_shot_augment(inputs) if self.few_shot_augment else inputs
        augmented = self.cutpaste(images)
        return {"loss": self.core(images, augmented_images=augmented)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.core.projector.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.encoder.eval()
        return self
