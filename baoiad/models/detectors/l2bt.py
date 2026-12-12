# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from itertools import chain
from typing import Optional, Sequence

import torch
from torch import Tensor

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class L2BTDetector(TrainableCoreDetector):
    """L2BT with the frozen teacher and two directional student mappings."""

    def __init__(
        self,
        layers: Sequence[int] = (7, 11),
        blur_w_l: int = 5,
        blur_w_u: int = 7,
        blur_pad_l: int = 2,
        blur_pad_u: int = 3,
        blur_repeats_l: int = 5,
        blur_repeats_u: int = 3,
        topk_ratio: float = 0.001,
        lr: float = 1e-4,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        module = anomalib_core.require_module("anomalib.models.image.l2bt.torch_model", "L2BT")
        self.core = module.L2BTModel(
            layers=layers,
            blur_w_l=blur_w_l,
            blur_w_u=blur_w_u,
            blur_pad_l=blur_pad_l,
            blur_pad_u=blur_pad_u,
            blur_repeats_l=blur_repeats_l,
            blur_repeats_u=blur_repeats_u,
            topk_ratio=topk_ratio,
        )
        self.lr = lr

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        losses = self.core(inputs)
        return {"loss": losses["loss"]}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            chain(self.core.backward_net.parameters(), self.core.forward_net.parameters()),
            lr=self.lr,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.teacher.eval()
        return self
