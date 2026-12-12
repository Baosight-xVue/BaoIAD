# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from itertools import chain
from typing import Optional

import torch
from torch import Tensor, nn

from baoiad.engine.optimizers.stable_adamw import StableAdamW
from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import TrainableCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class InpFormerDetector(TrainableCoreDetector):
    """INP-Former with the pinned trainable-module and initialization contract."""

    def __init__(
        self,
        encoder_name: str = "vit_base_patch14_reg4_dinov2",
        target_layers: Optional[list[int]] = None,
        fuse_layer_encoder: Optional[list[list[int]]] = None,
        fuse_layer_decoder: Optional[list[list[int]]] = None,
        remove_class_token: bool = True,
        inp_num: int = 6,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        module = anomalib_core.require_module("anomalib.models.image.inp_former.torch_model", "INP-Former")
        self.core = module.InpFormerModel(
            encoder_name=encoder_name,
            inp_num=inp_num,
            target_layers=target_layers,
            fuse_layer_encoder=fuse_layer_encoder,
            fuse_layer_decoder=fuse_layer_decoder,
            remove_class_token=remove_class_token,
        ).float()
        for parameter in self.core.parameters():
            parameter.requires_grad = False
        # Keep references as a tuple so checkpoint keys stay under ``core`` only.
        self.trainable_modules = (
            self.core.bottleneck,
            self.core.decoder,
            self.core.aggregation,
            self.core.prototype_token,
        )
        for module in self.trainable_modules:
            for parameter in module.parameters():
                parameter.requires_grad = True
        self._initialize_trainable_modules()

    def _initialize_trainable_modules(self) -> None:
        for root in self.trainable_modules:
            for module in root.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.LayerNorm):
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                    if module.weight is not None:
                        nn.init.constant_(module.weight, 1.0)

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        return {"loss": self.core(inputs)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return StableAdamW(
            chain.from_iterable(module.parameters() for module in self.trainable_modules),
            lr=1e-3,
            betas=(0.9, 0.999),
            weight_decay=1e-4,
            amsgrad=True,
            eps=1e-10,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.encoder.eval()
        return self
