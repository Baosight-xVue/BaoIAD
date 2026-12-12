# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import ModuleType
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import (
    ANOMALIB_COMMIT,
    TrainableCoreDetector,
)
from baoiad.registry import MODELS


def _build_stfpm_core(
    model_module: ModuleType,
    *,
    backbone: str,
    layers: Sequence[str],
    pre_trained: bool,
) -> nn.Module:
    """Build pinned STFPM without a constructor-time download when requested.

    The compatibility subclass mirrors only the constructor layout of
    Anomalib commit ``ANOMALIB_COMMIT``. It inherits the pinned upstream
    ``forward`` unchanged, preserves the exact teacher/student attribute names,
    and exists solely so strict checkpoint restoration can happen offline.
    """
    if pre_trained:
        return model_module.STFPMModel(backbone=backbone, layers=layers)

    class _OfflineSTFPMModel(model_module.STFPMModel):
        """Pinned STFPM layout with both timm downloads disabled."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.tiler = None
            self.backbone = backbone
            self.teacher_model = model_module.TimmFeatureExtractor(
                backbone=self.backbone,
                pre_trained=False,
                layers=layers,
            ).eval()
            self.student_model = model_module.TimmFeatureExtractor(
                backbone=self.backbone,
                pre_trained=False,
                layers=layers,
                requires_grad=True,
            )
            for parameters in self.teacher_model.parameters():
                parameters.requires_grad = False
            self.anomaly_map_generator = model_module.AnomalyMapGenerator()

    _OfflineSTFPMModel.__doc__ = (
        "Offline constructor compatibility for anomalib commit "
        f"{ANOMALIB_COMMIT}; forward is inherited unchanged."
    )
    return _OfflineSTFPMModel()


@MODELS.register_module(force=True)
class STFPMDetector(TrainableCoreDetector):
    """Student-Teacher Feature Pyramid Matching with a frozen teacher."""

    def __init__(
        self,
        backbone: str = "resnet18.tv_in1k",
        layers: Sequence[str] = ("layer1", "layer2", "layer3"),
        lr: float = 0.4,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
        *,
        pre_trained: bool = True,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        model_module = anomalib_core.require_module("anomalib.models.image.stfpm.torch_model", "STFPM")
        loss_module = anomalib_core.require_module("anomalib.models.image.stfpm.loss", "STFPM")
        self.core = _build_stfpm_core(
            model_module,
            backbone=backbone,
            layers=layers,
            pre_trained=bool(pre_trained),
        )
        self.loss_fn = loss_module.STFPMLoss()
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        del data_samples
        teacher_features, student_features = self.core(inputs)
        return {"loss": self.loss_fn(teacher_features, student_features)}

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Return the exact student-only optimizer from Anomalib STFPM."""
        return torch.optim.SGD(
            self.core.student_model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            dampening=0.0,
            weight_decay=self.weight_decay,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.teacher_model.eval()
        return self
