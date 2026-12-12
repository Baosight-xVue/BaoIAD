# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import (
    ANOMALIB_COMMIT,
    AnomalibCoreDetector,
)
from baoiad.registry import MODELS


def _build_cfm_core(
    model_module: Any,
    components_module: Any,
    *,
    rgb_backbone: str,
    group_size: int,
    num_group: int,
    pointmae_weights: str | Path | None,
    pre_trained: bool,
) -> nn.Module:
    """Build pinned CFM without constructor-time downloads when requested.

    The private compatibility subclasses mirror only the constructor layouts
    from the pinned Anomalib commit. All numerical methods, including
    ``forward``, remain inherited from the upstream classes. The download-free
    path is intended for immediate strict restoration of a complete checkpoint.
    """
    if pre_trained:
        return model_module.CFMModel(
            rgb_backbone=rgb_backbone,
            group_size=group_size,
            num_group=num_group,
            pointmae_weights=pointmae_weights,
        )

    class _OfflineFeatureExtractors(components_module.FeatureExtractors):
        """Pinned CFM backbone layout without loading pretrained weights."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            layers_keep = 12
            self.rgb_backbone = components_module.timm.create_model(
                model_name=rgb_backbone,
                pretrained=False,
                features_only=False,
            )
            self.rgb_backbone.blocks = nn.Sequential(*self.rgb_backbone.blocks[:layers_keep])
            self.xyz_backbone = components_module.PointTransformer(
                group_size=group_size,
                num_group=num_group,
            )
            self.xyz_backbone.blocks.blocks = nn.Sequential(*self.xyz_backbone.blocks.blocks[:layers_keep])

    class _OfflineMultimodalFeatures(components_module.MultimodalFeatures):
        """Pinned CFM multimodal layout using download-free extractors."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.extractors = _OfflineFeatureExtractors()
            self.average = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    class _OfflineCFMModel(model_module.CFMModel):
        """Pinned CFM model layout for strict offline state restoration."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.feature_extractors = _OfflineMultimodalFeatures().eval()
            for parameter in self.feature_extractors.parameters():
                parameter.requires_grad = False
            rgb_dim = 768
            xyz_dim = 384 * 3
            self.xyz_to_rgb_mapper = components_module.FeatureProjectionMLP(
                in_features=xyz_dim,
                out_features=rgb_dim,
            )
            self.rgb_to_xyz_mapper = components_module.FeatureProjectionMLP(
                in_features=rgb_dim,
                out_features=xyz_dim,
            )
            self.cos_sim = nn.CosineSimilarity(dim=1, eps=1e-6)
            self.anomaly_map_generator = model_module.CFMAnomalyMapGenerator()

    _OfflineCFMModel.__doc__ = (
        "Offline constructor compatibility for anomalib commit "
        f"{ANOMALIB_COMMIT}; forward is inherited unchanged."
    )
    return _OfflineCFMModel()


@MODELS.register_module(force=True)
class CFMDetector(AnomalibCoreDetector):
    """Cross-modal Feature Mapping with strict paired RGB and 3D inputs."""

    def __init__(
        self,
        rgb_backbone: str = "vit_base_patch8_224.dino",
        group_size: int = 128,
        num_group: int = 1024,
        pointmae_weights: str | Path | None = None,
        lr: float = 1e-4,
        data_preprocessor=None,
        init_cfg=None,
        *,
        pre_trained: bool = True,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if pre_trained:
            core_cls = anomalib_core.require_core("cfm.torch_model", "CFMModel")
            self.core = core_cls(
                rgb_backbone=rgb_backbone,
                group_size=group_size,
                num_group=num_group,
                pointmae_weights=pointmae_weights,
            )
        else:
            model_module = anomalib_core.require_module("anomalib.models.image.cfm.torch_model", "CFM")
            components_module = anomalib_core.require_module("anomalib.models.image.cfm.components", "CFM")
            self.core = _build_cfm_core(
                model_module,
                components_module,
                rgb_backbone=rgb_backbone,
                group_size=group_size,
                num_group=num_group,
                pointmae_weights=pointmae_weights,
                pre_trained=False,
            )
        self.lr = float(lr)

    @staticmethod
    def _paired_inputs(inputs: Any) -> tuple[Tensor, Tensor]:
        if not isinstance(inputs, Mapping):
            raise TypeError(
                "CFM requires a mapping with 'image' and 'point_cloud' or "
                "'depth_map'; an RGB tensor alone is invalid."
            )
        rgb = inputs.get("image")
        xyz = inputs.get("point_cloud")
        if xyz is None:
            xyz = inputs.get("depth_map")
        if not isinstance(rgb, Tensor) or not isinstance(xyz, Tensor):
            raise KeyError("CFM requires tensor fields 'image' and 'point_cloud'/'depth_map'.")
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise TypeError(f"CFM RGB input must have shape (B, 3, H, W), got {tuple(rgb.shape)}.")
        if xyz.ndim != 4 or xyz.shape[1] != 3:
            raise TypeError(f"CFM 3D input must have shape (B, 3, H, W), got {tuple(xyz.shape)}.")
        if rgb.shape[0] != xyz.shape[0]:
            raise ValueError("CFM RGB and 3D batch sizes differ.")
        if xyz.shape[-2:] != rgb.shape[-2:]:
            xyz = functional.interpolate(xyz, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return rgb, xyz

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        rgb, xyz = self._paired_inputs(inputs)
        if mode == "loss":
            output = self.core(rgb, xyz)
            if not isinstance(output, Mapping) or "loss" not in output:
                raise TypeError("CFM training core did not return its native loss mapping.")
            return dict(output)
        if mode == "predict":
            return self._predict_paired(rgb, xyz, data_samples)
        if mode == "tensor":
            return self.core(rgb, xyz)
        raise RuntimeError(f'Invalid mode "{mode}".')

    @torch.no_grad()
    def _predict_paired(self, rgb: Tensor, xyz: Tensor, data_samples=None):
        was_training = self.training
        self.eval()
        try:
            return self._pack_predictions(self.core(rgb, xyz), data_samples)
        finally:
            self.train(was_training)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Match Anomalib CFM: Adam over the two projection mappers only."""
        return torch.optim.Adam(self.core.mapper_parameters(), lr=self.lr)

    def parse_losses(self, losses: Mapping[str, Tensor | list[Tensor]]):
        """Optimize the native total once while retaining component logs.

        MMEngine's default parser sums every key containing ``loss``.  Native
        CFM returns a total plus two components, so passing that mapping through
        unchanged would optimize the same components twice.
        """
        if set(losses) != {"loss", "loss_rgb", "loss_xyz"}:
            raise ValueError(f"Unexpected native CFM loss keys: {sorted(losses)}")
        return super().parse_losses(
            {
                "loss": losses["loss"],
                "rgb_component": losses["loss_rgb"],
                "xyz_component": losses["loss_xyz"],
            }
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractors.eval()
        return self
