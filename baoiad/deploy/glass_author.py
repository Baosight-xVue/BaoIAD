"""GLASS reference initialization and Wide ResNet feature extraction."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from baoiad.models.backbones.feature_extractor import FeatureExtractor
from baoiad.models.detectors.glass import GLASSDetector
from baoiad.registry import MODELS


def _author_init_weight(module: nn.Module) -> None:
    """Apply the pinned author's initializer without touching Linear bias."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
    if isinstance(module, nn.BatchNorm2d):
        module.weight.data.normal_(1.0, 0.02)
        module.bias.data.fill_(0)
    elif isinstance(module, nn.Conv2d):
        module.weight.data.normal_(0.0, 0.02)


class AuthorProjection(nn.Module):
    """Projection with the pinned author's construction and RNG order."""

    def __init__(
        self,
        in_planes: int,
        out_planes: Optional[int] = None,
        n_layers: int = 1,
        layer_type: int = 0,
    ) -> None:
        super().__init__()
        if out_planes is None:
            out_planes = in_planes
        self.layers = nn.Sequential()
        current_in = in_planes
        for index in range(n_layers):
            self.layers.add_module(f"{index}fc", nn.Linear(current_in, out_planes))
            if index < n_layers - 1 and layer_type > 1:
                self.layers.add_module(f"{index}relu", nn.LeakyReLU(0.2))
            current_in = out_planes
        self.apply(_author_init_weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class AuthorDiscriminatorLogits(nn.Module):
    """Author-initialized discriminator exposing logits for the GLASS loss.

    The pinned author appends ``Sigmoid`` after the final bias-free Linear.
    BaoIAD applies that sigmoid in its loss/predict equations, so this
    adapter returns the preceding logits.  ``sigmoid(adapter(x))`` is the
    author discriminator output for identical state and input.
    """

    def __init__(
        self,
        in_planes: int = 1536,
        n_layers: int = 2,
        hidden: Optional[int] = 1024,
    ) -> None:
        super().__init__()
        current_hidden = in_planes if hidden is None else hidden
        self.body = nn.Sequential()
        for index in range(n_layers - 1):
            current_in = in_planes if index == 0 else current_hidden
            current_hidden = (
                int(current_hidden // 1.5) if hidden is None else hidden
            )
            self.body.add_module(
                f"block{index + 1}",
                nn.Sequential(
                    nn.Linear(current_in, current_hidden),
                    nn.BatchNorm1d(current_hidden),
                    nn.LeakyReLU(0.2),
                ),
            )
        # Sequential preserves the author's state-dict key ``tail.0.weight``.
        self.tail = nn.Sequential(nn.Linear(current_hidden, 1, bias=False))
        self.apply(_author_init_weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tail(self.body(inputs))


@MODELS.register_module()
class GLASSAuthorProbeFeatureExtractor(FeatureExtractor):
    """WRN extractor with the author's one training-mode all-ones probe."""

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        pretrained: bool = True,
        out_indices: tuple[int, ...] = (2, 3),
        frozen: bool = True,
        probe_size: int = 288,
        probe_device: Optional[str] = None,
        init_cfg=None,
    ) -> None:
        if not frozen:
            raise ValueError(
                "GLASSAuthorProbeFeatureExtractor is defined only for the frozen author-reference backbone."
            )
        # Build in training mode.  The parent freezes only when frozen=True.
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            out_indices=out_indices,
            frozen=False,
            init_cfg=init_cfg,
        )
        if probe_size <= 0:
            raise ValueError(f"probe_size must be positive, got {probe_size}")
        if not self.out_indices:
            raise ValueError("out_indices must not be empty")

        if probe_device is not None:
            self.to(torch.device(probe_device))
        self.train(True)
        with torch.no_grad():
            parameter = next(self.parameters())
            probe = torch.ones(
                1,
                3,
                probe_size,
                probe_size,
                device=parameter.device,
                dtype=parameter.dtype,
            )
            # The pinned author's ForwardHook returns None even for layer3, so
            # torchvision continues through layer4 during feature_dimensions.
            # Use the inherited full forward to preserve every BN side effect.
            outputs = super().forward(probe)
        observed = tuple(int(output.shape[1]) for output in outputs)
        if observed != tuple(self.channels):
            raise RuntimeError(
                f"Author WRN probe channel mismatch: observed={observed}, declared={self.channels}"
            )

        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()
        self.author_probe_size = int(probe_size)


@MODELS.register_module()
class GLASSAuthorReferenceDetector(GLASSDetector):
    """Keep the linear biases and parameter order of the reference model."""

    projection_cls = AuthorProjection
    discriminator_cls = AuthorDiscriminatorLogits
