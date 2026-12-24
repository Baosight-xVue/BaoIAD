"""Native BaoIAD adapters for trainable Anomalib image models.

The adapters reuse the pinned Anomalib PyTorch cores, while keeping optimization
and the ``loss``/``predict`` lifecycle under MMEngine.  They intentionally do not
instantiate Anomalib's Lightning modules or Engine.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from baoiad.models.detectors.anomalib14_base import (
    ANOMALIB_COMMIT,
    Anomalib14CoreDetector,
)
from baoiad.optional import OptionalDependencyError, optional_dependency_message
from baoiad.registry import MODELS


def _require_anomalib_module(import_name: str, feature: str) -> ModuleType:
    """Import one pinned Anomalib module with an actionable optional-extra error."""
    try:
        return import_module(import_name)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or import_name
        raise OptionalDependencyError(
            optional_dependency_message(
                extra="anomalib14",
                feature=feature,
                import_name=missing_name,
            ),
            name=missing_name,
        ) from exc


class _TrainableAnomalibDetector(Anomalib14CoreDetector):
    """Common MMEngine dispatch for trainable raw Anomalib cores."""

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        inputs = self._stack_inputs(inputs)
        if mode == "loss":
            return self._loss(inputs, data_samples)
        if mode == "predict":
            return self._predict(inputs, data_samples)
        if mode == "tensor":
            return self.core(inputs)
        raise RuntimeError(f'Invalid mode "{mode}".')

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        raise NotImplementedError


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

    class _OfflineCsFlowMultiScaleFeatureExtractor(
        model_module.CsFlowMultiScaleFeatureExtractor
    ):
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
            self.feature_extractor = (
                _OfflineCsFlowMultiScaleFeatureExtractor().eval()
            )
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


@MODELS.register_module(force=True)
class FREDetector(_TrainableAnomalibDetector):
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
        module = _require_anomalib_module(
            "anomalib.models.image.fre.torch_model", "FRE"
        )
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


@MODELS.register_module(force=True)
class STFPMDetector(_TrainableAnomalibDetector):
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
        model_module = _require_anomalib_module(
            "anomalib.models.image.stfpm.torch_model", "STFPM"
        )
        loss_module = _require_anomalib_module(
            "anomalib.models.image.stfpm.loss", "STFPM"
        )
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
            size = tuple(dimension // (2 ** scale) for dimension in self.input_size)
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
class CSFlowDetector(_TrainableAnomalibDetector):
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
            raise ValueError(
                "anomaly_map_mode must be exactly 'all' or 'max', "
                f"got {anomaly_map_mode!r}."
            )
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.author_score_reduction = author_score_reduction
        model_module = _require_anomalib_module(
            "anomalib.models.image.csflow.torch_model", "CS-Flow"
        )
        loss_module = _require_anomalib_module(
            "anomalib.models.image.csflow.loss", "CS-Flow"
        )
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
            anomaly_map_module = _require_anomalib_module(
                "anomalib.models.image.csflow.anomaly_map", "CS-Flow"
            )
            self.core.anomaly_map_generator.mode = (
                anomaly_map_module.AnomalyMapMode.MAX
            )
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
            scores = torch.from_numpy(np.mean(values ** 2 / 2, axis=(1, 2))).to(inputs.device)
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


__all__ = ["CSFlowDetector", "FREDetector", "STFPMDetector"]
