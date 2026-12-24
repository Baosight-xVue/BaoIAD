"""Native Bao adapters for transformer and PatchFlow Anomalib cores."""

from __future__ import annotations

from itertools import chain
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from baoiad.engine.optimizers.stable_adamw import StableAdamW
from baoiad.models.detectors.anomalib14_base import Anomalib14CoreDetector
from baoiad.models.detectors.anomalib14_trainable import _require_anomalib_module
from baoiad.registry import MODELS


class _CoreTrainableDetector(Anomalib14CoreDetector):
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


@MODELS.register_module(force=True)
class GeneralADDetector(_CoreTrainableDetector):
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
        module = _require_anomalib_module(
            "anomalib.models.image.general_ad.torch_model", "GeneralAD"
        )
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


@MODELS.register_module(force=True)
class InpFormerDetector(_CoreTrainableDetector):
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
        module = _require_anomalib_module(
            "anomalib.models.image.inp_former.torch_model", "INP-Former"
        )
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


@MODELS.register_module(force=True)
class L2BTDetector(_CoreTrainableDetector):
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
        module = _require_anomalib_module(
            "anomalib.models.image.l2bt.torch_model", "L2BT"
        )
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


@MODELS.register_module(force=True)
class FoundADDetector(_CoreTrainableDetector):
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
        model_module = _require_anomalib_module(
            "anomalib.models.image.foundad.torch_model", "FoundAD"
        )
        cutpaste_module = _require_anomalib_module(
            "anomalib.models.image.foundad.components.cutpaste", "FoundAD"
        )
        augmentation_module = _require_anomalib_module(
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
            augmentation_module.FewShotAugmentation()
            if use_few_shot_augmentation
            else None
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


@MODELS.register_module(force=True)
class PatchFlowDetector(_CoreTrainableDetector):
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
        model_module = _require_anomalib_module(
            "anomalib.models.image.patchflow.torch_model", "PatchFlow"
        )
        loss_module = _require_anomalib_module(
            "anomalib.models.image.patchflow.loss", "PatchFlow"
        )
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
        return torch.optim.Adam(
            self.core.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractor.eval()
        return self


__all__ = [
    "FoundADDetector",
    "GeneralADDetector",
    "InpFormerDetector",
    "L2BTDetector",
    "PatchFlowDetector",
]
