# SPDX-License-Identifier: Apache-2.0
"""Native statistical-fit lifecycles; no fake optimizer/dummy loss."""

from __future__ import annotations

import torch

from baoiad.models.detectors.anomalib14_base import Anomalib14CoreDetector, require_core
from baoiad.registry import MODELS


class _FitDetector(Anomalib14CoreDetector):
    fit_passes = 1

    def __init__(self, data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.register_buffer("fit_stage", torch.zeros((), dtype=torch.int64))
        self.register_buffer("fit_batch_count", torch.zeros((), dtype=torch.int64))

    @property
    def is_fitted(self) -> bool:
        return int(self.fit_stage) == self.fit_passes

    def forward(self, inputs, data_samples=None, mode="tensor"):
        inputs = self._stack_inputs(inputs)
        if mode == "predict":
            if not self.is_fitted:
                raise RuntimeError("Complete every fitting pass before prediction.")
            return self._predict(inputs, data_samples)
        if mode == "loss":
            raise RuntimeError("Statistical fitting has no gradient loss. Use Anomalib14FitLoop.")
        if mode == "tensor":
            return self.core(inputs)
        raise RuntimeError(f'Invalid mode "{mode}".')

    @torch.no_grad()
    def collect_fit_batch(self, inputs, data_samples=None):
        if self.is_fitted:
            raise RuntimeError("This unit is fitted; a new fit requires a new model/unit.")
        self.train()
        embeddings = self.core(self._stack_inputs(inputs))
        self._collect(embeddings)
        self.fit_batch_count.add_(1)

    def _collect(self, embeddings):
        """Most cores collect their own embeddings in training forward."""

    @torch.no_grad()
    def finalize_fit_pass(self):
        if self.is_fitted:
            return
        if not int(self.fit_batch_count):
            raise RuntimeError("Cannot finalize an empty fit pass.")
        self._finalize()
        self.fit_stage.add_(1)
        self.fit_batch_count.zero_()

    def get_extra_state(self):
        if int(self.fit_batch_count):
            raise RuntimeError("Mid-pass transient accumulators cannot be checkpointed; finish the pass.")
        return {"lifecycle_version": 1}

    def set_extra_state(self, state):
        if state.get("lifecycle_version") != 1:
            raise RuntimeError("Unsupported fit checkpoint lifecycle.")

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # PCA/whitening buffers can be dense column-major tensors. Upstream's
        # dynamic resize creates row-major destinations; equal values then take
        # a different GEMM path and change raw scores after loading. Preserve the
        # saved buffer strides before normal strict recursive copying.
        for module_name, module in self.core.named_modules():
            for name, buffer in list(module._buffers.items()):
                key = prefix + "core." + (module_name + "." if module_name else "") + name
                saved = state_dict.get(key)
                if (buffer is not None and isinstance(saved, torch.Tensor)
                        and saved.layout == buffer.layout == torch.strided
                        and (saved.shape != buffer.shape or saved.stride() != buffer.stride())):
                    module._buffers[name] = torch.empty_strided(
                        saved.size(), saved.stride(), dtype=buffer.dtype, device=buffer.device,
                    )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _freeze_feature_modules(self, required=False):
        """Freeze only pretrained feature parameters, not statistical-fit state."""
        frozen = False
        for name in ("feature_extractor", "backbone"):
            module = getattr(self.core, name, None)
            if isinstance(module, torch.nn.Module):
                module.requires_grad_(False)
                module.eval()
                frozen = True
        if required and not frozen:
            raise RuntimeError("Statistical-fit core exposes no feature module to freeze.")

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "core"):
            self._freeze_feature_modules()
        return self


@MODELS.register_module()
class MHPatchCoreDetector(_FitDetector):
    """MH-PatchCore: PCA, covariance whitening, then merge-reduce memory."""

    fit_passes = 3

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = require_core("mh_patchcore.torch_model", "MHPatchcoreModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _collect(self, embeddings):
        stage = int(self.fit_stage)
        if stage == 0:
            self.core.pca.update(embeddings)
        elif stage == 1:
            self.core.covariance.update(self.core.pca(embeddings))
        else:
            self.core.memory_bank.update(self.core.covariance(self.core.pca(embeddings)))

    def _finalize(self):
        (self.core.pca, self.core.covariance, self.core.memory_bank)[int(self.fit_stage)].finalize()


@MODELS.register_module()
class RADDetector(_FitDetector):
    """RAD per-image class-token and patch-token retrieval banks."""

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = require_core("rad.torch_model", "RadModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _finalize(self):
        self.core.build_memory_bank()


@MODELS.register_module()
class SuperADDDetector(_FitDetector):
    """SuperADD's actual exported memory-bank implementation (not supervised)."""

    def __init__(self, data_preprocessor=None, init_cfg=None, **core_args):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.core = require_core("super_add.torch_model", "SuperADDModel")(**core_args)
        self._freeze_feature_modules(required=True)

    def _finalize(self):
        self.core.subsample_embedding()


__all__ = ["MHPatchCoreDetector", "RADDetector", "SuperADDDetector"]
