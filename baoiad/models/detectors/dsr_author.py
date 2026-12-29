"""Inference with the six components of the original DSR release."""
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from mmengine.model import BaseModel
from torch import nn

from baoiad.registry import MODELS


class _DSRParts(nn.ModuleDict):
    """Expose the complete tensor path without changing checkpoint keys."""

    def forward(self, inputs):
        vq = self['vq']
        _, _, _, top, bottom = vq(inputs)
        _, bottom_rec, _ = self['subspace_restriction_hi'](
            bottom.detach().clone(), vq._vq_vae_bot)
        _, top_rec, _ = self['subspace_restriction_lo'](
            top.detach().clone(), vq._vq_vae_top)
        specific = self['image_recon_module'](
            torch.cat((vq.upsample_t(top_rec), bottom_rec), dim=1)).detach()
        general = vq._decoder_b(
            torch.cat((vq.upsample_t(top.detach()), bottom.detach()), dim=1)).detach()
        coarse = self['anomaly_det_module'](specific, general).softmax(dim=1)
        refined = self['upsample_module'](specific, general, coarse).softmax(dim=1)
        scores = F.avg_pool2d(coarse[:, 1:2], 21, stride=1, padding=10).flatten(1).amax(1)
        return scores, refined[:, 1:2, 16:240, 16:240]

@MODELS.register_module()
class DSRAuthorReleaseDetector(BaseModel):
    """DSR inference using author source revision 672bfb81 on PYTHONPATH."""

    def __init__(self, data_preprocessor=None, backend='deterministic'):
        super().__init__(data_preprocessor=data_preprocessor)
        if backend not in ('deterministic', 'source_default'):
            raise ValueError(f'Unsupported DSR author backend: {backend}')
        self.backend = backend
        from discrete_model import DiscreteLatentModel
        from dsr_model import (
            AnomalyDetectionModule,
            ImageReconstructionNetwork,
            SubspaceRestrictionModule,
            UpsamplingModule,
        )

        self.parts = _DSRParts(dict(
            vq=DiscreteLatentModel(128, 2, 64, 4096, 128, 0.25, 0.99),
            subspace_restriction_hi=SubspaceRestrictionModule(128),
            subspace_restriction_lo=SubspaceRestrictionModule(128),
            image_recon_module=ImageReconstructionNetwork(256, 128, 2, 64),
            anomaly_det_module=AnomalyDetectionModule(128),
            upsample_module=UpsamplingModule(128),
        ))

    @torch.inference_mode()
    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict' or self.training:
            raise ValueError('DSR author release requires eval mode and predict.')
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.stack(inputs)
        backend = nullcontext()
        if self.backend == 'deterministic':
            if inputs.is_cuda and torch.backends.cuda.matmul.allow_tf32:
                raise ValueError('Disable matmul TF32 for the deterministic DSR release.')
            backend = torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True, allow_tf32=True)
        with backend:
            scores, maps = self.parts(inputs.contiguous())
        for sample, score, anomaly_map in zip(data_samples, scores, maps, strict=True):
            sample.pred_score = float(score)
            sample.pred_anomaly_map = anomaly_map.cpu()
        return data_samples
