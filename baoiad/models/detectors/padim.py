"""PaDiM anomaly detector."""
import random
from typing import Any, Iterable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS
from baoiad.models.base_ad_model import MemoryBankADModel


@MODELS.register_module(force=True)
class PaDiMDetector(MemoryBankADModel):
    """PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection."""

    # Default n_features per backbone (from anomalib / original paper)
    _N_FEATURES_DEFAULTS = {
        'resnet18': 100,
        'wide_resnet50_2': 550,
    }

    def __init__(self, backbone: Union[str, dict] = 'wide_resnet50_2',
                 d_reduced=None, eps=0.01, sigma=4.0,
                 data_preprocessor=None, init_cfg=None, *,
                 community_contraction=False, anomalib_fit=False, **kwargs):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        if anomalib_fit:
            if not isinstance(backbone, dict) or backbone.get('type') != 'TIMMBackbone':
                raise ValueError('Anomalib PaDiM fit requires a TIMMBackbone config.')
            import timm

            # The reference builds an untrained model to resolve layer names
            # before building the fitted backbone and drawing its channel subset.
            timm.create_model(backbone['model_name'], pretrained=False,
                              features_only=True, exportable=True)

        # Build backbone with TIMMBackbone support
        if isinstance(backbone, dict) and backbone.get('type') == 'TIMMBackbone':
            backbone.setdefault('out_indices', (1, 2, 3))
            backbone.setdefault('frozen', True)
            self.backbone = MODELS.build(backbone)
            backbone_name = backbone.get('model_name', '')
        else:
            from baoiad.models.backbone_utils import build_feature_extractor
            self.backbone = build_feature_extractor(
                backbone, default_out_indices=(1, 2, 3), default_frozen=True)
            backbone_name = backbone if isinstance(backbone, str) else ''

        ch = self.backbone.out_channels  # e.g. (256, 512, 1024)
        total_dim = sum(ch)

        # Determine d_reduced
        if d_reduced is None:
            d_reduced = self._N_FEATURES_DEFAULTS.get(backbone_name, 100)
        self.d_reduced = min(d_reduced, total_dim)

        if anomalib_fit:
            indices = torch.randperm(total_dim)[:self.d_reduced].clone()
        else:
            rng = random.Random(42)
            indices = torch.tensor(rng.sample(range(total_dim), self.d_reduced))
        self.register_buffer('idx', indices)

        self.eps = eps
        self.anomalib_fit = anomalib_fit
        self.community_contraction = community_contraction or anomalib_fit

        # Gaussian smoothing (anomalib uses sigma=4, kernel_size=33)
        self.sigma = sigma
        if sigma > 0:
            kernel_size = 2 * int(4.0 * sigma + 0.5) + 1
            self.blur = _GaussianBlur2d(
                sigma=sigma, kernel_size=kernel_size, reflect=anomalib_fit)
        else:
            self.blur = None

        # Buffers for Gaussian stats (will be set by fit())
        self.register_buffer('mean', None)
        self.register_buffer('cov_inv', None)
        # Save unfinished fit data so a resumed run can finalize the statistics.
        self._features = []
        self._register_state_dict_hook(self._save_feature_cache_to_state_dict)
        self._register_load_state_dict_pre_hook(self._prepare_fitted_state)

    @staticmethod
    def _save_feature_cache_to_state_dict(module, state_dict, prefix, local_metadata):
        if module._features:
            state_dict[prefix + '_feature_cache'] = torch.stack(module._features, dim=0)
        return state_dict

    def _prepare_fitted_state(
        self, state_dict, prefix, local_metadata,
        strict, missing_keys, unexpected_keys, error_msgs,
    ):
        for name in ('mean', 'cov_inv'):
            fitted = state_dict.get(prefix + name)
            if isinstance(fitted, torch.Tensor) and getattr(self, name) is None:
                setattr(self, name, torch.empty_like(fitted, device=self.idx.device))
        key = prefix + '_feature_cache'
        if key not in state_dict:
            return
        tensor = state_dict.pop(key)
        self._features = [feature.detach().cpu() for feature in tensor]

    @torch.no_grad()
    def extract_features(self, x):
        feats = self.backbone(x)  # tuple of tensors
        f1, f2, f3 = feats[0], feats[1], feats[2]
        # Resize all to layer1 spatial size using nearest (matches anomalib)
        H, W = f1.shape[2], f1.shape[3]
        f2 = F.interpolate(f2, size=(H, W), mode='nearest')
        f3 = F.interpolate(f3, size=(H, W), mode='nearest')
        feat = torch.cat([f1, f2, f3], dim=1)  # B, C, H, W
        # Select random dimensions
        if self.anomalib_fit:
            return torch.index_select(feat, 1, self.idx)
        return feat[:, self.idx]

    def fit(self):
        """Compute Gaussian statistics from collected features."""
        if not self._features:
            return
        # _features: list of (d, H, W) tensors (on CPU)
        all_feats = torch.stack(self._features, dim=0)  # N, d, H, W
        if self.anomalib_fit:
            mean, cov_inv = self._fit_anomalib_gaussian(all_feats)
        else:
            N, d, H, W = all_feats.shape
            by_position = all_feats.permute(2, 3, 0, 1).reshape(H * W, N, d)
            mean = by_position.mean(dim=1)
            diff = by_position - mean.unsqueeze(1)
            cov = torch.bmm(diff.transpose(1, 2), diff) / max(N - 1, 1)
            cov = cov + self.eps * torch.eye(d, device=cov.device).unsqueeze(0)
            cov_inv = torch.cholesky_inverse(torch.linalg.cholesky(cov))

        # Move to model device (features are collected on CPU but model may be on GPU);
        # use the always-present `idx` buffer instead of `next(self.parameters())`,
        # which raises StopIteration when the model has no trainable parameters.
        device = self.idx.device
        self.register_buffer('mean', mean.to(device))
        self.register_buffer('cov_inv', cov_inv.to(device))
        self._features = []

    def _fit_anomalib_gaussian(self, features):
        """Fit the covariance at each location in Anomalib's reduction order."""
        count, channels, height, width = features.shape
        if count < 2:
            raise ValueError('Anomalib PaDiM fit requires at least two normal images.')
        vectors = features.view(count, channels, height * width)
        mean = vectors.mean(dim=0)
        cov = features.new_empty(channels, channels, height * width)
        identity = torch.eye(channels, dtype=features.dtype, device=features.device)
        for position in range(height * width):
            observations = vectors[:, :, position]
            centered = observations - observations.mean(dim=0)
            cov[:, :, position] = (
                (centered.T @ centered) / (count - 1) + self.eps * identity
            )
        precision = torch.linalg.inv(cov.permute(2, 0, 1) + 1e-5 * identity)
        return mean.T, precision

    def _move_inputs_to_device(self, inputs: Any) -> Any:
        device = self.idx.device
        if torch.is_tensor(inputs):
            return inputs.to(device)
        if isinstance(inputs, list):
            return [item.to(device) if torch.is_tensor(item) else item for item in inputs]
        if isinstance(inputs, tuple):
            return tuple(item.to(device) if torch.is_tensor(item) else item for item in inputs)
        return inputs

    def build_memory_bank(self, dataloader: Optional[Iterable[Any]] = None):
        """Build Gaussian statistics from cached features or a dataloader."""
        if self.mean is not None and self.cov_inv is not None and not self._features:
            return

        if dataloader is not None and not self._features:
            was_training = self.training
            self.train()
            with torch.no_grad():
                for batch in dataloader:
                    inputs = self._move_inputs_to_device(batch['inputs'])
                    self(inputs, batch.get('data_samples', []), mode='loss')
            self.train(was_training)

        self.fit()
        if self.mean is None or self.cov_inv is None:
            raise RuntimeError(
                'PaDiM Gaussian statistics are not built yet. '
                'Run loss-mode warmup or call build_memory_bank(train_loader) first.'
            )

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)

        feats = self.extract_features(inputs)  # B, d, H, W

        if mode == 'loss':
            # Collect features for fitting
            for i in range(feats.shape[0]):
                self._features.append(feats[i].cpu())
            return {'loss': torch.tensor(0.0, device=inputs.device, requires_grad=True)}

        elif mode == 'predict':
            if self.mean is None or self.cov_inv is None:
                raise RuntimeError(
                    'PaDiM Gaussian statistics are not built. '
                    'Call build_memory_bank()/fit() before predict.'
                )
            B, d, H, W = feats.shape
            if self.community_contraction:
                centered = feats.reshape(B, d, H * W) - self.mean.transpose(0, 1)
                by_position = centered.permute(2, 0, 1)
                row_times_precision = by_position @ self.cov_inv
                squared = (row_times_precision * by_position).sum(dim=-1).transpose(0, 1)
            else:
                feats_r = feats.permute(0, 2, 3, 1).reshape(B, H * W, d)
                diff = feats_r - self.mean.unsqueeze(0)
                squared = torch.einsum('bhd,hde,bhe->bh', diff, self.cov_inv, diff)
            score_map = squared.clamp_min(0).sqrt().reshape(B, 1, H, W)
            score_map = F.interpolate(score_map, size=inputs.shape[-2:], mode='bilinear', align_corners=False)

            # Apply Gaussian smoothing (per anomalib / original paper)
            if self.blur is not None:
                score_map = self.blur(score_map)

            img_scores = score_map.view(B, -1).max(dim=1).values
            return build_predict_results(data_samples, img_scores, score_map)

        return feats


class _GaussianBlur2d(nn.Module):
    """2D Gaussian blur using depthwise convolution."""

    def __init__(self, sigma: float, kernel_size: int, *, reflect: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.reflect = reflect
        # Build 1D Gaussian kernel
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        # 2D kernel via outer product
        kernel_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0)  # (K, K)
        if reflect:
            kernel_2d = kernel_2d / kernel_2d.sum(dim=-1).sum(dim=-1)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)
        self.register_buffer('kernel', kernel_2d)
        self.padding = kernel_size // 2

    def forward(self, x):
        # x: (B, C, H, W) — apply per-channel
        channels = x.shape[1]
        kernel = self.kernel.expand(channels, -1, -1, -1)
        if self.reflect:
            x = F.pad(x, (self.padding,) * 4, mode='reflect')
            return F.conv2d(x, kernel, groups=channels)
        return F.conv2d(x, kernel, padding=self.padding, groups=channels)
