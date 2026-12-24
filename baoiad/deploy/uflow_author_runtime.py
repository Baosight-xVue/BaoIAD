"""Deployment entry points for the metric-specific U-Flow author's releases."""

from math import prod
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor, nn
from mmcv.transforms import BaseTransform
from PIL import Image
from torchvision import transforms

from baoiad.models.detectors.uflow import UFlowDetector
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS
from baoiad.structures import ADDataSample


@TRANSFORMS.register_module()
class UFlowAuthorDeployInput(BaseTransform):
    """Use the author's PIL RGB and mask preprocessing at 448 pixels."""

    def __init__(self) -> None:
        self.image = transforms.Compose([
            transforms.Resize(448),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        self.mask = transforms.Compose([transforms.Resize(448), transforms.ToTensor()])

    def transform(self, row: dict) -> dict:
        path = Path(row['img_path'])
        with Image.open(path) as image:
            inputs = self.image(image.convert('RGB'))
        mask_path = row.get('gt_mask_path')
        if mask_path:
            with Image.open(mask_path) as source:
                mask = self.mask(source)
        else:
            mask = torch.zeros(1, *inputs.shape[-2:])
        sample = ADDataSample(metainfo={'img_path': str(path)})
        sample.gt_label = int(row['gt_label'])
        sample.gt_mask = mask
        return {'inputs': inputs, 'data_samples': sample}


class AuthorUFlowGraph(nn.Module):
    """Transport the two flow inputs with a leading batch axis for fixed profiles."""

    def __init__(self, graph: nn.Module, shapes: tuple[tuple[int, int, int], ...]) -> None:
        super().__init__()
        self.graph = graph
        self.shapes = shapes
        self.widths = tuple(prod(shape) for shape in shapes)

    def forward(self, packed: Tensor):
        features = [
            part.contiguous().reshape(-1, height, width, channels).permute(0, 3, 1, 2)
            for part, (channels, height, width) in zip(packed.split(self.widths, dim=1), self.shapes)
        ]
        return self.graph(features, rev=False)


@MODELS.register_module()
class UFlowAuthorDeployDetector(UFlowDetector):
    """Restore the original release and expose public and selected outputs."""

    def __init__(self, release_branch: str = 'auc', data_preprocessor=None) -> None:
        if release_branch not in ('auc', 'pro', 'miou'):
            raise ValueError(f'Unknown U-Flow release branch: {release_branch}')
        super().__init__(input_size=(448, 448), flow_steps=4, backbone='mcait',
                         pretrained_mcait=False, data_preprocessor=data_preprocessor)
        self.release_branch = release_branch
        shapes = tuple((ch, 448 // scale, 448 // scale) for ch, scale in zip(
            self.feature_extractor.channels, self.feature_extractor.scale_factors,
        ))
        self.flow = AuthorUFlowGraph(self.flow, shapes)

    def load_state_dict(self, state_dict: Mapping, strict: bool = True, assign: bool = False):
        """Apply the author release's Lightning key projection before strict restore."""
        if any(key.startswith('model.') for key in state_dict):
            inference = {}
            for key, value in state_dict.items():
                name = key.split('model.')[-1]
                if any(fragment in name for fragment in ('log_loss_weights', 'aupro', 'f1', 'mcc')):
                    continue
                if name in inference:
                    raise ValueError(f'Duplicate U-Flow inference key: {name}')
                inference[name] = value
            if len(inference) != 1449:
                raise ValueError(f'Expected 1449 U-Flow inference tensors, got {len(inference)}')
            state_dict = inference
        state_dict = {
            ('flow.graph.' + key.removeprefix('flow.') if key.startswith('flow.module_list.') else key): value
            for key, value in state_dict.items()
        }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if isinstance(inputs, (list, tuple)):
            inputs = torch.stack(inputs)
        features = self.feature_extractor(inputs)
        packed = torch.cat([feature.permute(0, 2, 3, 1).flatten(1) for feature in features], dim=1)
        latents, jacobians = self.flow(packed)
        if mode == 'tensor':
            return latents, jacobians
        if mode == 'loss':
            return {'loss': self._compute_loss(latents, jacobians)}
        if mode != 'predict':
            raise ValueError(f'Unknown U-Flow deployment mode: {mode}')
        likelihood = self.compute_likelihood_anomaly_map(latents, (448, 448))
        if self.release_branch == 'miou':
            release = self.compute_nfa_anomaly_map(latents, (256, 256))
        else:
            release = self.compute_likelihood_anomaly_map(latents, (256, 256))
        samples = build_predict_results(
            data_samples, torch.amax(likelihood, dim=(-2, -1)), likelihood,
            extra_scores={'pred_release_score': torch.amax(release, dim=(-2, -1))},
        )
        for index, sample in enumerate(samples):
            sample.pred_release_anomaly_map = release[index].detach().cpu()
            if self.release_branch == 'miou':
                sample.pred_release_nfa_mask = sample.pred_release_anomaly_map > 0
        return samples
