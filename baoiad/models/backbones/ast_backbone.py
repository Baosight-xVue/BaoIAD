"""AST feature extractors: EfficientNet block-level and generic timm extractors.

Moved from detectors/ast.py to centralize backbone/feature extraction logic.
"""

from pathlib import Path

import torch
import torch.nn as nn
from mmengine.model import BaseModule
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class EfficientNetFeatureExtractor(BaseModule):
    """Extract features from a specific layer of EfficientNet-b5."""

    def __init__(self, model_name='tf_efficientnet_b5', layer_idx=35, pretrained=True, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        import timm
        self.net = timm.create_model(model_name, pretrained=pretrained, features_only=False)
        self.layer_idx = layer_idx
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        x = self.net.conv_stem(x)
        x = self.net.bn1(x)
        for idx, block in enumerate(self.net.blocks):
            if isinstance(block, nn.Sequential):
                for sub_idx, sub_block in enumerate(block):
                    x = sub_block(x)
            else:
                x = block(x)
        return x


@MODELS.register_module(force=True)
class EfficientNetLayerExtractor(BaseModule):
    """Extract features from EfficientNet at a specific block index (flat enumeration)."""

    def __init__(self, model_name='tf_efficientnet_b5', extract_layer=35, pretrained=True, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        import timm
        self.net = timm.create_model(model_name, pretrained=pretrained, features_only=False)
        self.extract_layer = extract_layer
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        x = self.net.conv_stem(x)
        x = self.net.bn1(x)
        block_idx = 0
        for stage in self.net.blocks:
            if isinstance(stage, nn.Sequential):
                for sub_block in stage:
                    x = sub_block(x)
                    if block_idx == self.extract_layer:
                        return x
                    block_idx += 1
            else:
                x = stage(x)
                if block_idx == self.extract_layer:
                    return x
                block_idx += 1
        return x


@MODELS.register_module()
class ASTAuthorEfficientNetB5(BaseModule):
    """Load the EfficientNet-PyTorch weights used in the AST release."""

    weight_sha256 = 'b641769706a245cea68d309c3d35a864b6317e686e315fe79ed3d81e78c6f51c'

    def __init__(self, weights_path: str = '', extract_layer: int = 35, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        from efficientnet_pytorch import EfficientNet

        from baoiad.checkpoint import load_checkpoint
        from baoiad.datasets.anomalib14_fewshot import file_sha256

        path = (Path(weights_path).expanduser() if weights_path else
                Path(torch.hub.get_dir()) / 'checkpoints' / 'efficientnet-b5-b6417697.pth')
        if not path.is_file():
            raise FileNotFoundError(f'AST author backbone weights not found at {path}. Set model.backbone.weights_path.')
        if file_sha256(path) != self.weight_sha256:
            raise ValueError('AST author EfficientNet-B5 checkpoint SHA-256 mismatch.')
        self.net = EfficientNet.from_name('efficientnet-b5')
        self.net.load_state_dict(load_checkpoint(path, trusted=False), strict=True)
        if not 0 <= extract_layer < len(self.net._blocks):
            raise ValueError(f'AST extract_layer {extract_layer} is outside the EfficientNet block list.')
        self.extract_layer = extract_layer
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        value = self.net._swish(self.net._bn0(self.net._conv_stem(images)))
        rate = self.net._global_params.drop_connect_rate or 0
        count = len(self.net._blocks)
        for index, block in enumerate(self.net._blocks[:self.extract_layer + 1]):
            value = block(value, drop_connect_rate=rate * (float(index) / count))
        return value


@MODELS.register_module(force=True)
class GenericFeatureExtractor(BaseModule):
    """Extract features from any timm model using features_only mode.

    Works with ResNet, EfficientNet, and other timm backbones.
    Returns features from a specified output index.
    """

    def __init__(self, model_name='wide_resnet50_2', out_index=-1, pretrained=True, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.backbone = MODELS.build(dict(
            type='TIMMBackbone', model_name=model_name,
            pretrained=pretrained, features_only=True, frozen=True,
        ))
        self.out_index = out_index

    @torch.no_grad()
    def forward(self, x):
        feats = self.backbone(x)
        return feats[self.out_index]
