"""Portable inference for the official MemSeg network and published fitted memory."""

from __future__ import annotations

import ast
from collections import OrderedDict
import io
import math
from pathlib import Path
import pickle

from mmengine.model import BaseModel
import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torchvision.models import resnet18
from torchvision.transforms import functional as TF

from baoiad.deploy.bundle import file_sha256
from baoiad.registry import MODELS, TRANSFORMS


_MODEL_SHA = "5846cecbe2f6bf8124bcf5f74de9abaedfc73d9cf00264015096473f95b363b6"
_SIZE = 256
_MEMORY_SHAPES = ((64, 64, 64), (128, 32, 32), (256, 16, 16))
_PROJECTION_SHAPES = ((3, 256, 256), *_MEMORY_SHAPES, *_MEMORY_SHAPES, (64, 128, 128))
_PROJECTION_WIDTHS = tuple(math.prod(shape) for shape in _PROJECTION_SHAPES)


class _BankUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("torch._utils", "_rebuild_tensor"): torch._utils._rebuild_tensor,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected MemSeg memory type: {module}.{name}")
        return allowed[module, name]


def _projection_model(source: Path, category: str) -> nn.Module:
    if file_sha256(source) != _MODEL_SHA:
        raise ValueError("MemSeg author model source differs from the pinned release.")
    tree = ast.parse(source.read_text())
    # torchsummary is used only by the source's standalone diagnostic.
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "torchsummary")
    ]
    symbols = {"__name__": "memseg_published_model"}
    exec(compile(tree, str(source), "exec"), symbols)
    # The complete portable checkpoint already binds every initialized tensor.
    symbols["resnet18"] = lambda pretrained=True: resnet18(weights=None)
    return symbols["ProjectionNet"](
        num_classes=2, data_type=category, use_se=False, use_duibi=False, duochidu=True
    )


class _MemoryFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = resnet18(weights=None)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # The original bn1 hook retains the tensor modified by the in-place ReLU.
        stem = self.net.relu(self.net.bn1(self.net.conv1(x)))
        layer1 = self.net.layer1(self.net.maxpool(stem))
        layer2 = self.net.layer2(layer1)
        layer3 = self.net.layer3(layer2)
        return stem, layer1, layer2, layer3


class _ProjectionLogits(nn.Module):
    def __init__(self, source: Path, category: str) -> None:
        super().__init__()
        self.net = _projection_model(source, category)

    def forward(self, packed: Tensor) -> Tensor:
        # Keeping the leading batch axis makes the standard fixed-tail export
        # dispatch usable for this otherwise multi-input author projection.
        parts = packed.split(_PROJECTION_WIDTHS, dim=1)
        inputs = [part.reshape(packed.size(0), *shape).contiguous()
                  for part, shape in zip(parts, _PROJECTION_SHAPES, strict=True)]
        return self.net(*inputs)[0]


@TRANSFORMS.register_module()
class MemSegAuthorDeployInput:
    """Apply the exact accepted published input and mask transforms."""

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            row["ori_shape"] = (image.height, image.width)
            x = TF.to_tensor(image.resize((_SIZE, _SIZE)).convert("RGB"))
        row["img"] = TF.normalize(x, [.485, .456, .406], [.229, .224, .225])
        row["img_shape"] = (_SIZE, _SIZE)
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as mask:
                row["gt_mask"] = TF.to_tensor(mask.convert("L").resize((_SIZE, _SIZE)))
        else:
            row["gt_mask"] = torch.zeros(1, _SIZE, _SIZE)
        return row


@MODELS.register_module()
class MemSegAuthorDeployDetector(BaseModel):
    """Keep the fitted-memory lookup and scoring on the host around two graphs."""

    def __init__(self, source_model: str, memory_bank: str, memory_sha256: str, category: str) -> None:
        super().__init__()
        self.category = category
        self.memory_features = _MemoryFeatures()
        self.projection = _ProjectionLogits(Path(source_model), category)
        self.pool = nn.AvgPool2d(3, 1, 1)
        self.memory_count = {"screw": 120, "toothbrush": 10}.get(category, 30)
        memory = Path(memory_bank)
        if file_sha256(memory) != memory_sha256:
            raise ValueError("MemSeg fitted memory differs from the bound release.")
        with memory.open("rb") as stream:
            bank = _BankUnpickler(stream).load()
        for layer, shape in enumerate(_MEMORY_SHAPES, 1):
            features = bank[f"layer{layer}"]
            if (not isinstance(features, Tensor) or features.ndim != 4
                    or features.shape[0] < self.memory_count or tuple(features.shape[1:]) != shape
                    or not torch.isfinite(features).all()):
                raise ValueError(f"Invalid MemSeg fitted memory for layer {layer}.")
            self.register_buffer(f"memory_{layer}", features[:self.memory_count], persistent=False)

    @staticmethod
    def _difference(features: Tensor, bank: Tensor) -> Tensor:
        maps = []
        for feature in features:
            delta = [torch.pow(reference - feature, 2)**.5 for reference in bank]
            nearest = torch.argmin(torch.tensor([diff.sum() for diff in delta]))
            maps.append(delta[int(nearest)])
        return torch.stack(maps)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training:
            raise ValueError("The released MemSeg adapter is inference-only.")
        if not data_samples or any(sample.cls_name != self.category for sample in data_samples):
            raise ValueError("MemSeg inputs must match the fitted memory category.")
        x = torch.stack(inputs) if isinstance(inputs, list) else inputs
        stem, *features = self.memory_features(x)
        original_scale = 1 if self.category in ("cable", "transistor") else 100
        distance_scale = 1000 if self.category == "transistor" else 100
        originals = [value * original_scale for value in features]
        differences = [
            self._difference(self.pool(value), getattr(self, f"memory_{layer}")) * distance_scale
            for layer, value in enumerate(features, 1)
        ]
        packed = torch.cat([value.flatten(1) for value in (x, *originals, *differences, stem)], dim=1)
        probability = self.projection(packed).cpu().softmax(dim=1)[:, 1]
        for y, sample in zip(probability, data_samples, strict=True):
            values = y.numpy()
            sample.pred_anomaly_map = y[None]
            sample.pred_score = float(np.sort(values.ravel())[-100:].mean())
            sample.pred_max_score = float(values.max())
        return data_samples
