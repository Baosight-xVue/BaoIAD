"""Deploy the pinned RD++ author MVTec category release."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from threading import RLock
from types import ModuleType

import cv2
from mmengine.model import BaseModel
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T

from baoiad.registry import MODELS, TRANSFORMS

_SIZE = 256
_COMMIT = "7f2ceb7c87e602617b8600e1a498f7ef7f5247d6"
_MANIFEST_SHA256 = "60d6922e8471ee30905a71e01a58444e73a4d086b1109435a7591203c493415b"
_IMPORT_LOCK = RLock()


def _checked_source(root: Path, name: str, files: dict) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"RD++ author code escapes its root: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != files[name]["sha256"]:
        raise ValueError(f"RD++ author source changed: {path}")
    return path


def _source_module(path: Path, name: str) -> ModuleType:
    with _IMPORT_LOCK:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load pinned RD++ module: {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        return sys.modules[name]


def _inference_definitions(path: Path, names: set[str], namespace: dict) -> dict:
    """Load only verified inference definitions, without the training-only imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = [node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError(f"RD++ author inference definitions changed: {path}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@TRANSFORMS.register_module()
class RDPPAuthorDeployInput:
    """Apply the author's OpenCV RGB path and original mask threshold."""

    def __init__(self) -> None:
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
        self.mask_transform = T.Compose([T.Resize((_SIZE, _SIZE)), T.ToTensor()])

    def __call__(self, row: dict) -> dict:
        image = cv2.imread(row["img_path"])
        if image is None:
            raise ValueError(f"Could not open RD++ image: {row['img_path']}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb / 255., (_SIZE, _SIZE))
        normalized = (resized - self.mean) / self.std
        row["img"] = torch.from_numpy(normalized.transpose(2, 0, 1)).float()
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as mask:
                mask_tensor = self.mask_transform(mask)
        else:
            if row.get("gt_label", 0) != 0:
                raise ValueError("A labeled RD++ anomaly requires its original mask.")
            mask_tensor = torch.zeros((1, _SIZE, _SIZE))
        row["gt_mask"] = (mask_tensor > 0.5).to(torch.int64)
        return row


@MODELS.register_module()
class RDPPAuthorDeployDetector(BaseModel):
    """Restore the author teacher, projection, bottleneck and decoder."""

    def __init__(self, source_root: str, source_manifest: str, category: str,
                 data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        if not category:
            raise ValueError("RD++ needs the category of its release checkpoint.")
        author_root = Path(source_root).resolve(strict=True)
        manifest_bytes = Path(source_manifest).read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != _MANIFEST_SHA256:
            raise ValueError("RD++ author source manifest changed.")
        manifest = json.loads(manifest_bytes)
        if manifest["commit"] != _COMMIT:
            raise ValueError("RD++ author source revision changed.")
        files = manifest["code_files"]

        resnet = _checked_source(author_root, "model/resnet.py", files)
        decoder = _checked_source(author_root, "model/de_resnet.py", files)
        proj = _checked_source(author_root, "utils/utils_train.py", files)
        scoring = _checked_source(author_root, "utils/utils_test.py", files)
        teacher_module = _source_module(resnet, "_baoiad_rdpp_7f2ceb7_resnet")
        decoder_module = _source_module(decoder, "_baoiad_rdpp_7f2ceb7_de_resnet")
        proj_module = _inference_definitions(
            proj, {"ProjLayer", "MultiProjectionLayer"},
            {"__name__": "_baoiad_rdpp_7f2ceb7_projection", "torch": torch, "nn": nn},
        )
        self.encoder, self.bn = teacher_module.wide_resnet50_2(pretrained=False)
        self.proj = proj_module["MultiProjectionLayer"](base=64)
        self.decoder = decoder_module.de_wide_resnet50_2(pretrained=False)
        self.category = category
        self._calculate_map = _inference_definitions(
            scoring, {"cal_anomaly_map"}, {"torch": torch, "F": F, "np": np},
        )["cal_anomaly_map"]

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or data_samples is None or len(data_samples) != 1:
            raise ValueError("The author RD++ release scores one image at a time.")
        sample = data_samples[0]
        if sample.cls_name != self.category:
            raise ValueError("The RD++ category must match the release checkpoint.")
        if not isinstance(inputs, Tensor):
            inputs = torch.stack(inputs)
        if inputs.shape != (1, 3, _SIZE, _SIZE):
            raise ValueError("RD++ author evaluation expects one 256 × 256 RGB input.")
        features = self.encoder(inputs)
        outputs = self.decoder(self.bn(self.proj(features)))
        raw, _ = self._calculate_map(features, outputs, _SIZE, amap_mode="a")
        anomaly = gaussian_filter(raw, sigma=4)
        sample.pred_anomaly_map = torch.from_numpy(anomaly)
        sample.pred_score = float(np.max(anomaly))
        sample.gt_label = int(sample.gt_mask.max())
        return [sample]
