"""Portable inference for the two published unified UniAD MVTec AD states."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
import json
import logging
from pathlib import Path
import sys
from threading import RLock
from types import MethodType, ModuleType

import cv2
from mmengine.config import ConfigDict
from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T
import yaml

from baoiad.registry import MODELS, TRANSFORMS


AUTHOR_COMMIT = "a5b9d9d20c2aae680fa00fe5088616b611e05f3c"
SOURCE_MANIFEST_SHA256 = "aa54b2845e53f1ee87614f1fc3038ef888414b209e3f4fc0b719b093bf4da178"
AUTHOR_PROFILES = {"slurm8": (8,), "torch1": (8, 5)}
_CONFIG = "experiments/MVTec-AD/config.yaml"
_SIZE = 224
_IMPORT_LOCK = RLock()


def author_model_files(manifest: dict) -> dict:
    """Select the pinned model package, config, dependency and license files."""
    exact = {"LICENSE", "README.md", _CONFIG, "utils/__init__.py", "utils/misc_helper.py"}
    return {name: record for name, record in manifest["code_files"].items()
            if name in exact or (name.startswith("models/") and name.endswith(".py"))}


def _author_model_root(directory: str, source_manifest: str) -> Path:
    root = Path(directory).resolve(strict=True)
    manifest_bytes = Path(source_manifest).read_bytes()
    if sha256(manifest_bytes).hexdigest() != SOURCE_MANIFEST_SHA256:
        raise ValueError("UniAD author source manifest changed.")
    manifest = json.loads(manifest_bytes)
    if manifest["commit"] != AUTHOR_COMMIT:
        raise ValueError("UniAD author source revision changed.")
    files = author_model_files(manifest)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != files.keys():
        raise ValueError(f"Wrong UniAD author model package file set: {root}")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f"UniAD author model file escapes its package: {path}")
        if sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"UniAD author model file changed: {path}")
    return root


@contextmanager
def _author_imports(root: Path):
    """Resolve verified source's absolute package imports only during construction."""
    packages = ("models", "utils")

    def belongs(name):
        return name.split(".", 1)[0] in packages

    with _IMPORT_LOCK:
        previous = {name: module for name, module in sys.modules.copy().items() if belongs(name)}
        for name in previous:
            del sys.modules[name]
        logging_config = logging.basicConfig
        write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        for name in packages:
            namespace = ModuleType(name)
            namespace.__spec__ = ModuleSpec(name, loader=None, is_package=True)
            namespace.__path__ = [str(root / name)]
            namespace.__spec__.submodule_search_locations = namespace.__path__
            sys.modules[name] = namespace
        try:
            yield
        finally:
            for name in tuple(sys.modules):
                if belongs(name):
                    del sys.modules[name]
            sys.modules.update(previous)
            logging.basicConfig = logging_config
            sys.dont_write_bytecode = write_bytecode


def author_neighbor_mask(feature_size, neighbor_size) -> Tensor:
    """Keep the exact row-major 7 × 7 neighborhood exclusion of the author mask."""
    height, width = feature_size
    rows = torch.arange(height).repeat_interleave(width)
    cols = torch.arange(width).repeat(height)
    outside = ((rows[:, None] - rows).abs() > neighbor_size[0] // 2
               ) | ((cols[:, None] - cols).abs() > neighbor_size[1] // 2)
    return torch.zeros(outside.shape, dtype=torch.float32).masked_fill(~outside, float("-inf"))


def _read_author_mask(self, feature_size, neighbor_size):
    return self.deployment_neighbor_mask


class _UniADAuthorGraph(nn.Module):
    """Run the original EfficientNet-B4, MFCN and UniAD reconstructor."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        with _author_imports(root):
            model_helper = import_module("models.model_helper")
            misc = import_module("utils.misc_helper")
            config = misc.update_config(ConfigDict(yaml.safe_load((root / _CONFIG).read_text())))
            config.net[0].kwargs.pretrained = False
            # Reconstruction dumps are an optional diagnostic side effect.
            config.net[2].kwargs.save_recon = None
            source = model_helper.ModelHelper(config.net)
        self.backbone = source.backbone
        self.neck = source.neck
        self.reconstruction = source.reconstruction
        transformer = self.reconstruction.transformer
        neighbor_size = transformer.neighbor_mask.neighbor_size
        transformer.register_buffer(
            "deployment_neighbor_mask",
            author_neighbor_mask(transformer.feature_size, neighbor_size),
            persistent=False,
        )
        transformer.generate_mask = MethodType(_read_author_mask, transformer)

    def forward(self, images: Tensor) -> Tensor:
        features = self.backbone({"image": images})
        aligned = self.neck(features)
        return self.reconstruction(aligned)["pred"]


@TRANSFORMS.register_module()
class UniADAuthorDeployInput:
    """Decode images and masks with the accepted original MVTec input contract."""

    def __init__(self) -> None:
        self.image_transform = T.Compose([
            T.Resize((_SIZE, _SIZE), T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.mask_transform = T.Compose([
            T.Resize((_SIZE, _SIZE), T.InterpolationMode.NEAREST), T.ToTensor(),
        ])

    def __call__(self, row: dict) -> dict:
        image = cv2.imread(row["img_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode UniAD image: {row['img_path']}")
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        row["img"] = self.image_transform(rgb)
        mask_path = row.get("gt_mask_path")
        if mask_path:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not decode UniAD mask: {mask_path}")
            raw_mask = Image.fromarray(mask)
        else:
            raw_mask = Image.new("L", rgb.size, color=255 if row.get("gt_label", 0) else 0)
        row["gt_mask"] = self.mask_transform(raw_mask)
        return row


@MODELS.register_module()
class UniADAuthorDeployDetector(BaseModel):
    """Restore a published task checkpoint and preserve both original image scores."""

    def __init__(self, source_root: str, source_manifest: str, branch: str,
                 data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        if branch not in AUTHOR_PROFILES:
            raise ValueError(f"Unknown UniAD author MVTec branch: {branch!r}")
        self.branch = branch
        self.network = _UniADAuthorGraph(_author_model_root(source_root, source_manifest))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if len(state_dict) == 838 and all(key.startswith("module.") for key in state_dict):
            published_state = {key.removeprefix("module."): value for key, value in state_dict.items()}
            return self.network.load_state_dict(published_state, strict=True, assign=assign)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training or not data_samples:
            raise ValueError("UniAD author deployment is an evaluation-only predictor.")
        if not isinstance(inputs, Tensor):
            inputs = torch.stack(inputs)
        if inputs.shape != (len(data_samples), 3, _SIZE, _SIZE):
            raise ValueError("UniAD author inference expects [N, 3, 224, 224] RGB tensors.")
        if len(data_samples) not in AUTHOR_PROFILES[self.branch]:
            raise ValueError(f"UniAD {self.branch} expects original batch sizes {AUTHOR_PROFILES[self.branch]}.")
        pred = self.network(inputs)
        maps = pred.detach().cpu().numpy()[:, 0]
        std = maps.reshape(len(data_samples), -1).std(axis=1)
        scores = F.avg_pool2d(pred, (16, 16), stride=1).flatten(1).amax(1).tolist()
        for index, sample in enumerate(data_samples):
            sample.pred_anomaly_map = torch.from_numpy(maps[index])
            sample.pred_score = scores[index]
            sample.pred_score_std = float(std[index])
        return data_samples
