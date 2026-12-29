"""Portable SuperADD public MVTec AD 2 release with original category banks."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
import sys
from threading import RLock
from types import ModuleType

import cv2
from mmengine.model import BaseModel
import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torchvision import transforms as T

from baoiad.deploy.bundle import file_sha256
from baoiad.registry import MODELS, TRANSFORMS


AUTHOR_COMMIT = "44cf25144442fbbc1334ea59d1632327a4376d1a"
DINO_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
SCOPE_SHA256 = "8e5bc1d83603e3192223dc34bc88286288e1a56dfd80cbfdc45304fd0d2ff652"
CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")
TILE_PROFILES = (3, 6, 12, 14)
LAYERS = (7, 15, 23, 31)
_LOCK = RLock()


def _verified(root: Path, record: dict) -> dict:
    root = root.resolve(strict=True)
    manifest = root / "AUTHOR_SOURCE_MANIFEST.json"
    if file_sha256(manifest) != record["sha256"]:
        raise ValueError(f"SuperADD source manifest changed: {manifest}")
    doc = json.loads(manifest.read_bytes())
    for row in doc["files"]:
        source = (root / row["path"]).resolve(strict=True)
        if not source.is_relative_to(root) or file_sha256(source) != row["sha256"]:
            raise ValueError(f"SuperADD source file changed: {source}")
    return doc


@contextmanager
def _author_imports(author: Path, dino: Path):
    """Resolve the pinned author packages without leaking their absolute imports."""
    package = "industrial"

    def belongs(name):
        return name.split(".", 1)[0] in (package, "dinov3")

    with _LOCK:
        previous = {name: obj for name, obj in sys.modules.copy().items() if belongs(name)}
        for name in previous:
            del sys.modules[name]
        old_path = sys.path.copy()
        old_bytecode = sys.dont_write_bytecode
        sys.path.insert(0, str(dino))
        sys.dont_write_bytecode = True
        namespace = ModuleType(package)
        namespace.__spec__ = ModuleSpec(package, loader=None, is_package=True)
        namespace.__path__ = [str(author / "tracks/industrial/src/industrial"), str(author / "utils/industrial")]
        namespace.__spec__.submodule_search_locations = namespace.__path__
        sys.modules[package] = namespace
        try:
            yield importlib.import_module("industrial.model"), importlib.import_module("dinov3.hub.backbones")
        finally:
            sys.path[:] = old_path
            sys.dont_write_bytecode = old_bytecode
            for name in tuple(sys.modules):
                if belongs(name):
                    del sys.modules[name]
            sys.modules.update(previous)


class _DinoTiles(nn.Module):
    def __init__(self, dino: nn.Module) -> None:
        super().__init__()
        self.dino = dino

    def forward(self, tiles: Tensor):
        with torch.inference_mode():
            return self.dino.get_intermediate_layers(tiles, n=LAYERS, norm=False)


@TRANSFORMS.register_module()
class SuperADDAuthorDeployInput:
    """Apply the original public dataset image and mask transforms."""

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as image:
            tensor = T.functional.to_tensor(image.convert("RGB"))
        row["img"] = tensor
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as mask:
                resized = T.functional.resize(mask.convert("L"), list(tensor.shape[-2:]),
                                              interpolation=T.InterpolationMode.NEAREST)
                row["gt_mask"] = (T.functional.to_tensor(resized) > 0.5).float()
        elif row.get("gt_label", 0):
            raise ValueError("The SuperADD anomaly comparison requires the original GT mask.")
        return row


@MODELS.register_module()
class SuperADDAuthorDeployDetector(BaseModel):
    """Share the frozen author encoder while isolating eight original task states."""

    def __init__(self, source_root: str, dinov3_root: str, scope: str,
                 banks: dict, settings: dict, data_preprocessor: dict | None = None,
                 scope_sha256: str = SCOPE_SHA256) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        issue = Path(scope)
        if file_sha256(issue) != scope_sha256:
            raise ValueError("SuperADD release deployment scope changed.")
        frozen = json.loads(issue.read_bytes())
        if set(banks) != set(settings) or set(banks) != set(CATEGORIES):
            raise ValueError("SuperADD deployment requires all eight released category banks and settings.")
        self.cases = frozen["cases"]
        self.banks = {name: Path(path) for name, path in banks.items()}
        self.settings = {name: Path(path) for name, path in settings.items()}
        author_root = Path(source_root).resolve(strict=True)
        dino_root = Path(dinov3_root).resolve(strict=True)
        if _verified(author_root, frozen["source_state"]["author"]["manifest"])["commit"] != AUTHOR_COMMIT:
            raise ValueError("Wrong SuperADD author revision.")
        if _verified(dino_root, frozen["source_state"]["dinov3"]["manifest"])["commit"] != DINO_COMMIT:
            raise ValueError("Wrong SuperADD DINOv3 revision.")
        with _author_imports(author_root, dino_root) as (author, backbones):
            self.author = author
            encoder = backbones.dinov3_vith16plus(pretrained=False).eval()
        for size in TILE_PROFILES:
            self.add_module(f"encoder_{size}", _DinoTiles(encoder))
        self._active = None

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "cls_token" in state_dict and "patch_embed.proj.weight" in state_dict:
            # Published state is a bare DINOv3 state dict. The four graph
            # wrappers share that exact state before exporter snapshots.
            return self.encoder_3.dino.load_state_dict(state_dict, strict=True, assign=assign)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _encode(self, tiles: Tensor):
        batch, _, height, width = tiles.shape
        if batch not in TILE_PROFILES or (height, width) != (640, 640) or tiles.requires_grad:
            raise ValueError("Expected original detached AD 2 tiles of size [3/6/12/14,3,640,640].")
        return self.get_submodule(f"encoder_{batch}")(tiles)

    def _load_category(self, category: str, device: torch.device):
        if self._active is not None and self._active[:2] == (category, device):
            return self._active[2]
        self._active = None
        if category not in self.cases:
            raise ValueError(f"Missing a published SuperADD bank for category {category!r}.")
        frozen = self.cases[category]["state"]
        weight, settings = self.banks[category], self.settings[category]
        if file_sha256(weight) != frozen["bank"]["sha256"] or file_sha256(settings) != frozen["settings"]["sha256"]:
            raise ValueError(f"SuperADD fitted state changed for {category}.")
        source = self.author
        doc = json.loads(settings.read_bytes())
        config = doc["constructor"]
        detector = source.SuperADD.__new__(source.SuperADD)
        detector.device = str(device)
        detector.layers = config["layers"]
        detector.preprocessing = source.PreProcessing(str(device), config["resize_factor"], (1., 1.))
        detector.patch_exec = source.PatchedExecution(config["patch_size"], config["patch_overlap"], 16)
        detector.backbone = self._encode
        detector.evaluation_downscale = config["evaluation_downscale"]
        detector.postprocessing = source.PostProcessing(config["closing_radius"], config["closing_angles"],
                                                        config["closing_lower_threshold"], config["binary_erosion"])
        detector.threshold = doc["trained"]["threshold"]
        with np.load(weight, allow_pickle=False) as archive:
            if set(archive.files) != {str(layer) for layer in LAYERS}:
                raise ValueError(f"Wrong SuperADD bank layer keys for {category}.")
            detector.prototype_embeddings = {
                layer: torch.from_numpy(archive[str(layer)]).to(device) for layer in LAYERS
            }
        self._active = (category, device, detector)
        return detector

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode="predict"):
        if mode != "predict" or self.training or data_samples is None or len(data_samples) != 1:
            raise ValueError("The SuperADD release predicts one original image at a time.")
        sample, = data_samples
        image, = inputs
        if not isinstance(image, Tensor) or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Expected SuperADD CHW RGB image.")
        detector = self._load_category(sample.cls_name, image.device)
        raw, binary = detector.predict(image)
        if raw.dtype != np.float32 or binary.dtype != np.uint8 or raw.shape != binary.shape:
            raise RuntimeError("Unexpected author SuperADD prediction dtype or geometry.")
        sample.pred_anomaly_map = torch.from_numpy(raw).unsqueeze(0)
        sample.pred_anomaly_map_source_float16 = torch.from_numpy(raw.astype(np.float16)).unsqueeze(0)
        sample.pred_anomaly_map_binary = torch.from_numpy(binary).unsqueeze(0)
        if hasattr(sample, "gt_mask"):
            mask = sample.gt_mask.detach().cpu().numpy().astype(np.uint8)[0]
            gt = cv2.resize(mask, binary.shape[::-1], interpolation=cv2.INTER_LINEAR)
        else:
            gt = np.zeros_like(binary)
        sample.gt_mask = torch.from_numpy(gt)
        return data_samples
