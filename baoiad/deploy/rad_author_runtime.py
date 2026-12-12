"""Export the frozen RAD encoder and retain the accepted shared-bank host."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
from threading import RLock

from mmengine.model import BaseModel
import torch
from torch import Tensor, nn

from baoiad.checkpoint import load_checkpoint
from baoiad.deploy.bundle import file_sha256
from baoiad.models.detectors.rad_author import RADAuthorDetector, _verified_bank
from baoiad.registry import MODELS


RELEASE = "f6b6a1c5408f66d13120192372665657b1247864"
SCOPE_SHA256 = "266b7e176091ec2a650ef533d80515804e30b5d2115c3dc5f1381af99d0f3666"
LAYERS = (3, 6, 9, 11)
PROFILES = (8, 7, 6, 5, 4, 3, 2)
_SOURCE_NAMES = {"dinov3", "rad_bank", "rad_evaluation", "rad_metrics", "rad_retrieval", "rad_resources"}
_IMPORT_LOCK = RLock()


def _reader_source(root: Path, expected_sha: str) -> None:
    manifest = root / "AUTHOR_SOURCE_MANIFEST.json"
    if file_sha256(manifest) != expected_sha:
        raise ValueError("RAD source manifest differs from the accepted release.")
    data = json.loads(manifest.read_bytes())
    if data["commit"] != RELEASE:
        raise ValueError("Unexpected RAD author revision.")
    for item in data["files"]:
        path = (root / item["path"]).resolve(strict=True)
        if (not path.is_relative_to(root) or path.stat().st_size != item["bytes"]
                or file_sha256(path) != item["sha256"]):
            raise ValueError(f"RAD source file escaped its root or changed: {item['path']}")


@contextmanager
def _source_context(root: Path):
    """Resolve pinned imports for each native or converted bundle independently."""
    def belongs(name):
        return name.split(".", 1)[0] in _SOURCE_NAMES

    with _IMPORT_LOCK:
        previous_modules = {n: m for n, m in sys.modules.copy().items() if belongs(n)}
        for name in previous_modules:
            del sys.modules[name]
        previous_path = sys.path.copy()
        previous_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(root))
        try:
            yield
        finally:
            sys.path[:] = previous_path
            sys.dont_write_bytecode = previous_bytecode
            for name in tuple(sys.modules):
                if belongs(name):
                    del sys.modules[name]
            sys.modules.update(previous_modules)


def _portable_bank(directory: Path, receipt: Path, scope: dict) -> Path:
    bank = scope["bank"]
    if file_sha256(receipt) != bank["integrity"]["sha256"]:
        raise ValueError("RAD bank integrity receipt differs from the accepted state.")
    if directory == Path(bank["manifest"]["path"]).parent:
        # The existing author receipt binds original device/inode/size/mtime.
        # Standard export rehashes all bank files before release copying.
        return _verified_bank(directory, receipt, bank["integrity"]["sha256"])
    if {p.name for p in directory.iterdir()} != set(bank["files"]):
        raise ValueError("Packaged RAD bank file inventory changed.")
    for name, item in bank["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Invalid packaged RAD bank asset: {path}")
        if file_sha256(path) != item["sha256"]:
            raise ValueError(f"Packaged RAD bank asset changed: {path}")
    return directory


class _RADFeatures(nn.Module):
    """The author scorer calls the same extraction API on a graph-visible module."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, images: Tensor):
        return self.network.get_intermediate_layers(
            images, n=LAYERS, return_class_token=True, reshape=False, norm=True,
        )

    def get_intermediate_layers(self, images, *, n, return_class_token, reshape, norm):
        if tuple(n) != LAYERS or (return_class_token, reshape, norm) != (True, False, True):
            raise ValueError("RAD graph expects the published layer and token settings.")
        return self(images)


@MODELS.register_module()
class RADAuthorDeployDetector(RADAuthorDetector):
    """Use the existing author host path with a relocatable, streaming bank."""

    def __init__(self, author_source: str, encoder_weights: str,
                 bank_path: str, bank_receipt: str, scope: str) -> None:
        # The parent accepts only original bank inodes; this portable variant
        # verifies copied bytes, then reuses the parent's complete forward.
        BaseModel.__init__(self)
        scope_path = Path(scope)
        if file_sha256(scope_path) != SCOPE_SHA256:
            raise ValueError("RAD deployment scope differs from the accepted shared-bank scope.")
        frozen = json.loads(scope_path.read_bytes())
        self.encoder_weights = Path(encoder_weights)
        if file_sha256(self.encoder_weights) != frozen["weight"]["sha256"]:
            raise ValueError("RAD requires the original DINOv3 ViT-B/16 weight.")
        directory = _portable_bank(Path(bank_path).resolve(strict=True), Path(bank_receipt), frozen)
        source = Path(author_source).resolve(strict=True)
        _reader_source(source, frozen["source"]["sha256"])
        with _source_context(source):
            bank_module = import_module("rad_bank")
            ops = import_module("rad_evaluation")
            encoder = import_module("dinov3.hub.backbones").load_dinov3_model("dinov3_vitb16")
            self._retriever = ops.ChunkedRetriever
            self._bank = bank_module.BankReader(directory, expected_provenance=dict(
                encoder=dict(name="dinov3_vitb16", checkpoint_sha256=frozen["weight"]["sha256"]),
                reference_count=3629, seed=1,
                preprocessing=dict(image_size=512, crop_size=448, resize="square",
                                   interpolation="bilinear",
                                   order=["Resize", "ToTensor", "CenterCrop", "Normalize"],
                                   mean=[.485, .456, .406], std=[.229, .224, .225]),
            ))
            self.register_buffer("smoothing", ops.gaussian_kernel("cpu"), persistent=False)
        if self._bank.n_samples != 3629 or tuple(self._bank.layers) != LAYERS:
            raise ValueError("RAD requires all four layers of the 3,629-row shared bank.")
        if self._bank.provenance.get("categories") != frozen["class_order"]:
            raise ValueError("The original RAD class order differs from the shared bank's provenance.")
        self.backbone = _RADFeatures(encoder.eval().requires_grad_(False))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        raw = state_dict
        if raw and all(name.startswith("backbone.network.") for name in raw):
            raw = {name.removeprefix("backbone.network."): tensor for name, tensor in raw.items()}
        published = load_checkpoint(self.encoder_weights, map_location="cpu", trusted=False)
        if raw.keys() != published.keys() or not all(
                raw[name].dtype == tensor.dtype and raw[name].shape == tensor.shape
                and torch.equal(raw[name].cpu(), tensor) for name, tensor in published.items()):
            raise ValueError("Supplied RAD checkpoint differs from the pinned encoder state.")
        return self.backbone.network.load_state_dict(raw, strict=True, assign=assign)
