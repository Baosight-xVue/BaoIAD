"""Deployment adapter for the pinned INP-Former multiclass release."""

from __future__ import annotations

import ast
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path

from mmengine.model import BaseModel
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T

from baoiad.deploy.bundle import file_sha256
from baoiad.deploy.foundad_author_runtime import _pinned_import_directory
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS

_SOURCE_COMMIT = "17d265381d9b323a2ef6e05aab0665a85edebe84"
_SOURCE_MANIFEST_SHA = "87649040ebdb63b710bbd1dcfdcea0623b52e42ac462aaae18756b6d480aafd6"
_CROP = 392
_RESIZE = 448
_MAP_SIZE = 256


def _verified_source(root: Path) -> None:
    manifest = root / "AUTHOR_SOURCE_MANIFEST.json"
    if file_sha256(manifest) != _SOURCE_MANIFEST_SHA:
        raise ValueError("INP-Former source manifest differs from the accepted release.")
    source = json.loads(manifest.read_bytes())
    if source["commit"] != _SOURCE_COMMIT:
        raise ValueError("INP-Former source revision differs from the accepted release.")
    for entry in source["files"]:
        relative = Path(entry["path"])
        if relative.suffix == ".py":
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or file_sha256(path) != entry["sha256"]:
                raise ValueError(f"INP-Former source file differs: {relative}")


def _author_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import the accepted INP-Former module {path}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _author_scores(root: Path):
    # Import only the two pure Torch functions. The source module also imports
    # the optional CUDA ADEval metric, which runs outside deployment inference.
    src = root / "utils.py"
    names = {"cal_anomaly_maps", "get_gaussian_kernel"}
    functions = [
        node for node in ast.parse(src.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in functions} != names:
        raise ValueError("The author INP-Former scoring functions are missing.")
    symbols = {"torch": torch, "F": F, "math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(src), "exec"), symbols)
    return symbols["cal_anomaly_maps"], symbols["get_gaussian_kernel"]


def _build_author_model(root: Path) -> nn.Module:
    model_class = _author_module("_bao_inpformer_uad", root / "models/uad.py").INP_Former
    transformer = _author_module("_bao_inpformer_vit", root / "models/vision_transformer.py")
    with _pinned_import_directory("dinov2", root):
        from dinov2.models.vision_transformer import vit_base

        encoder = vit_base(
            patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
            num_register_tokens=4, interpolate_antialias=False, interpolate_offset=0.1,
        )
    blocks = dict(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True,
                  norm_layer=partial(nn.LayerNorm, eps=1e-8))
    return model_class(
        encoder=encoder,
        bottleneck=nn.ModuleList([transformer.Mlp(768, 3072, 768, drop=0.)]),
        aggregation=nn.ModuleList([transformer.Aggregation_Block(**blocks)]),
        decoder=nn.ModuleList(transformer.Prototype_Block(**blocks) for _ in range(8)),
        target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
        remove_class_token=True,
        fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        prototype_token=nn.ParameterList([nn.Parameter(torch.randn(6, 768))]),
    )


class _AuthorGraph(nn.Module):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, images: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        encoded, decoded, _ = self.core(images)
        return encoded, decoded


@TRANSFORMS.register_module()
class InpformerAuthorDeployInput:
    """Match the released PIL RGB and original mask preprocessing order."""

    def __init__(self) -> None:
        self.image_transform = T.Compose([
            T.Resize((_RESIZE, _RESIZE)),
            T.ToTensor(),
            T.CenterCrop(_CROP),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.mask_transform = T.Compose([
            T.Resize((_RESIZE, _RESIZE)),
            T.CenterCrop(_CROP),
            T.ToTensor(),
        ])

    def __call__(self, row: dict) -> dict:
        with Image.open(row["img_path"]) as opened:
            width, height = opened.size
            row["img"] = self.image_transform(opened.convert("RGB"))
        row["img_shape"] = (_CROP, _CROP)
        row["ori_shape"] = (height, width)
        mask_path = row.get("gt_mask_path")
        if mask_path:
            with Image.open(mask_path) as opened:
                mask = self.mask_transform(opened)
            mask = F.interpolate(mask.unsqueeze(0), size=_MAP_SIZE, mode="nearest")[0]
            row["gt_mask"] = (mask > 0.5).to(mask.dtype).amax(dim=0, keepdim=True)
        elif row.get("gt_label", 0) == 0:
            row["gt_mask"] = torch.zeros((1, _MAP_SIZE, _MAP_SIZE))
        else:
            raise ValueError("A labeled INP-Former anomaly requires its source mask.")
        return row


@MODELS.register_module()
class InpformerAuthorDeployDetector(BaseModel):
    """Package the shared author graph and retain released native map scoring."""

    def __init__(self, author_source: str, data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        source = Path(author_source).resolve(strict=True)
        _verified_source(source)
        self.network = _AuthorGraph(_build_author_model(source))
        self.anomaly_maps, gaussian = _author_scores(source)
        self.register_buffer("gaussian_weight", gaussian(kernel_size=5, sigma=4).weight.detach(),
                             persistent=False)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        if mode != "predict" or self.training:
            raise ValueError("The released INP-Former adapter is evaluation-only.")
        if isinstance(inputs, list):
            inputs = torch.stack(inputs)
        encoded, decoded = self.network(inputs)
        maps, _ = self.anomaly_maps(encoded, decoded, inputs.shape[-1])
        maps = F.interpolate(maps, size=_MAP_SIZE, mode="bilinear", align_corners=False)
        maps = F.conv2d(maps, self.gaussian_weight, padding=2)
        flattened = maps.flatten(1)
        scores = torch.sort(flattened, dim=1, descending=True)[0][:, :int(_MAP_SIZE**2 * 0.01)]
        return build_predict_results(data_samples, scores.mean(dim=1), maps)
