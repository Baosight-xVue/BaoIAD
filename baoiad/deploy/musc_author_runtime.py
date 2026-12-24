"""Source-bound MuSc deployment with a visual graph and original host scoring."""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import Tensor, nn

from baoiad.deploy.bundle import file_sha256
from baoiad.models.detectors.musc_author import MuScAuthorDetector
from baoiad.registry import MODELS


SOURCE_SHA = '8f06947c4cd1ca9742654d7295518265be55a073d7e750d9bd7df706637b495f'
SOURCE_COMMIT = '72d58ad56c0cafa2b056bd0aa7676f9c21fccbc4'
OPENAI_SHA = '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
MODEL_NAME = 'ViT-L-14-336'
IMAGE_SIZE = 518
LAYERS = (6, 12, 18, 24)


def load_author_source(root: str | Path, manifest: str | Path) -> str:
    """Import the verified checkout under a private namespace."""
    root, manifest = Path(root).resolve(strict=True), Path(manifest).resolve(strict=True)
    if file_sha256(manifest) != SOURCE_SHA:
        raise ValueError('MuSc source manifest differs from the frozen author revision.')
    doc = json.loads(manifest.read_text())
    if doc['commit'] != SOURCE_COMMIT or doc['clip_sha256'] != OPENAI_SHA or len(doc['files']) != 113:
        raise ValueError('MuSc source manifest has the wrong commit or CLIP lineage.')
    for relative, proof in doc['files'].items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or file_sha256(path) != proof['sha256']:
            raise ValueError(f'Frozen MuSc source file differs: {relative}')
    import_id = '_bao_musc_author_' + sha256(str(root).encode()).hexdigest()[:24]
    if import_id not in sys.modules:
        package = ModuleType(import_id)
        package.__path__ = [str(root)]
        package.__package__ = import_id
        package.__spec__ = ModuleSpec(import_id, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[import_id] = package
    return import_id


def _source_clip(source: str):
    # The author exposes models/backbone before importing the embedded package.
    author_root = Path(sys.modules[source].__path__[0])
    backbone = str((author_root / 'models/backbone').resolve(strict=True))
    clip_root = Path(backbone) / 'open_clip'
    factory_name = f'{source}.models.backbone.open_clip.factory'
    model_name = f'{source}.models.backbone.open_clip.model'
    if factory_name in sys.modules and model_name in sys.modules:
        return sys.modules[factory_name], sys.modules[model_name]

    def is_clip(name):
        return name == 'open_clip' or name.startswith('open_clip.')

    previous = {name: value for name, value in sys.modules.copy().items() if is_clip(name)}
    previous_path = sys.path.copy()
    for name in previous:
        del sys.modules[name]
    sys.path.insert(0, backbone)
    try:
        factory, model = import_module(factory_name), import_module(model_name)
        for name in ('open_clip', 'open_clip.utils'):
            path = Path(sys.modules[name].__file__).resolve(strict=True)
            if not path.is_relative_to(clip_root):
                raise ImportError(f'MuSc resolved an unbound open_clip module: {path}')
        return factory, model
    finally:
        sys.path[:] = previous_path
        for name in list(sys.modules):
            if is_clip(name):
                del sys.modules[name]
        sys.modules.update(previous)


def build_visual(source: str) -> nn.Module:
    factory, author = _source_clip(source)
    cfg = factory.get_model_config(MODEL_NAME)
    if cfg['vision_cfg']['image_size'] != 336 or cfg['vision_cfg']['patch_size'] != 14:
        raise ValueError('MuSc source config lacks the expected OpenAI ViT-L/14 geometry.')
    cfg['vision_cfg']['image_size'] = IMAGE_SIZE
    return author._build_vision_tower(
        cfg['embed_dim'], cfg['vision_cfg'], quick_gelu=cfg.get('quick_gelu', False),
        cast_dtype=factory.get_cast_dtype('fp32'),
    )


def visual_release_state(source_root: Path, manifest: Path, weights: Path) -> dict:
    """Run the author's OpenAI loader and resize functions before strict export."""
    if file_sha256(weights) != OPENAI_SHA:
        raise ValueError('MuSc OpenAI ViT-L/14 archive differs from the released hash.')
    source = load_author_source(source_root, manifest)
    factory, author = _source_clip(source)
    original = factory.load_openai_model(str(weights), precision='fp32', device='cpu', jit=False)
    selected = {name: tensor for name, tensor in original.state_dict().items() if name.startswith('visual.')}
    visual = build_visual(source)
    author.resize_pos_embed(selected, SimpleNamespace(visual=visual))
    visual.load_state_dict({name.removeprefix('visual.'): tensor for name, tensor in selected.items()}, strict=True)
    return {f'backbone.visual_graph.visual.{name}': val for name, val in visual.state_dict().items()}


class MuScAuthorVisualGraph(nn.Module):
    """Export raw projected CLS and four patch-token tensors on one device."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual

    def forward(self, images: Tensor):
        if not images.is_cuda:
            raise ValueError('MuSc author visual graph requires CUDA FP16 autocast.')
        with torch.autocast('cuda', dtype=torch.float16, cache_enabled=False):
            cls, patches = self.visual(images.float(), list(LAYERS))
        return cls, patches


@MODELS.register_module()
class MuScAuthorVisualBackbone(nn.Module):
    def __init__(self, author_source_root: str, author_source_manifest: str):
        super().__init__()
        self.author_namespace = load_author_source(author_source_root, author_source_manifest)
        self.visual_graph = MuScAuthorVisualGraph(build_visual(self.author_namespace))
        self.visual_graph.requires_grad_(False)
        self.resolved_feature_layers = LAYERS
        self.width = 1024

    def encode_image(self, images: Tensor, out_layers: list[int]):
        if tuple(index + 1 for index in out_layers) != LAYERS:
            raise ValueError('MuSc deploy requires the original four CLIP feature layers.')
        cls, patches = self.visual_graph(images)
        cls /= cls.norm(dim=-1, keepdim=True)
        return cls, [tensor.cpu() for tensor in patches]


@MODELS.register_module()
class MuScAuthorDeployDetector(MuScAuthorDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._capturing_graph = False

    def _load_author_ops(self):
        namespace = self.backbone.author_namespace
        return tuple(getattr(import_module(f'{namespace}.models.modules._{name}'), name)
                     for name in ('LNAMD', 'MSM', 'RsCIN'))

    @contextmanager
    def deployment_graph_capture(self):
        """Permit short export-only visual calibration without scoring a subgroup."""
        if self._capturing_graph or self._pending_samples:
            raise RuntimeError('MuSc graph capture must start with a fresh group.')
        self._capturing_graph = True
        try:
            yield
        finally:
            self._capturing_graph = False
            self._pending_patch_tokens.clear()
            self._pending_cls_tokens.clear()
            self._pending_samples.clear()

    def score_all(self):
        if self._capturing_graph:
            return list(self._pending_samples)
        return super().score_all()
