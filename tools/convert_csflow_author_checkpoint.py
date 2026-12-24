"""Convert a verified CS-Flow 768px author graph into a BaoIAD checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope

from baoiad import register_all_modules
from baoiad.checkpoint import load_checkpoint
from baoiad.datasets.anomalib14_fewshot import file_sha256
from baoiad.registry import MODELS

AUTHOR_COMMIT = '88a13b8b3c6eeb1e9bfdcef453adb552fb476cd3'
BACKBONE_SHA256 = 'b641769706a245cea68d309c3d35a864b6317e686e315fe79ed3d81e78c6f51c'
SOURCE_SHA256 = {
    'config.py': '9d48142e4dd331657d22396f7db46751b59d903f8e3605866151ab5b2749db9f',
    'freia_funcs.py': 'cea2199e3200ffe76ca367bfb91fbd9044abe74c38e6c95078496248713dff97',
    'model.py': '42ab84b54d87142d5267b81750e33f9152d8e0acddae2bef0f210dc369da6f31',
    'utils.py': '71d096841a909480cb1505a2115680f87eb522cb3f58d880ed751e6c682d0cee',
}


def load_author_flow(checkpoint: Path, expected_sha256: str, source: Path, *, trusted: bool):
    """Bind the native pickle and its module definitions before trusted loading."""
    if not trusted:
        raise ValueError('Verified legacy author checkpoints require --trusted-checkpoint.')
    if file_sha256(checkpoint) != expected_sha256.lower():
        raise ValueError(f'CS-Flow checkpoint SHA-256 mismatch: {checkpoint}.')
    source = source.resolve()
    for filename, digest in SOURCE_SHA256.items():
        path = source / filename
        if file_sha256(path) != digest:
            raise ValueError(f'Pinned CS-Flow author source mismatch: {path}.')
        loaded = sys.modules.get(path.stem)
        if loaded is not None and Path(getattr(loaded, '__file__', '') or '.').resolve() != path:
            raise RuntimeError(f'Python module {path.stem!r} already comes from another source.')
    sys.path.insert(0, str(source))
    try:
        flow = load_checkpoint(checkpoint, map_location='cpu', trusted=True)
    finally:
        sys.path.pop(0)
    if not isinstance(flow, torch.nn.Module) or not hasattr(flow, 'module_list'):
        raise TypeError('Expected an original CS-Flow graph checkpoint.')
    return flow.eval()


def import_author_flow(detector: torch.nn.Module, author_flow: torch.nn.Module) -> int:
    """Load trained coupling tensors and verify the graph's fixed permutations."""
    original = [layer for layer in author_flow.module_list
                if hasattr(layer, 'perm') or hasattr(layer, 's1')]
    received = detector.core.graph.graph.module_list
    copied = 0
    for author_layer, bao_layer in zip(original, received, strict=True):
        if hasattr(author_layer, 'perm'):
            for field in ('perm', 'perm_inv'):
                if not all(torch.equal(a, b) for a, b in zip(
                    getattr(author_layer, field), getattr(bao_layer, field), strict=True,
                )):
                    raise ValueError(f'CS-Flow author {field} does not match the target graph.')
        else:
            for original_name, target_name in (
                ('s1', 'cross_convolution1'), ('s2', 'cross_convolution2'),
            ):
                state = getattr(author_layer, original_name).state_dict()
                target = getattr(bao_layer, target_name)
                target.load_state_dict(state, strict=True)
                for key, tensor in target.state_dict().items():
                    if tensor.dtype != state[key].dtype or not torch.equal(tensor, state[key]):
                        raise ValueError(f'CS-Flow tensor {target_name}.{key} changed during import.')
                copied += len(state)
    if copied != len(author_flow.state_dict()):
        raise ValueError('The import did not account for all tensors in the author graph.')
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--author-source', type=Path, required=True)
    parser.add_argument('--backbone-weights', type=Path, required=True)
    parser.add_argument('--category', required=True)
    parser.add_argument('--trusted-checkpoint', action='store_true')
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)
    if file_sha256(args.backbone_weights) != BACKBONE_SHA256:
        raise ValueError('The CS-Flow author EfficientNet-B5 weight SHA-256 does not match.')
    flow = load_author_flow(
        args.checkpoint, args.source_sha256, args.author_source, trusted=args.trusted_checkpoint,
    )

    register_all_modules()
    cfg = Config.fromfile(ROOT / 'configs/anomalib14/csflow_author_768.py')
    init_default_scope(cfg.default_scope)
    cfg.model.author_backbone_weights = str(args.backbone_weights)
    detector = MODELS.build(cfg.model).eval()
    import_author_flow(detector, flow)
    with args.output.open('xb') as output:
        torch.save(dict(state_dict=detector.state_dict(), meta=dict(
            source_checkpoint_sha256=args.source_sha256.lower(),
            backbone_sha256=BACKBONE_SHA256,
            author_commit=AUTHOR_COMMIT,
            author_permutations=True,
            category=args.category,
        )), output)


if __name__ == '__main__':
    main()
