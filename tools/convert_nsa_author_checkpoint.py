"""Convert the author's NSA ResNet-18 MVTec model archive for BaoIAD scoring."""
import argparse
import hashlib
from pathlib import Path

import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.models.detectors.nsa import NSAResNetEncDec


def convert_checkpoint(source: Path, output: Path) -> None:
    archive = load_checkpoint(source, map_location='cpu', trusted=False)
    if not isinstance(archive, dict):
        raise ValueError('NSA archive must contain an author model state dictionary.')
    wrapped = 'model_state_dict' in archive
    weights = archive['model_state_dict'] if wrapped else archive
    if not isinstance(weights, dict):
        raise ValueError('NSA model_state_dict must be a dictionary of tensors.')

    with torch.device('meta'):
        expected = NSAResNetEncDec(out_channels=1).state_dict()
    missing = sorted(expected.keys() - weights.keys())
    extra = sorted(weights.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f'NSA archive has incompatible model keys. Missing {missing}. Extra {extra}.')
    for key, spec in expected.items():
        value = weights[key]
        if not isinstance(value, torch.Tensor) or value.shape != spec.shape or value.dtype != spec.dtype:
            raise ValueError(f'NSA archive has an incompatible tensor at {key}.')

    state = {f'model.{key}': value for key, value in weights.items()}
    state['_image_buffer_count'] = torch.tensor(0)
    checkpoint = dict(
        state_dict=state,
        meta=dict(
            source_format='nsa-author-91959168-resnet18-' + ('intermediate' if wrapped else 'final'),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        ),
    )
    with output.open('xb') as stream:
        torch.save(checkpoint, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.source, args.output)
