"""Combine original DSR release weights into a BaoIAD inference checkpoint."""
import argparse
from pathlib import Path

import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.models.detectors.dsr_author import DSRAuthorReleaseDetector


def convert_release(weights_dir: Path, category: str, output: Path) -> None:
    detector = DSRAuthorReleaseDetector()
    for name, module in detector.parts.items():
        filename = ('vq_model_pretrained_128_4096.pckl' if name == 'vq'
                    else f'DSR_{name}_{category}.pckl')
        state = load_checkpoint(weights_dir / filename, trusted=False)
        # The release evaluator permits extra keys only in its specific decoder.
        info = module.load_state_dict(state, strict=name != 'image_recon_module')
        if info.missing_keys:
            raise ValueError(f'{filename} is missing trained tensors: {info.missing_keys}')
        if any(not torch.equal(value, state[key]) for key, value in module.state_dict().items()):
            raise ValueError(f'{filename} did not load with exact tensor values.')
    with output.open('xb') as stream:
        torch.save({'state_dict': detector.state_dict()}, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights_dir', type=Path)
    parser.add_argument('category')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert_release(args.weights_dir, args.category, args.output)
