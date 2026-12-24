"""Extract the model and fitted CFA state from a native training checkpoint."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from baoiad.checkpoint import load_checkpoint


def convert_checkpoint(source: Path, output: Path) -> None:
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # NumPy 1.x
        from numpy.core.multiarray import _reconstruct

    # The author archive stores the NumPy MT19937 state as a uint32 array.
    metadata_types = [
        (_reconstruct, 'numpy.core.multiarray._reconstruct'),
        type(np.dtype(np.uint32)),
    ]
    with torch.serialization.safe_globals(metadata_types):
        archive = load_checkpoint(source, map_location='cpu', trusted=False)

    if not isinstance(archive, dict):
        raise ValueError('CFA checkpoint must contain model and loss_fn dictionaries.')
    result = {}
    for key in ('model', 'loss_fn'):
        state = archive.get(key)
        if not isinstance(state, dict) or not state or any(
            not isinstance(tensor, torch.Tensor) for tensor in state.values()
        ):
            raise ValueError(f'CFA checkpoint requires a tensor dictionary at {key}.')
        result[key] = state

    with NamedTemporaryFile(dir=output.parent, prefix='.cfa-convert-') as stream:
        torch.save(result, stream)
        stream.flush()
        os.link(stream.name, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.source, args.output)
