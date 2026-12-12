"""Package a completed EfficientAD-S 70k state with its saved calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.models.detectors.efficientad import EfficientADDetector


def convert(checkpoint: Path, receipt: Path, output: Path, trusted: bool) -> None:
    record = json.loads(receipt.read_bytes())
    if not record['completed'] or record['selection'] != 'fixed_last_70000':
        raise ValueError('Expected a completed fixed-last EfficientAD-S 70k run.')
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != record['checkpoint_sha256']:
        raise ValueError('Checkpoint does not match the calibration receipt.')

    state = load_checkpoint(checkpoint, trusted=trusted)['state_dict']
    state.pop('_paper_protocol_fingerprint', None)
    quantiles = record['terminal_test']['calibration']
    for name in ('qa_st', 'qb_st', 'qa_ae', 'qb_ae'):
        terminal = state[name].new_tensor(quantiles[name])
        if not torch.isfinite(terminal) or (state[name] != 0 and state[name] != terminal):
            raise ValueError(f'Checkpoint and terminal calibration conflict for {name}.')
        state[name] = terminal
    if not (state['qb_st'] > state['qa_st'] and state['qb_ae'] > state['qa_ae']):
        raise ValueError('Both terminal calibration ranges must be positive.')

    model = EfficientADDetector(padding=True, pad_maps=False, teacher_pretrained=None)
    model.load_state_dict(state, strict=True)
    with output.open('xb') as stream:
        torch.save({'state_dict': state}, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trusted-checkpoint', action='store_true')
    args = parser.parse_args()
    convert(args.checkpoint, args.receipt, args.output, args.trusted_checkpoint)
