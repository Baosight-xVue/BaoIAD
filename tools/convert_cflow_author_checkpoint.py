"""Convert a CFlow author's WRN50-2, three-scale, eight-block archive for BaoIAD."""
import argparse
import hashlib
from pathlib import Path

import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.models.backbones.feature_extractor import FeatureExtractor
from baoiad.models.detectors.cflow import build_cflow_head


def _encoder_key(bao_key):
    stem = {'stem.0': 'conv1', 'stem.1': 'bn1'}
    if bao_key.startswith('stem.'):
        section, submodule, field = bao_key.split('.', 2)
        return f'{stem[f"{section}.{submodule}"]}.{field}'
    _, index, field = bao_key.split('.', 2)
    return f'layer{int(index) + 1}.{field}'


def _validate_state(source, expected, name):
    if not isinstance(source, dict):
        raise ValueError(f'{name} must be a dictionary of tensors.')
    missing = sorted(expected.keys() - source.keys())
    extra = sorted(source.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f'{name} has incompatible keys. Missing {missing}. Extra {extra}.')
    for key, spec in expected.items():
        value = source[key]
        if not isinstance(value, torch.Tensor) or value.shape != spec.shape or value.dtype != spec.dtype:
            raise ValueError(f'{name} has an incompatible tensor at {key}.')


def convert_checkpoint(source: Path, output: Path) -> None:
    archive = load_checkpoint(source, map_location='cpu', trusted=False)
    if not isinstance(archive, dict):
        raise ValueError('CFlow archive must contain an encoder and an ordered decoder list.')
    encoder = archive.get('encoder_state_dict')
    decoders = archive.get('decoder_state_dict')
    if not isinstance(decoders, list) or len(decoders) != 3:
        raise ValueError('CFlow archive must contain three ordered decoder state dictionaries.')

    with torch.device('meta'):
        backbone = FeatureExtractor(
            backbone_name='wide_resnet50_2', pretrained=False, include_classifier=False,
            out_indices=(2, 3, 4),
        )
        encoder_key_map = {key: _encoder_key(key) for key in backbone.state_dict()}
        encoder_specs = {encoder_key_map[key]: spec for key, spec in backbone.state_dict().items()}
        # Both permutation initializers produce the same tensor layout. All learned
        # parameters and permutations are copied from the archive.
        decoder_specs = [
            build_cflow_head(dim, 128, 8, 1.9, author_protocol=True).state_dict()
            for dim in backbone.out_channels
        ]

    _validate_state(encoder, encoder_specs, 'encoder_state_dict')
    state = {f'backbone.{key}': encoder[native] for key, native in encoder_key_map.items()}
    for index, (decoder, spec) in enumerate(zip(decoders, decoder_specs, strict=True)):
        _validate_state(decoder, spec, f'decoder_state_dict[{index}]')
        state.update({f'flows.{index}.{key}': value for key, value in decoder.items()})

    with source.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    checkpoint = dict(
        state_dict=state,
        meta=dict(
            source_format='cflow-author-b2ebf9e6-wrn50-2-three-scale-eight-block',
            source_sha256=digest.hexdigest(),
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
