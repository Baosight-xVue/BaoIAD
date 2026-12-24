"""Convert a paired GANomaly author archive for BaoIAD's strict 256 px config."""
import argparse
import hashlib
from pathlib import Path

import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.models.detectors.ganomaly import GanomalyDiscriminator, Generator


def _sha256(path: Path) -> str:
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _author_generator_key(bao_key: str) -> str:
    block, stage, name = bao_key.split('.', 2)
    if stage == 'final_conv_layer':
        name = 'final-2048-1-conv.weight'
    return f'{block}.main.{name}'


def _convert_state(path, archive, expected, author_key):
    source = archive.get('state_dict')
    if not isinstance(source, dict):
        raise ValueError(f'{path} must contain a state_dict.')
    mapped_keys = {key: author_key(key) for key in expected}
    source_keys = set(mapped_keys.values())
    if len(source_keys) != len(mapped_keys) or set(source) != source_keys:
        missing = sorted(source_keys - set(source))
        extra = sorted(set(source) - source_keys)
        raise ValueError(f'{path} has unexpected author keys. Missing {missing}. Extra {extra}.')
    state = {}
    for target, origin in mapped_keys.items():
        actual = source[origin]
        spec = expected[target]
        if not isinstance(actual, torch.Tensor) or actual.shape != spec.shape or actual.dtype != spec.dtype:
            raise ValueError(f'{path} has an incompatible tensor at {origin}.')
        state[target] = actual
    return state


def convert_checkpoint(weights_dir: Path, output: Path) -> None:
    generator_file = weights_dir / 'netG.pth'
    discriminator_file = weights_dir / 'netD.pth'
    generator = load_checkpoint(generator_file, map_location='cpu', trusted=False)
    discriminator = load_checkpoint(discriminator_file, map_location='cpu', trusted=False)
    epoch = generator.get('epoch')
    other_epoch = discriminator.get('epoch')
    if type(epoch) is not int or epoch < 1 or type(other_epoch) is not int or other_epoch != epoch:
        raise ValueError('netG.pth and netD.pth must record the same positive epoch.')

    with torch.device('meta'):
        expected_generator = Generator((256, 256), 100, 3, 64, input_padding=1).state_dict()
        expected_discriminator = GanomalyDiscriminator((256, 256), 3, 64, input_padding=1).state_dict()
    g_state = _convert_state(generator_file, generator, expected_generator, _author_generator_key)
    d_state = _convert_state(discriminator_file, discriminator, expected_discriminator, lambda key: key)
    checkpoint = dict(
        state_dict={**{f'generator.{key}': value for key, value in g_state.items()},
                    **{f'discriminator.{key}': value for key, value in d_state.items()}},
        meta=dict(
            source_format='ganomaly-author-78da4ea9-256px-paired-weights',
            author_epoch=epoch,
            input_size=[256, 256],
            source_sha256={p.name: _sha256(p) for p in (generator_file, discriminator_file)},
        ),
    )
    with output.open('xb') as stream:
        torch.save(checkpoint, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.weights_dir, args.output)
