"""Validate CFA's restricted conversion of archived training metadata."""
import numpy as np
import pytest
import torch

from tools.convert_cfa_author_checkpoint import convert_checkpoint


def test_cfa_conversion_keeps_tensor_groups_and_preserves_existing_output(tmp_path):
    source = tmp_path / 'epoch.pth'
    output = tmp_path / 'weights.pt'
    archive = {
        'model': {'weight': torch.ones(2)},
        'loss_fn': {'C': torch.zeros(2)},
        'rng': {'numpy': np.random.RandomState(42).get_state()},
    }
    torch.save(archive, source)

    convert_checkpoint(source, output)

    result = torch.load(output, weights_only=True, map_location='cpu')
    assert set(result) == {'model', 'loss_fn'}
    assert torch.equal(result['model']['weight'], archive['model']['weight'])
    assert torch.equal(result['loss_fn']['C'], archive['loss_fn']['C'])
    frozen_bytes = output.read_bytes()
    with pytest.raises(FileExistsError):
        convert_checkpoint(source, output)
    assert output.read_bytes() == frozen_bytes
