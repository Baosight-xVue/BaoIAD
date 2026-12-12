"""Validate the released GANomaly state mapping and pair checks."""
import pytest
import torch

from tools.convert_ganomaly_author_checkpoint import (
    _author_generator_key,
    _convert_state,
    convert_checkpoint,
)


def test_generator_mapping_uses_names_even_when_checkpoint_entries_are_reordered():
    expected = {
        'encoder1.input_layers.initial-conv-3-64.weight': torch.empty(1),
        'encoder1.final_conv_layer.weight': torch.empty(1),
    }
    source = {
        'encoder1.main.final-2048-1-conv.weight': torch.tensor([7.]),
        'encoder1.main.initial-conv-3-64.weight': torch.tensor([2.]),
    }

    mapped = _convert_state('netG.pth', {'state_dict': source}, expected, _author_generator_key)

    assert [tensor.item() for tensor in mapped.values()] == [2., 7.]
    source['encoder1.main.final-2048-1-conv.weight'] = torch.empty(2)
    with pytest.raises(ValueError, match='incompatible tensor'):
        _convert_state('netG.pth', {'state_dict': source}, expected, _author_generator_key)


def test_conversion_rejects_two_different_source_epochs(tmp_path):
    torch.save(dict(epoch=1, state_dict={}), tmp_path / 'netG.pth')
    torch.save(dict(epoch=2, state_dict={}), tmp_path / 'netD.pth')
    output = tmp_path / 'bao.pth'

    with pytest.raises(ValueError, match='same positive epoch'):
        convert_checkpoint(tmp_path, output)
    assert not output.exists()
