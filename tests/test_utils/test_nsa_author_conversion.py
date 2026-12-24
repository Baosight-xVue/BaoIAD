"""Check that NSA conversion accepts only the complete author model layout."""
import pytest
import torch

from tools.convert_nsa_author_checkpoint import convert_checkpoint


@pytest.mark.parametrize('wrapped', [False, True])
def test_nsa_author_converter_rejects_partial_model_state(tmp_path, wrapped):
    source = tmp_path / 'native.pt'
    output = tmp_path / 'bao.pth'
    state = {'unexpected.weight': torch.zeros(1)}
    torch.save({'model_state_dict': state} if wrapped else state, source)

    with pytest.raises(ValueError, match='incompatible model keys'):
        convert_checkpoint(source, output)
    assert not output.exists()
