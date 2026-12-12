"""Exercise DifferNet's native tensor archive mapping and validation."""
import pytest
import torch

from tools.convert_differnet_author_checkpoint import _author_key, convert_checkpoint


def test_author_graph_uses_one_based_coupling_indices():
    assert _author_key('backbone_features.3.weight') == 'feature_extractor.features.3.weight'
    assert _author_key('flow.layers.1.s1.fc1.weight') == 'nf.module_list.2.s1.fc1.weight'
    assert _author_key('flow.layers.15.s2.fc3.bias') == 'nf.module_list.16.s2.fc3.bias'


def test_conversion_rejects_partial_author_weights(tmp_path):
    source = tmp_path / 'author.pt'
    output = tmp_path / 'bao.pth'
    torch.save({'feature_extractor.features.0.weight': torch.zeros(1)}, source)

    with pytest.raises(ValueError, match='Incompatible DifferNet checkpoint keys'):
        convert_checkpoint(source, output)
    assert not output.exists()
