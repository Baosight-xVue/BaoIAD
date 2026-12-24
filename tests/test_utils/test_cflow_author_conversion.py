"""Exercise CFlow's native checkpoint key and tensor validation."""
import pytest
import torch

from tools.convert_cflow_author_checkpoint import _encoder_key, _validate_state, convert_checkpoint


def test_cflow_encoder_key_names_match_the_author_resnet():
    assert _encoder_key('stem.0.weight') == 'conv1.weight'
    assert _encoder_key('stem.1.running_mean') == 'bn1.running_mean'
    assert _encoder_key('layers.3.1.conv2.weight') == 'layer4.1.conv2.weight'


def test_cflow_author_validator_rejects_missing_keys_and_wrong_tensor_types():
    spec = {'module_list.0.w_perm': torch.empty(2, 2)}
    with pytest.raises(ValueError, match='incompatible keys'):
        _validate_state({}, spec, 'decoder_state_dict[0]')
    with pytest.raises(ValueError, match='incompatible tensor'):
        _validate_state({'module_list.0.w_perm': torch.zeros(2, 2, dtype=torch.int64)},
                        spec, 'decoder_state_dict[0]')


def test_cflow_author_converter_rejects_missing_decoder_scale(tmp_path):
    source = tmp_path / 'native.pt'
    output = tmp_path / 'bao.pth'
    torch.save({'encoder_state_dict': {}, 'decoder_state_dict': [{}, {}]}, source)

    with pytest.raises(ValueError, match='three ordered decoder'):
        convert_checkpoint(source, output)

    assert not output.exists()
