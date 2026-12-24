"""Persist safe deployment outputs and accept source-bound structured input."""
import json

import numpy as np
import pytest

from baoiad.deploy.cli import _manifest_source, _save_predictions, parser
from baoiad.deploy.bundle import source_identity


def test_predictions_preserve_categorical_explanation_and_bundle_identity(tmp_path):
    output = tmp_path/'predictions'
    _save_predictions([dict(input_id='x', pred_label=1, explanation='visible crack')], output,
                      bundle_identity={'manifest_sha256': 'abc'})
    saved = json.loads((output/'predictions.json').read_text())
    assert saved['bundle_identity']['manifest_sha256'] == 'abc'
    assert saved['rows'][0]['metadata']['explanation'] == 'visible crack'
    with np.load(output/'000000.npz', allow_pickle=False) as arrays:
        assert int(arrays['pred_label']) == 1


def test_object_predictions_fail_without_publishing_partial_output(tmp_path):
    output = tmp_path/'predictions'
    with pytest.raises(ValueError, match='pickle'):
        _save_predictions([dict(pred_label={'unsupported': 1})], output)
    assert not output.exists()
    assert not list(tmp_path.iterdir())


def test_source_manifest_keeps_rgb_xyz_pairing_and_resolves_paths(tmp_path):
    for name in ('rgb.png', 'xyz.npy'):
        (tmp_path/name).write_bytes(b'payload')
    path = tmp_path/'inputs.json'
    path.write_text(json.dumps([dict(img_path='rgb.png', xyz_path='xyz.npy', cls_name='bagel')]))
    rows = _manifest_source(path)
    assert rows[0]['img_path'] == str(tmp_path/'rgb.png')
    assert rows[0]['xyz_path'] == str(tmp_path/'xyz.npy')
    assert rows[0]['cls_name'] == 'bagel'
    assert len(source_identity(rows)[0]['xyz_path']['sha256']) == 64


def test_incomplete_manifest_fails_before_prediction(tmp_path):
    path = tmp_path/'inputs.json'
    path.write_text('[{"xyz_path":"only.npy"}]')
    with pytest.raises(ValueError, match='img_path'):
        _manifest_source(path)


def test_source_flags_are_exclusive():
    with pytest.raises(SystemExit):
        parser().parse_args(['predict', '--model', 'x', '--source', 'x', '--source-manifest', 'x', '--output', 'x'])


def test_only_external_asset_methods_can_omit_checkpoint(tmp_path):
    from baoiad.deploy.bundle import export_bundle
    with pytest.raises(ValueError, match='requires its actual'):
        export_bundle('unused.py', None, tmp_path/'output', method='rd')
    assert not (tmp_path/'output').exists()
    args = parser().parse_args(['export', '--method', 'vlmad', '--config', 'vlm.py', '--output', 'bundle'])
    assert args.checkpoint is None


def test_manifest_preserves_empty_optional_mask_path(tmp_path):
    (tmp_path/'rgb.png').write_bytes(b'payload')
    path=tmp_path/'inputs.json'
    path.write_text('[{"img_path":"rgb.png","gt_mask_path":""}]')
    assert _manifest_source(path)[0]['gt_mask_path'] == ''
    path.write_text('[{"img_path":""}]')
    with pytest.raises(ValueError, match='img_path'):
        _manifest_source(path)


def test_validation_requires_only_named_graphs():
    from baoiad.deploy.cli import _execution_check
    args = parser().parse_args(['val', '--model', 'b', '--reference', 'a', '--output', 'o',
                                '--source', 'x', '--require-graph', 'encoder', '--require-graph', 'aux'])
    calls = {'encoder': 2, 'aux': 0}
    assert _execution_check(calls, [])['required_graphs_passed'] is None
    assert _execution_check(calls, ['encoder'])['required_graphs_passed'] is True
    assert _execution_check(calls, args.require_graph)['missing_required_graphs'] == ['aux']
    for empty in (None, {}, {'encoder': lambda: 1}, {'encoder': True}):
        assert _execution_check(empty, ['encoder'])['required_graphs_passed'] is False
