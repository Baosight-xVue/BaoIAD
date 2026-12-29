"""Regression tests for deployment evidence and invalid model outputs."""
import numpy as np
import pytest
import torch

from baoiad.deploy.evaluation import compare_predictions
from baoiad.deploy.native import _prediction_dict
from baoiad.deploy.strict import check_predictions
from baoiad.models.predict_utils import build_predict_results


@pytest.mark.parametrize('bad', [None, np.array([]), 'missing', np.array([None])])
def test_invalid_maps_cannot_match(bad):
    rows = [dict(input_id='a', pred_score=1., pred_anomaly_map=bad)]
    with pytest.raises(ValueError):
        compare_predictions(rows, rows)


def test_missing_on_both_sides_and_duplicate_visits():
    rows = [dict(input_id='a', pred_score=1.)]
    with pytest.raises(ValueError):
        compare_predictions(rows, rows, required_fields=['pred_anomaly_map'])
    with pytest.raises(ValueError):
        compare_predictions(rows * 2, rows * 2)


def test_batch_cannot_share_a_single_map():
    with pytest.raises(ValueError):
        build_predict_results(None, torch.ones(2), torch.ones(2, 2))


def test_validation_preserves_score_precision():
    from baoiad.deploy.strict import capture
    from types import SimpleNamespace
    with capture(SimpleNamespace()):
        for dtype in (torch.float16, torch.float32, torch.float64):
            values = torch.tensor([0.5], dtype=dtype)
            sample = build_predict_results(None, values)[0]
            row = _prediction_dict(sample, {'input_id': 'a'}, preserve_scalar_dtype=True)
            checked = check_predictions([row], ['a'], ['pred_score'])
            assert checked[0]['fields']['pred_score']['dtype'] == values.numpy().dtype.str


def test_duplicate_ids_and_visits_are_distinct():
    from baoiad.deploy.strict import validation_inputs
    entries = [dict(img_path="a", input_id="x"), dict(img_path="b", input_id="x")]
    with pytest.raises(ValueError):
        validation_inputs(entries, allow_repeats=True)
    entries[1] = dict(img_path="a", input_id="y")
    with pytest.raises(ValueError):
        validation_inputs(entries)
    assert validation_inputs(entries, allow_repeats=True)[1:] == (["x", "y"], 1)


def test_saa_constant_maps_fail_before_scoring():
    from baoiad.deploy.saaplus_author_worker import normalize_category
    maps = [np.ones((2, 2))]
    with pytest.raises(ValueError, match='nonzero'):
        normalize_category(maps, maps)


def test_saa_component_roundtrip_records_each_image(tmp_path):
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from baoiad.deploy.saaplus_author_worker import connect_encoder
    from baoiad.deploy.saaplus_author_runtime import serve_encoder

    model = SimpleNamespace(image_encoder=torch.nn.Identity())
    inputs = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    host, child = socket.socketpair()
    indices = []
    host.settimeout(10)
    child.settimeout(10)
    with host, ThreadPoolExecutor(max_workers=1) as pool:
        encoder = torch.jit.trace(torch.nn.ReLU(), inputs)
        task = pool.submit(serve_encoder, host, tmp_path, encoder, 'cpu', 2, indices.append)
        with child:
            connect_encoder(model, child, tmp_path)
            for image in (inputs, -inputs):
                assert torch.equal(model.image_encoder(image), image.relu())
                child.sendall(b'D')
        task.result()
    assert indices == [0, 1]


def test_source_manifest_rejects_untrusted_bytes(tmp_path, monkeypatch):
    import hashlib
    import json
    from baoiad.deploy import source_manifest as sm

    p = tmp_path / 'model.py'
    p.write_bytes(b'example')
    data = dict(files={'model.py': dict(sha256=sm._digest(p))})
    expected = hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()
    spec = dict(metadata={}, paths=['model.py'], layout='files', filename=None,
                include_size=False, sha256=expected, previous_sha256='0' * 64)
    monkeypatch.setattr(sm, 'profiles', lambda: {'demo': spec})
    path = sm.prepare('demo', tmp_path, tmp_path / 'copy')
    assert sm.check_manifest(path, spec['previous_sha256']) == data
    p.write_bytes(b'changed')
    with pytest.raises(ValueError, match='revision'):
        sm.prepare('demo', tmp_path, tmp_path / 'new')
    assert not (tmp_path / 'new').exists()
    path.write_bytes(b'{}')
    with pytest.raises(ValueError, match='digest'):
        sm.check_manifest(path, spec['previous_sha256'])


def test_source_inventory_rejects_local_changes(tmp_path):
    import hashlib
    import subprocess
    from baoiad.deploy.state_manifest import build

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    git("init", "-q")
    file = tmp_path / "model.py"
    file.write_bytes(b"pass")
    git("add", "model.py")
    git("-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "-qm", "test")
    spec = {"checkout": ".", "commit": git("rev-parse", "HEAD")}
    assert build("source", spec, tmp_path)["files"] == [
        {"path": "model.py", "bytes": 4, "sha256": hashlib.sha256(b"pass").hexdigest()}
    ]
    file.write_bytes(b"edit")
    with pytest.raises(ValueError, match="tracked source"):
        build("source", spec, tmp_path)
