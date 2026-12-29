"""Exercise serialization, relocation, component export, predictions and validation."""
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image
from mmengine.model import BaseModel

from baoiad.registry import MODELS
from baoiad.structures import ADDataSample
from baoiad.deploy import bundle as bundle_module
from baoiad.deploy.bundle import DeploymentBundle, export_bundle
from baoiad.deploy.evaluation import benchmark_bundle, compare_predictions


@MODELS.register_module(force=True)
class DeploymentTestDetector(BaseModel):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.Sigmoid())

    def forward(self, inputs, data_samples=None, mode='predict'):
        inputs = torch.stack(inputs) if isinstance(inputs, list) else inputs
        maps = self._features(inputs).mean(dim=1)
        return [ADDataSample(pred_score=value.mean(), pred_anomaly_map=value)
                for value in maps]

    def _features(self, inputs):
        return self.backbone(inputs)


class _ConditionalBackbone(torch.nn.Sequential):
    def forward(self, inputs, *, condition):
        return super().forward(inputs + condition)


@MODELS.register_module(force=True)
class PackedDeploymentTestDetector(DeploymentTestDetector):
    def __init__(self):
        super().__init__()
        self.backbone = _ConditionalBackbone(*self.backbone)

    def _features(self, inputs):
        return self.backbone(inputs, condition=inputs)


@pytest.fixture
def inputs(tmp_path, monkeypatch, request):
    from baoiad.deploy import catalog
    detector = getattr(request, 'param', DeploymentTestDetector)
    original_capabilities = catalog.get_capabilities
    def test_capabilities(method):
        result = original_capabilities(method)
        result['model_types'] = [detector.__name__]
        result['graph_components'] = ['backbone']
        return result
    monkeypatch.setattr(catalog, 'get_capabilities', test_capabilities)
    config = tmp_path/'config.py'
    config.write_text(f"model=dict(type={detector.__name__!r})\n"
                      "test_pipeline=[dict(type='LoadImage'),dict(type='ResizeAD',size=8),"
                      "dict(type='NormalizeAD'),dict(type='PackADInputs')]\n")
    checkpoint = tmp_path/'trained.pth'
    model = detector()
    torch.save({'state_dict': model.state_dict()}, checkpoint)
    images = tmp_path/'images'
    images.mkdir()
    for number in range(2):
        Image.fromarray(np.full((12, 10, 3), 30+number*140, dtype=np.uint8)).save(images/f'{number}.png')
    return config, checkpoint, images


@pytest.mark.parametrize("shared_archive", [False, True])
def test_bundle_relocates_with_original_checkpoint_removed(inputs, tmp_path, monkeypatch, shared_archive):
    config, checkpoint, images = inputs
    archive = tmp_path/'archive'
    if shared_archive:
        monkeypatch.setenv('BAOIAD_DEPLOY_BLOB_DIR', str(archive))
    bundle = export_bundle(config, checkpoint, tmp_path/'bundle', method='rd')
    expected = DeploymentBundle(bundle).predict(images)
    if shared_archive:
        sibling = export_bundle(config, checkpoint, tmp_path/'sibling', method='rd')
        snapshot = bundle/'checkpoint.pth'
        assert snapshot.samefile(sibling/'checkpoint.pth')
        assert not snapshot.samefile(checkpoint)
        assert not snapshot.stat().st_mode & 0o222
    moved = tmp_path/'moved'
    shutil.move(bundle, moved)
    if shared_archive:
        shutil.rmtree(archive)
        shutil.rmtree(sibling)
    checkpoint.unlink()
    config.unlink()
    actual = DeploymentBundle(moved).predict(images)
    assert compare_predictions(expected, actual)['all_exact']
    assert len(actual) == 2 and 'gt_label' not in actual[0]
    assert not np.array_equal(actual[0]['pred_anomaly_map'], actual[1]['pred_anomaly_map'])


def test_bundle_rejects_modified_asset(inputs, tmp_path):
    config, checkpoint, _ = inputs
    path = export_bundle(config, checkpoint, tmp_path/'bundle', method='rd')
    with (path/'checkpoint.pth').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='changed'):
        DeploymentBundle(path)


def test_shared_graphs_reuse_storage_and_relocate(inputs, tmp_path, monkeypatch):
    config, checkpoint, images = inputs
    archive = tmp_path/'archive'
    monkeypatch.setenv('BAOIAD_DEPLOY_BLOB_DIR', str(archive))
    monkeypatch.setattr(bundle_module, '_MIN_SHARED_GRAPH_BYTES', 1)
    path = export_bundle(config, checkpoint, tmp_path/'graph-bundle', method='rd',
                         format='torchscript', sample=[{'img_path': str(images/'0.png')}])
    reference = DeploymentBundle(path)
    graph = path/reference.metadata['graph_root']/reference.metadata['graph']['artifact']
    digest = bundle_module.file_sha256(graph)
    assert graph.samefile(archive/digest)
    duplicate = tmp_path/'staged-graph'
    shutil.copyfile(graph, duplicate)
    bundle_module._share_staged_graph(duplicate, digest, archive)
    assert graph.samefile(duplicate)
    assert not graph.stat().st_mode & 0o222
    expected = reference.predict(images)
    moved = tmp_path/'moved'
    shutil.move(path, moved)
    shutil.rmtree(archive)
    duplicate.unlink()
    assert compare_predictions(expected, DeploymentBundle(moved).predict(images))['all_exact']


def test_export_refuses_existing_output(inputs, tmp_path):
    config, checkpoint, _ = inputs
    destination = tmp_path/'bundle'
    destination.mkdir()
    sentinel = destination/'untouched'
    sentinel.write_text('existing')
    with pytest.raises(FileExistsError):
        export_bundle(config, checkpoint, destination, method='rd')
    assert sentinel.read_text() == 'existing'


def test_torchscript_capture_retains_explicit_author_batch_size(inputs, tmp_path):
    config, checkpoint, images = inputs
    samples = [{'img_path': str(path)} for path in sorted(images.glob('*.png'))]
    destination = tmp_path/'torchscript'
    with pytest.raises(ValueError, match='exactly one explicit batch'):
        export_bundle(config, checkpoint, destination, method='rd', format='torchscript',
                      sample=samples[:1], capture_batch_size=2)
    original = export_bundle(config, checkpoint, tmp_path/'native', method='rd')
    converted = export_bundle(config, checkpoint, destination, method='rd', format='torchscript',
                              sample=samples, capture_batch_size=2)
    native = DeploymentBundle(original)
    candidate = DeploymentBundle(converted)
    assert candidate.metadata['graph']['input_shape'][0] == 2
    assert compare_predictions(native.predict(samples, batch_size=2),
                               candidate.predict(samples, batch_size=2))['all_within_tolerance']


@pytest.mark.parametrize('inputs', [DeploymentTestDetector, PackedDeploymentTestDetector], indirect=True)
def test_torchscript_dispatches_full_and_tail_batches(inputs, tmp_path):
    config, checkpoint, images = inputs
    samples = [{'img_path': str(path)} for path in sorted(images.glob('*.png'))]
    native_path = export_bundle(config, checkpoint, tmp_path/'native', method='rd')
    candidate_path = export_bundle(
        config, checkpoint, tmp_path/'profiled', method='rd', format='torchscript',
        sample=samples, capture_batch_profiles=[2, 1],
    )
    reference = DeploymentBundle(native_path)
    candidate = DeploymentBundle(candidate_path)
    assert candidate.metadata['capture_batch_profiles'] == [2, 1]
    assert len(candidate.metadata['graphs']) == 1
    graph = candidate.metadata['graphs'][0]
    expected_kind = 'packed' if isinstance(reference.native.model, PackedDeploymentTestDetector) else 'tensor'
    assert all(item['input_layout']['kind'] == expected_kind for item in graph['batch_profiles'])
    cohort = samples + [dict(samples[0], input_id='return-visit')]
    assert compare_predictions(reference.predict(cohort, batch_size=2),
                               candidate.predict(cohort, batch_size=2))['all_within_tolerance']
    with pytest.raises(RuntimeError, match='Unsupported batch size 3'):
        candidate.predict(cohort, batch_size=3)


def test_onnx_component_preserves_two_actual_inputs(inputs, tmp_path):
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    config, checkpoint, images = inputs
    original = export_bundle(config, checkpoint, tmp_path/'native', method='rd')
    converted = export_bundle(config, checkpoint, tmp_path/'onnx', method='rd', format='onnx',
                              sample=images/'0.png', component='backbone')
    source = DeploymentBundle(original)
    candidate = DeploymentBundle(converted)
    result = compare_predictions(source.predict(images), candidate.predict(images), threshold=0.5)
    assert result['all_within_tolerance'] and result['alarm_changes'] == 0
    timing = benchmark_bundle(candidate, images, warmup=1, runs=2)
    assert timing['end_to_end_run']['count'] == 2
    assert timing['samples_per_run'] == 2
    assert timing['network_runtime_roundtrip']['count'] >= 2


def test_onnx_cpu_optimization_survives_profiled_bundle_reload(inputs, tmp_path):
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    from baoiad.deploy.cli import main

    config, checkpoint, images = inputs
    samples = [{'img_path': str(path)} for path in sorted(images.glob('*.png'))]
    train = tmp_path/'train.json'
    train.write_text(json.dumps(samples))
    source = tmp_path/'source.json'
    source.write_text(json.dumps(samples + [dict(samples[0], input_id='return-visit')]))
    reference = export_bundle(config, checkpoint, tmp_path/'native', method='rd')
    target = tmp_path/'onnx'
    assert main(['export', '--format', 'onnx', '--method', 'rd', '--config', str(config),
                 '--checkpoint', str(checkpoint), '--output', str(target),
                 '--sample-manifest', str(train), '--capture-batch-profiles', '2', '1',
                 '--onnx-cpu-optimization-level', 'extended']) == 0
    graphs = DeploymentBundle(target).metadata['graphs']
    assert [row['graph']['onnx_cpu_optimization_level'] for row in graphs[0]['batch_profiles']] == [
        'extended', 'extended',
    ]
    commands = ['--model', str(target), '--source-manifest', str(source), '--batch-size', '2']
    predict, parity, timing = (tmp_path/name for name in ('predict', 'parity.json', 'timing.json'))
    assert main(['predict', *commands, '--output', str(predict)]) == 0
    validate = ['val', *commands, '--output', str(parity), '--reference', str(reference)]
    assert main(validate) == 1
    assert main([*validate, '--allow-repeats']) == 0
    assert json.loads(parity.read_text())['unique_inputs'] == 2
    assert main(['benchmark', *commands, '--output', str(timing), '--warmup', '1', '--runs', '2']) == 0
    predicted, compared, timed = [json.loads(path.read_text())
                                  for path in (predict/'predictions.json', parity, timing)]
    assert predicted['count'] == compared['count'] == timed['samples_per_run'] == 3
    identity = predicted['bundle_identity']
    assert identity == compared['candidate_identity'] == timed['bundle_identity']
    assert identity['runtime']['onnx_cpu_optimization_level'] == 'extended'
    assert {batch: run['onnx_cpu_optimization_level']
            for batch, run in identity['runtimes'][0]['batch_profiles'].items()} == {'1': 'extended', '2': 'extended'}


def test_prediction_comparison_rejects_identity_and_shape_changes():
    a=[dict(input_id='a', img_path='a', pred_score=np.float32(0.2),pred_anomaly_map=np.zeros((2,2)))]
    b=[dict(input_id='b', img_path='b', pred_score=np.float32(0.2),pred_anomaly_map=np.zeros((2,2)))]
    with pytest.raises(ValueError, match='identity'):
        compare_predictions(a,b)
    b[0]['img_path']='a'
    b[0]['input_id']='a'
    b[0]['pred_anomaly_map']=np.zeros((3,3))
    result=compare_predictions(a,b)
    assert not result['all_within_tolerance']


def test_checkpoint_snapshot_must_match_before_native_construction(inputs, tmp_path, monkeypatch):
    import baoiad.deploy.bundle as implementation
    config, checkpoint, _ = inputs
    copy = implementation.shutil.copyfile
    def corrupt_snapshot(source, destination):
        result = copy(source, destination)
        if destination.name == 'checkpoint.pth':
            destination.write_bytes(b'changed after snapshot')
        return result
    monkeypatch.setattr(implementation.shutil, 'copyfile', corrupt_snapshot)
    with pytest.raises(RuntimeError, match='changed while being snapshotted'):
        export_bundle(config, checkpoint, tmp_path/'bundle', method='rd')
    assert not (tmp_path/'bundle').exists()
    assert len(list(tmp_path.glob('bundle.failed-*'))) == 1


def test_native_copy_requires_explicit_reload_and_preserves_ids(inputs, tmp_path):
    from baoiad.deploy.cli import main
    config, checkpoint, images = inputs
    reference = export_bundle(config, checkpoint, tmp_path / 'reference', method='rd')
    copy = shutil.copytree(reference, tmp_path / 'copy')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([dict(img_path=str(images / '0.png'), input_id='sample-A')]))
    output = tmp_path / 'check.json'
    args = ['val', '--model', str(copy), '--reference', str(reference),
            '--source-manifest', str(manifest), '--output', str(output)]
    assert main(args) == 1
    assert not output.exists()
    assert main([*args, '--reload-only']) == 0
    report = json.loads(output.read_text())
    assert report['validation_mode'] == 'reload'
    assert report['rows'][0]['image'] == 'sample-A'
    assert report['required_graphs_passed'] is None


def test_default_validation_requires_exported_fields(inputs, tmp_path, monkeypatch):
    from baoiad.deploy.cli import main
    config, checkpoint, images = inputs
    reference = export_bundle(config, checkpoint, tmp_path / 'reference', method='rd')
    target = export_bundle(config, checkpoint, tmp_path / 'target', method='rd',
                           format='torchscript', sample=str(images / '0.png'))
    real_predict = DeploymentBundle.predict

    def missing_map(self, *args, **kwargs):
        rows = real_predict(self, *args, **kwargs)
        for row in rows:
            del row['pred_anomaly_map']
        return rows

    monkeypatch.setattr(DeploymentBundle, 'predict', missing_map)
    assert main(['val', '--model', str(target), '--reference', str(reference),
                 '--source', str(images), '--output', str(tmp_path / 'report.json')]) == 1
