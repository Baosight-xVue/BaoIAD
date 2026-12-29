"""Unified deployment command line, with optional runtimes imported on demand."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='baoiad', description='BaoIAD deployment tools')
    commands = root.add_subparsers(dest='command', required=True)
    info = commands.add_parser('capabilities', help='Inspect planned and verified method/backend coverage')
    info.add_argument('--method')
    export = commands.add_parser('export', help='Package trained state and export a declared network component')
    export.add_argument('--config', required=True)
    export.add_argument('--checkpoint', help='Trained/fitted state; omitted only for an external-assets-only method')
    export.add_argument('--method', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--format', choices=['torch', 'torchscript', 'onnx', 'tensorrt', 'openvino', 'coreml', 'coreai', 'paddle'], default='torch')
    sample = export.add_mutually_exclusive_group()
    sample.add_argument('--sample', help='Train/calibration image exercising the real inference path')
    sample.add_argument('--sample-manifest', help='JSON input record/list for paired or structured inputs')
    export.add_argument('--component', help='Explicit model submodule, such as backbone')
    export.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    export.add_argument('--dynamic-batch', action='store_true')
    export.add_argument('--onnx-mode', choices=('standard', 'exact'), default='standard',
                        help='Use exact for Amazon PatchCore ONNX CPU FP32 B1 with AuthorConvB1.')
    export.add_argument('--onnx-cpu-optimization-level', choices=('disabled', 'basic', 'extended', 'all'),
                        help='Store an explicit ONNX Runtime CPU graph optimization level in the bundle')
    export.add_argument('--capture-batch-size', type=int, default=1,
                        help='Capture one fixed batch from an equally sized sample manifest')
    export.add_argument('--capture-batch-profiles', type=int, nargs='+',
                        help='Capture these fixed sizes from a manifest sized to the largest batch')
    export.add_argument('--asset', action='append', default=[], metavar='CONFIG_VALUE=FILE')
    export.add_argument('--module', action='append', default=[], metavar='NAME=FILE', help='Bundle an explicit standalone registration module')
    export.add_argument('--cfg-options', default='{}', help='Model/config overrides as a JSON object')
    for command in ['predict', 'val', 'benchmark']:
        child = commands.add_parser(command)
        child.add_argument('--torchscript-mode', choices=('standard', 'exact'), default='standard',
                           help='Use a stable TorchScript execution path. Check equality separately with val.')
        child.add_argument('--model', required=True, help='BaoIAD deployment bundle directory')
        source = child.add_mutually_exclusive_group(required=True)
        source.add_argument('--source', help='Image or image directory')
        source.add_argument('--source-manifest', help='JSON input record/list; paths relative to the manifest')
        child.add_argument('--output', required=True)
        child.add_argument('--batch-size', type=int, default=1)
        if command == 'val':
            child.add_argument('--reference', required=True, help='Original native bundle')
            child.add_argument('--reference-batch-size', type=int,
                               help='Native reference batch size; defaults to --batch-size')
            child.add_argument('--atol', type=float, default=1e-6)
            child.add_argument('--rtol', type=float, default=1e-5)
            child.add_argument('--require-graph', action='append', default=[], metavar='NAME',
                               help='Require at least one call to this converted component. Repeat for multiple names.')
            child.add_argument('--reload-only', action='store_true',
                               help='Compare two native bundles without claiming deployment.')
            child.add_argument('--allow-repeats', action='store_true',
                               help='Allow repeated paths with distinct visit IDs.')
            child.add_argument('--require-bitwise', action='store_true',
                               help='Fail unless each declared field and each batch passes strict validation.')
            child.add_argument('--field', action='append', default=[], metavar='PRED_FIELD',
                               help='Required prediction field. In bitwise mode specify the full set.')
            child.add_argument('--threshold', type=float)
        if command == 'benchmark':
            child.add_argument('--warmup', type=int, default=3)
            child.add_argument('--runs', type=int, default=10)
            child.add_argument('--components', help='Comma-separated neural stages; use the same set for matched comparisons')
    for child in (export, *[commands.choices[n] for n in ('predict','val','benchmark')]):
        child.add_argument('--device', default='cpu')
        child.add_argument('--threads', type=int, help='CPU thread budget shared by PyTorch, ORT and OpenVINO CPU')
        child.add_argument('--trusted-checkpoint', action='store_true')
    return root


def _manifest_source(filename):
    path = Path(filename).expanduser().resolve(strict=True)
    source = json.loads(path.read_text())
    rows = source if isinstance(source, list) else [source]
    if not rows or any(not isinstance(row, dict) or ('img_path' not in row and 'img' not in row)
                       or ('img_path' in row and not row['img_path']) for row in rows):
        raise ValueError('Input manifest must contain a nonempty record/list with img_path or img.')
    for row in rows:
        for key, value in list(row.items()):
            if key.endswith('_path') and isinstance(value, str) and value:
                value_path = Path(value).expanduser()
                row[key] = str((value_path if value_path.is_absolute() else path.parent / value_path).resolve(strict=True))
    return rows


def _save_predictions(records, output: Path, *, bundle_identity=None, input_identity=None):
    import numpy as np
    from .bundle import file_sha256, write_json
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        index = []
        for number, record in enumerate(records):
            arrays = {name: np.asarray(value) for name, value in record.items() if name.startswith('pred_')}
            if any(value.dtype.hasobject for value in arrays.values()):
                raise ValueError('Prediction arrays must not require pickle deserialization.')
            path = staging / f'{number:06d}.npz'
            np.savez_compressed(path, **arrays)
            metadata = {key: value for key, value in record.items()
                        if not key.startswith('pred_') and isinstance(value, (str, int, float, bool, type(None)))}
            index.append(dict(input_id=str(record.get('input_id', record.get('img_path', number))),
                              metadata=metadata, arrays=path.name, sha256=file_sha256(path), fields=list(arrays)))
        write_json(staging/'predictions.json', dict(count=len(index), rows=index,
                                                   bundle_identity=bundle_identity, input_identity=input_identity))
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging)
        raise


def _validate_validation_pair(reference, candidate) -> dict:
    """Fail closed unless bundles form one native-to-candidate comparison."""
    if reference.metadata.get('format') != 'torch':
        raise ValueError('Validation reference must be an original torch bundle.')
    if reference.root == candidate.root:
        raise ValueError('Validation reference and candidate must be different bundle paths.')

    fields = {
        'method': 'method',
        'checkpoint_sha256': 'source_checkpoint_sha256',
        'detector_type': 'detector_type',
        'inference_contract_sha256': 'inference_contract_sha256',
    }
    compared = {}
    for label, metadata_key in fields.items():
        expected = reference.metadata.get(metadata_key)
        actual = candidate.metadata.get(metadata_key)
        if not isinstance(expected, str) or not expected:
            raise ValueError(f'Validation reference has no {label}.')
        if not isinstance(actual, str) or not actual:
            raise ValueError(f'Validation candidate has no {label}.')
        if actual != expected:
            raise ValueError(
                f'Validation {label} differs: '
                f'reference={expected!r}, candidate={actual!r}.'
            )
        compared[label] = expected
    return compared


def _execution_check(calls, required):
    """A requested graph needs an observed call, not just a manifest entry."""
    names = list(dict.fromkeys(required))
    counts = {k: v for k, v in (calls or {}).items() if type(v) is int and v >= 0}
    missing = [k for k in names if not counts.get(k)]
    return dict(graph_calls=counts, required_graphs=names, missing_required_graphs=missing,
                unexecuted_graphs=[k for k, v in counts.items() if not v],
                required_graphs_passed=not missing if names else None)


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == 'capabilities':
            from .catalog import get_capabilities
            print(json.dumps(get_capabilities(args.method), indent=2))
            return 0
        if args.command == 'val' and args.reference_batch_size is not None and args.reference_batch_size < 1:
            raise ValueError('--reference-batch-size must be positive.')
        if args.threads is not None:
            if args.threads < 1:
                raise ValueError('--threads must be positive.')
            os.environ['OMP_NUM_THREADS'] = str(args.threads)
            os.environ['MKL_NUM_THREADS'] = str(args.threads)
            import torch
            torch.set_num_threads(args.threads)
        from .bundle import DeploymentBundle, export_bundle, native_device_for, write_json
        if args.command == 'export':
            assets = {}
            for value in args.asset:
                if '=' not in value:
                    raise ValueError('--asset requires CONFIG_VALUE=FILE')
                key, path = value.split('=', 1)
                if not key or key in assets:
                    raise ValueError('Each asset must have a unique nonempty config value.')
                assets[key] = path
            options = json.loads(args.cfg_options)
            if not isinstance(options, dict):
                raise ValueError('--cfg-options must be a JSON object.')
            modules = {}
            for value in args.module:
                name, separator, filename = value.partition('=')
                if not separator or not name or not filename or name in modules:
                    raise ValueError('--module requires unique NAME=FILE declarations.')
                modules[name] = filename
            result = export_bundle(args.config, args.checkpoint, args.output, method=args.method,
                                   format=args.format, sample=_manifest_source(args.sample_manifest) if args.sample_manifest else args.sample,
                                   component=args.component,
                                   device=args.device, precision=args.precision,
                                   trusted=args.trusted_checkpoint, assets=assets, cfg_options=options,
                                   dynamic_batch=args.dynamic_batch, modules=modules,
                                   capture_batch_size=args.capture_batch_size,
                                   capture_batch_profiles=args.capture_batch_profiles,
                                   onnx_mode=args.onnx_mode,
                                   onnx_cpu_optimization_level=args.onnx_cpu_optimization_level)
            print(result)
            return 0
        options = {'torchscript_mode': 'exact'} if args.torchscript_mode == 'exact' else {}
        bundle = DeploymentBundle(args.model, device=args.device, trusted=args.trusted_checkpoint, **options)
        source = _manifest_source(args.source_manifest) if args.source_manifest else args.source
        output = Path(args.output).expanduser()
        if args.command != 'predict' and output.exists():
            raise FileExistsError(output)
        if args.command == 'predict':
            from .bundle import source_identity
            identity = source_identity(source)
            records = bundle.predict(source, batch_size=args.batch_size)
            if source_identity(source) != identity:
                raise ValueError('Prediction input content changed during inference.')
            _save_predictions(records, output, bundle_identity=bundle.identity, input_identity=identity)
            return 0
        from .evaluation import benchmark_bundle, compare_predictions
        calls = {}
        if args.command == 'benchmark':
            result = benchmark_bundle(bundle, source, warmup=args.warmup, runs=args.runs,
                                      batch_size=args.batch_size, device=args.device,
                                      components=args.components.split(',') if args.components else None)
        else:
            reference = DeploymentBundle(args.reference, device=native_device_for(bundle.metadata['format'], args.device),
                                         trusted=args.trusted_checkpoint)
            validation_identity = _validate_validation_pair(reference, bundle)
            from .bundle import source_identity
            identity = source_identity(source)
            reference_batch_size = args.reference_batch_size or args.batch_size
            from .strict import CallTrace, capture, strict_pair, validation_inputs
            records, ids, unique_count = validation_inputs(source, allow_repeats=args.allow_repeats)
            calls = getattr(bundle, 'graph_calls', {})
            required = args.require_graph or list(calls)
            if args.reload_only:
                if bundle.metadata['format'] != 'torch' or args.require_graph or args.require_bitwise:
                    raise ValueError('--reload-only requires two native bundles without graph or strict flags.')
            elif bundle.metadata['format'] == 'torch' or not calls:
                raise ValueError('Deployment validation requires a converted graph. Use --reload-only for native copies.')
            checks = {}
            if args.require_bitwise:
                original, deployed, checks = strict_pair(
                    reference, bundle, records, fields=args.field, required=required,
                    batch_size=args.batch_size, reference_batch_size=reference_batch_size,
                    allow_repeats=args.allow_repeats)
            else:
                trace = None if args.reload_only else CallTrace(calls, required)
                with capture(reference.native):
                    original = reference.predict(records, batch_size=reference_batch_size)
                with capture(bundle.native, trace):
                    deployed = bundle.predict(records, batch_size=args.batch_size)
                if trace is not None:
                    checks.update(all_batches_executed=trace.finish(ids), batch_calls=trace.batches)
            for rows in (original, deployed):
                if [row.get('input_id') for row in rows] != ids:
                    raise ValueError('Incomplete or misordered predictions.')
            expected = set(bundle.metadata.get('prediction_fields', ())).union(args.field)
            result = compare_predictions(original, deployed, atol=args.atol, rtol=args.rtol,
                                         threshold=args.threshold, required_fields=expected)
            result.update(checks)
            if source_identity(source) != identity:
                raise ValueError('Validation input content changed during inference.')
            result.update(backend=bundle.metadata['format'], unique_inputs=unique_count,
                          validation_mode='reload' if args.reload_only else 'deployment',
                          execution_scope=bundle.metadata.get('execution_scope'),
                          native_remaining_components=bundle.metadata.get('native_remaining_components', []),
                          **_execution_check(calls, required))
            result.update(reference_identity=reference.identity, candidate_identity=bundle.identity,
                          validation_identity=validation_identity,
                          reference_batch_size=reference_batch_size, candidate_batch_size=args.batch_size,
                          input_identity=identity,
                          reference_bundle=str(Path(args.reference).resolve()),
                          candidate_bundle=str(Path(args.model).resolve()))
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result)
        if args.command == 'val' and result['missing_required_graphs']:
            print('Missing required graph calls:', ', '.join(result['missing_required_graphs']), file=sys.stderr)
            return 2
        if args.command == 'val' and result.get('all_batches_executed') is False:
            return 2
        if args.command == 'val' and args.require_bitwise and not (
                result['all_bitwise'] and result['all_batches_executed'] and result['all_fingerprints_equal']):
            return 2
        if args.command == 'val' and bundle.metadata.get('onnx_mode') == 'exact':
            if not result['all_bitwise'] or not calls.get('encoder'):
                return 2
        if args.command == 'val' and (not result['all_within_tolerance'] or result.get('alarm_changes', 0)):
            return 2
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
        print(f'baoiad {args.command}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
