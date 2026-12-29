"""Measure actual bundle predictions and compare matching per-sample fields."""
from __future__ import annotations

import os
import platform
import importlib.metadata
from pathlib import Path
try:
    import resource
except ImportError:  # Windows
    resource = None
import sys
import time

import numpy as np


def _prediction_fields(record: dict) -> set[str]:
    """Return fields that belong to the published prediction contract."""
    return {
        name
        for name in record
        if name.startswith('pred_') or name == 'explanation'
    }


def _prediction_array(name: str, value) -> np.ndarray:
    """Validate the per-image field before comparison or fingerprinting."""
    array = np.asarray(value)
    if name in {'pred_score', 'pred_score_std', 'pred_score_mean', 'pred_score_max',
                'pred_max_score', 'pred_nfa_score', 'pred_release_score',
                'pred_normalized_score', 'pred_score_logit'}:
        if array.size != 1 or array.dtype.kind not in 'biuf':
            raise ValueError(f'{name} must contain one real image score.')
    if name in {'pred_anomaly_map', 'pred_anomaly_map_raw', 'pred_nfa_anomaly_map',
                'pred_raw_anomaly_map', 'pred_release_anomaly_map',
                'pred_anomaly_map_source_float16', 'pred_anomaly_map_binary'}:
        if array.ndim not in (2, 3) or not array.size or array.dtype.kind not in 'biuf':
            raise ValueError(f'{name} must be a nonempty H×W or C×H×W array of real values.')
    return array


def synchronize(device: str) -> None:
    if device.startswith('cuda'):
        import torch
        torch.cuda.synchronize(device)
    elif device.startswith('mps'):
        import torch
        torch.mps.synchronize()


def summarize(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return dict(count=0)
    return dict(count=int(array.size), mean_ms=float(array.mean()),
                p50_ms=float(np.percentile(array, 50)), p95_ms=float(np.percentile(array, 95)))


def benchmark_bundle(bundle, source, *, warmup: int = 3, runs: int = 10,
                     batch_size: int = 1, device: str = 'cpu', components=None) -> dict:
    if warmup < 0 or runs < 1 or batch_size < 1:
        raise ValueError('warmup must be nonnegative; runs and batch_size must be positive.')
    if device != bundle.identity['device']:
        raise ValueError('Benchmark device must match the loaded deployment bundle.')
    from .bundle import source_identity
    initial_source = source_identity(source)
    for _ in range(warmup):
        bundle.predict(source, batch_size=batch_size)
    with bundle.measure_network(components=components) as component:
        result = _benchmark_bundle(bundle, source, warmup=0, runs=runs,
                                   batch_size=batch_size, device=device)
    if source_identity(source) != initial_source:
        raise ValueError('Benchmark input content changed during warmup or measurement.')
    result['warmup'] = warmup
    result['network_component'] = component
    measured = [name for name in component if bundle.network_component_times_ms.get(name)]
    result['measured_network_components'] = measured
    result['warmup_state_policy'] = 'reuse the same loaded instance; preserve native cache/adaptation behavior'
    result['network_measurement_status'] = 'measured' if measured else 'unavailable_for_native_orchestration'
    if bundle.metadata['format'] == 'torch':
        result['network_timing_scope'] = 'synchronized native component call; instrumentation adds synchronization overhead'
    return result


def _benchmark_bundle(bundle, source, *, warmup: int = 3, runs: int = 10,
                     batch_size: int = 1, device: str = 'cpu') -> dict:
    if warmup < 0 or runs < 1 or batch_size < 1:
        raise ValueError('warmup must be nonnegative; runs and batch_size must be positive.')
    if device != bundle.identity['device']:
        raise ValueError('Benchmark device must match the loaded deployment bundle.')
    from .bundle import source_identity
    initial_source = source_identity(source)
    for _ in range(warmup):
        bundle.predict(source, batch_size=batch_size)
    synchronize(device)
    bundle.network_times_ms.clear()
    for values in bundle.network_component_times_ms.values():
        values.clear()
    if device.startswith('cuda'):
        import torch
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    samples = None
    identities = None
    network_run_times = []
    for _ in range(runs):
        synchronize(device)
        started = time.perf_counter()
        network_offset = len(bundle.network_times_ms)
        records = bundle.predict(source, batch_size=batch_size)
        synchronize(device)
        times.append((time.perf_counter() - started) * 1000)
        network_run_times.append(sum(bundle.network_times_ms[network_offset:]))
        if not records:
            raise ValueError('Benchmark source contains no predictions.')
        if samples is not None and samples != len(records):
            raise ValueError('Benchmark source cardinality changed between runs.')
        current = [str(row.get('input_id', row.get('img_path', index))) for index, row in enumerate(records)]
        if identities is not None and current != identities:
            raise ValueError('Benchmark sample identity or order changed between runs.')
        identities = current
        samples = len(records)
    if not samples:
        raise ValueError("No benchmark samples.")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    result: dict = dict(
        validation_status='measurement_only', bundle_identity=bundle.identity,
        method=bundle.metadata['method'], format=bundle.metadata['format'], device=device,
        precision=bundle.metadata['precision'], execution_scope=bundle.metadata['execution_scope'],
        warmup=warmup, runs=runs, samples_per_run=samples, batch_size=batch_size,
        end_to_end_run=summarize(times),
        amortized_per_image=summarize([value / samples for value in times]),
        network_runtime_roundtrip=summarize(bundle.network_times_ms),
        network_components={name: summarize(values) for name, values in bundle.network_component_times_ms.items()},
        network_total_per_run=summarize(network_run_times),
        network_amortized_per_image=summarize([value/samples for value in network_run_times]),
        network_timing_scope='host input/output transfer and synchronous component backend call',
        end_to_end_scope='source decoding, configured preprocessing, all network calls, native scoring and output conversion',
        rss_process_lifetime_peak_bytes=None if peak is None else int(peak if sys.platform == 'darwin' else peak * 1024),
        bundle_bytes=sum(path.stat().st_size for path in Path(bundle.root).rglob('*') if path.is_file()),
        pid=os.getpid(),
        load_time_ms=bundle.load_time_ms,
        export_seconds=bundle.metadata.get('export_seconds'),
        hardware=dict(system=platform.system(), release=platform.release(), machine=platform.machine(),
                      processor=platform.processor(), logical_cpus=os.cpu_count()),
        export_environment=bundle.metadata.get('environment', {}),
        thread_settings={name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        throughput_images_per_second=float(samples * runs * 1000 / sum(times)),
        decode_cache_policy='source reopened each run; operating system filesystem cache uncontrolled',
        input_ids=identities,
        concurrent_workload_control='uncontrolled; use an isolated target device for publication latency claims',
    )
    result['runtime_environment'] = {}
    for package in ('torch', 'mmengine', 'timm', 'numpy', 'onnxruntime', 'onnxruntime-gpu',
                    'openvino', 'tensorrt-cu12', 'coremltools', 'coreai-core'):
        try:
            result['runtime_environment'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if source_identity(source) != initial_source:
        raise ValueError('Benchmark input content changed during measurement.')
    result['input_identity'] = initial_source
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        result['hardware']['cpu_model'] = next(
            (line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
             if line.startswith('model name')), platform.processor())
    import torch
    result['thread_settings']['torch_intraop'] = torch.get_num_threads()
    result['thread_settings']['torch_interop'] = torch.get_num_interop_threads()
    if device.startswith('cuda'):
        result['torch_allocator_peak_bytes'] = int(torch.cuda.max_memory_allocated(device))
        result['hardware']['cuda_device_name'] = torch.cuda.get_device_name(device)
        properties = torch.cuda.get_device_properties(device)
        result['hardware']['cuda_device_uuid'] = str(getattr(properties, 'uuid', 'unavailable'))
        result['hardware']['cuda_total_memory_bytes'] = properties.total_memory
        result['runtime_environment']['torch_cuda'] = getattr(torch, "version").cuda
        result['runtime_environment']['cudnn'] = torch.backends.cudnn.version()
        result['gpu_memory_scope'] = 'PyTorch allocator only; external backend allocations are excluded'
    return result


def compare_predictions(reference: list[dict], candidate: list[dict], *,
                        atol: float = 1e-6, rtol: float = 1e-5,
                        threshold: float | None = None, required_fields=()) -> dict:
    """Compare candidate outputs against native/reference outputs.

    Relative tolerance is anchored to the reference value:
    ``abs(candidate - reference) <= atol + rtol * abs(reference)``.
    The exactness flag checks shape, dtype, and element values.
    """
    if atol < 0 or rtol < 0 or not np.isfinite([atol, rtol]).all():
        raise ValueError('Comparison tolerances must be finite and nonnegative.')
    if len(reference) != len(candidate) or not reference:
        raise ValueError('Comparison requires the same nonempty sample list.')
    required = set(required_fields)
    seen = set()
    fields = {}
    rows = []
    for index, (original, converted) in enumerate(zip(reference, candidate)):
        identity = original.get('input_id', original.get('image', original.get('img_path', str(index))))
        other = converted.get('input_id', converted.get('image', converted.get('img_path', str(index))))
        if not isinstance(identity, str) or not identity.strip() or identity in seen:
            raise ValueError(f'Invalid or duplicate sample identity at {index}.')
        seen.add(identity)
        if identity != other:
            raise ValueError(f'Sample order or identity differs at {index}.')
        names = _prediction_fields(original)
        if names != _prediction_fields(converted) or not names or not required.issubset(names):
            raise ValueError(f'Prediction field coverage differs for {identity}.')
        checks = {}
        for name in sorted(names):
            a = _prediction_array(name, original[name])
            b = _prediction_array(name, converted[name])
            shape_equal = a.shape == b.shape
            numeric = a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc'
            if not a.size or not b.size or (not numeric and name != 'explanation'):
                raise ValueError(f'Empty or invalid prediction {name} for {identity}.')
            if name == 'explanation' and not all(isinstance(x, str) and x.strip()
                                                 for x in (original[name], converted[name])):
                raise ValueError('Expected nonempty explanation text.')
            finite = bool(np.isfinite(a).all() and np.isfinite(b).all()) if numeric else True
            exact = bool(shape_equal and finite and a.dtype == b.dtype and np.array_equal(a, b))
            bitwise = bool(exact and not a.dtype.hasobject and a.tobytes() == b.tobytes())
            max_relative = None
            first_outside = None
            zero_reference_mismatches = 0
            categorical = name.endswith('_label')
            continuous = (
                not categorical
                and a.dtype.kind in 'fc'
                and b.dtype.kind in 'fc'
            )
            close = exact
            if numeric and shape_equal and finite and a.size:
                difference_dtype = (
                    np.complex128
                    if 'c' in (a.dtype.kind, b.dtype.kind)
                    else np.float64
                )
                base = a.astype(difference_dtype)
                errors = np.abs(base - b.astype(difference_dtype))
                delta = float(errors.max())
                nonzero = base != 0
                zero_reference_mismatches = int(np.count_nonzero(~nonzero & (errors != 0)))
                if nonzero.any():
                    with np.errstate(over="ignore"):
                        ratio = float((errors[nonzero] / np.abs(base[nonzero])).max())
                    if np.isfinite(ratio):
                        max_relative = ratio
                if not exact:
                    # Use the same precision as max_abs, even for FP16 inputs.
                    outside = errors > (atol + rtol * np.abs(base)) if continuous else a != b
                    if np.any(outside):
                        first_outside = [int(i) for i in np.unravel_index(np.argmax(outside), a.shape)]
                    elif continuous:
                        close = True
            else:
                delta = None
            item = fields.setdefault(name, dict(exact=0, bitwise=0, within_tolerance=0, count=0, max_abs=0.0, max_relative=None))
            item['count'] += 1
            item['exact'] += int(exact)
            item['bitwise'] += int(bitwise)
            if max_relative is not None:
                item['max_relative'] = max(item['max_relative'] or 0.0, max_relative)
            item['within_tolerance'] += int(close)
            if delta is not None:
                item['max_abs'] = max(item['max_abs'], delta)
            checks[name] = dict(exact=exact, within_tolerance=close, same_shape=shape_equal,
                                finite=finite, bitwise=bitwise, max_relative=max_relative,
                                first_outside=first_outside, zero_reference_mismatches=zero_reference_mismatches,
                                reference_dtype=str(a.dtype), candidate_dtype=str(b.dtype), max_abs=delta)
        record: dict = dict(image=str(identity), fields=checks)
        if threshold is not None:
            if not np.isfinite(threshold) or 'pred_score' not in names:
                raise ValueError('Alarm comparison needs a finite threshold and native pred_score.')
            original_score = np.asarray(original['pred_score']).item()
            converted_score = np.asarray(converted['pred_score']).item()
            record['alarm_changed'] = bool((original_score >= threshold) != (converted_score >= threshold))
        rows.append(record)
    result = dict(count=len(rows), atol=atol, rtol=rtol, fields=fields, rows=rows,
                  all_bitwise=all(v['bitwise'] == v['count'] for v in fields.values()),
                  all_exact=all(v['exact']==v['count'] for v in fields.values()),
                  all_within_tolerance=all(v['within_tolerance']==v['count'] for v in fields.values()))
    if threshold is not None:
        result.update(threshold=threshold, alarm_changes=sum(r['alarm_changed'] for r in rows))
    return result
