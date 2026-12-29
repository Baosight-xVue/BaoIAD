"""Relocatable deployment bundles with native scoring and optional network backends."""
from __future__ import annotations

import copy
import hashlib
from contextlib import ExitStack, contextmanager, nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid
from typing import Any

SCHEMA_VERSION = 1
_MIN_SHARED_GRAPH_BYTES = 32 * 1024**2


def native_device_for(format: str, device: str) -> str:
    """Keep proprietary accelerators on their backend and native scoring on CPU."""
    if format in {'openvino', 'coreml', 'coreai'}:
        return 'cpu'
    return device

_ASSET_SUFFIXES = frozenset({
    '.pt', '.pth', '.ckpt', '.npy', '.npz', '.pkl', '.faiss', '.index',
    '.pckl', '.safetensors',
})
_ASSET_PATH_KEYS = frozenset({
    'distribution_meta_path', 'model_path', 'reference_image_paths',
    'reference_root', 'config_path',
})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_identity(source: Any) -> Any:
    """Bind a structured input and any existing local payloads without inferring labels."""
    if isinstance(source, (str, Path)):
        if not source:
            return source
        path = Path(source).expanduser()
        if path.is_file():
            return dict(path=str(path.resolve()), sha256=file_sha256(path))
        if path.is_dir():
            suffixes = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
            return [source_identity(child) for child in sorted(path.rglob('*'))
                    if child.is_file() and child.suffix.lower() in suffixes]
        return str(source)
    if isinstance(source, dict):
        return {key: source_identity(value) for key, value in source.items()}
    if isinstance(source, (tuple, list)):
        return [source_identity(value) for value in source]
    if hasattr(source, 'dtype') and hasattr(source, 'tobytes'):
        return dict(dtype=str(source.dtype), shape=list(source.shape), sha256=hashlib.sha256(source.tobytes()).hexdigest())
    return source


def _map_strings(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, dict):
        return {key: _map_strings(item, replacements) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_map_strings(item, replacements) for item in value)
    return value


def _repo_root(config: Path) -> Path:
    for candidate in (config.parent, *config.parents):
        if (candidate / 'pyproject.toml').is_file() and (candidate / 'baoiad').is_dir():
            return candidate
    return config.parent


def _asset_roots(config: str | Path, invocation_root: str | Path | None = None) -> tuple[Path, ...]:
    config_path = Path(config).expanduser().resolve(strict=True)
    candidates = (
        Path.cwd() if invocation_root is None else Path(invocation_root).expanduser(),
        _repo_root(config_path),
        config_path.parent,
    )
    roots = []
    for candidate in candidates:
        absolute = candidate.absolute()
        if absolute not in roots:
            roots.append(absolute)
    return tuple(roots)


def _resolve_asset(value: str, roots: tuple[Path, ...]) -> Path:
    if not value:
        raise ValueError('A required model asset path cannot be empty.')
    requested = Path(value).expanduser()
    candidates = [requested] if requested.is_absolute() else [root / requested for root in roots]
    matches: dict[Path, Path] = {}
    for candidate in candidates:
        if candidate.exists() or candidate.is_symlink():
            resolved = candidate.resolve(strict=True)
            matches.setdefault(resolved, candidate)
    if not matches:
        searched = ', '.join(str(path) for path in candidates)
        raise FileNotFoundError(f'Required model asset {value!r} was not found; searched: {searched}. Bind the exact source with --asset CONFIG_VALUE=FILE.')
    if len(matches) != 1:
        found = ', '.join(str(path) for path in matches)
        raise ValueError(f'Relative model asset {value!r} is ambiguous; matches: {found}')
    original = next(iter(matches.values()))
    if original.is_symlink():
        raise ValueError(f'Model asset may not be a symbolic link: {original}')
    return next(iter(matches))


def _is_model_asset(value: str, key: str | None) -> bool:
    if value.startswith(('http://', 'https://')):
        return False
    return Path(value).suffix.lower() in _ASSET_SUFFIXES or key in _ASSET_PATH_KEYS


def _asset_paths(
    value: Any,
    roots: tuple[Path, ...],
    key: str | None = None,
    explicit: dict[str, str] | None = None,
):
    if isinstance(value, str) and _is_model_asset(value, key):
        replacement = (explicit or {}).get(value, value)
        yield value, _resolve_asset(replacement, roots)
    elif isinstance(value, dict):
        for child_key, child in value.items():
            yield from _asset_paths(child, roots, str(child_key), explicit)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _asset_paths(child, roots, key, explicit)


def _asset_manifest(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f'Model asset may not be a symbolic link: {path}')
    if path.is_file():
        digest = file_sha256(path)
        return {'kind': 'file', 'sha256': digest, 'bytes': path.stat().st_size}
    if not path.is_dir():
        raise ValueError(f'Model asset must be a regular file or directory: {path}')
    files: dict[str, str] = {}
    digest = hashlib.sha256()
    for child in sorted(path.rglob('*'), key=lambda item: item.relative_to(path).as_posix()):
        relative = child.relative_to(path).as_posix()
        if child.is_symlink():
            raise ValueError(f'Model asset tree contains a symbolic link: {child}')
        if child.is_dir():
            continue
        if not child.is_file():
            raise ValueError(f'Model asset tree contains a non-regular entry: {child}')
        checksum = file_sha256(child)
        files[relative] = checksum
        digest.update(relative.encode('utf-8'))
        digest.update(b'\0')
        digest.update(checksum.encode('ascii'))
        digest.update(b'\n')
    return {
        'kind': 'directory',
        'sha256': digest.hexdigest(),
        'files': files,
        'bytes': sum((path / relative).stat().st_size for relative in files),
    }


def _local_blob_store(destination_dir: Path) -> Path | None:
    configured = os.environ.get('BAOIAD_DEPLOY_BLOB_DIR')
    if not configured:
        return None
    store = Path(configured)
    if not store.is_absolute():
        raise ValueError('BAOIAD_DEPLOY_BLOB_DIR must be an absolute path.')
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    if store.stat().st_dev != destination_dir.stat().st_dev:
        return None
    return store


def _snapshot_bundle_file(source: Path, destination: Path, digest: str) -> None:
    """Optionally share identical read-only files in a local deployment archive."""
    store = _local_blob_store(destination.parent)
    if store is None:
        shutil.copyfile(source, destination)
        return
    blob = store / digest
    if not blob.exists():
        fd, name = tempfile.mkstemp(prefix='.snapshot-', dir=store)
        os.close(fd)
        temporary = Path(name)
        try:
            shutil.copyfile(source, temporary)
            if file_sha256(temporary) != digest:
                raise RuntimeError(f'Source changed while copying bundle file: {source}')
            temporary.chmod(0o444)
            try:
                os.link(temporary, blob)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    if blob.is_symlink() or not blob.is_file() or blob.stat().st_mode & 0o222:
        raise RuntimeError(f'Expected an immutable local bundle blob: {blob}')
    os.link(blob, destination)


def _share_staged_graph(path: Path, digest: str, store: Path) -> None:
    """Publish a private export file by digest without copying its bytes."""
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise RuntimeError(f'Expected a private regular graph file: {path}')
    blob = store / digest
    path.chmod(0o444)
    try:
        os.link(path, blob)
        return
    except FileExistsError:
        if (blob.is_symlink() or not blob.is_file() or blob.stat().st_mode & 0o222
                or file_sha256(blob) != digest):
            raise RuntimeError(f'Expected an immutable graph blob with matching bytes: {blob}')
    # The staging directory is private until the complete export is published.
    with tempfile.TemporaryDirectory(prefix='.share-', dir=path.parent) as staging:
        link = Path(staging) / path.name
        os.link(blob, link)
        os.replace(link, path)


def _copy_asset(path: Path, destination: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest['kind'] == 'file':
        _snapshot_bundle_file(path, destination, manifest['sha256'])
    elif _local_blob_store(destination.parent) is not None:
        def snapshot_member(source: str, target: str) -> None:
            member = Path(source).relative_to(path).as_posix()
            digest = manifest['files'].get(member)
            if digest is None:
                raise RuntimeError(f'Model asset changed while it was copied: {path}')
            _snapshot_bundle_file(Path(source), Path(target), digest)

        shutil.copytree(path, destination, symlinks=True, copy_function=snapshot_member)
    else:
        shutil.copytree(path, destination, symlinks=True)
    return _asset_manifest(destination)


def _validate_asset_manifest(root: Path, manifests: Any) -> dict[str, str]:
    if not isinstance(manifests, dict):
        raise ValueError('Deployment asset manifest must be a dictionary.')
    root = root.resolve(strict=True)
    checked: dict[str, str] = {}
    for original, expected in manifests.items():
        if not isinstance(expected, dict):
            raise ValueError(f'Invalid deployment asset manifest for {original!r}.')
        relative = expected.get('bundle_path')
        if not isinstance(relative, str) or not relative:
            raise ValueError(f'Deployment asset {original!r} has no bundle path.')
        candidate = root / relative
        if candidate.is_symlink():
            raise ValueError(f'Deployment asset may not be a symbolic link: {relative}')
        path = candidate.resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(f'Deployment asset escapes bundle root: {relative}') from error
        actual = _asset_manifest(path)
        declared = {key: value for key, value in expected.items() if key != 'bundle_path'}
        if actual != declared:
            raise ValueError(f'Deployment asset changed or contains unlisted files: {relative}')
        relative_path = path.relative_to(root)
        if actual['kind'] == 'file':
            checked[relative_path.as_posix()] = actual['sha256']
        else:
            checked.update({(relative_path / name).as_posix(): digest
                            for name, digest in actual['files'].items()})
    return checked


def _prepare_assets(
    model_config: Any,
    config: str | Path,
    staging: Path,
    explicit: dict[str, str] | None = None,
    invocation_root: str | Path | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    roots = _asset_roots(config, invocation_root)
    normalized_explicit = {}
    for key, value in (explicit or {}).items():
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (roots[0] / path).absolute()
        normalized_explicit[str(key)] = str(path)
    resolved = {
        original: path
        for original, path in _asset_paths(
            model_config, roots, explicit=normalized_explicit
        )
    }
    # The Amazon adapter also needs the release source tree and its two JSON manifests.
    if model_config.get('type') == 'PatchCoreAmazonAuthorDeployDetector':
        for key in ('author_source', 'author_manifest', 'index_manifest'):
            original = model_config[key]
            resolved[original] = _resolve_asset(normalized_explicit.get(original, original), roots)
    for original, value in normalized_explicit.items():
        resolved[original] = _resolve_asset(value, roots)
    replacements: dict[str, str] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for original, path in resolved.items():
        source_manifest = _asset_manifest(path)
        name = source_manifest['sha256'][:16] + '-' + path.name
        relative = 'assets/' + name
        target = staging / relative
        if not target.exists():
            copied_manifest = _copy_asset(path, target, source_manifest)
            if copied_manifest != source_manifest:
                raise RuntimeError(f'Model asset changed while it was copied: {path}')
        replacements[original] = relative
        manifests[original] = {**source_manifest, 'bundle_path': relative}
    return replacements, manifests


def export_bundle(
    config: str | Path,
    checkpoint: str | Path | None,
    output: str | Path,
    *,
    method: str,
    format: str = 'torch',
    sample: Any = None,
    component: str | list[str] | tuple[str, ...] | None = None,
    device: str = 'cpu',
    precision: str = 'fp32',
    trusted: bool = False,
    assets: dict[str, str] | None = None,
    cfg_options: dict | None = None,
    dynamic_batch: bool = False,
    modules: dict[str, str] | None = None,
    capture_batch_size: int = 1,
    capture_batch_profiles: list[int] | tuple[int, ...] | None = None,
    onnx_mode: str = 'standard',
    onnx_cpu_optimization_level: str | None = None,
) -> Path:
    """Publish an immutable bundle only after its actual model can be loaded."""
    from .catalog import get_capabilities
    from .native import build_native

    if onnx_mode not in ('standard', 'exact'):
        raise ValueError('Unknown ONNX mode.')
    if onnx_mode == 'exact':
        if (format != 'onnx' or method != 'patchcore' or device != 'cpu' or precision != 'fp32'
                or dynamic_batch or capture_batch_size != 1 or capture_batch_profiles is not None
                or onnx_cpu_optimization_level not in (None, 'disabled')):
            raise ValueError('Exact mode requires PatchCore ONNX CPU FP32 static batch 1 with optimization disabled.')
        onnx_cpu_optimization_level = 'disabled'
        from .patchcore_exact import operator_library
        operator_library()
    if onnx_cpu_optimization_level is not None:
        from .backends import ONNX_CPU_OPTIMIZATION_LEVELS

        if format != 'onnx':
            raise ValueError('ONNX CPU optimization level requires an ONNX export.')
        if (not isinstance(onnx_cpu_optimization_level, str)
                or onnx_cpu_optimization_level not in ONNX_CPU_OPTIMIZATION_LEVELS):
            raise ValueError(f'Unsupported ONNX CPU optimization level: {onnx_cpu_optimization_level!r}.')
    capability = get_capabilities(method)
    if (isinstance(capture_batch_size, bool) or not isinstance(capture_batch_size, int)
            or capture_batch_size < 1):
        raise ValueError('Graph capture batch size must be a positive integer.')
    profiles = (capture_batch_size,)
    if capture_batch_profiles is not None:
        if (capture_batch_size != 1 or dynamic_batch or not capture_batch_profiles
                or any(type(size) is not int or size < 1 for size in capture_batch_profiles)
                or len(set(capture_batch_profiles)) != len(capture_batch_profiles)):
            raise ValueError('Fixed batch profiles require distinct positive sizes and no other batch option.')
        profiles = tuple(sorted(capture_batch_profiles, reverse=True))
    if (profiles[0] > 1 or capture_batch_profiles is not None) and (
            format == 'torch' or not isinstance(sample, (list, tuple))
            or len(sample) != profiles[0]):
        raise ValueError('Multi-image graph capture requires exactly one explicit batch of samples.')
    if format != 'torch' and capability['deployment_strategy'] == 'native_only':
        raise ValueError(f"{capability['display']} requires its original orchestration; this graph exporter is not applicable.")
    destination = Path(output).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f'Deployment output already exists: {destination}')
    if checkpoint is None and capability.get('checkpoint_policy') != 'external_assets_only':
        raise ValueError(f"{capability['display']} requires its actual trained/fitted checkpoint.")
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True) if checkpoint is not None else None
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{destination.name}-', dir=destination.parent))
    export_started = time.perf_counter()
    module_context = ExitStack()
    try:
        from .modules import activate_modules, snapshot_modules
        module_metadata = snapshot_modules(modules or {}, staging)
        module_context.enter_context(activate_modules(staging, module_metadata))
        from mmengine.config import Config
        resolved_config = Config.fromfile(str(config), import_custom_modules=False)
        if cfg_options:
            resolved_config.merge_from_dict(cfg_options)
        if capability.get('checkpoint_policy') == 'external_assets_only':
            if resolved_config.model.get('backend', 'ollama') != 'huggingface-local':
                raise ValueError('A portable VLM-AD bundle requires hashed local generator assets; Ollama server state is unbound.')
        if checkpoint is None:
            import torch
            checkpoint = staging / 'external-state.pth'
            torch.save({'state_dict': {}}, checkpoint)
        checkpoint_digest = file_sha256(checkpoint)
        snapshot = staging / 'checkpoint.pth'
        _snapshot_bundle_file(checkpoint, snapshot, checkpoint_digest)
        if file_sha256(snapshot) != checkpoint_digest or file_sha256(checkpoint) != checkpoint_digest:
            raise RuntimeError('Source checkpoint changed while being snapshotted.')
        (staging / 'assets').mkdir()
        replacements, asset_manifest = _prepare_assets(
            resolved_config.get('model', {}), config, staging, explicit=assets
        )
        absolute_assets = {original: str(staging / relative) for original, relative in replacements.items()}
        runtime_options = _map_strings(resolved_config.to_dict(), absolute_assets)
        native = build_native(config, snapshot, device=native_device_for(format, device),
                              trusted=trusted, cfg_options=runtime_options)
        detector_type = native.cfg.model.get('type')
        detector_name = detector_type if isinstance(detector_type, str) else detector_type.__name__
        accepted = capability.get('model_types', [])
        if detector_name not in accepted:
            raise ValueError(f"Config detector {detector_name!r} is not bound to method {method!r}. Expected one of {accepted}.")
        catalog_components = capability.get('graph_components_by_model', {}).get(
            detector_name, capability['graph_components'])
        if method.lower() == "differnet" and native.cfg.get("differnet_deploy_scale_profiles"):
            catalog_components = [f"differnet_scale_profiles.scale{size}" for size in (448, 224, 112)] + ["flow"]
        if format != 'torch' and not catalog_components:
            raise ValueError(f'{detector_name} only supports native deployment.')
        required_state = capability.get('required_state_by_model', {}).get(
            detector_name, capability.get('required_state', []))
        config_dict = native.cfg.to_dict()
        config_dict = _map_strings(config_dict, {
            **replacements, **{str(staging / relative): relative for relative in replacements.values()}
        })
        Config(config_dict).dump(str(staging / 'config.py'))
        pipeline_text = json.dumps(native.pipeline_cfg, sort_keys=True, default=str, allow_nan=False)
        pipeline_digest = hashlib.sha256(pipeline_text.encode()).hexdigest()
        versions = {}
        for package in ('baoiad', 'torch', 'mmengine', 'mmcv-lite', 'timm', 'numpy'):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        metadata = dict(
            schema_version=SCHEMA_VERSION, method=capability['slug'], format=format,
            config='config.py', checkpoint='checkpoint.pth', asset_replacements=replacements,
            asset_manifest=asset_manifest,
            source_checkpoint_sha256=checkpoint_digest, environment=versions,
            detector_type=detector_name, model_state_dtypes=sorted({str(v.dtype) for v in native.model.state_dict().values() if hasattr(v, 'dtype')}),
            inference_contract_sha256=hashlib.sha256(json.dumps(dict(
                config_sha256=file_sha256(staging / 'config.py'), assets=asset_manifest,
                modules=module_metadata, resolved_pipeline_sha256=pipeline_digest), sort_keys=True).encode()).hexdigest(),
            resolved_pipeline_sha256=pipeline_digest, resolved_pipeline_config=pipeline_text,
            runtime_modules=module_metadata,
            catalog_graph_components=catalog_components, required_state=required_state,
            source_variant=config_dict.get('source_variant'),
            arithmetic_policy=getattr(native, 'math_policy', None),
            precision=precision, execution_scope='native_model',
            native_scoring=True, trusted_checkpoint_required=trusted,
            checkpoint_policy=capability.get('checkpoint_policy', 'strict_state_dict'),
        )
        if format != 'torch':
            _write_network_graphs(
                staging, metadata, native, catalog_components, detector_name, sample,
                component, profiles, capture_batch_profiles, format, precision,
                dynamic_batch, onnx_mode, onnx_cpu_optimization_level,
            )
        elif precision != 'fp32':
            raise ValueError('Native bundle preserves source precision; choose fp32 as the unmodified export request.')
        graph_store = _local_blob_store(staging / 'graph') if format != 'torch' else None
        files = {}
        for path in sorted(staging.rglob('*')):
            if not path.is_file():
                continue
            relative = path.relative_to(staging)
            digest = file_sha256(path)
            if (graph_store is not None and relative.parts[0] == 'graph'
                    and path.stat().st_size >= _MIN_SHARED_GRAPH_BYTES):
                _share_staged_graph(path, digest, graph_store)
            files[str(relative)] = digest
        metadata['files'] = files
        metadata['export_seconds'] = time.perf_counter() - export_started
        write_json(staging / 'bundle.json', metadata)
        # Model execution validation is recorded separately and never implied by serialization.
        os.rename(staging, destination)
        return destination
    except BaseException as error:
        write_json(staging / 'failure.json', dict(error_type=type(error).__name__, error=str(error)))
        failure = destination.parent / f'{destination.name}.failed-{uuid.uuid4().hex[:8]}'
        os.rename(staging, failure)
        raise RuntimeError(f'Export failed; evidence retained at {failure}: {error}') from error
    finally:
        module_context.close()


def _component_batch_size(first, current):
    """Accept variable leading sizes only when structure, tails and dtype agree."""
    sample, other = first['sample'], current['sample']
    if (sample.ndim == 0 or other.ndim == 0 or other.shape[0] < 1
            or tuple(sample.shape[1:]) != tuple(other.shape[1:])
            or sample.dtype != other.dtype
            or first['input_layout'] != current['input_layout']
            or first['native_output_dtypes'] != current['native_output_dtypes']
            or first['output_tree'] != current['output_tree']):
        raise ValueError('Incompatible component input or output across batch profiles.')
    return int(other.shape[0])


def _write_network_graphs(
    staging, metadata, native, catalog_components, detector_name, sample, component,
    profiles, capture_batch_profiles, format, precision, dynamic_batch, onnx_mode,
    onnx_cpu_optimization_level,
):
    """Capture the actual scoring path, then export the recorded tensor boundaries."""
    if sample is None:
        raise ValueError('Graph export requires --sample from training/calibration inputs.')
    from .graph import export_graph
    requested, explicit = _component_requests(
        component, catalog_components
    )
    if format == 'onnx':
        metadata['onnx_mode'] = onnx_mode
    if onnx_mode == 'exact' and (detector_name != 'PatchCoreAmazonAuthorDeployDetector'
                                 or requested != ['encoder']):
        raise ValueError('Exact mode requires the Amazon PatchCore encoder only.')
    from .evaluation import _prediction_fields
    captures_by_batch = {}
    output_fields = set()

    def capture_example(example, size):
        predictions = native.predict(example, batch_size=size)
        for prediction in predictions:
            output_fields.update(_prediction_fields(prediction))
        return predictions

    for batch in profiles:
        example_source = sample[:batch] if capture_batch_profiles is not None else sample
        capture_context = getattr(native.model, 'deployment_graph_capture', None)
        with capture_context() if callable(capture_context) else nullcontext():
            captured, skipped = _capture_graph_components(
                native.model, requested,
                lambda src=example_source, size=batch: capture_example(src, size),
                explicit=explicit,
            )
        captures_by_batch[batch] = (captured, skipped)
    captures, remaining = captures_by_batch[profiles[0]]
    if explicit:
        remaining.extend(
            dict(component=name, reason='not_requested_by_explicit_filter')
            for name in catalog_components
            if name not in requested
        )
    if not captures:
        reasons = '; '.join(
            f"{item['component']}: {item['reason']}" for item in remaining
        )
        raise ValueError(
            'No eligible graph component was captured from the actual '
            f'prediction path. {reasons}'
        )
    graph_dir = staging / 'graph'
    graph_dir.mkdir()
    from .precision import deployment_precision
    from .transport import PackedModule
    import torch
    graphs = []
    with deployment_precision(native.device, torch, cudnn_allow_tf32=getattr(native, "_cudnn_allow_tf32", False)):
        for index, captured in enumerate(captures):
            variants = []
            exported_sizes = set()
            for batch, (batch_captures, _) in captures_by_batch.items():
                if [item['component'] for item in batch_captures] != [item['component'] for item in captures]:
                    raise ValueError('Fixed batch profiles captured different graph components.')
                item = batch_captures[index]
                relative_root = f'graph/{index}'
                if len(profiles) > 1:
                    # A model may split images into fixed-size blocks before calling a
                    # component. Route by the actual tensor's leading dimension.
                    size = _component_batch_size(captured, item)
                    if size in exported_sizes:
                        continue
                    exported_sizes.add(size)
                    relative_root += f'/batch-{size}'
                target = staging / relative_root
                target.mkdir(parents=True)
                graph = export_graph(
                    PackedModule(item['module'], _graph_input_layout(item['input_layout'], precision)),
                    item['sample'], target, format=format,
                    precision=precision, dynamic_batch=dynamic_batch,
                    **({'patchcore_exact': True} if onnx_mode == 'exact' else {}),
                )
                if onnx_cpu_optimization_level is not None:
                    graph['onnx_cpu_optimization_level'] = onnx_cpu_optimization_level
                variants.append(dict(
                    component=item['component'], input_layout=item['input_layout'],
                    graph_root=relative_root, graph=graph,
                    native_output_dtypes=item['native_output_dtypes'],
                    captured_calls=item['captured_calls'],
                ))
            main = dict(variants[0])
            if len(variants) > 1:
                main['batch_profiles'] = variants
            graphs.append(main)
    first = graphs[0]
    metadata.update(
        prediction_fields=sorted(output_fields),
        graphs=graphs,
        graph_components=[item['component'] for item in graphs],
        graph_count=len(graphs),
        component=first['component'], graph_root=first['graph_root'],
        graph=first['graph'],
        native_output_dtypes=first['native_output_dtypes'],
        native_remaining_components=remaining,
        execution_scope='network_backend_with_native_scoring',
        sample_identity=source_identity(sample),
        capture_batch_size=profiles[0],
    )
    if capture_batch_profiles is not None:
        metadata['capture_batch_profiles'] = list(profiles)


def reexport_torchscript(root, output, *, sample, device='cpu', trusted=False,
                         component=None, batch_profiles=(1,)):
    """Re-export registered network components from an intact native bundle.

    Use training/calibration examples in the original test pipeline. The new
    bundle retains the source state and inference contract. Graph creation
    makes no claim that a later reload or numerical comparison will succeed.
    """
    profiles = tuple(batch_profiles)
    if (not profiles or not all(type(n) is int and n > 0 for n in profiles)
            or len(set(profiles)) != len(profiles)):
        raise ValueError('Provide distinct positive batch sizes.')
    profiles = tuple(sorted(profiles, reverse=True))
    if not isinstance(sample, (list, tuple)) or len(sample) != profiles[0]:
        raise ValueError('Provide one explicit calibration batch of the largest size.')
    src = Path(root).expanduser().resolve(strict=True)
    destination = Path(output).expanduser().resolve()
    if destination.is_relative_to(src) or destination.exists():
        raise ValueError('Use a new output directory outside the source bundle.')
    if json.loads((src / 'bundle.json').read_text())['format'] != 'torch':
        raise ValueError('Re-export requires the original native torch bundle.')
    started = time.perf_counter()
    bundle = DeploymentBundle(src, device=device, trusted=trusted)
    meta = copy.deepcopy(bundle.metadata)
    components = meta.get('catalog_graph_components')
    if not components or meta['format'] != 'torch' or meta['precision'] != 'fp32':
        raise ValueError('Expected a native FP32 bundle with registered network components.')
    destination.parent.mkdir(exist_ok=True, parents=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{destination.name}-', dir=destination.parent))
    try:
        meta.update(format='torchscript', reexport_source_sha256=bundle.identity['manifest_sha256'])
        _write_network_graphs(
            staging, meta, bundle.native, components, meta['detector_type'], list(sample),
            component, profiles, profiles if len(profiles) > 1 else None, 'torchscript',
            'fp32', False, 'standard', None,
        )
        for name, expected in meta['files'].items():
            source = (src / name).resolve(strict=True)
            target = (staging / name).resolve()
            if (not source.is_relative_to(src) or not target.is_relative_to(staging)
                    or target.exists() or target.is_relative_to(staging / 'graph')):
                raise ValueError(f'Invalid source file {name}.')
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, target)
            if file_sha256(target) != expected:
                raise ValueError(f'Source changed during re-export: {name}.')
        for member in (staging / 'graph').rglob('*'):
            if member.is_file():
                meta['files'][member.relative_to(staging).as_posix()] = file_sha256(member)
        meta['export_seconds'] = time.perf_counter() - started
        meta['reexport_torch_version'] = importlib.metadata.version('torch')
        write_json(staging / 'bundle.json', meta)
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return destination


def _choose_component(model, candidates: list[str]) -> str:
    for path in candidates:
        try:
            component = model.get_submodule(path)
        except AttributeError:
            continue
        if component is not None:
            return path
    raise ValueError('No verified network component found. Supply --component after inspecting the model.')


def _component_requests(component, catalog: list[str]) -> tuple[list[str], bool]:
    """Normalize explicit component filters without expanding catalog scope."""
    if component is None:
        return list(dict.fromkeys(catalog)), False
    values = [component] if isinstance(component, str) else list(component)
    requested = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError('Explicit graph components must be strings.')
        requested.extend(part.strip() for part in value.split(',') if part.strip())
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError('Explicit graph component selection is empty.')
    unsupported = [name for name in requested if name not in catalog]
    if unsupported:
        raise ValueError(
            'Explicit graph components are not declared by the method catalog: '
            + ', '.join(unsupported)
        )
    return requested, True


def _graph_input_layout(layout, precision: str):
    """Adapt only graph-side packed dtypes; retain native runtime validation."""
    converted = copy.deepcopy(layout)
    if converted.get('kind') == 'packed':
        dtype = 'torch.float16' if precision == 'fp16' else 'torch.float32'
        converted['dtypes'] = [dtype] * len(converted.get('dtypes', []))
    return converted


def _capture_graph_components(model, candidates, predict_once, *, explicit: bool):
    """Capture tensor boundaries once, retaining named reasons for every skip."""
    import torch
    from .graph import flatten_tensors
    from .transport import capture_inputs

    records = {}
    remaining = []
    owner_by_module = {}
    hooks = []
    for name in candidates:
        try:
            module = model.get_submodule(name)
        except (AttributeError, KeyError) as error:
            remaining.append(dict(component=name, reason=f'missing_submodule: {error}'))
            continue
        if not isinstance(module, torch.nn.Module):
            remaining.append(dict(component=name, reason='not_a_torch_module'))
            continue
        owner = owner_by_module.get(id(module))
        if owner is not None:
            remaining.append(dict(component=name, reason=f'alias_of:{owner}'))
            continue
        owner_by_module[id(module)] = name
        record = dict(
            component=name, module=module, inputs=[], output_trees=[],
            output_dtypes=[], output_requires_grad=[], train_modes=[], errors=[],
        )
        records[name] = record

        def before(_module, args, kwargs, *, target=record):
            target['train_modes'].append(bool(_module.training))
            try:
                packed, layout = capture_inputs(args, kwargs)
                if not isinstance(packed, torch.Tensor):
                    raise TypeError('capture_inputs did not return a packed Tensor')
                target['inputs'].append((packed.detach().clone(), layout))
            except Exception as error:
                target['errors'].append(
                    f'input_boundary:{type(error).__name__}: {error}'
                )

        def after(_module, _args, _kwargs, output, *, target=record):
            try:
                leaves, tree = flatten_tensors(output)
                target['output_trees'].append(tree)
                target['output_dtypes'].append([
                    str(value.dtype).removeprefix('torch.') for value in leaves
                ])
                target['output_requires_grad'].append(
                    any(value.requires_grad for value in leaves)
                )
            except Exception as error:
                target['errors'].append(
                    f'output_boundary:{type(error).__name__}: {error}'
                )

        hooks.append(module.register_forward_pre_hook(before, with_kwargs=True))
        hooks.append(module.register_forward_hook(after, with_kwargs=True))
    try:
        predict_once()
    finally:
        for hook in hooks:
            hook.remove()

    eligible = []
    for name in candidates:
        record = records.get(name)
        if record is None:
            continue
        reason = None
        if record['errors']:
            reason = '; '.join(record['errors'])
        elif any(record['train_modes']):
            reason = 'active_train_mode'
        elif any(record['output_requires_grad']):
            reason = 'requires_native_autograd'
        elif not record['inputs']:
            reason = 'not_called_by_prediction_path'
        elif len(record['inputs']) != len(record['output_trees']):
            reason = 'input_output_call_count_mismatch'
        else:
            sample, layout = record['inputs'][0]
            if any(
                item_layout != layout or tuple(item.shape) != tuple(sample.shape)
                or item.dtype != sample.dtype
                for item, item_layout in record['inputs'][1:]
            ):
                reason = 'variable_input_layout_shape_or_dtype'
            elif any(tree != record['output_trees'][0]
                     for tree in record['output_trees'][1:]):
                reason = 'variable_output_tree'
            elif any(dtypes != record['output_dtypes'][0]
                     for dtypes in record['output_dtypes'][1:]):
                reason = 'variable_output_dtypes'
        if reason is not None:
            remaining.append(dict(component=name, reason=reason))
            continue
        eligible.append(dict(
            component=name, module=record['module'], sample=sample,
            input_layout=layout,
            native_output_dtypes=record['output_dtypes'][0],
            output_tree=record['output_trees'][0],
            captured_calls=len(record['inputs']),
        ))

    selected = []
    ordered = sorted(
        eligible,
        key=lambda item: (item['component'].count('.'), candidates.index(item['component'])),
    )
    for record in ordered:
        parent = next((item['component'] for item in selected
                       if record['component'].startswith(item['component'] + '.')), None)
        if parent is None:
            selected.append(record)
        else:
            remaining.append(dict(
                component=record['component'], reason=f'covered_by_parent:{parent}'
            ))
    selected.sort(key=lambda item: candidates.index(item['component']))
    if explicit and remaining:
        failures = '; '.join(
            f"{item['component']}: {item['reason']}" for item in remaining
        )
        raise ValueError(f'Explicit graph component selection is unsupported: {failures}')
    return selected, remaining


def _restore_cuda_policy(metadata, options):
    """Recover the two separate TF32 flags carried by legacy author bundles."""
    policy = metadata.get('arithmetic_policy')
    if not isinstance(policy, dict):
        return
    # The released AnomalyCLIP and AnomalyDINO manifests use different
    # names for the same pair of settings. Never infer a policy from a
    # model name or the single aggregate 'fp32_tf32_enabled' flag.
    names = {
        'AnomalyDINOAuthorDetector': ('cudnn_tf32', 'cuda_matmul_tf32'),
        'AnomalyCLIPAuthorDeployDetector': ('cudnn_tf32_enabled', 'cuda_matmul_tf32_enabled'),
    }.get(metadata.get('detector_type'))
    if names is None or not any(key in policy for key in names):
        return
    conv, matmul = names
    requested = policy.get(conv)
    if type(requested) is not bool or policy.get(matmul) is not False:
        raise ValueError('Invalid or unsupported author CUDA arithmetic policy.')
    if options.get('native_cuda_cudnn_tf32', requested) is not requested:
        raise ValueError('Config and manifest specify different cuDNN policies.')
    options['native_cuda_cudnn_tf32'] = requested


class DeploymentBundle:
    """Load the original model/scoring and replace only the declared network block."""

    def __init__(self, root: str | Path, *, device: str = 'cpu', trusted: bool = False,
                 extension_policy=None, torchscript_mode='standard'):
        load_started = time.perf_counter()
        from .native import build_native
        self.root = Path(root).expanduser().resolve(strict=True)
        self.metadata = json.loads((self.root / 'bundle.json').read_text())
        metadata = self.metadata
        if torchscript_mode not in ('standard', 'exact'):
            raise ValueError('Unknown TorchScript execution mode.')
        if torchscript_mode == 'exact' and metadata['format'] != 'torchscript':
            raise ValueError('TorchScript exact mode requires a TorchScript bundle.')
        if metadata['schema_version'] != SCHEMA_VERSION:
            raise ValueError('Unsupported BaoIAD deployment bundle schema.')
        # Asset members are also listed in the flat bundle manifest. Verify
        # their bytes once, retaining both manifest consistency checks.
        checked_assets = _validate_asset_manifest(self.root, metadata.get('asset_manifest', {}))
        for name, expected in metadata['files'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Invalid deployment artifact path: {name}')
            path = self.root / relative
            if not path.is_file():
                raise ValueError(f'Deployment artifact changed or is missing: {name}')
            digest = checked_assets.get(relative.as_posix())
            if digest is None:
                digest = file_sha256(path)
            if digest != expected:
                raise ValueError(f'Deployment artifact changed or is missing: {name}')
        if metadata.get('trusted_checkpoint_required') and not trusted:
            raise ValueError('This legacy checkpoint requires explicit --trusted-checkpoint when loading.')
        from mmengine.config import Config
        from .modules import activate_modules
        with activate_modules(self.root, metadata.get('runtime_modules', {})):
            config = Config.fromfile(str(self.root / metadata['config']), import_custom_modules=False)
            # Asset paths are resolved against the bundle, never the caller current directory.
            mapping = {relative: str(self.root / relative)
                       for relative in metadata.get('asset_replacements', {}).values()}
            options = _map_strings(config.to_dict(), mapping)
            _restore_cuda_policy(metadata, options)
            self.native = build_native(self.root / metadata['config'], self.root / metadata['checkpoint'],
                                       device=native_device_for(metadata['format'], device), trusted=trusted, cfg_options=options)
        self.network_times_ms: list[float] = []
        self.network_component_times_ms: dict[str, list[float]] = {}
        self.identity = dict(manifest_sha256=file_sha256(self.root/'bundle.json'),
                             checkpoint_sha256=metadata['source_checkpoint_sha256'],
                             detector_type=metadata['detector_type'],
                             inference_contract_sha256=metadata['inference_contract_sha256'],
                             method=metadata['method'], format=metadata['format'], precision=metadata['precision'],
                             execution_scope=metadata['execution_scope'], device=device,
                             native_device=native_device_for(metadata['format'], device))
        self.identity['arithmetic_policy'] = self.native.math_policy
        if extension_policy is not None and metadata["format"] not in {"onnx", "openvino", "paddle"}:
            raise ValueError("Extension policies require ONNX, OpenVINO or Paddle.")
        if metadata['format'] != 'torch':
            from .backends import load_graph
            if torchscript_mode == 'exact':
                from functools import partial
                load_graph = partial(load_graph, torchscript_mode='exact')
                self.identity['torchscript_mode'] = 'exact'
            if extension_policy is not None:
                from .extension import checked_loader
                load_graph, verify_extensions = checked_loader(self.root, metadata, device, extension_policy)
            runtime_records = _install_graph_runtimes(
                self, metadata, device, load_graph
            )
            if extension_policy is not None:
                verify_extensions()
            self.identity['runtimes'] = runtime_records
            self.identity['runtime'] = runtime_records[0]['runtime']
        self.load_time_ms = (time.perf_counter() - load_started) * 1000

    def predict(self, source, *, batch_size: int = 1):
        from .modules import activate_modules
        with activate_modules(self.root, self.metadata.get('runtime_modules', {})):
            return self.native.predict(source, batch_size=batch_size)

    @contextmanager
    def measure_network(self, components=None):
        """Time the same non-overlapping network stages in native/converted bundles."""
        from .catalog import get_capabilities
        from .evaluation import synchronize
        capability = get_capabilities(self.metadata['method'])
        candidates = self.metadata.get('catalog_graph_components')
        if candidates is None:
            candidates = capability.get('graph_components_by_model', {}).get(
                self.metadata.get('detector_type'), capability['graph_components'])
        requested, explicit = _component_requests(components, candidates)
        matched = _maximal_available_components(self.native.model, requested)
        matched_names = [name for name, _module in matched]
        if explicit:
            missing = [name for name in requested if name not in matched_names]
            if missing:
                raise ValueError(
                    'Requested network components are unavailable or overlap: '
                    + ', '.join(missing)
                )
        if not matched:
            if candidates:
                raise ValueError('No catalog network component exists on the native model.')
            yield []
            return
        graph_records = self.metadata.get('graphs') or (
            [dict(component=self.metadata['component'])]
            if self.metadata['format'] != 'torch' else []
        )
        compiled = {record['component'] for record in graph_records}
        unconverted = [item for item in matched if item[0] not in compiled]
        started = {name: [] for name, _module in unconverted}
        device = self.identity['native_device']
        hooks = []

        def make_before(name):
            def before(_module, _args, _kwargs):
                synchronize(device)
                started[name].append(time.perf_counter())
            return before

        def make_after(name):
            def after(_module, _args, _kwargs, _output):
                synchronize(device)
                elapsed = (time.perf_counter() - started[name].pop()) * 1000
                self.network_times_ms.append(elapsed)
                self.network_component_times_ms.setdefault(name, []).append(elapsed)
            return after

        for name, module in unconverted:
            hooks.append(module.register_forward_pre_hook(
                make_before(name), with_kwargs=True
            ))
            hooks.append(module.register_forward_hook(
                make_after(name), with_kwargs=True
            ))
        sentinel = object()
        previous = getattr(self, '_network_timing_components', sentinel)
        self._network_timing_components = set(matched_names)
        try:
            yield matched_names
        finally:
            for hook in hooks:
                hook.remove()
            if previous is sentinel:
                del self._network_timing_components
            else:
                self._network_timing_components = previous


def _maximal_available_components(model, candidates):
    """Return unique catalog modules without timing descendants twice."""
    available = []
    seen_modules = set()
    for index, name in enumerate(candidates):
        try:
            module = model.get_submodule(name)
        except (AttributeError, KeyError):
            continue
        if id(module) in seen_modules:
            continue
        seen_modules.add(id(module))
        available.append((index, name, module))
    selected = []
    for index, name, module in sorted(
        available, key=lambda item: (item[1].count('.'), item[0])
    ):
        if any(name.startswith(parent + '.') for _i, parent, _m in selected):
            continue
        selected.append((index, name, module))
    return [(name, module) for _index, name, module in sorted(selected)]


def _install_graph_runtimes(bundle, metadata, device, load_graph):
    """Install all backend stages, including legacy single-graph bundles."""
    import numpy as np
    import torch
    from .graph import unflatten_tensors
    from .transport import pack_inputs
    from .evaluation import synchronize

    identity = getattr(bundle, 'identity', {})
    native_device = identity.get('native_device') if isinstance(identity, dict) else None
    if not native_device:
        native_device = native_device_for(metadata.get('format', 'torch'), device)

    graph_records = metadata.get('graphs')
    if not graph_records:
        graph_records = [dict(
            component=metadata['component'], graph=metadata['graph'],
            graph_root=metadata['graph_root'],
            native_output_dtypes=metadata['native_output_dtypes'],
            input_layout={'kind': 'tensor'},
        )]
    runtime_records = []

    def graph_runner(record, execute):
        tree = record['graph']['output_tree']
        native_dtypes = record['native_output_dtypes']

        def run(packed):
            array = packed.detach().cpu().numpy().astype(
                np.dtype(record['graph']['input_dtype']), copy=False
            )
            outputs = execute(array)
            if len(outputs) != len(native_dtypes):
                raise ValueError('Backend output coverage changed after export.')
            tensors = [
                torch.from_numpy(value).to(
                    device=packed.device, dtype=getattr(torch, dtype)
                )
                for value, dtype in zip(outputs, native_dtypes)
            ]
            return unflatten_tensors(tensors, tree)

        return run

    def make_forward(record, run):
        name = record['component']
        layout = record.get('input_layout', {'kind': 'tensor'})
        bundle.network_component_times_ms.setdefault(name, [])
        if not hasattr(bundle, "graph_calls"):
            bundle.graph_calls = {}
        bundle.graph_calls[name] = 0

        def deployed_forward(*args, **kwargs):
            selected = getattr(bundle, '_network_timing_components', None)
            measuring = selected is not None and name in selected
            if measuring:
                synchronize(native_device)
                started = time.perf_counter()
            packed = pack_inputs(args, kwargs, layout)
            if packed.requires_grad:
                raise ValueError(
                    'This backend component cannot participate in '
                    'test-time gradient updates.'
                )
            restored = run(packed)
            bundle.graph_calls[name] += 1
            if measuring:
                synchronize(native_device)
                elapsed = (time.perf_counter() - started) * 1000
                bundle.network_times_ms.append(elapsed)
                bundle.network_component_times_ms[name].append(elapsed)
            return restored

        return deployed_forward

    def profiled_runner(runners):
        def run(packed):
            batch = packed.shape[0] if packed.ndim else 0
            if batch not in runners:
                raise ValueError(f'Unsupported batch size {batch}; available fixed profiles: {sorted(runners)}.')
            return runners[batch](packed)
        return run

    for record in graph_records:
        component_module = bundle.native.model.get_submodule(record['component'])
        if variants := record.get('batch_profiles'):
            runners = {}
            runtime_profiles = {}
            for variant in variants:
                batch = variant['graph']['input_shape'][0]
                if (batch in runners or variant['component'] != record['component']
                        or variant['input_layout'] != record['input_layout']):
                    raise ValueError('Invalid fixed batch profile in bundle metadata.')
                execute = load_graph(variant['graph'], bundle.root / variant['graph_root'], device)
                runners[batch] = graph_runner(variant, execute)
                runtime_profiles[str(batch)] = getattr(execute, 'runtime_info', {})
            runtime_records.append(dict(component=record['component'],
                                        runtime=next(iter(runtime_profiles.values())),
                                        batch_profiles=runtime_profiles))
            component_module.forward = make_forward(record, profiled_runner(runners))
            continue
        execute = load_graph(
            record['graph'], bundle.root / record['graph_root'], device
        )
        runtime_records.append(dict(
            component=record['component'],
            runtime=getattr(execute, 'runtime_info', {}),
        ))
        component_module.forward = make_forward(record, graph_runner(record, execute))
    return runtime_records
