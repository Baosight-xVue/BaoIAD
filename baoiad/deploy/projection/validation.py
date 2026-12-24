"""Evaluate the actual contribution of a projected layer to the model output."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from os import fspath

from .bridge import MountedProjection, _read
from ..strict import CallTrace, capture, check_predictions, fingerprint


@contextmanager
def _observe(model, names):
    events = []

    def hook(name):
        def record(module, args, output):
            x, = args
            events.append(dict(component=name, input=fingerprint(x.detach().cpu().numpy()),
                               output=fingerprint(output.detach().cpu().numpy())))
        return record

    with ExitStack() as handlers:
        for name in names:
            handle = model.get_submodule(name).register_forward_hook(hook(name))
            handlers.callback(handle.remove)
        yield events


def validate_projection(native, artifact, source, *, target, fields, plugin=None, loader=None,
                        batch_size=1, device="cpu", trusted=False, atol=1e-6, rtol=1e-5):
    """Run a conventional Conv2d path and its independently reloaded hybrid.

    Validates only the supplied input sequence. Class completeness requires a
    separate frozen manifest. Methods with special ordering, packed weights or
    test-time adaptation must implement those protocols explicitly.
    """
    from pathlib import Path
    from ..bundle import DeploymentBundle, file_sha256, source_identity
    from ..evaluation import compare_predictions
    from ..native import _expand_sources

    root, folder = Path(native).resolve(strict=True), Path(artifact).resolve(strict=True)
    manifest = file_sha256(root / "bundle.json")
    artifact_id = file_sha256(folder / "projection.json")
    meta = _read(folder)
    if meta["native_id"] != manifest or meta["format"] != target:
        raise ValueError("The component artifact and native state do not match.")
    records = _expand_sources(source)
    ids = [fspath(row["img_path"]) if row.get("img_path") is not None else f"array:{index}"
           for index, row in enumerate(records)]
    fields = tuple(fields)
    if not ids or not all(ids) or len(set(ids)) != len(ids) or not fields:
        raise ValueError("Specify unique inputs and the complete output field set.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("A positive batch size is required.")
    inputs = source_identity(records)
    layers = list(dict.fromkeys(item["component"] for item in meta["profiles"]))
    original = DeploymentBundle(root, device=device, trusted=trusted)
    if original.metadata["format"] != "torch":
        raise ValueError("An original native bundle is required.")
    reference_batches = []
    with _observe(original.native.model, layers) as left, capture(original.native, reference_batches.append):
        reference = original.predict(records, batch_size=batch_size)
    expected = check_predictions(reference, ids, fields)
    if source_identity(records) != inputs:
        raise ValueError("The reference changed the supplied inputs.")
    reference_identity = original.identity
    del original
    candidate = DeploymentBundle(root, device=device, trusted=trusted)
    if candidate.identity != reference_identity or candidate.metadata["format"] != "torch":
        raise ValueError("The candidate host state differs from the native reference.")
    with MountedProjection(candidate.native.model, manifest, folder, target=target, plugin=plugin,
                           loader=loader) as mounted:
        trace = CallTrace(mounted.counts, layers)
        with _observe(candidate.native.model, layers) as right, capture(candidate.native, trace):
            outputs = candidate.predict(records, batch_size=batch_size)
        actual = check_predictions(outputs, ids, fields)
        active = trace.finish(ids)
        stats = mounted.finish()
        scope = dict(mounted.scope, **stats)
    if (not active or reference_batches != [item["input_ids"] for item in trace.batches]
            or reference_batches != [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]):
        raise ValueError("Every declared component must execute in every matched inference batch.")
    if (source_identity(records) != inputs or file_sha256(root / "bundle.json") != manifest
            or file_sha256(folder / "projection.json") != artifact_id or _read(folder) != meta
            or check_predictions(reference, ids, fields) != expected):
        raise ValueError("Inputs, reference fields, or deployment artifacts changed during validation.")
    result = compare_predictions(reference, outputs, atol=atol, rtol=rtol)
    result.update(scope=scope, source=inputs, native=reference_identity, batch_calls=trace.batches,
                  reference_fingerprints=expected, candidate_fingerprints=actual,
                  feature_fingerprints_equal=bool(left) and left == right,
                  projection_and_outputs_bitwise=bool(left) and left == right and expected == actual)
    return result
