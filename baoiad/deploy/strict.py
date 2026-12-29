"""Fail-closed validation of live deployment. Keep the public prediction API unchanged."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluation import _prediction_array, _prediction_fields


def fingerprint(value):
    """Retain scalar width, dimensions and signed zero. Never coerce outputs to FP32."""
    a = np.asarray(value)
    if not a.size or a.dtype.kind not in "biufc" or not np.isfinite(a).all():
        raise ValueError("Bitwise validation needs nonempty, finite numeric fields.")
    return dict(dtype=a.dtype.str, shape=list(a.shape), sha256=sha256(a.tobytes("C")).hexdigest())


def check_predictions(rows, input_ids, fields):
    """A missing output on both sides is an error too."""
    fields = tuple(fields)
    expected = set(fields)
    if (not expected or len(expected) != len(fields)
            or not all(isinstance(f, str) and f.startswith("pred_") for f in expected)):
        raise ValueError("Specify the complete expected pred_* field set.")
    if not input_ids or len(input_ids) != len(set(input_ids)) or not all(input_ids):
        raise ValueError("A nonempty sequence of unique input IDs is required.")
    if len(rows) != len(input_ids):
        raise ValueError("Incomplete input coverage.")
    records = []
    for index, (row, key) in enumerate(zip(rows, input_ids)):
        if row.get("input_id") != key:
            raise ValueError(f"Missing or misordered prediction at index {index}.")
        actual = _prediction_fields(row)
        if actual != expected:
            raise ValueError(f"Output contract differs at index {index}: {sorted(actual)} vs {sorted(expected)}.")
        values = {n: fingerprint(_prediction_array(n, row[n])) for n in sorted(actual)}
        records.append(dict(input_id=key, fields=values))
    return records


class CallTrace:
    """Log successful graph calls attributable to each original inference batch."""

    def __init__(self, counts, required):
        self.counts = counts
        self.required = tuple(dict.fromkeys(required))
        if not self.required or not all(isinstance(n, str) and n for n in self.required):
            raise ValueError("Select at least one deployed component.")
        self.batches = []
        self.previous = self._snapshot()

    def _snapshot(self):
        counts = dict(self.counts)
        if any(type(c) is not int or c < 0 for c in counts.values()):
            raise ValueError("Invalid execution counters.")
        return counts

    def __call__(self, ids):
        now = self._snapshot()
        if not ids or any(now.get(k, -1) < v for k, v in self.previous.items()):
            raise ValueError("Invalid inference batch or reset graph counters.")
        delta = {k: v - self.previous.get(k, 0) for k, v in now.items()}
        self.batches.append(dict(input_ids=list(ids), calls=delta,
                                 missing=[k for k in self.required if not delta.get(k)]))
        self.previous = now

    def finish(self, input_ids):
        mapped = [uid for batch in self.batches for uid in batch["input_ids"]]
        if not input_ids or mapped != list(input_ids) or self.previous != self._snapshot():
            raise ValueError("Graph trace does not cover the declared input sequence.")
        return not any(b["missing"] for b in self.batches)


@contextmanager
def capture(native, trace=None):
    """Preserve zero-rank predictions and enable original-batch instrumentation."""
    if hasattr(native, "_validation_observer"):
        raise RuntimeError("A validation is already using this native model.")
    from baoiad.models.predict_utils import preserve_score_dtype
    native._validation_observer = trace
    token = preserve_score_dtype.set(True)
    try:
        yield
    finally:
        preserve_score_dtype.reset(token)
        del native._validation_observer


def validation_inputs(source, *, allow_repeats=False):
    from .native import _expand_sources

    records = _expand_sources(source)
    # Normalize mapping inputs just like the CLI manifest and plain file inputs.
    # _expand_sources copied each mapping, so the caller's paths remain intact.
    for row in records:
        if row.get("img_path") is not None:
            if not str(row["img_path"]).strip():
                raise ValueError("img_path cannot be empty.")
            row["img_path"] = str(Path(row["img_path"]).expanduser().resolve())
    paths = [row.get("img_path") or f"array:{i}" for i, row in enumerate(records)]
    ids = [row.get("input_id", path) for row, path in zip(records, paths)]
    if not ids or any(not isinstance(key, str) or not key.strip() for key in ids) or len(ids) != len(set(ids)):
        raise ValueError("A nonempty sequence of unique input IDs is required.")
    if len(set(paths)) != len(paths) and not allow_repeats:
        raise ValueError("Repeated images require --allow-repeats and unique visit IDs.")
    return records, ids, len(set(paths))


def strict_pair(reference, candidate, source, *, fields, required, batch_size, reference_batch_size,
                allow_repeats=False):
    """Verify the provided source list. Dataset completeness is checked separately."""
    from .bundle import source_identity
    from .cli import _validate_validation_pair
    _validate_validation_pair(reference, candidate)
    if candidate.metadata["format"] not in {"torchscript", "onnx", "openvino", "paddle", "coreml", "coreai", "tensorrt"}:
        raise ValueError("Strict validation requires a deployed candidate.")
    if reference.native.model is candidate.native.model:
        raise ValueError("Independent model instances are required.")
    records, ids, _ = validation_inputs(source, allow_repeats=allow_repeats)
    fields = tuple(fields)
    if not fields:
        raise ValueError("Specify the expected prediction fields.")
    identity = source_identity(records)
    calls = getattr(candidate, "graph_calls", {})
    if not calls:
        raise ValueError("No deployed components were registered.")
    trace = CallTrace(calls, required or list(calls))
    with capture(reference.native):
        original = reference.predict(records, batch_size=reference_batch_size)
    expected = check_predictions(original, ids, fields)
    if source_identity(records) != identity:
        raise ValueError("Reference prediction changed the validation inputs.")
    with capture(candidate.native, trace):
        deployed = candidate.predict(records, batch_size=batch_size)
    observed = check_predictions(deployed, ids, fields)
    if source_identity(records) != identity or check_predictions(original, ids, fields) != expected:
        raise ValueError("Validation inputs or reference predictions changed during inference.")
    return original, deployed, dict(
        all_batches_executed=trace.finish(ids), batch_calls=trace.batches,
        reference_fingerprints=expected, candidate_fingerprints=observed,
        all_fingerprints_equal=observed == expected)
