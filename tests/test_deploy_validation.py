"""Validation contracts that do not require optional backend SDKs."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baoiad.deploy.cli import _validate_validation_pair, main
from baoiad.deploy.evaluation import compare_predictions


def _bundle(
    root: Path,
    *,
    format: str = "torch",
    method: str = "rd",
    checkpoint: str = "checkpoint-sha",
    detector_type: str = "ReverseDistillation",
    contract: str = "contract-sha",
    manifest: str = "manifest-sha",
):
    return SimpleNamespace(
        root=root,
        metadata={
            "format": format,
            "method": method,
            "source_checkpoint_sha256": checkpoint,
            "detector_type": detector_type,
            "inference_contract_sha256": contract,
        },
        identity={"manifest_sha256": manifest},
    )


def test_validation_pair_accepts_relocated_identical_native_bundle(tmp_path):
    reference = _bundle(tmp_path / "reference", manifest="same-manifest")
    candidate = _bundle(tmp_path / "relocated", manifest="same-manifest")

    identity = _validate_validation_pair(reference, candidate)

    assert identity == {
        "method": "rd",
        "checkpoint_sha256": "checkpoint-sha",
        "detector_type": "ReverseDistillation",
        "inference_contract_sha256": "contract-sha",
    }


def test_validation_pair_accepts_matching_converted_candidate(tmp_path):
    reference = _bundle(tmp_path / "reference")
    candidate = _bundle(tmp_path / "candidate", format="openvino")

    assert _validate_validation_pair(reference, candidate)["method"] == "rd"


def test_validation_pair_rejects_same_path_and_non_native_reference(tmp_path):
    same = _bundle(tmp_path / "same")
    with pytest.raises(ValueError, match="different bundle paths"):
        _validate_validation_pair(same, same)

    reference = _bundle(tmp_path / "reference", format="onnx")
    candidate = _bundle(tmp_path / "candidate", format="onnx")
    with pytest.raises(ValueError, match="original torch bundle"):
        _validate_validation_pair(reference, candidate)


@pytest.mark.parametrize(
    ("field", "override"),
    [
        ("method", {"method": "patchcore"}),
        ("checkpoint_sha256", {"checkpoint": "different-checkpoint"}),
        ("detector_type", {"detector_type": "PatchCore"}),
        ("inference_contract_sha256", {"contract": "different-contract"}),
    ],
)
def test_validation_pair_rejects_identity_mismatch(tmp_path, field, override):
    reference = _bundle(tmp_path / "reference")
    candidate = _bundle(tmp_path / "candidate", **override)

    with pytest.raises(ValueError, match=field):
        _validate_validation_pair(reference, candidate)


def test_validation_pair_rejects_missing_contract_identity(tmp_path):
    reference = _bundle(tmp_path / "reference")
    candidate = _bundle(tmp_path / "candidate")
    del candidate.metadata["inference_contract_sha256"]

    with pytest.raises(ValueError, match="candidate has no inference_contract_sha256"):
        _validate_validation_pair(reference, candidate)


def test_integer_and_boolean_outputs_are_exact_regardless_of_tolerance():
    reference = [{
        "input_id": "sample",
        "pred_label": np.asarray(0, dtype=np.float32),
        "pred_count": np.asarray(2, dtype=np.int64),
        "pred_flag": np.asarray(False),
        "pred_score": np.asarray(0.2, dtype=np.float32),
    }]
    candidate = [{
        "input_id": "sample",
        "pred_label": np.asarray(1, dtype=np.float32),
        "pred_count": np.asarray(3, dtype=np.int64),
        "pred_flag": np.asarray(True),
        "pred_score": np.asarray(0.25, dtype=np.float32),
    }]

    result = compare_predictions(reference, candidate, atol=1.0, rtol=1.0)

    assert result["fields"]["pred_label"]["within_tolerance"] == 0
    assert result["fields"]["pred_count"]["within_tolerance"] == 0
    assert result["fields"]["pred_flag"]["within_tolerance"] == 0
    assert result["fields"]["pred_score"]["within_tolerance"] == 1
    assert result["all_within_tolerance"] is False


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_relative_tolerance_is_anchored_to_reference_at_asymmetric_boundaries(sign):
    reference = [{"input_id": "sample", "pred_score": np.float64(sign * 100.0)}]

    inside = [{"input_id": "sample", "pred_score": np.float64(sign * 90.5)}]
    inside_result = compare_predictions(reference, inside, atol=0.0, rtol=0.1)
    assert inside_result["all_within_tolerance"] is True

    outside = [{"input_id": "sample", "pred_score": np.float64(sign * 110.5)}]
    outside_result = compare_predictions(reference, outside, atol=0.0, rtol=0.1)
    assert outside_result["all_within_tolerance"] is False


def test_signed_zero_is_exact_value_equality_but_not_byte_equality():
    positive_zero = np.asarray(0.0, dtype=np.float32)
    negative_zero = np.asarray(-0.0, dtype=np.float32)
    assert np.array_equal(positive_zero, negative_zero)
    assert positive_zero.tobytes() != negative_zero.tobytes()

    result = compare_predictions(
        [{"input_id": "sample", "pred_score": positive_zero}],
        [{"input_id": "sample", "pred_score": negative_zero}],
    )

    assert result["all_exact"] is True
    assert result["all_within_tolerance"] is True


def test_explanation_is_compared_exactly_and_required_on_both_sides():
    reference = [{
        "input_id": "sample",
        "pred_label": 1,
        "explanation": "YES: crack detected",
    }]
    candidate = [{
        "input_id": "sample",
        "pred_label": 1,
        "explanation": "NO: surface is normal",
    }]

    result = compare_predictions(reference, candidate, atol=100, rtol=100)
    assert result["fields"]["explanation"]["within_tolerance"] == 0
    assert result["all_within_tolerance"] is False

    del candidate[0]["explanation"]
    with pytest.raises(ValueError, match="field coverage"):
        compare_predictions(reference, candidate)


@pytest.mark.parametrize("reference_batch_size", [None, 32])
def test_val_uses_resolved_source_manifest_for_both_bundles(tmp_path, monkeypatch, reference_batch_size):
    image = tmp_path / "rgb.png"
    xyz = tmp_path / "xyz.tiff"
    image.write_bytes(b"rgb")
    xyz.write_bytes(b"xyz")
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({
        "img_path": image.name,
        "xyz_path": xyz.name,
        "input_id": "paired-sample",
    }))
    reference_path = tmp_path / "reference"
    candidate_path = tmp_path / "candidate"
    reference_path.mkdir()
    candidate_path.mkdir()
    seen = []

    class FakeBundle:
        def __init__(self, root, **_kwargs):
            self.root = Path(root).resolve()
            self.metadata = {
                "format": "torch" if self.root == reference_path else "openvino",
                "method": "cfm",
                "source_checkpoint_sha256": "checkpoint-sha",
                "detector_type": "CFMDetector",
                "inference_contract_sha256": "contract-sha",
            }
            self.identity = {
                "manifest_sha256": self.root.name,
                "method": "cfm",
            }

            self.native = SimpleNamespace()
            self.graph_calls = {"encoder": 0}

        def predict(self, source, *, batch_size):
            if self.native._validation_observer:
                self.graph_calls["encoder"] += 1
                self.native._validation_observer(["paired-sample"])
            seen.append((source, batch_size))
            return [{
                "input_id": "paired-sample",
                "pred_score": np.float32(0.5),
            }]

    monkeypatch.setattr("baoiad.deploy.bundle.DeploymentBundle", FakeBundle)
    output = tmp_path / "validation.json"

    argv = [
        "val",
        "--model", str(candidate_path),
        "--reference", str(reference_path),
        "--source-manifest", str(manifest),
        "--output", str(output),
        "--batch-size", "1",
    ]
    if reference_batch_size is not None:
        argv += ["--reference-batch-size", str(reference_batch_size)]
    result = main(argv)

    assert result == 0
    assert len(seen) == 2
    assert [batch for _, batch in seen] == [reference_batch_size or 1, 1]
    for source, _ in seen:
        assert source == [{
            "img_path": str(image.resolve()),
            "xyz_path": str(xyz.resolve()),
            "input_id": "paired-sample",
        }]
    receipt = json.loads(output.read_text())
    assert receipt["reference_batch_size"] == (reference_batch_size or 1)
    assert receipt["candidate_batch_size"] == 1
    assert receipt["validation_identity"]["detector_type"] == "CFMDetector"
    assert receipt["input_identity"][0]["img_path"]["sha256"]
    assert receipt["input_identity"][0]["xyz_path"]["sha256"]


def test_identical_infinities_are_invalid_outputs():
    values = [dict(input_id='same', pred_score=np.float32(np.inf))]
    result = compare_predictions(values, values)
    assert not result['all_exact']
    assert not result['all_within_tolerance']
    assert result['rows'][0]['fields']['pred_score']['finite'] is False
