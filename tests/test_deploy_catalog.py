import json
from pathlib import Path
import re

import pytest

from baoiad.deploy.catalog import ALL_METHODS, get_capabilities
from baoiad.method_inventory import METHODS as CORE_METHODS


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_catalog_contains_exactly_51_unique_methods():
    slugs = [method.slug for method in ALL_METHODS]
    displays = [method.display.casefold() for method in ALL_METHODS]

    assert len(ALL_METHODS) == 51
    assert len(slugs) == len(set(slugs))
    assert len(displays) == len(set(displays))
    assert slugs[:37] == [method.slug for method in CORE_METHODS]
    assert set(slugs[37:]) == {
        "anomalyvfm", "csflow", "fre", "inpformer", "l2bt", "patchflow",
        "stfpm", "mhpatchcore", "generalad", "cfm", "foundad", "rad",
        "vlmad", "superadd",
    }


def test_every_catalog_config_exists():
    missing = [
        config_path
        for method in ALL_METHODS
        for config_path in method.config_paths
        if not (REPO_ROOT / config_path).is_file()
    ]
    assert missing == []


def test_catalog_model_types_cover_config_registry_types():
    for method in ALL_METHODS:
        configured_types = set()
        for config_path in method.config_paths:
            text = (REPO_ROOT / config_path).read_text()
            match = re.search(
                r"\bmodel\s*=\s*dict\s*\(\s*\n?\s*type\s*=\s*['\"]([^'\"]+)",
                text,
            )
            if match:
                configured_types.add(match.group(1))
        assert configured_types
        assert configured_types.issubset(method.model_types)


def test_capabilities_are_json_serializable_planning_records():
    records = get_capabilities()

    assert len(records) == 51
    json.dumps(records)
    assert all(isinstance(record["graph_components"], list) for record in records)
    assert all(
        isinstance(record["graph_components_by_model"], dict)
        for record in records
    )
    assert all(
        isinstance(record["required_state_by_model"], dict)
        for record in records
    )
    assert all(record["model_types"] for record in records)
    assert all(record["candidate_backends"] for record in records)
    assert all(record["validated_backends"] == [] for record in records)
    assert all(record["validation_receipts"] == [] for record in records)


def test_method_lookup_accepts_slug_and_display_name():
    by_slug = get_capabilities("mhpatchcore")
    by_display = get_capabilities("MH-PatchCore")

    assert by_slug == by_display
    assert by_slug["display"] == "MH-PatchCore"

    with pytest.raises(KeyError, match="Unknown deployment method"):
        get_capabilities("not-a-method")


def test_special_execution_contracts_are_explicit():
    musc = get_capabilities("musc")
    anovl = get_capabilities("anovl")
    cfm = get_capabilities("cfm")
    vlmad = get_capabilities("vlmad")
    patchcore = get_capabilities("patchcore")

    assert musc["execution_requirements"] == ["transductive_group"]
    assert musc["deployment_strategy"] == "staged_graphs_native_orchestration"
    assert musc["graph_components_by_model"] == {
        "MuScDetector": [],
        "MuScAuthorDetector": [],
        "MuScAuthorDeployDetector": ["backbone.visual_graph"],
    }
    assert "test_time_gradients" in anovl["execution_requirements"]
    assert anovl["deployment_strategy"] == "native_only"
    assert cfm["input_contract"] == "paired_rgb+organized_xyz"
    assert "rgbxyz" in cfm["execution_requirements"]
    assert vlmad["output_contract"] == "pred_label+explanation"
    assert vlmad["candidate_backends"] == ["native_transformers", "native_ollama"]
    assert vlmad["graph_components"] == []
    assert "fit_state" in patchcore["execution_requirements"]
    assert patchcore["graph_components"] == ["backbone", "neck"]


def test_candidate_backend_never_implies_validation():
    for method in ALL_METHODS:
        assert method.validated_backends == ()
        assert method.validation_receipts == ()
        assert set(method.validated_backends).issubset(method.candidate_backends)


def test_multistage_graph_catalog_covers_source_confirmed_prediction_modules():
    assert get_capabilities("rd")["graph_components"] == [
        "teacher", "ocbe", "student",
    ]
    assert get_capabilities("efficientad")["graph_components"] == [
        "teacher", "student", "ae",
    ]
    assert get_capabilities("csflow")["graph_components"] == [
        "core.feature_extractor", "core.graph",
    ]
    assert get_capabilities("stfpm")["graph_components"] == [
        "core.teacher_model", "core.student_model",
    ]
    assert get_capabilities("uflow")["graph_components"] == [
        "feature_extractor", "flow",
    ]
    assert get_capabilities("differnet")["graph_components"] == [
        "backbone_features", "flow",
    ]
    assert get_capabilities("cflow")["graph_components"] == [
        "backbone", "flows.0", "flows.1", "flows.2",
    ]
    assert get_capabilities("fastflow")["graph_components"] == [
        "backbone", "norms.0", "norms.1", "norms.2",
        "flows.0", "flows.1", "flows.2",
    ]
    assert get_capabilities("patchflow")["graph_components"] == [
        "core.feature_extractor", "core.flow",
    ]
    assert get_capabilities("inpformer")["graph_components"] == [
        "core.encoder", "core.aggregation.0", "core.bottleneck.0",
        "core.decoder.0", "core.decoder.1", "core.decoder.2",
        "core.decoder.3", "core.decoder.4", "core.decoder.5",
        "core.decoder.6", "core.decoder.7",
    ]
    assert get_capabilities("cfm")["graph_components"] == [
        "core.feature_extractors.extractors", "core.xyz_to_rgb_mapper",
        "core.rgb_to_xyz_mapper",
    ]


def test_fre_graph_and_state_boundaries_are_detector_specific():
    fre = get_capabilities("fre")

    assert fre["graph_components_by_model"] == {
        "FREDetector": ["core.feature_extractor", "core.fre_model"],
        "PaperShapedFREPCADetector": ["core.feature_extractor"],
        "FREAuthorPCADetector": ["feature_extractor"],
    }
    assert fre["required_state_by_model"] == {
        "FREDetector": [
            "feature_extractor_weights", "reconstruction_model_weights",
        ],
        "PaperShapedFREPCADetector": [
            "feature_extractor_weights", "pca_state",
        ],
        "FREAuthorPCADetector": [
            "feature_extractor_weights", "pca_state",
        ],
    }
    assert fre["model_types"] == [
        "FREDetector", "PaperShapedFREPCADetector", "FREAuthorPCADetector",
    ]


def test_graph_boundary_sets_never_mix_ancestors_and_descendants():
    for record in get_capabilities():
        boundary_sets = [record["graph_components"]]
        boundary_sets.extend(record["graph_components_by_model"].values())
        for components in boundary_sets:
            for index, component in enumerate(components):
                assert not any(
                    other.startswith(component + ".")
                    or component.startswith(other + ".")
                    for other in components[index + 1:]
                ), (record["slug"], components)


def test_public_result_methods_resolve_to_their_configs_and_formats():
    import csv

    def rows(name):
        with (REPO_ROOT / "results" / name).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    methods = rows("reproduction.csv")
    deployment = rows("deployment.csv")
    assert len(methods) == len({m["method_id"] for m in methods}) == 49
    assert len(deployment) == 294
    for method in methods:
        key = method["method_id"]
        record = get_capabilities(key)
        assert set(method["config_paths"].split(" | ")) <= set(record["config_paths"])
        group = [r for r in deployment if r["method_id"] == key]
        assert {r["format"] for r in group} == {
            "TorchScript", "ONNX", "OpenVINO", "Core ML", "TensorRT", "PaddlePaddle"
        }
        for field in ("category", "sample_list_sha256", "unique_test_images", "checked_outputs"):
            assert len({r[field] for r in group}) == 1
