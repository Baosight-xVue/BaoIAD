"""Dependency-light deployment planning catalog for BaoIAD's 51 methods.

The catalog describes *candidate* graph boundaries.  It deliberately does not
claim that a backend or hardware target works until a validation receipt is
attached by the deployment validation layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from baoiad.method_inventory import METHODS as LEGACY_METHODS
from baoiad.method_inventory import MethodEntry


@dataclass(frozen=True)
class DeploymentCapability:
    """A method-specific deployment plan, independent of optional ML stacks."""

    slug: str
    display: str
    family: str
    model_types: tuple[str, ...]
    config_paths: tuple[str, ...]
    execution_requirements: tuple[str, ...]
    checkpoint_policy: str
    input_contract: str
    output_contract: str
    graph_components: tuple[str, ...]
    graph_components_by_model: tuple[tuple[str, tuple[str, ...]], ...]
    deployment_strategy: str
    required_state: tuple[str, ...]
    required_state_by_model: tuple[tuple[str, tuple[str, ...]], ...]
    candidate_backends: tuple[str, ...]
    validated_backends: tuple[str, ...] = ()
    validation_receipts: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-serializable planning record."""
        return {
            "slug": self.slug,
            "display": self.display,
            "family": self.family,
            "model_types": list(self.model_types),
            "config_paths": list(self.config_paths),
            "execution_requirements": list(self.execution_requirements),
            "checkpoint_policy": self.checkpoint_policy,
            "input_contract": self.input_contract,
            "output_contract": self.output_contract,
            "graph_components": list(self.graph_components),
            "graph_components_by_model": {
                model_type: list(components)
                for model_type, components in self.graph_components_by_model
            },
            "deployment_strategy": self.deployment_strategy,
            "required_state": list(self.required_state),
            "required_state_by_model": {
                model_type: list(state)
                for model_type, state in self.required_state_by_model
            },
            "candidate_backends": list(self.candidate_backends),
            "validated_backends": list(self.validated_backends),
            "validation_receipts": list(self.validation_receipts),
            "limitations": list(self.limitations),
        }


ANOMALIB14_METHODS: tuple[MethodEntry, ...] = (
    MethodEntry("anomalyvfm", "AnomalyVFM", "Vision foundation / zero-shot",
                ("configs/anomalib14/anomalyvfm.py", "configs/anomalib14/anomalyvfm_author_deploy.py"), "", ""),
    MethodEntry("csflow", "CSFlow", "Normalizing flow",
                ("configs/anomalib14/csflow.py", "configs/anomalib14/csflow_author_largest.py"), "", ""),
    MethodEntry("fre", "FRE-PCA", "Feature-memory / density",
                ("configs/anomalib14/fre.py", "configs/anomalib14/fre_pca.py",
                 "configs/anomalib14/fre_author_b5_pca_456_mvtec.py"), "", ""),
    MethodEntry("inpformer", "INP-Former", "Reconstruction / ViT",
                ("configs/anomalib14/inpformer.py",), "", ""),
    MethodEntry("l2bt", "L2BT", "Knowledge distillation",
                ("configs/anomalib14/l2bt.py", "configs/anomalib14/l2bt_author_deploy.py"), "", ""),
    MethodEntry("patchflow", "PatchFlow", "Normalizing flow",
                ("configs/anomalib14/patchflow.py",), "", ""),
    MethodEntry("stfpm", "STFPM", "Knowledge distillation",
                ("configs/anomalib14/stfpm.py", "configs/stfpm/stfpm_author_release.py"), "", ""),
    MethodEntry("mhpatchcore", "MH-PatchCore", "Feature-memory / density",
                ("configs/anomalib14/mhpatchcore.py", "configs/anomalib14/mhpatchcore_author_deploy.py"), "", ""),
    MethodEntry("generalad", "GeneralAD", "Discriminative",
                ("configs/anomalib14/generalad.py", "configs/anomalib14/generalad_author_deploy.py"), "", ""),
    MethodEntry("cfm", "CFM", "RGB+3D multimodal",
                ("configs/anomalib14/cfm.py", "configs/anomalib14/cfm_rgbxyz.py"), "", ""),
    MethodEntry("foundad", "FoundAD", "Few-shot / registration",
                ("configs/anomalib14/foundad.py",), "", ""),
    MethodEntry("rad", "RAD", "Feature-memory / density",
                ("configs/anomalib14/rad.py", "configs/anomalib14/rad_author_shared_deploy.py"), "", ""),
    MethodEntry("vlmad", "VLM-AD", "Vision-language / foundation",
                ("configs/anomalib14/vlmad.py",), "", ""),
    MethodEntry("superadd", "SuperADD", "Feature-memory / density",
                ("configs/anomalib14/superadd.py", "configs/anomalib14/superadd_author_deploy.py"), "", ""),
)


# Exact ``nn.Module.get_submodule`` paths observed in the registered detector
# source.  These are graph-boundary candidates, not validation claims.  An empty
# tuple is intentional when no tensor graph can preserve the native contract.
_GRAPH_COMPONENTS: dict[str, tuple[str, ...]] = {
    "glass": ("feature_extractor",),
    "dinomaly": ("encoder",),
    "simplenet": ("feature_extractor", "projection", "discriminator"),
    "rdpp": (
        "teacher_conv1", "teacher_bn1", "teacher_relu", "teacher_maxpool",
        "teacher_layer1", "teacher_layer2", "teacher_layer3", "proj_layer",
        "ocbe", "student",
    ),
    "ast": ("feature_extractor", "teacher", "student"),
    "rd": ("teacher", "ocbe", "student"),
    "uninet": ("teachers.0",),
    "supersimplenet": ("feature_extractor",),
    "vitad": ("net_t",),
    "uflow": ("feature_extractor", "flow"),
    "efficientad": ("teacher", "student", "ae"),
    "patchcore": ("backbone", "neck"),
    "destseg": ("teacher_net", "student_net", "segmentation_net"),
    "musc": (),
    "memseg": ("backbone", "decoder"),
    "anomalydino": ("backbone",),
    "cflow": ("backbone", "flows.0", "flows.1", "flows.2"),
    "draem": ("encoder_recon", "decoder_recon", "encoder_disc", "decoder_disc"),
    "padim": ("backbone",),
    "cfa": ("backbone", "descriptor"),
    "aaclip": ("adapted_model",),
    "differnet": ("backbone_features", "flow"),
    "dfm": ("backbone",),
    "fastflow": (
        "backbone", "norms.0", "norms.1", "norms.2",
        "flows.0", "flows.1", "flows.2",
    ),
    "uniad": ("backbone",),
    "anovl": ("clip.visual",),
    "anomalyclip": ("clip.visual",),
    "dsr": ("discrete_latent_model",),
    "winclip": ("clip.visual",),
    "regad": ("backbone",),
    "cutpaste": ("backbone",),
    "pyramidflow": ("core",),
    "nsa": ("model",),
    "adaclip": ("clip.visual",),
    "dfkde": ("backbone",),
    "saaplus": ("saliency_backbone",),
    "ganomaly": ("generator",),
    "anomalyvfm": ("core.model",),
    "csflow": ("core.feature_extractor", "core.graph"),
    "fre": ("core.feature_extractor", "core.fre_model"),
    "inpformer": (
        "core.encoder", "core.aggregation.0", "core.bottleneck.0",
        "core.decoder.0", "core.decoder.1", "core.decoder.2", "core.decoder.3",
        "core.decoder.4", "core.decoder.5", "core.decoder.6", "core.decoder.7",
    ),
    "l2bt": ("core.teacher", "core.backward_net", "core.forward_net"),
    "patchflow": ("core.feature_extractor", "core.flow"),
    "stfpm": ("core.teacher_model", "core.student_model"),
    "mhpatchcore": ("core.feature_extractor",),
    "generalad": ("core.feature_extractor", "core.discriminator"),
    "cfm": (
        "core.feature_extractors.extractors", "core.xyz_to_rgb_mapper",
        "core.rgb_to_xyz_mapper",
    ),
    "foundad": ("core.encoder", "core.projector"),
    "rad": ("core.feature_extractor",),
    "vlmad": (),
    "superadd": ("core.patch_exec", "core.backbone"),
}

_GRAPH_COMPONENTS_BY_MODEL: dict[str, dict[str, tuple[str, ...]]] = {
    "anomalyvfm": {"AnomalyVFMAuthorDeployDetector": ("core",)},
    "rad": {"RADAuthorDeployDetector": ("backbone",)},
    "superadd": {"SuperADDAuthorDeployDetector": ("encoder_3", "encoder_6", "encoder_12", "encoder_14")},
    "generalad": {"GeneralADAuthorDeployDetector": ("core",)},
    "adaclip": {"AdaCLIPAuthorDeployDetector": ("author_graph",)},
    "musc": {
        "MuScDetector": (),
        "MuScAuthorDetector": (),
        "MuScAuthorDeployDetector": ("backbone.visual_graph",),
    },
    "pyramidflow": {"PyramidFlowAuthorDeployDetector": ("core",)},
    "anomalyclip": {"AnomalyCLIPAuthorDeployDetector": ("author_graph",)},
    "aaclip": {"AACLIPAuthorDeployDetector": ("author_score",)},
    "uflow": {"UFlowAuthorDeployDetector": ("feature_extractor", "flow")},
    "rdpp": {"RDPPAuthorDeployDetector": ("encoder", "proj", "bn", "decoder")},
    "uninet": {"UniNetSource1203DeployDetector": ("source",)},
    "uniad": {"UniADAuthorDeployDetector": ("network",)},
    "saaplus": {"SAAPlusAuthorCohortDeployDetector": ()},
    "inpformer": {"InpformerAuthorDeployDetector": ("network",)},
    "glass": {"GLASSAuthorReferenceDetector": ("feature_extractor", "projection", "discriminator")},
    "dinomaly": {"DinomalyAuthorReleaseDetector": ("net",)},
    "stfpm": {"STFPMAuthorReleaseDetector": ("teacher", "student")},
    "cfa": {"CFAAuthorDetector": ("descriptor",)},
    "ganomaly": {"GanomalyAuthorDeployDetector": ("author_batch_graph",)},
    "foundad": {"FoundADAuthorDeployDetector": ("encoder", "predictor")},
    "l2bt": {"L2BTAuthorDeployDetector": ("teacher", "backward_net", "forward_net")},
    "patchcore": {"PatchCoreAmazonAuthorDeployDetector": ("encoder",)},
    "mhpatchcore": {"MHPatchCoreAuthorDeployDetector": ("encoder",)},
    "patchflow": {"PatchFlowAuthorDeployDetector": ("detector",)},
    "memseg": {"MemSegAuthorDeployDetector": ("memory_features", "projection")},
    "fre": {
        "FREDetector": ("core.feature_extractor", "core.fre_model"),
        "PaperShapedFREPCADetector": ("core.feature_extractor",),
        "FREAuthorPCADetector": ("feature_extractor",),
    },
}

_MODEL_TYPES: dict[str, tuple[str, ...]] = {
    "glass": ("GLASSDetector", "GLASSAuthorReferenceDetector"),
    "dinomaly": ("DinomalyDetector", "DinomalyAuthorReleaseDetector"),
    "simplenet": ("SimpleNetDetector",), "rdpp": ("RDPPDetector", "RDPPAuthorDeployDetector"),
    "ast": ("ASTDetector", "ASTPaperRGBDetector"), "rd": ("ReverseDistillation",),
    "uninet": ("UniNetDetector", "UniNetSource1203DeployDetector"),
    "supersimplenet": ("SuperSimpleNetDetector", "SuperSimpleNetReleaseDetector"),
    "vitad": ("ViTADDetector",), "uflow": ("UFlowDetector", "UFlowAuthorDeployDetector"),
    "efficientad": ("EfficientADDetector", "EfficientADPaperReferenceDetector"),
    "patchcore": ("PatchCore", "PatchCoreAmazonAuthorDeployDetector"),
    "destseg": ("DeSTSegDetector", "DeSTSegAuthorOutputDetector"),
    "musc": ("MuScDetector", "MuScAuthorDetector", "MuScAuthorDeployDetector"),
    "memseg": ("MemSegDetector", "MemSegAuthorDeployDetector"), "anomalydino": ("AnomalyDINODetector",),
    "cflow": ("CFlowDetector",), "draem": ("DRAEMDetector", "DRAEMReleaseDetector"),
    "padim": ("PaDiMDetector", "PaDiMCheckpointReference"), "cfa": ("CFADetector", "CFAAuthorDetector"),
    "aaclip": ("AACLIPDetector", "AACLIPAuthorDeployDetector"), "differnet": ("DifferNetDetector",),
    "dfm": ("DFMDetector",), "fastflow": ("FastFlowDetector",),
    "uniad": ("UniADDetector", "UniADAuthorDeployDetector"), "anovl": ("AnoVLDetector",),
    "anomalyclip": ("AnomalyCLIPOfficialDetector", "AnomalyCLIPAuthorDeployDetector"), "dsr": ("DSRDetector",),
    "winclip": ("WinClipDetector",), "regad": ("RegADDetector",),
    "cutpaste": ("CutPasteDetector",), "pyramidflow": ("PyramidFlowDetector", "PyramidFlowAuthorDeployDetector"),
    "nsa": ("NSADetector",), "adaclip": ("AdaCLIPDetector", "AdaCLIPAuthorDeployDetector"),
    "dfkde": ("DFKDEDetector",), "saaplus": ("SAADetector", "SAAPlusAuthorCohortDeployDetector"),
    "ganomaly": ("GanomalyDetector", "GanomalyAuthorDeployDetector"),
    "anomalyvfm": ("AnomalyVFMDetector", "AnomalyVFMAuthorDeployDetector"),
    "csflow": ("CSFlowDetector",),
    "fre": ("FREDetector", "PaperShapedFREPCADetector", "FREAuthorPCADetector"),
    "inpformer": ("InpFormerDetector", "InpformerAuthorDeployDetector"), "l2bt": ("L2BTDetector", "L2BTAuthorDeployDetector"),
    "patchflow": ("PatchFlowDetector", "PatchFlowAuthorDeployDetector"),
    "stfpm": ("STFPMDetector", "STFPMAuthorReleaseDetector"),
    "mhpatchcore": ("MHPatchCoreDetector", "MHPatchCoreAuthorDeployDetector"),
    "generalad": ("GeneralADDetector", "GeneralADAuthorDeployDetector"),
    "cfm": ("CFMDetector",), "foundad": ("FoundADDetector", "FoundADAuthorDeployDetector"),
    "rad": ("RADDetector", "RADAuthorDeployDetector"), "vlmad": ("VLMADDetector", "VLMADLiteralDeployDetector"),
    "superadd": ("SuperADDDetector", "SuperADDAuthorDeployDetector"),
}

_FIT_STATE = {
    "efficientad", "patchcore", "memseg", "anomalydino", "padim", "cfa",
    "dfm", "regad", "cutpaste", "dfkde", "fre", "mhpatchcore", "rad", "superadd",
}
_VLM = {"aaclip", "anovl", "anomalyclip", "winclip", "adaclip", "saaplus", "vlmad"}
_NATIVE_ONLY = {"anovl", "saaplus", "vlmad"}
_STAGED = {"aaclip", "anomalyclip", "winclip", "adaclip", "cfm", "musc"}
_MIXED = _FIT_STATE | {"uflow", "cutpaste", "generalad", "anomalyvfm"}

_STATE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "efficientad": ("model_weights", "teacher_statistics", "score_quantiles"),
    "patchcore": ("feature_extractor_weights", "memory_bank", "coreset_indices"),
    "memseg": ("model_weights", "normal_feature_memory"),
    "anomalydino": ("foundation_weights", "support_memory_bank"),
    "padim": ("feature_extractor_weights", "channel_indices", "gaussian_statistics"),
    "cfa": ("model_weights", "centroid_memory_bank"),
    "dfm": ("feature_extractor_weights", "pca_state", "gaussian_state"),
    "regad": ("model_weights", "support_features", "embedding_statistics"),
    "cutpaste": ("model_weights", "density_mean", "density_inverse_covariance"),
    "dfkde": ("feature_extractor_weights", "pca_state", "kde_state"),
    "fre": ("feature_extractor_weights", "pca_state"),
    "mhpatchcore": ("feature_extractor_weights", "pca_state", "covariance_state", "memory_bank"),
    "rad": ("foundation_weights", "class_token_bank", "patch_token_bank"),
    "superadd": ("foundation_weights", "memory_bank"),
    "winclip": ("clip_weights", "text_embeddings", "optional_reference_embeddings"),
    "vlmad": ("pinned_generator_weights", "processor_assets", "prompt_contract"),
    "saaplus": ("grounding_dino_weights", "sam_weights", "saliency_weights", "prompt_contract"),
}

_REQUIRED_STATE_BY_MODEL: dict[str, dict[str, tuple[str, ...]]] = {
    "anomalyvfm": {"AnomalyVFMAuthorDeployDetector": (
        "author_radio_dora_state", "author_decoder_state", "author_predictor_state",
        "pinned_nvidia_radio_base", "author_and_nvidia_radio_source",
    )},
    "rad": {"RADAuthorDeployDetector": ("published_encoder", "shared_streaming_positional_bank")},
    "superadd": {"SuperADDAuthorDeployDetector": ("published_encoder", "eight_published_banks_and_thresholds")},
    "saaplus": {"SAAPlusAuthorCohortDeployDetector": (
        "grounding_dino_task_state", "pinned_bert_state_and_tokenizer", "sam_vit_h_state",
        "wide_resnet50_racm_state", "author_source_and_sm80_extension", "fixed_test_category_rosters",
    )},
    "generalad": {
        "GeneralADAuthorDeployDetector": ("original_selected_lightning_state", "pinned_author_scoring_source"),
    },
    "adaclip": {
        "AdaCLIPAuthorDeployDetector": (
            "clip_visual_and_text_weights", "released_38_key_prompt_and_projection_state",
            "tokenized_class_templates", "historical_class_rng_boundaries",
        ),
    },
    "musc": {
        "MuScAuthorDeployDetector": ("official_vitl14_visual_weights", "pinned_author_host_source"),
    },
    "pyramidflow": {
        "PyramidFlowAuthorDeployDetector": ("flow_encoder_weights", "frozen_train_normal_latent_template"),
    },
    "anomalyclip": {
        "AnomalyCLIPAuthorDeployDetector": ("clip_visual_dpam20_weights", "released_epoch15_prompt_features"),
    },
    "aaclip": {
        "AACLIPAuthorDeployDetector": (
            "clip_visual_weights", "fixed_image_adapter", "frozen_mvtec_class_prompt_embeddings",
        ),
    },
    "mhpatchcore": {
        "MHPatchCoreAuthorDeployDetector": (
            "feature_extractor_weights", "original_per_category_streaming_fitted_state",
            "original_per_category_faiss_indices",
        ),
    },
    "patchcore": {
        "PatchCoreAmazonAuthorDeployDetector": (
            "feature_extractor_weights", "original_per_category_faiss_indices", "released_patchcore_params",
        ),
    },
    "fre": {
        "FREDetector": (
            "feature_extractor_weights", "reconstruction_model_weights",
        ),
        "PaperShapedFREPCADetector": (
            "feature_extractor_weights", "pca_state",
        ),
        "FREAuthorPCADetector": ("feature_extractor_weights", "pca_state"),
    },
}

_LIMITATIONS: dict[str, tuple[str, ...]] = {
    "anomalyvfm": (
        "Author RADIO/DoRA inference requires CUDA FP16 autocast, fixed 768-pixel RGB input and native scoring.",
    ),
    "superadd": ("Author public-eight predicts original float32/float16 and binary pixel maps. The released method has no native image score.",),
    "musc": (
        "Legacy MuSc detectors are native-only. The source-bound author adapter can export the CLIP visual tower.",
        "LNAMD, MSM and RsCIN still require the whole ordered unlabeled category with source batch profiles.",
        "Official arithmetic uses CUDA FP16 autocast inside CLIP and LNAMD; CPU runs cannot qualify that scope.",
    ),
    "anovl": ("Original prediction performs per-input gradient-based test-time adaptation.",),
    "saaplus": (
        "The author zero-shot adapter requires the complete ordered frozen category, including class-wide normalization.",
        "Native inference uses the original sm80 GroundingDINO extension in a separately provisioned Py3.9 CUDA runtime.",
        "The generic benchmark measures end-to-end subprocess latency; child GPU memory and stage timings are unavailable.",
    ),
    "vlmad": ("Classification-only generative runtime; output is label plus explanation, not a numeric score or pixel map.", "Portable bundles require hashed local Hugging Face generator assets; Ollama server state is not packaged."),
    "cfm": ("The strict RGBXYZ variant requires paired organized RGB and XYZ tensors at batch size one.",),
    "aaclip": ("Strict inference requires the source-bound text and image adapter assets.",),
    "fre": (
        "FREDetector uses the learned reconstruction model and has no PCA state; "
        "PaperShapedFREPCADetector retains fitted PCA scoring natively.",
    ),
}

_GRAPH_BACKENDS = ("torchscript", "onnxruntime", "openvino", "tensorrt", "coreml", "coreai", "paddle")


def _execution_requirements(slug: str) -> tuple[str, ...]:
    requirements: list[str] = []
    if slug == "musc":
        requirements.append("transductive_group")
    else:
        requirements.append("single")
    if slug in _FIT_STATE:
        requirements.append("fit_state")
    if slug == "anovl":
        requirements.append("test_time_gradients")
    if slug == "cfm":
        requirements.append("rgbxyz")
    if slug in _VLM:
        requirements.append("vlm")
    return tuple(requirements)


def _strategy(slug: str) -> str:
    if slug in _NATIVE_ONLY:
        return "native_only"
    if slug in _STAGED:
        return "staged_graphs_native_orchestration"
    if slug in _MIXED:
        return "mixed_graph_native_scoring"
    return "full_graph_candidate"


def _candidate_backends(slug: str) -> tuple[str, ...]:
    if slug == "vlmad":
        return ("native_transformers", "native_ollama")
    if slug in _NATIVE_ONLY:
        return ("native_pytorch",)
    return ("native_pytorch",) + _GRAPH_BACKENDS


def _required_state(slug: str) -> tuple[str, ...]:
    if slug in _STATE_OVERRIDES:
        return _STATE_OVERRIDES[slug]
    if slug in _VLM:
        return ("model_weights", "prompt_or_text_state")
    return ("model_weights",)


def _build(entry: MethodEntry) -> DeploymentCapability:
    output_contract = "pred_label+explanation" if entry.slug == "vlmad" else "pred_score+anomaly_map"
    input_contract = "paired_rgb+organized_xyz" if entry.slug == "cfm" else "rgb_image"
    return DeploymentCapability(
        slug=entry.slug,
        display=entry.display,
        family=entry.family,
        model_types=_MODEL_TYPES[entry.slug],
        config_paths=entry.config_paths + {
            "patchcore": ("configs/patchcore/patchcore_wrn50_224_mvtec_amazon_deploy.py",),
            "saaplus": ("configs/saaplus/saaplus_author_release_deploy.py",),
        }.get(entry.slug, ()),
        execution_requirements=_execution_requirements(entry.slug),
        checkpoint_policy='external_assets_only' if entry.slug == 'vlmad' else 'strict_state_dict',
        input_contract=input_contract,
        output_contract=output_contract,
        graph_components=_GRAPH_COMPONENTS[entry.slug],
        graph_components_by_model=tuple(
            _GRAPH_COMPONENTS_BY_MODEL.get(entry.slug, {}).items()
        ),
        deployment_strategy=_strategy(entry.slug),
        required_state=_required_state(entry.slug),
        required_state_by_model=tuple(
            _REQUIRED_STATE_BY_MODEL.get(entry.slug, {}).items()
        ),
        candidate_backends=_candidate_backends(entry.slug),
        limitations=_LIMITATIONS.get(entry.slug, ()),
    )


ALL_METHODS: tuple[DeploymentCapability, ...] = tuple(
    _build(entry) for entry in (*LEGACY_METHODS, *ANOMALIB14_METHODS)
)

_BY_NAME = {
    name.casefold(): capability
    for capability in ALL_METHODS
    for name in (capability.slug, capability.display)
}


def get_capabilities(method: str | None = None) -> list[dict[str, Any]] | dict[str, Any]:
    """Return all planning records, or one record selected by slug/display name.

    Hardware/backend validation is intentionally absent until a receipt-bearing
    validator supplies it; catalog membership alone is never validation.
    """
    if method is None:
        return [capability.to_record() for capability in ALL_METHODS]
    try:
        capability = _BY_NAME[method.casefold()]
    except KeyError as error:
        known = ", ".join(capability.slug for capability in ALL_METHODS)
        raise KeyError(f"Unknown deployment method {method!r}. Known methods: {known}") from error
    return capability.to_record()


__all__ = ["ALL_METHODS", "ANOMALIB14_METHODS", "DeploymentCapability", "get_capabilities"]
