# SPDX-License-Identifier: Apache-2.0
"""Bao-native adapters for the multimodal and zero-shot Anomalib14 methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import Tensor, nn
from torch.nn import functional

from baoiad.models.detectors.anomalib14_base import (
    ANOMALIB_COMMIT,
    Anomalib14CoreDetector,
    require_core,
)
from baoiad.optional import OptionalDependencyError, optional_dependency_message
from baoiad.registry import MODELS
from baoiad.structures import ADDataSample


def _require_optional(import_name: str, feature: str) -> Any:
    """Import an adapter-only dependency without hiding non-import failures."""
    try:
        return import_module(import_name)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or import_name
        raise OptionalDependencyError(
            optional_dependency_message(
                extra="anomalib14", feature=feature, import_name=missing_name
            ),
            name=missing_name,
        ) from exc


def _build_cfm_core(
    model_module: Any,
    components_module: Any,
    *,
    rgb_backbone: str,
    group_size: int,
    num_group: int,
    pointmae_weights: str | Path | None,
    pre_trained: bool,
) -> nn.Module:
    """Build pinned CFM without constructor-time downloads when requested.

    The private compatibility subclasses mirror only the constructor layouts
    from the pinned Anomalib commit. All numerical methods, including
    ``forward``, remain inherited from the upstream classes. The download-free
    path is intended for immediate strict restoration of a complete checkpoint.
    """
    if pre_trained:
        return model_module.CFMModel(
            rgb_backbone=rgb_backbone,
            group_size=group_size,
            num_group=num_group,
            pointmae_weights=pointmae_weights,
        )

    class _OfflineFeatureExtractors(components_module.FeatureExtractors):
        """Pinned CFM backbone layout without loading pretrained weights."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            layers_keep = 12
            self.rgb_backbone = components_module.timm.create_model(
                model_name=rgb_backbone,
                pretrained=False,
                features_only=False,
            )
            self.rgb_backbone.blocks = nn.Sequential(
                *self.rgb_backbone.blocks[:layers_keep]
            )
            self.xyz_backbone = components_module.PointTransformer(
                group_size=group_size,
                num_group=num_group,
            )
            self.xyz_backbone.blocks.blocks = nn.Sequential(
                *self.xyz_backbone.blocks.blocks[:layers_keep]
            )

    class _OfflineMultimodalFeatures(components_module.MultimodalFeatures):
        """Pinned CFM multimodal layout using download-free extractors."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.extractors = _OfflineFeatureExtractors()
            self.average = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    class _OfflineCFMModel(model_module.CFMModel):
        """Pinned CFM model layout for strict offline state restoration."""

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.feature_extractors = _OfflineMultimodalFeatures().eval()
            for parameter in self.feature_extractors.parameters():
                parameter.requires_grad = False
            rgb_dim = 768
            xyz_dim = 384 * 3
            self.xyz_to_rgb_mapper = components_module.FeatureProjectionMLP(
                in_features=xyz_dim,
                out_features=rgb_dim,
            )
            self.rgb_to_xyz_mapper = components_module.FeatureProjectionMLP(
                in_features=rgb_dim,
                out_features=xyz_dim,
            )
            self.cos_sim = nn.CosineSimilarity(dim=1, eps=1e-6)
            self.anomaly_map_generator = model_module.CFMAnomalyMapGenerator()

    _OfflineCFMModel.__doc__ = (
        "Offline constructor compatibility for anomalib commit "
        f"{ANOMALIB_COMMIT}; forward is inherited unchanged."
    )
    return _OfflineCFMModel()


@MODELS.register_module(force=True)
class AnomalyVFMDetector(Anomalib14CoreDetector):
    """Frozen, pretrained AnomalyVFM raw core (no Lightning/Engine lifecycle)."""

    def __init__(self, data_preprocessor=None, init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        core_cls = require_core("anomalyvfm.torch_model", "AnomalyVFMModel")
        self.core = core_cls()
        self.core.eval()
        for parameter in self.core.parameters():
            parameter.requires_grad = False

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        inputs = self._stack_inputs(inputs)
        if mode == "loss":
            raise RuntimeError("AnomalyVFM is pretrained zero-shot and has no Bao training loss.")
        if mode == "predict":
            return self._predict(inputs, data_samples)
        if mode == "tensor":
            return self.core(inputs)
        raise RuntimeError(f'Invalid mode "{mode}".')

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()
        return self


@MODELS.register_module(force=True)
class CFMDetector(Anomalib14CoreDetector):
    """Cross-modal Feature Mapping with strict paired RGB and 3D inputs."""

    def __init__(
        self,
        rgb_backbone: str = "vit_base_patch8_224.dino",
        group_size: int = 128,
        num_group: int = 1024,
        pointmae_weights: str | Path | None = None,
        lr: float = 1e-4,
        data_preprocessor=None,
        init_cfg=None,
        *,
        pre_trained: bool = True,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if pre_trained:
            core_cls = require_core("cfm.torch_model", "CFMModel")
            self.core = core_cls(
                rgb_backbone=rgb_backbone,
                group_size=group_size,
                num_group=num_group,
                pointmae_weights=pointmae_weights,
            )
        else:
            model_module = _require_optional(
                "anomalib.models.image.cfm.torch_model", "CFM"
            )
            components_module = _require_optional(
                "anomalib.models.image.cfm.components", "CFM"
            )
            self.core = _build_cfm_core(
                model_module,
                components_module,
                rgb_backbone=rgb_backbone,
                group_size=group_size,
                num_group=num_group,
                pointmae_weights=pointmae_weights,
                pre_trained=False,
            )
        self.lr = float(lr)

    @staticmethod
    def _paired_inputs(inputs: Any) -> tuple[Tensor, Tensor]:
        if not isinstance(inputs, Mapping):
            raise TypeError(
                "CFM requires a mapping with 'image' and 'point_cloud' or "
                "'depth_map'; an RGB tensor alone is invalid."
            )
        rgb = inputs.get("image")
        xyz = inputs.get("point_cloud")
        if xyz is None:
            xyz = inputs.get("depth_map")
        if not isinstance(rgb, Tensor) or not isinstance(xyz, Tensor):
            raise KeyError("CFM requires tensor fields 'image' and 'point_cloud'/'depth_map'.")
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise TypeError(f"CFM RGB input must have shape (B, 3, H, W), got {tuple(rgb.shape)}.")
        if xyz.ndim != 4 or xyz.shape[1] != 3:
            raise TypeError(f"CFM 3D input must have shape (B, 3, H, W), got {tuple(xyz.shape)}.")
        if rgb.shape[0] != xyz.shape[0]:
            raise ValueError("CFM RGB and 3D batch sizes differ.")
        if xyz.shape[-2:] != rgb.shape[-2:]:
            xyz = functional.interpolate(
                xyz, size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        return rgb, xyz

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        rgb, xyz = self._paired_inputs(inputs)
        if mode == "loss":
            output = self.core(rgb, xyz)
            if not isinstance(output, Mapping) or "loss" not in output:
                raise TypeError("CFM training core did not return its native loss mapping.")
            return dict(output)
        if mode == "predict":
            return self._predict_paired(rgb, xyz, data_samples)
        if mode == "tensor":
            return self.core(rgb, xyz)
        raise RuntimeError(f'Invalid mode "{mode}".')

    @torch.no_grad()
    def _predict_paired(self, rgb: Tensor, xyz: Tensor, data_samples=None):
        was_training = self.training
        self.eval()
        try:
            return self._pack_predictions(self.core(rgb, xyz), data_samples)
        finally:
            self.train(was_training)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Match Anomalib CFM: Adam over the two projection mappers only."""
        return torch.optim.Adam(self.core.mapper_parameters(), lr=self.lr)

    def parse_losses(self, losses: Mapping[str, Tensor | list[Tensor]]):
        """Optimize the native total once while retaining component logs.

        MMEngine's default parser sums every key containing ``loss``.  Native
        CFM returns a total plus two components, so passing that mapping through
        unchanged would optimize the same components twice.
        """
        if set(losses) != {"loss", "loss_rgb", "loss_xyz"}:
            raise ValueError(f"Unexpected native CFM loss keys: {sorted(losses)}")
        return super().parse_losses({
            "loss": losses["loss"],
            "rgb_component": losses["loss_rgb"],
            "xyz_component": losses["loss_xyz"],
        })

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.feature_extractors.eval()
        return self


@dataclass(frozen=True)
class VLMPrompt:
    """Upstream VLM-AD prompt pair without importing its Lightning package."""

    predict: str
    few_shot: str


DEFAULT_VLM_PROMPT = VLMPrompt(
    predict=(
        "You are given an image. It is either normal or anomalous."
        " First say 'YES' if the image is anomalous, or 'NO' if it is normal.\n"
        "Then give the reason for your decision.\n"
        "For example, 'YES: The image has a crack on the wall.'"
    ),
    few_shot=(
        "These are a few examples of normal picture without any anomalies."
        " You have to use these to determine if the image I provide in the next"
        " chat is normal or anomalous."
    ),
)


class _LocalHuggingFaceBackend:
    ALLOWED_MODELS = frozenset({
        "llava-hf/llava-v1.6-vicuna-7b-hf",
        "llava-hf/llava-v1.6-vicuna-13b-hf",
        "llava-hf/llava-v1.6-mistral-7b-hf",
    })

    def __init__(
        self,
        model_name: str,
        model_path: str | Path,
        revision: str,
        *,
        max_new_tokens: int = 100,
        device: str = "cuda",
    ) -> None:
        if model_name not in self.ALLOWED_MODELS:
            raise ValueError(f"Unsupported upstream Hugging Face VLM-AD model: {model_name!r}.")
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                "VLM-AD local Hugging Face material is unavailable: "
                f"{self.model_path}. A complete local model directory is required."
            )
        self.model_name = model_name
        self.revision = revision
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
            raise ValueError("VLM-AD max_new_tokens must be a positive integer.")
        self.max_new_tokens = max_new_tokens
        if device != "cuda":
            raise ValueError("Pinned local-HF VLM-AD permits only the admitted CUDA device.")
        self.device = device
        self.reference_images: list[Path] = []
        self._processor = None
        self._model: nn.Module | None = None

    def add_reference_image(self, image: Path) -> None:
        self.reference_images.append(image)

    def _load(self) -> None:
        if self._model is not None:
            return
        transformers = _require_optional("transformers", "VLM-AD local Hugging Face backend")
        if not torch.cuda.is_available():
            raise RuntimeError("VLM-AD local Hugging Face backend requires admitted CUDA.")
        self._processor = transformers.LlavaNextProcessor.from_pretrained(
            str(self.model_path), revision=self.revision, local_files_only=True
        )
        self._model = transformers.LlavaNextForConditionalGeneration.from_pretrained(
            str(self.model_path),
            revision=self.revision,
            local_files_only=True,
            torch_dtype=torch.float16,
        ).to(self.device)
        self._model.eval()

    def predict(self, image_path: Path, prompt: VLMPrompt) -> str:
        self._load()
        pil_image = _require_optional("PIL.Image", "VLM-AD local Hugging Face backend")
        with pil_image.open(image_path) as source_image:
            image = source_image.convert("RGB").copy()
        references = []
        for path in self.reference_images:
            with pil_image.open(path) as source_image:
                references.append(source_image.convert("RGB").copy())
        messages: list[dict[str, Any]] = []
        if references:
            messages.append(self._message(prompt.few_shot, len(references)))
        messages.append(self._message(prompt.predict, 1))
        processed_prompt = [
            self._processor.apply_chat_template(messages, add_generation_prompt=True)
        ]
        images = [*references, image]
        inputs = self._processor(
            images, processed_prompt, return_tensors="pt", padding=True
        ).to(self._model.device)
        input_length = int(inputs["input_ids"].shape[1])
        try:
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            generated = outputs[0, input_length:]
            return self._processor.decode(generated, skip_special_tokens=True).strip()
        finally:
            image.close()
            for reference in references:
                reference.close()

    @staticmethod
    def _message(content: str, image_count: int) -> dict[str, Any]:
        parts = [{"type": "text", "text": content}]
        parts.extend({"type": "image"} for _ in range(image_count))
        return {"role": "user", "content": parts}


class _LoopbackOllamaBackend:
    def __init__(self, model_name: str, endpoint: str) -> None:
        if model_name != "llava":
            raise ValueError("Pinned VLM-AD supports only the Ollama model name 'llava'.")
        parsed = urlparse(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("VLM-AD Ollama endpoint must be an unauthenticated loopback URL.")
        self.model_name = model_name
        self.endpoint = endpoint.rstrip("/")
        self.reference_images: list[Path] = []

    def add_reference_image(self, image: Path) -> None:
        self.reference_images.append(image)

    def predict(self, image_path: Path, prompt: VLMPrompt) -> str:
        ollama = _require_optional("ollama", "VLM-AD loopback Ollama backend")
        client = ollama.Client(host=self.endpoint)
        messages: list[dict[str, Any]] = []
        if self.reference_images:
            messages.append({
                "role": "user",
                "content": prompt.few_shot,
                "images": [str(path) for path in self.reference_images],
            })
        messages.append({
            "role": "user",
            "content": prompt.predict,
            "images": [str(image_path)],
        })
        try:
            response = client.chat(model=self.model_name, messages=messages)
        except Exception as exc:
            raise RuntimeError(
                "VLM-AD could not use the loopback Ollama service at "
                f"{self.endpoint} with local model {self.model_name!r}."
            ) from exc
        return response["message"]["content"].strip()


@MODELS.register_module(force=True)
class VLMADDetector(Anomalib14CoreDetector):
    """Path-backed, classification-only VLM-AD using local inference backends."""

    def __init__(
        self,
        backend: str = "ollama",
        model_name: str = "llava",
        model_path: str | Path | None = None,
        model_revision: str = "main",
        endpoint: str = "http://127.0.0.1:11434",
        reference_image_paths: Sequence[str | Path] = (),
        predict_prompt: str = DEFAULT_VLM_PROMPT.predict,
        few_shot_prompt: str = DEFAULT_VLM_PROMPT.few_shot,
        max_new_tokens: int = 100,
        local_device: str = "cuda",
        data_preprocessor=None,
        init_cfg=None,
    ) -> None:
        # Reject paid/remote choices before any backend dependency import or request.
        if backend not in {"huggingface-local", "ollama"}:
            raise ValueError(
                "VLM-AD backend must be 'huggingface-local' or 'ollama'; "
                "paid and remote API backends are forbidden."
            )
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.prompt = VLMPrompt(predict=predict_prompt, few_shot=few_shot_prompt)
        if backend == "huggingface-local":
            if model_path is None:
                raise ValueError("huggingface-local VLM-AD requires model_path.")
            self.backend = _LocalHuggingFaceBackend(
                model_name=model_name,
                model_path=model_path,
                revision=model_revision,
                max_new_tokens=max_new_tokens,
                device=local_device,
            )
        else:
            if model_path is not None:
                raise ValueError("model_path is not applicable to the Ollama backend.")
            self.backend = _LoopbackOllamaBackend(model_name=model_name, endpoint=endpoint)
        for image_path in reference_image_paths:
            self.add_reference_image(image_path)

    @staticmethod
    def _existing_image(path: str | Path, role: str) -> Path:
        image_path = Path(path).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"VLM-AD {role} image is unavailable: {image_path}.")
        return image_path

    def add_reference_image(self, image_path: str | Path) -> None:
        self.backend.add_reference_image(self._existing_image(image_path, "reference"))

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        del inputs
        if mode == "loss":
            raise RuntimeError("VLM-AD is inference-only and has no differentiable Bao loss.")
        if mode == "predict":
            return self._predict_paths(data_samples)
        if mode == "tensor":
            raise RuntimeError("VLM-AD has no tensor score/map output; use mode='predict'.")
        raise RuntimeError(f'Invalid mode "{mode}".')

    def _predict_paths(self, data_samples) -> list[ADDataSample]:
        if not data_samples:
            raise ValueError("VLM-AD requires data_samples containing original img_path metadata.")
        for sample in data_samples:
            if not hasattr(sample, "img_path") or not sample.img_path:
                raise ValueError("VLM-AD requires original img_path metadata for every sample.")
            response = self.backend.predict(
                self._existing_image(sample.img_path, "query"), self.prompt
            )
            label = self.response_to_label(response)
            sample.pred_label = torch.tensor(label, dtype=torch.long)
            sample.explanation = response
        return data_samples

    @staticmethod
    def response_to_label(response: str) -> int:
        """Parse the generated suffix using the strict documented YES/NO contract."""
        normalized = response.lstrip().upper()
        if normalized.startswith("YES"):
            return 1
        if normalized.startswith("NO"):
            return 0
        raise RuntimeError("VLM-AD response must begin with the requested binary judgment YES or NO.")


__all__ = ["AnomalyVFMDetector", "CFMDetector", "VLMADDetector", "VLMPrompt"]
