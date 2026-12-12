# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import AnomalibCoreDetector
from baoiad.registry import MODELS
from baoiad.structures import ADDataSample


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
    ALLOWED_MODELS = frozenset(
        {
            "llava-hf/llava-v1.6-vicuna-7b-hf",
            "llava-hf/llava-v1.6-vicuna-13b-hf",
            "llava-hf/llava-v1.6-mistral-7b-hf",
        }
    )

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
        transformers = anomalib_core.require_module(
            "transformers", "VLM-AD local Hugging Face backend", extra="local-vlm"
        )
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
        pil_image = anomalib_core.require_module(
            "PIL.Image", "VLM-AD local Hugging Face backend", extra="local-vlm"
        )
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
        processed_prompt = [self._processor.apply_chat_template(messages, add_generation_prompt=True)]
        images = [*references, image]
        inputs = self._processor(images, processed_prompt, return_tensors="pt", padding=True).to(
            self._model.device
        )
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
        ollama = anomalib_core.require_module("ollama", "VLM-AD loopback Ollama backend")
        client = ollama.Client(host=self.endpoint)
        messages: list[dict[str, Any]] = []
        if self.reference_images:
            messages.append(
                {
                    "role": "user",
                    "content": prompt.few_shot,
                    "images": [str(path) for path in self.reference_images],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": prompt.predict,
                "images": [str(image_path)],
            }
        )
        try:
            response = client.chat(model=self.model_name, messages=messages)
        except Exception as exc:
            raise RuntimeError(
                "VLM-AD could not use the loopback Ollama service at "
                f"{self.endpoint} with local model {self.model_name!r}."
            ) from exc
        return response["message"]["content"].strip()


@MODELS.register_module(force=True)
class VLMADDetector(AnomalibCoreDetector):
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
            response = self.backend.predict(self._existing_image(sample.img_path, "query"), self.prompt)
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
