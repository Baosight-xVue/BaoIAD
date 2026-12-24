"""Portable inference adapter for the pinned VLM-AD FP32 literal release."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from mmengine.model import BaseModel
from PIL import Image
import torch

from baoiad.deploy.bundle import file_sha256
from baoiad.models.detectors.anomalib14_special import DEFAULT_VLM_PROMPT
from baoiad.registry import MODELS, TRANSFORMS


MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
REVISION = "c916e6cdcd760b4cecd1dd4907f84ac649f93b23"
SOURCE = "0cc8e6331a2a667fdb286b981d335393dc846383"
INDEX_KEYS_SHA256 = "cf4c17ab089ea6f1c4617bd749c87ad33e6de8e2516ca606b6132e56b74e8877"


@TRANSFORMS.register_module()
class VLMADLiteralPathInput:
    """Keep the source path for PIL decoding through the fixed HF processor."""

    def __call__(self, row: dict) -> dict:
        if not row.get("img_path"):
            raise ValueError("The literal VLM-AD processor requires an original image file.")
        row["img"] = torch.empty(0, dtype=torch.uint8)
        return row


class _PinnedLiteralHF:
    def __init__(self, root: Path, keys: set[str]) -> None:
        self.root = root
        self.expected_keys = keys
        self.processor = None
        self.generator = None

    def load(self, device: torch.device) -> None:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The accepted literal VLM-AD generation profile requires CUDA.")
        if self.generator is not None:
            if self.generator.device != device:
                raise RuntimeError("Reopen the VLM-AD bundle to change its generation device.")
            return
        from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor, __version__

        if __version__ != "4.48.3":
            raise RuntimeError("Transformers differs from the accepted VLM-AD generation environment.")
        processor = LlavaNextProcessor.from_pretrained(str(self.root), revision=REVISION, local_files_only=True)
        generator, info = LlavaNextForConditionalGeneration.from_pretrained(
            str(self.root), revision=REVISION, local_files_only=True, output_loading_info=True)
        info_names = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if any(info.get(name) for name in info_names):
            raise ValueError(f"The pinned LLaVA load reported differences: {info!r}")
        parameters = list(generator.parameters())
        floating = [parameter for parameter in parameters if parameter.is_floating_point()]
        if (len(floating) != 687 or {item.dtype for item in floating} != {torch.float32}
                or sum(p.numel() for p in parameters) != 7063431168
                or self.expected_keys != set(generator.state_dict())):
            raise ValueError("The pinned VLM-AD generator has incorrect FP32 state coverage.")
        self.processor = processor
        self.generator = generator.to(device).eval()

    @torch.inference_mode()
    def predict(self, image_path: Path, device: torch.device):
        self.load(device)
        messages = [{"role": "user", "content": [{"type": "text", "text": DEFAULT_VLM_PROMPT.predict}, {"type": "image"}]}]
        with Image.open(image_path) as image:
            template = [self.processor.apply_chat_template(messages, add_generation_prompt=True)]
            inputs = self.processor([image], template, return_tensors="pt", padding=True).to(device)
            output_ids = self.generator.generate(**inputs, max_new_tokens=100)[0]
        input_ids = inputs["input_ids"][0]
        generated_ids = output_ids[input_ids.numel():]
        if (not 0 < generated_ids.numel() <= 100
                or not torch.equal(output_ids[:input_ids.numel()], input_ids)):
            raise ValueError("The literal VLM-AD generation prefix/budget changed.")
        full = self.processor.decode(output_ids, skip_special_tokens=True)
        suffix = self.processor.decode(generated_ids, skip_special_tokens=True)
        return input_ids.cpu(), output_ids.cpu(), generated_ids.cpu(), full, suffix


@MODELS.register_module()
class VLMADLiteralDeployDetector(BaseModel):
    """Restore portable public assets without building a generator during packaging."""

    def __init__(self, backend: str, model_path: str, model_binding: str,
                 data_preprocessor: dict | None = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor)
        if backend != "huggingface-local":
            raise ValueError("Literal VLM-AD requires the local Transformers assets.")
        root = Path(model_path).resolve(strict=True)
        bindings = json.loads(Path(model_binding).read_bytes())
        if ((bindings["model_name"], bindings["revision"], bindings["source_commit"]) != (MODEL, REVISION, SOURCE)
                or bindings["prompt"] != {"predict": DEFAULT_VLM_PROMPT.predict, "few_shot": DEFAULT_VLM_PROMPT.few_shot}
                or bindings["transformers"] != "4.48.3" or len(bindings["files"]) != 14):
            raise ValueError("VLM-AD release identity or prompt drift.")
        for name, digest in bindings["files"].items():
            if Path(name).name != name or file_sha256(root / name) != digest:
                raise ValueError(f"VLM-AD asset changed: {name}")
        keys = set(json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"])
        payload = ("\n".join(sorted(keys)) + "\n").encode()
        if sha256(payload).hexdigest() != INDEX_KEYS_SHA256 or len(keys) != 687:
            raise ValueError("VLM-AD checkpoint tensor index differs from the official load.")
        self._backend = _PinnedLiteralHF(root, keys)
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def forward(self, inputs, data_samples=None, mode="predict"):
        del inputs
        if mode != "predict" or self.training or not data_samples or len(data_samples) != 1:
            raise ValueError("The VLM-AD release predicts one image per query.")
        sample, = data_samples
        image_path = Path(sample.img_path).resolve(strict=True)
        ids, output, generated, full, suffix = self._backend.predict(image_path, self._device_anchor.device)
        sample.pred_label = int(full.startswith("Y"))
        sample.explanation = full
        sample.pred_input_ids = ids
        sample.pred_output_ids = output
        sample.pred_generated_ids = generated
        sample.pred_generated_suffix = suffix
        return data_samples
