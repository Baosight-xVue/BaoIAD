"""A minimal custom BaoIAD detector and per-sample result writer.

The detector is intentionally simple: it measures each pixel's RGB distance
from a configured reference colour.  It exists to demonstrate BaoIAD's public
extension points, not to provide a research baseline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from collections.abc import Mapping
from typing import Sequence

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from PIL import Image, ImageDraw

from baoiad.models.base_ad_model import BaseADModel
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import METRICS, MODELS


@MODELS.register_module()
class ReferenceColorDetector(BaseADModel):
    """Score pixels by RGB distance from a fixed reference colour.

    Args:
        reference_rgb: Expected normal RGB value in the input's raw scale.
        input_scale: Divisor used to map inputs and ``reference_rgb`` to
            approximately ``[0, 1]``.
        data_preprocessor: Standard MMEngine data preprocessor configuration.
    """

    def __init__(
        self,
        reference_rgb: Sequence[float] = (128.0, 128.0, 128.0),
        input_scale: float = 255.0,
        data_preprocessor: dict | None = None,
    ) -> None:
        if len(reference_rgb) != 3:
            raise ValueError("reference_rgb must contain exactly three values")
        if input_scale <= 0:
            raise ValueError("input_scale must be positive")
        super().__init__(
            freeze_backbone=False,
            data_preprocessor=data_preprocessor,
        )
        reference = torch.tensor(reference_rgb, dtype=torch.float32)
        self.register_buffer("reference_rgb", reference.view(1, 3, 1, 1))
        self.input_scale = float(input_scale)

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode: str = "predict"):
        """Return BaoIAD ``ADDataSample`` predictions or the raw map tensor."""
        if mode == "loss":
            raise RuntimeError("ReferenceColorDetector is an inference-only example")
        if mode not in {"predict", "tensor"}:
            raise RuntimeError(f"Unsupported forward mode: {mode!r}")

        batch = self._stack_inputs(inputs).float()
        if batch.ndim == 3:
            batch = batch.unsqueeze(0)
        if batch.ndim != 4 or batch.shape[1] != 3:
            raise ValueError(f"Expected inputs with shape [N, 3, H, W], got {tuple(batch.shape)}")

        normalized = batch / self.input_scale
        reference = self.reference_rgb.to(batch) / self.input_scale
        anomaly_maps = torch.linalg.vector_norm(normalized - reference, dim=1)
        anomaly_maps = (anomaly_maps / math.sqrt(3.0)).clamp_(0.0, 1.0)
        image_scores = anomaly_maps.flatten(1).amax(dim=1)

        if mode == "tensor":
            return anomaly_maps.unsqueeze(1)
        return build_predict_results(
            data_samples=data_samples,
            img_scores=image_scores,
            score_maps=anomaly_maps,
        )


def _safe_component(value: object, fallback: str) -> str:
    """Return a filename-safe final path component."""
    component = Path(str(value or fallback)).name
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in component)
    return cleaned or fallback


@METRICS.register_module()
class CustomMethodDemoWriter(BaseMetric):
    """Write one anomaly map, visualization, and score row per test sample."""

    default_prefix = "custom_demo"

    def __init__(self, output_dir: str, overlay_alpha: float = 0.45, **kwargs) -> None:
        super().__init__(collect_device="cpu", **kwargs)
        if not 0.0 <= overlay_alpha <= 1.0:
            raise ValueError("overlay_alpha must be between 0 and 1")
        self.output_dir = Path(output_dir)
        self.overlay_alpha = float(overlay_alpha)

    def process(self, data_batch: dict, data_samples: Sequence) -> None:
        """Collect only the fields required for deterministic offline writing."""
        del data_batch
        for sample in data_samples:
            def get_field(name: str, sample=sample):
                return sample[name] if isinstance(sample, Mapping) else getattr(sample, name)

            anomaly_map = get_field("pred_anomaly_map").detach().cpu().float().numpy().squeeze()
            if anomaly_map.ndim != 2:
                raise ValueError(
                    "pred_anomaly_map must reduce to a 2-D map, "
                    f"got shape {tuple(anomaly_map.shape)}"
                )
            self.results.append(
                {
                    "img_path": str(get_field("img_path")),
                    "cls_name": str(get_field("cls_name")),
                    "defect_type": str(get_field("defect_type")),
                    "gt_label": int(get_field("gt_label")),
                    "pred_score": float(get_field("pred_score")),
                    "anomaly_map": anomaly_map,
                }
            )

    @staticmethod
    def _heatmap(normalized_map: np.ndarray) -> np.ndarray:
        """Create a dependency-free blue-to-red RGB heatmap."""
        values = np.clip(normalized_map, 0.0, 1.0)
        red = values * 255.0
        blue = (1.0 - values) * 255.0
        green = (1.0 - np.abs(values - 0.5) * 2.0) * 160.0
        return np.stack([red, green, blue], axis=-1).astype(np.uint8)

    def _write_visualization(
        self,
        image_path: Path,
        anomaly_map: np.ndarray,
        score: float,
        output_path: Path,
    ) -> None:
        original = Image.open(image_path).convert("RGB")
        height, width = anomaly_map.shape
        if original.size != (width, height):
            original = original.resize((width, height), Image.Resampling.BILINEAR)
        original_array = np.asarray(original, dtype=np.float32)
        heatmap_array = self._heatmap(anomaly_map)
        overlay = (
            original_array * (1.0 - self.overlay_alpha)
            + heatmap_array.astype(np.float32) * self.overlay_alpha
        ).clip(0, 255).astype(np.uint8)

        header_height = 24
        canvas = Image.new("RGB", (width * 3, height + header_height), color=(32, 32, 32))
        canvas.paste(original, (0, header_height))
        canvas.paste(Image.fromarray(heatmap_array, mode="RGB"), (width, header_height))
        canvas.paste(Image.fromarray(overlay, mode="RGB"), (width * 2, header_height))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 6), "input", fill=(255, 255, 255))
        draw.text((width + 4, 6), "map", fill=(255, 255, 255))
        draw.text((width * 2 + 2, 6), f"s={score:.3f}", fill=(255, 255, 255))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path)

    def compute_metrics(self, results: list[dict]) -> dict[str, float]:
        """Materialize deterministic artifacts after MMEngine gathers results."""
        output_dir = self.output_dir
        maps_dir = output_dir / "anomaly_maps"
        visualizations_dir = output_dir / "visualizations"
        maps_dir.mkdir(parents=True, exist_ok=True)
        visualizations_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        ordered_results = sorted(results, key=lambda item: item["img_path"])
        for index, result in enumerate(ordered_results):
            cls_name = _safe_component(result["cls_name"], "class")
            defect_type = _safe_component(result["defect_type"], "unknown")
            stem = _safe_component(Path(result["img_path"]).stem, f"sample_{index:04d}")
            relative_path = Path(cls_name) / defect_type / f"{stem}.png"
            anomaly_map = np.asarray(result["anomaly_map"], dtype=np.float32)

            map_path = maps_dir / relative_path
            map_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((np.clip(anomaly_map, 0.0, 1.0) * 255).astype(np.uint8)).save(map_path)

            visualization_path = visualizations_dir / relative_path
            self._write_visualization(
                image_path=Path(result["img_path"]),
                anomaly_map=anomaly_map,
                score=float(result["pred_score"]),
                output_path=visualization_path,
            )
            rows.append(
                {
                    "sample": str(relative_path.with_suffix("")),
                    "input_path": result["img_path"],
                    "gt_label": int(result["gt_label"]),
                    "pred_score": float(result["pred_score"]),
                    "anomaly_map": str(map_path.relative_to(output_dir)),
                    "visualization": str(visualization_path.relative_to(output_dir)),
                }
            )

        payload = {
            "artifact_type": "synthetic_interface_demo",
            "scientific_result": False,
            "note": "These outputs verify the extension interface only; they are not benchmark results.",
            "count": len(rows),
            "rows": rows,
        }
        (output_dir / "scores.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {"written_samples": float(len(rows))}
