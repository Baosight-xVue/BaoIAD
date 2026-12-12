"""BaoIAD deployment adapter for the frozen SAA+ whole-category host runtime."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

from mmengine.model import BaseModel
import numpy as np
import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.registry import MODELS, TRANSFORMS
from baoiad.structures import ADDataSample


SCOPE_SHA256 = "5e0d50f0c11de2d65e26279b6bed37774b7de3739601679e541008a45ec77908"


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


@TRANSFORMS.register_module()
class SAAPlusAuthorCohortInput:
    """Transport input identity to the author BGR and label decoder."""

    def __call__(self, row):
        if not row.get("img_path") or not row.get("cls_name") or "img" in row:
            raise ValueError("SAA+ requires original image files and an explicit class identity.")
        sample = ADDataSample(metainfo=dict(img_path=row["img_path"], cls_name=row["cls_name"],
                                            gt_mask_path=row.get("gt_mask_path")))
        sample.gt_label = int(row["gt_label"])
        return dict(inputs=torch.empty(0, dtype=torch.uint8), data_samples=sample)


@MODELS.register_module()
class SAAPlusAuthorCohortDeployDetector(BaseModel):
    """Use the released complete category and the exact external CUDA runtime."""

    requires_full_test_postprocess = True

    def __init__(self, model_path: str, runtime_python: str | None = None,
                 data_preprocessor: dict | None = None):
        super().__init__(data_preprocessor=data_preprocessor)
        self.root = Path(model_path).resolve(strict=True)
        scope_path = self.root / "evidence/scope.json"
        if digest(scope_path) != SCOPE_SHA256:
            raise ValueError("The frozen SAA+ acceptance scope changed.")
        self.scope = json.loads(scope_path.read_text())
        self.grounding = self.root / "weights/groundingdino_swint_ogc.pth"
        self.grounding_digest = self.scope["source"]["assets"]["groundingdino"]["sha256"]
        self.runtime_python = runtime_python
        self._loaded = False
        self._pending = threading.local()

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if not strict or digest(self.grounding) != self.grounding_digest:
            raise ValueError("SAA+ requires the original complete GroundingDINO task checkpoint.")
        expected = load_checkpoint(self.grounding, map_location="cpu")["model"]
        if len(expected) != 940 or state_dict.keys() != expected.keys():
            raise ValueError("SAA+ GroundingDINO keys differ from the author checkpoint.")
        for key, tensor in expected.items():
            actual = state_dict[key]
            if actual.dtype != tensor.dtype or not torch.equal(actual, tensor):
                raise ValueError(f"SAA+ GroundingDINO checkpoint differs at {key}.")
        self._loaded = True
        return super().load_state_dict({}, strict=True, **kwargs)

    def forward(self, inputs, data_samples=None, mode="tensor"):
        if mode != "predict" or not self._loaded or not data_samples:
            raise RuntimeError("SAA+ deployment requires checkpoint-bound full-category prediction.")
        if not hasattr(self._pending, "samples"):
            self._pending.samples = []
        self._pending.samples.extend(data_samples)
        return data_samples

    def _query(self, samples):
        category = samples[0].cls_name
        candidates = []
        for dataset, branch in self.scope["branches"].items():
            for entry in branch["categories"]:
                if entry["category"] == category:
                    candidates.append((dataset, entry))
        keys = [str(Path(sample.img_path).resolve(strict=True)) for sample in samples]
        mask_keys = [str(Path(sample.gt_mask_path).resolve(strict=True))
                     if sample.gt_mask_path else None for sample in samples]
        labels = [int(sample.gt_label) for sample in samples]
        for dataset, entry in candidates:
            if len(samples) != entry["samples"]:
                continue
            path = self.root / "cohorts" / f"{dataset}-{category}.json"
            if digest(path) != entry["evidence"]["manifest"]["sha256"]:
                raise ValueError(f"The frozen SAA+ class manifest changed: {category}")
            roster = json.loads(path.read_text())
            root = Path(roster["data_root"])
            rows = [dict(row, image=str((root / row["id"]).resolve(strict=True)),
                         mask=str((root / row["mask"]).resolve(strict=True)) if row["mask"] else None)
                    for row in roster["rows"]]
            if keys == [row["image"] for row in rows] and mask_keys == [row["mask"] for row in rows] \
                    and labels == [row["label"] for row in rows]:
                return dict(dataset=dataset, category=category, prompts=entry["prompts"], rows=rows)
        raise ValueError(f"SAA+ requires the complete, exact ordered roster with labels/masks for {category}.")

    def score_all(self):
        samples = getattr(self._pending, "samples", [])
        self._pending.samples = []
        if not samples:
            raise RuntimeError("No complete SAA+ category was supplied.")
        return self._predict_category(samples, self._query(samples))

    def _predict_category(self, samples, query):
        runtime = os.environ.get("BAOIAD_SAAPLUS_PYTHON") or self.runtime_python
        if not runtime:
            raise RuntimeError("Set BAOIAD_SAAPLUS_PYTHON to the frozen CPython 3.9.25 interpreter.")
        # Do not resolve the executable symlink: venv startup depends on its original path.
        runtime = Path(runtime).expanduser().absolute()
        if not runtime.is_file():
            raise FileNotFoundError(runtime)
        if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 \
                or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Bind CUDA_VISIBLE_DEVICES to one allocated SAA+ sm80 device.")
        with tempfile.TemporaryDirectory(prefix="baoiad-saa-author-") as folder:
            output = Path(folder)
            query_path = output / "query.json"
            query_path.write_text(json.dumps(query))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TORCH_HOME=str(self.root / "torch"), MPLCONFIGDIR=str(output / "matplotlib-cache"))
            subprocess.run([str(runtime), "-I", "-B", str(self.root / "worker.py"),
                            str(self.root), str(query_path), str(output)],
                           check=True, env=env, cwd=output)
            receipt = json.loads((output / "receipt.json").read_text())
            if receipt["ids"] != [row["id"] for row in query["rows"]] or len(receipt["fields"]) != len(samples):
                raise RuntimeError("SAA+ returned an incomplete category.")
            for index, (sample, fields) in enumerate(zip(samples, receipt["fields"])):
                with np.load(output / f"{index:04d}.npz", allow_pickle=False) as result:
                    sample.pred_anomaly_map = torch.from_numpy(result["final_anomaly"]).unsqueeze(0)
                    sample.pred_similarity_map = torch.from_numpy(result["final_similarity"]).unsqueeze(0)
                    sample.pred_score = float(result["final_image_score"])
                    sample.gt_mask = torch.from_numpy(result["final_gt"])
                # Preserved in standard predict NPZ so the authoritative archive
                # verifier can check all ten fields without storing each raw image.
                sample.pred_author_field_digests = json.dumps(fields, sort_keys=True)
            return samples
