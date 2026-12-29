"""BaoIAD deployment adapter for the SAA+ whole-category host runtime."""

from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading

from mmengine.model import BaseModel
import numpy as np
import torch

from baoiad.checkpoint import load_checkpoint
from baoiad.registry import MODELS, TRANSFORMS
from baoiad.structures import ADDataSample


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def serve_encoder(channel, output, encoder, device, count, completed):
    """Each D marks one completed source image, including all its SAM calls."""
    index = calls = 0
    while True:
        event = channel.recv(1)
        if not event:
            break
        if event == b"E" and index < count:
            array = np.load(output / "encoder-input.npy", allow_pickle=False)
            with torch.no_grad():
                embedding = encoder(torch.from_numpy(array).to(device))
            np.save(output / "embedding.npy", embedding.detach().cpu().numpy(), allow_pickle=False)
            channel.sendall(b"R")
            calls += 1
        elif event == b"D" and calls:
            if completed is not None:
                completed(index)
            calls = 0
            index += 1
        else:
            raise RuntimeError("Missing or unexpected SAA+ image encoder invocation.")
    if index != count or calls:
        raise RuntimeError("Incomplete SAA+ image encoder coverage.")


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
    """Run one full category in a separate CUDA environment."""

    requires_full_test_postprocess = True
    deferred_graph_calls = True

    def __init__(self, model_path: str, runtime_python: str | None = None,
                 dataset: str = "mvtec", grounding_sha256: str | None = None,
                 data_preprocessor: dict | None = None, pinned_runtime: bool = False,
                 export_encoder: bool = False):
        super().__init__(data_preprocessor=data_preprocessor)
        self.root = Path(model_path).resolve(strict=True)
        if dataset not in ("mvtec", "visa_public"):
            raise ValueError("Select mvtec or visa_public for SAA+ prompts.")
        self.dataset = dataset
        self.grounding = self.root / "weights/groundingdino_swint_ogc.pth"
        self.grounding_digest = grounding_sha256 or digest(self.grounding)
        self.runtime_python = runtime_python
        self.pinned_runtime = pinned_runtime
        self.export_encoder = export_encoder
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.sam_digest = digest(self.root / "weights/sam_vit_h_4b8939.pth")
        if export_encoder:
            from importlib import import_module
            sam = import_module("segment_anything").sam_model_registry["vit_h"](checkpoint=None)
            weights = load_checkpoint(self.root / "weights/sam_vit_h_4b8939.pth", map_location="cpu")
            sam.load_state_dict(weights, strict=True)
            self.sam = torch.nn.Module()
            self.sam.image_encoder = sam.image_encoder.eval().requires_grad_(False)
        self._loaded = False
        self._pending = threading.local()

    def load_state_dict(self, state_dict, strict=True, assign=False, **kwargs):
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
        # The encoder is restored independently from the verified SAM file.
        return super().load_state_dict(self.state_dict(), strict=True, **kwargs)

    def forward(self, inputs, data_samples=None, mode="tensor"):
        if mode != "predict" or not self._loaded or not data_samples:
            raise RuntimeError("SAA+ deployment requires checkpoint-bound full-category prediction.")
        if not hasattr(self._pending, "samples"):
            self._pending.samples = []
        self._pending.samples.extend(data_samples)
        return data_samples

    def _query(self, samples):
        category = samples[0].cls_name
        rows = []
        seen = set()
        for sample in samples:
            if sample.cls_name != category:
                raise ValueError("SAA+ normalizes one category at a time.")
            image = Path(sample.img_path).resolve(strict=True)
            if image in seen:
                raise ValueError(f"Duplicate SAA+ input: {image.name}")
            seen.add(image)
            mask = Path(sample.gt_mask_path).resolve(strict=True) if sample.gt_mask_path else None
            rows.append(dict(id=str(image), image=str(image), image_sha256=digest(image),
                             mask=str(mask) if mask else None, mask_sha256=digest(mask) if mask else None,
                             label=int(sample.gt_label)))
        return dict(dataset=self.dataset, category=category, rows=rows,
                    grounding_sha256=self.grounding_digest)

    def score_all(self, completed=None):
        samples = getattr(self._pending, "samples", [])
        self._pending.samples = []
        if not samples:
            raise RuntimeError("No complete SAA+ category was supplied.")
        return self._predict_category(samples, self._query(samples), completed)

    def _predict_category(self, samples, query, completed):
        runtime = os.environ.get("BAOIAD_SAAPLUS_PYTHON") or self.runtime_python
        if not runtime:
            raise RuntimeError("Set BAOIAD_SAAPLUS_PYTHON to the interpreter with the author dependencies.")
        # Do not resolve the executable symlink: venv startup depends on its original path.
        runtime = Path(runtime).expanduser().absolute()
        if not runtime.is_file():
            raise FileNotFoundError(runtime)
        if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 \
                or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Bind CUDA_VISIBLE_DEVICES to one compatible CUDA device.")
        with tempfile.TemporaryDirectory(prefix="baoiad-saa-author-") as folder:
            output = Path(folder)
            query_path = output / "query.json"
            query["sam_sha256"] = self.sam_digest
            query["pinned"] = self.pinned_runtime
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TORCH_HOME=str(self.root / "torch"), MPLCONFIGDIR=str(output / "matplotlib-cache"))
            command = [str(runtime), "-I", "-B", str(Path(__file__).with_name("saaplus_author_worker.py")),
                       str(self.root), str(query_path), str(output)]
            if self.export_encoder:
                host, child = socket.socketpair()
                with host, child:
                    query["encoder_fd"] = child.fileno()
                    query_path.write_text(json.dumps(query))
                    with subprocess.Popen(command, env=env, cwd=output,
                                          pass_fds=(child.fileno(),)) as process:
                        child.close()
                        try:
                            serve_encoder(host, output, self.sam.image_encoder, self._device_anchor.device,
                                          len(samples), completed)
                        except BaseException:
                            process.kill()
                            raise
                        if process.wait():
                            raise RuntimeError("SAA+ encoder worker failed.")
            else:
                query_path.write_text(json.dumps(query))
                subprocess.run(command, check=True, env=env, cwd=output)
            receipt = json.loads((output / "receipt.json").read_text())
            if receipt["ids"] != [row["id"] for row in query["rows"]] or len(receipt["fields"]) != len(samples):
                raise RuntimeError("SAA+ returned an incomplete category.")
            for index, (sample, fields) in enumerate(zip(samples, receipt["fields"])):
                with np.load(output / f"{index:04d}.npz", allow_pickle=False) as result:
                    sample.pred_anomaly_map = torch.from_numpy(result["final_anomaly"]).unsqueeze(0)
                    sample.pred_similarity_map = torch.from_numpy(result["final_similarity"]).unsqueeze(0)
                    sample.pred_score = float(result["final_image_score"])
                    sample.gt_mask = torch.from_numpy(result["final_gt"])
                with np.load(output / f"raw-{index:04d}.npz", allow_pickle=False) as raw:
                    sample.pred_raw_anomaly_map = torch.from_numpy(raw["anomaly"])
                    sample.pred_raw_similarity_map = torch.from_numpy(raw["similarity"])
                sample.set_metainfo(dict(author_field_digests=fields))
            return samples
