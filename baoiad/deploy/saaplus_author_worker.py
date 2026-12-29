"""SAA+ complete-cohort worker for an isolated CUDA runtime."""

import ast
import hashlib
import importlib.metadata
from importlib import import_module
from typing import Callable
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"SAA+ source bytes changed: {path}")
    return path


def read_json(path):
    return json.loads(path.read_text())


def frozen_function(path, name, namespace: dict) -> Callable:
    tree = ast.parse(path.read_text())
    node, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def array_digest(value):
    import numpy as np

    value = np.asarray(value)
    return dict(dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def predict_maps(model, image):
    """Run object localization before filtering and rescoring defect proposals."""
    thresholds = model.box_threshold, model.text_threshold
    objects, _, area = model.ensemble_text_guided_mask_proposal(
        image, [model.object_prompt], ["PlaceHolder"], model.object_max_area,
        model.object_min_area, *thresholds)
    model.defect_max_area = area * model.defect_area_threshold
    model.defect_min_area = 0.0
    proposals, logits, _ = model.ensemble_text_guided_mask_proposal(
        image, model.defect_prompt_list, model.filter_prompt_list,
        model.defect_max_area, model.defect_min_area, *thresholds)
    masks, scores, saliency = model.saliency_prompting(image, objects, proposals, logits)
    anomaly = model.confidence_prompting(masks, scores, saliency)
    model.is_sam_set = False
    return anomaly, saliency


def normalize_category(anomalies, similarities):
    """Normalize each field over the entire category after bicubic resizing."""
    import numpy as np

    if not anomalies or len(anomalies) != len(similarities):
        raise ValueError("Expected one anomaly map and one similarity map per image.")

    def normalize(values):
        batch = np.stack(values)
        lo, hi = batch.min(), batch.max()
        if not np.isfinite(batch).all() or hi <= lo:
            raise ValueError("SAA+ category maps must be finite and have nonzero range.")
        return (batch - lo) / (hi - lo)

    maps = normalize(anomalies)
    return dict(anomaly_maps=maps, similarity_maps=normalize(similarities),
                image_scores=maps.reshape(len(maps), -1).max(axis=1))


def connect_encoder(sam, channel, output):
    """Transfer SAM inputs and embeddings without serializing arbitrary objects."""
    import numpy as np
    import torch

    def encode(image):
        np.save(output / "encoder-input.npy", image.detach().cpu().numpy(), allow_pickle=False)
        channel.sendall(b"E")
        if channel.recv(1) != b"R":
            raise RuntimeError("SAA+ host encoder failed.")
        result = np.load(output / "embedding.npy", allow_pickle=False)
        return torch.from_numpy(result).to(device=image.device)

    sam.image_encoder.forward = encode


def run(asset, query, output):
    if query["pinned"] and sys.version_info[:3] != (3, 9, 25):
        raise RuntimeError("SAA+ requires CPython 3.9.25 runtime.")
    import cv2
    import numpy as np
    import torch
    import torchvision
    import timm

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("SAA+ needs one visible CUDA device with a matching GroundingDINO build.")
    if query["pinned"] and (torch.__version__ != "1.10.0+cu113" or getattr(torch, "version").cuda != "11.3"
            or torchvision.__version__ != "0.11.1+cu113" or timm.__version__ != "0.6.13"
            or np.__version__ != "1.23.5" or cv2.__version__ != "4.7.0"
            or importlib.metadata.version("matplotlib") != "3.7.3"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0)):
        raise RuntimeError("SAA+ requires its pinned dependencies and one visible sm80 GPU.")
    checked(asset / "weights/groundingdino_swint_ogc.pth", query["grounding_sha256"])
    checked(asset / "weights/sam_vit_h_4b8939.pth", query["sam_sha256"])
    source = asset / "source"
    sys.path[:0] = [str(source), str(source / "GroundingDINO"), str(source / "SAM")]
    groundingdino = import_module("groundingdino")
    extension, = (asset / "extension").glob("_C*.so")
    groundingdino.__path__.append(str(extension.parent))
    _C = import_module("groundingdino._C")
    SAA = import_module("SAA")

    if (Path(_C.__file__ or "").resolve() != extension.resolve()
            or Path(sys.modules[SAA.Model.__module__].__file__ or "").resolve() != source / "SAA/model.py"):
        raise RuntimeError("SAA+ did not import the bound author source and compiled extension.")

    os.chdir(asset / "weights")
    seed = frozen_function(source / "utils/training_utils.py", "setup_seed",
                           dict(torch=torch, np=np, random=random))
    seed(111)
    loads = {}
    sam_modules = []
    channel = None
    if "encoder_fd" in query:
        import socket
        channel = socket.socket(fileno=query["encoder_fd"])
    original_load = torch.nn.Module.load_state_dict

    def observe(module, incoming, *args, **kwargs):
        result = original_load(module, incoming, *args, **kwargs)
        name = type(module).__name__
        if name == "Sam":
            sam_modules.append(module)
        if name in ("GroundingDINO", "Sam"):
            actual = module.state_dict()
            shared = actual.keys() & incoming.keys()
            if name in loads or any(actual[k].dtype != incoming[k].dtype
                                    or not torch.equal(actual[k].cpu(), incoming[k].cpu())
                                    for k in shared):
                raise RuntimeError(f"Unexpected SAA+ state load: {name}")
            loads[name] = (len(incoming), len(shared), sorted(result.missing_keys),
                           sorted(result.unexpected_keys))
        return result

    with patch.object(torch.nn.Module, "load_state_dict", observe):
        model = SAA.Model(
            dino_config_file=str(source / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"),
            dino_checkpoint=str(asset / "weights/groundingdino_swint_ogc.pth"),
            sam_checkpoint=str(asset / "weights/sam_vit_h_4b8939.pth"),
            box_threshold=0.1, text_threshold=0.1, out_size=400, device="cuda:0",
        )
    if loads != {"GroundingDINO": (940, 939, [], ["label_enc.weight"]), "Sam": (594, 594, [], [])}:
        raise RuntimeError(f"SAA+ load coverage changed: {loads}")
    if channel is not None:
        sam, = sam_modules
        connect_encoder(sam, channel, output)
    dataset, category = query["dataset"], query["category"]
    prompts = SAA.build_general_prompts(category) + SAA.manul_prompts[dataset][category]
    properties = SAA.property_prompts[dataset][category]
    model.set_ensemble_text_prompts(prompts, verbose=False)
    model.set_property_text_prompts(properties, verbose=False)
    model = model.to("cuda:0")

    wrn, = (asset / "torch/hub/checkpoints").glob("*.pth")
    weights = torch.load(wrn, map_location="cpu")
    consumed = model.visual_saliency_extractor.backbone.state_dict()
    expected_counters = {key: value.item() for key, value in weights.items()
                         if key.endswith("num_batches_tracked") and value.ndim == 0
                         and value.dtype == torch.float32}
    casts = set()
    for key, value in consumed.items():
        weight = weights[key]
        if value.dtype != weight.dtype:
            if (key not in expected_counters or value.dtype != torch.int64
                    or weight.dtype != torch.float32 or value.ndim != 0
                    or value.item() != expected_counters[key] or weight.item() != expected_counters[key]):
                raise ValueError(f"Wrong SAA+ WRN counter: {key}")
            casts.add(key)
        if not torch.equal(value.cpu(), weight.to(dtype=value.dtype)):
            raise ValueError(f"Wrong SAA+ WRN state: {key}")
    if len(consumed) != 258 or len(casts) != 43 or casts != expected_counters.keys():
        raise ValueError("Incomplete SAA+ WRN state restoration.")
    del consumed, weights

    provenance, anomalies, similarities, target_maps = [], [], [], []
    for index, row in enumerate(query["rows"]):
        image = cv2.imread(str(checked(Path(row["image"]), row["image_sha256"])), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode SAA+ image {row['image']}")
        if row["mask"] is None:
            mask = np.zeros(image.shape[:2], dtype=np.float64)
        else:
            mask = cv2.imread(str(checked(Path(row["mask"]), row["mask_sha256"])), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not decode SAA+ mask {row['mask']}")
            mask[mask > 0] = 255
        anomaly, similarity = predict_maps(model, image)
        if channel is not None:
            channel.sendall(b"D")
        np.savez(output / f"raw-{index:04d}.npz", anomaly=anomaly, similarity=similarity)
        # Resize each map before stacking to limit peak memory.
        anomalies.append(cv2.resize(anomaly, (400, 400), interpolation=cv2.INTER_CUBIC))
        similarities.append(cv2.resize(similarity, (400, 400), interpolation=cv2.INTER_CUBIC))
        target_maps.append(cv2.resize((mask > 0).astype(mask.dtype), (400, 400),
                                      interpolation=cv2.INTER_NEAREST))
        provenance.append(dict(raw_bgr=array_digest(image), raw_gt=array_digest(mask),
                               raw_label=array_digest(np.int64(row["label"])),
                               raw_anomaly=array_digest(anomaly), raw_similarity=array_digest(similarity)))

    if channel is not None:
        channel.close()
    projection = normalize_category(anomalies, similarities)
    for i, (row, raw_digests) in enumerate(zip(query["rows"], provenance)):
        final = dict(final_anomaly=projection["anomaly_maps"][i],
                     final_similarity=projection["similarity_maps"][i],
                     final_gt=target_maps[i], final_metric_gt_int64=target_maps[i].astype(np.int64),
                     final_image_score=np.float64(projection["image_scores"][i]))
        np.savez(output / f"{i:04d}.npz", **final)
        raw_digests.update({name: array_digest(value) for name, value in final.items()})
    (output / "receipt.json").write_text(json.dumps(dict(
        dataset=dataset, category=category, ids=[row["id"] for row in query["rows"]],
        fields=provenance, ground_state=loads, wrn_keys=258, wrn_counter_casts=43,
    ), allow_nan=False))


if __name__ == "__main__":
    asset, query, output = map(Path, sys.argv[1:])
    run(asset, read_json(query), output)
