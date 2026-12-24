# SPDX-License-Identifier: Apache-2.0
"""Strict frozen-manifest dataset for pooled Anomalib14 few-shot training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Sequence

from baoiad.datasets.mvtec_ad import MVTecADDataset
from baoiad.registry import DATASETS


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_fewshot_manifest(
    manifest_path: str | Path,
    data_root: str | Path,
    shots_per_category: int,
    required_categories: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate and resolve a frozen normal-training manifest.

    The manifest must be a JSON list whose entries contain exactly
    ``relative_path``, ``category`` and ``sha256``. Paths are relative to the
    MVTec root and must have the form ``category/train/good/file``.
    """
    if shots_per_category <= 0:
        raise ValueError("shots_per_category must be positive.")
    categories = tuple(required_categories)
    if len(categories) < 2 or len(set(categories)) != len(categories):
        raise ValueError("required_categories must contain at least two unique categories.")
    if not {"carpet", "grid"}.issubset(categories):
        raise ValueError("required_categories must include at least carpet and grid.")

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Few-shot manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, list):
        raise TypeError("Few-shot manifest must be a JSON list.")
    expected_count = shots_per_category * len(categories)
    if len(payload) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} manifest entries, got {len(payload)}.")

    root = Path(data_root).resolve(strict=True)
    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    counts = {category: 0 for category in categories}
    resolved = []
    required_keys = {"relative_path", "category", "sha256"}
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict) or set(entry) != required_keys:
            raise ValueError(f"Manifest entry {index} must contain exactly {sorted(required_keys)}.")
        category = entry["category"]
        if category not in counts:
            raise ValueError(f"Manifest entry {index} uses undeclared category {category!r}.")
        relative = PurePosixPath(entry["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest entry {index} has an unsafe relative path.")
        if len(relative.parts) != 4 or tuple(relative.parts[1:3]) != ("train", "good"):
            raise ValueError(
                f"Manifest entry {index} must point to category/train/good/file."
            )
        if relative.parts[0] != category:
            raise ValueError(f"Manifest entry {index} category does not match its path.")
        if relative.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            raise ValueError(f"Manifest entry {index} is not a supported image path.")
        relative_text = relative.as_posix()
        if relative_text in seen_paths:
            raise ValueError(f"Manifest reuses path {relative_text!r}.")
        expected_hash = entry["sha256"]
        if not isinstance(expected_hash, str) or not SHA256_PATTERN.fullmatch(expected_hash):
            raise ValueError(f"Manifest entry {index} has an invalid lowercase SHA-256 value.")
        if expected_hash in seen_hashes:
            raise ValueError(f"Manifest reuses content hash {expected_hash}.")

        path = (root / Path(*relative.parts)).resolve(strict=True)
        # A qualified data root may bind whole categories through symlinks.
        # Keep each sample inside its declared category's real directory;
        # individual file links cannot escape that directory. Content remains
        # independently bound to the predeclared manifest SHA below.
        category_root = (root / category).resolve(strict=True)
        try:
            path.relative_to(category_root)
        except ValueError as exc:
            raise ValueError(f"Manifest entry {index} escapes the dataset root.") from exc
        if not path.is_file():
            raise ValueError(f"Manifest entry {index} is not a file: {path}")
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Manifest entry {index} hash mismatch: expected {expected_hash}, got {actual_hash}."
            )

        seen_paths.add(relative_text)
        seen_hashes.add(expected_hash)
        counts[category] += 1
        resolved.append(
            {
                "relative_path": relative_text,
                "category": category,
                "sha256": expected_hash,
                "path": path,
            }
        )

    invalid_counts = {category: count for category, count in counts.items() if count != shots_per_category}
    if invalid_counts:
        raise ValueError(
            f"Manifest must contain exactly {shots_per_category} entries per category; got {invalid_counts}."
        )
    return resolved


@DATASETS.register_module(force=True)
class Anomalib14FewShotDataset(MVTecADDataset):
    """MVTec normal-training subset frozen by a content-hashed manifest."""

    def __init__(
        self,
        data_root: str,
        *args,
        manifest_path: str,
        shots_per_category: int,
        required_categories: Sequence[str],
        split: str = "train",
        **kwargs,
    ) -> None:
        if split != "train":
            raise ValueError("Anomalib14FewShotDataset only supports split='train'.")
        self.manifest_path = str(manifest_path)
        self.shots_per_category = int(shots_per_category)
        self.required_categories = tuple(required_categories)
        self.manifest_entries = validate_fewshot_manifest(
            manifest_path=self.manifest_path,
            data_root=data_root,
            shots_per_category=self.shots_per_category,
            required_categories=self.required_categories,
        )
        kwargs["cls_names"] = list(self.required_categories)
        kwargs["multi_class"] = True
        super().__init__(*args, data_root=data_root, split=split, **kwargs)

    def load_data_list(self) -> list[dict]:
        available = {
            Path(item["img_path"]).resolve(): item
            for item in super().load_data_list()
            if item["gt_label"] == 0 and item["defect_type"] == "good"
        }
        selected = []
        for entry in self.manifest_entries:
            path = entry["path"]
            if path not in available:
                raise ValueError(f"Manifest path is not an available normal training sample: {path}")
            item = available[path]
            if item["cls_name"] != entry["category"]:
                raise ValueError(f"Dataset category mismatch for manifest path: {path}")
            selected.append(item)
        return selected


__all__ = ["Anomalib14FewShotDataset", "file_sha256", "validate_fewshot_manifest"]
