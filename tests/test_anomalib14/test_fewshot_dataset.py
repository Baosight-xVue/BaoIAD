"""Strict FoundAD pooled few-shot manifest contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from baoiad.datasets.anomalib14_fewshot import (
    Anomalib14FewShotDataset,
    file_sha256,
    validate_fewshot_manifest,
)
from baoiad.registry import DATASETS


CATEGORIES = ("carpet", "grid")


def _make_pool(root: Path) -> list[dict]:
    entries = []
    for index, category in enumerate(CATEGORIES):
        path = root / category / "train" / "good" / f"{index:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"real-normal-{category}".encode())
        entries.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "category": category,
                "sha256": file_sha256(path),
            }
        )
    return entries


def _write_manifest(path: Path, entries) -> Path:
    path.write_text(json.dumps(entries))
    return path


def test_valid_manifest_builds_exact_two_category_k1_dataset(tmp_path):
    entries = _make_pool(tmp_path)
    manifest = _write_manifest(tmp_path / "manifest.json", entries)
    dataset = Anomalib14FewShotDataset(
        data_root=str(tmp_path),
        manifest_path=str(manifest),
        shots_per_category=1,
        required_categories=CATEGORIES,
        pipeline=[],
    )
    assert len(dataset) == 2
    items=[dataset.get_data_info(i) for i in range(len(dataset))]
    assert {item["cls_name"] for item in items} == set(CATEGORIES)
    assert all(item["gt_label"] == 0 for item in items)
    assert isinstance(
        DATASETS.build(
            dict(
                type="Anomalib14FewShotDataset",
                data_root=str(tmp_path),
                manifest_path=str(manifest),
                shots_per_category=1,
                required_categories=CATEGORIES,
                pipeline=[],
            )
        ),
        Anomalib14FewShotDataset,
    )


@pytest.mark.parametrize("mutation", ["traversal", "test_path", "category_mismatch", "hash_mismatch"])
def test_manifest_rejects_unsafe_non_normal_or_unverified_entries(tmp_path, mutation):
    entries = _make_pool(tmp_path)
    if mutation == "traversal":
        entries[0]["relative_path"] = "../carpet/train/good/000.png"
    elif mutation == "test_path":
        entries[0]["relative_path"] = "carpet/test/good/000.png"
    elif mutation == "category_mismatch":
        entries[0]["category"] = "grid"
    else:
        entries[0]["sha256"] = "0" * 64
    manifest = _write_manifest(tmp_path / "manifest.json", entries)
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_fewshot_manifest(manifest, tmp_path, 1, CATEGORIES)


def test_manifest_rejects_duplicate_path_content_and_wrong_category_counts(tmp_path):
    entries = _make_pool(tmp_path)
    duplicate_path = [entries[0], entries[0].copy()]
    with pytest.raises(ValueError, match="reuses path"):
        validate_fewshot_manifest(
            _write_manifest(tmp_path / "duplicate-path.json", duplicate_path),
            tmp_path,
            1,
            CATEGORIES,
        )

    second = tmp_path / "grid" / "train" / "good" / "000.png"
    second.write_bytes((tmp_path / "carpet" / "train" / "good" / "000.png").read_bytes())
    entries[1]["sha256"] = file_sha256(second)
    with pytest.raises(ValueError, match="reuses content hash"):
        validate_fewshot_manifest(
            _write_manifest(tmp_path / "duplicate-content.json", entries),
            tmp_path,
            1,
            CATEGORIES,
        )

    wrong_counts = _make_pool(tmp_path)
    wrong_counts[1] = {
        **wrong_counts[0],
        "relative_path": "carpet/train/good/another.png",
    }
    another = tmp_path / wrong_counts[1]["relative_path"]
    another.write_bytes(b"another-carpet-normal")
    wrong_counts[1]["sha256"] = file_sha256(another)
    with pytest.raises(ValueError, match="exactly 1 entries per category"):
        validate_fewshot_manifest(
            _write_manifest(tmp_path / "wrong-counts.json", wrong_counts),
            tmp_path,
            1,
            CATEGORIES,
        )


def test_dataset_rejects_non_train_split_and_missing_required_categories(tmp_path):
    entries = _make_pool(tmp_path)
    manifest = _write_manifest(tmp_path / "manifest.json", entries)
    with pytest.raises(ValueError, match="only supports split='train'"):
        Anomalib14FewShotDataset(
            data_root=str(tmp_path),
            manifest_path=str(manifest),
            shots_per_category=1,
            required_categories=CATEGORIES,
            split="test",
        )
    with pytest.raises(ValueError, match="include at least carpet and grid"):
        validate_fewshot_manifest(manifest, tmp_path, 1, ("carpet", "tile"))


def test_manifest_accepts_whole_category_alias_with_content_binding(tmp_path):
    pool = tmp_path / "qualified-pool"
    entries = _make_pool(pool)
    data_root = tmp_path / "data"
    data_root.mkdir()
    for category in CATEGORIES:
        (data_root / category).symlink_to(pool / category, target_is_directory=True)
    manifest = _write_manifest(tmp_path / "aliased-manifest.json", entries)
    resolved = validate_fewshot_manifest(manifest, data_root, 1, CATEGORIES)
    assert len(resolved) == 2
    assert all(row["path"].is_relative_to(pool) for row in resolved)


def test_manifest_rejects_symlink_escape(tmp_path):
    data_root = tmp_path / "data"
    entries = _make_pool(data_root)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside-dataset-root")
    carpet_path = data_root / entries[0]["relative_path"]
    carpet_path.unlink()
    carpet_path.symlink_to(outside)
    entries[0]["sha256"] = file_sha256(outside)
    manifest = _write_manifest(tmp_path / "symlink.json", entries)
    with pytest.raises(ValueError, match="escapes the dataset root"):
        validate_fewshot_manifest(manifest, data_root, 1, CATEGORIES)
