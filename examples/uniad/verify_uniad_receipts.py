#!/usr/bin/env python3
"""CPU-only validation of the sanitized UniAD parity receipt bundle."""

from __future__ import annotations

import gzip
import json
import math
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
EXPECTED_CATEGORIES = {
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
}


def close(actual: float, expected: float, tolerance: float = 1e-12) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{actual!r} != {expected!r}")


FIELDS = {"input", "mask", "label", "feature_rec", "feature_align", "pred", "std", "pool16"}


def validate_visits(name, branch, manifest):
    if manifest["source_paired_sha256"] != branch["integrity"]["paired_sha256"]:
        raise AssertionError(f"{name}: paired manifest identity differs")
    seen = Counter()
    batches = {}
    for batch in manifest["batches"]:
        key = (batch["rank"], batch["batch_start"])
        if key in batches or len(batch["ids"]) != len(batch["fields"]):
            raise AssertionError(f"{name}: incomplete or repeated batch {key}")
        batches[key] = batch
        if batch["native_sha256"] != batch["bao_sha256"]:
            raise AssertionError(f"{name}/{key}: archived batch hashes differ")
        for sample, fields in zip(batch["ids"], batch["fields"]):
            if set(fields) != FIELDS or any(
                v["exact"] is not True or v["max_abs"] != 0 for v in fields.values()
            ):
                raise AssertionError(f"{name}/{sample}: field check failed")
            seen[sample] += 1
    unique = Counter(sample.split("/", 1)[0] for sample in seen)
    if unique != {row["category"]: row["unique_images"] for row in branch["categories"]}:
        raise AssertionError(f"{name}: unique sample counts differ")
    repeats = Counter({sample: n - 1 for sample, n in seen.items() if n > 1})
    if repeats != Counter(branch["duplicate_visits"]):
        raise AssertionError(f"{name}: repeated sample identifiers differ")
    return batches


def validate_cable(batches, paired_digest):
    with ZipFile(ROOT / "cable_pair.zip") as z:
        meta = json.loads(z.read("metadata.json"))
        batch = batches[(meta["rank"], meta["batch_start"])]
        if (meta["branch"] != "slurm8" or meta["source_paired_sha256"] != paired_digest
                or batch["ids"][meta["slot"]] != meta["id"]
                or meta["id"] != "cable/test/poke_insulation/009.png"):
            raise AssertionError("Cable sample identity differs")
        for field, shape in (("pred", [1, 224, 224]), ("pool16", [])):
            pair = []
            for arm in ("native", "bao"):
                member = f"{arm}_{field}.bin"
                record = meta["members"][member]
                raw = z.read(member)
                if (meta["sources"][arm]["batch_npz_sha256"] != batch[f"{arm}_sha256"]
                        or record["dtype"] != "<f4" or record["array_shape"] != shape
                        or len(raw) != 4 * math.prod(shape) or len(raw) != record["bytes"]
                        or sha256(raw).hexdigest() != record["sha256"]):
                    raise AssertionError(f"Cable {member}: payload or metadata differs")
                pair.append(raw)
            if pair[0] != pair[1]:
                raise AssertionError(f"Cable {field}: original bytes differ")
            if field == "pool16":
                score, = struct.unpack("<f", pair[0])
    return score


def validate_branch(name: str, branch: dict, paper: dict, receipts: ZipFile) -> dict:
    rows = branch["categories"]
    categories = {row["category"] for row in rows}
    if len(rows) != 15 or categories != EXPECTED_CATEGORIES:
        raise AssertionError(f"{name}: incomplete or duplicate category roster")

    duplicates = branch["duplicate_visits"]
    if len(duplicates) != len(set(duplicates)):
        raise AssertionError(f"{name}: repeated duplicate identifiers")
    extra = Counter(sample.split("/", 1)[0] for sample in duplicates)
    for row in rows:
        category = row["category"]
        payload = receipts.read(f"{name}/{category}.json")
        source = json.loads(payload)
        if sha256(payload).hexdigest() != row["source_receipt_sha256"]:
            raise AssertionError(f"{name}/{category}: source receipt digest differs")
        if (source["branch"], source["category"]) != (name, category):
            raise AssertionError(f"{name}/{category}: source identity differs")
        for dest, src in (("unique_images","count"), ("visits","visits"), ("exact_unique","exact"),
                          ("exact_field_visits","exact_field_visits")):
            if row[dest] != source[src]:
                raise AssertionError(f"{name}/{category}: source {src} differs")
        if row["visits"] - row["unique_images"] != extra[category]:
            raise AssertionError(f"{name}/{category}: duplicate count differs")
        if row["exact_unique"] != row["unique_images"]:
            raise AssertionError(f"{name}/{row['category']}: unique parity is not exact")
        counts = row["exact_field_visits"]
        if set(counts) != FIELDS or any(count != row["visits"] for count in counts.values()):
            raise AssertionError(f"{name}/{row['category']}: a receipt field visit differs")

    unique_images = sum(row["unique_images"] for row in rows)
    visits = sum(row["visits"] for row in rows)
    exact_unique = sum(row["exact_unique"] for row in rows)
    duplicate_visits = visits - unique_images
    if unique_images != 1725 or visits != {"slurm8": 1728, "torch1": 1725}[name]:
        raise AssertionError(f"{name}: sample count differs from the published scope")
    if duplicate_visits != len(branch["duplicate_visits"]):
        raise AssertionError(f"{name}: duplicate-visit accounting differs")

    image_macro = 100.0 * sum(row["image_auroc"] for row in rows) / len(rows)
    pixel_macro = 100.0 * sum(row["pixel_auroc"] for row in rows) / len(rows)
    reported = branch["reported_macro_percent"]
    close(image_macro, reported["image_auroc"])
    close(pixel_macro, reported["pixel_auroc"])

    return {
        "branch": name,
        "categories": len(rows),
        "unique_images": unique_images,
        "visits": visits,
        "exact_unique": exact_unique,
        "duplicate_visits": duplicate_visits,
        "image_auroc_percent": image_macro,
        "pixel_auroc_percent": pixel_macro,
        "paper_delta_image_pp": image_macro - paper["image_auroc_percent"],
        "paper_delta_pixel_pp": pixel_macro - paper["pixel_auroc_percent"],
    }


def check_scoring_diagnostics(branches):
    diagnostics = json.loads((ROOT / "scoring_diagnostics.json").read_text())
    if set(diagnostics) != set(branches):
        raise ValueError("Missing scoring diagnostics")
    for name, branch in branches.items():
        records = diagnostics[name]["duplicates"]
        if Counter(row["id"] for row in records) != Counter(branch["duplicate_visits"]):
            raise ValueError(f"{name}: duplicate IDs differ from per-visit manifest")
        for row in records:
            if (set(row["identical_fields"]) != {"mask", "pred", "std", "pool16", "label"}
                    or row["map_max_abs"] != 0):
                raise ValueError(f"{name}/{row['id']}: different results across visits")
        flags = diagnostics[name]["auc_direction_flipped"]
        if set(flags) != EXPECTED_CATEGORIES or any(
            set(row) != {"image_pool16", "pixel", "image_std"}
            or any(flag is not False for flag in row.values())
            for row in flags.values()
        ):
            raise ValueError(f"{name}: unexpected AUROC direction")


def main() -> None:
    evidence = json.loads((ROOT / "evidence.json").read_text(encoding="utf-8"))
    paper = evidence["references"]["paper"]
    if set(evidence["branches"]) != {"slurm8", "torch1"} or set(evidence["scope"]["receipt_fields"]) != FIELDS:
        raise AssertionError("Unexpected branches or receipt fields")
    with ZipFile(ROOT / "category_receipts.zip") as receipts:
        summaries = [
            validate_branch(name, branch, paper, receipts)
            for name, branch in evidence["branches"].items()
        ]
    with gzip.open(ROOT / "sample_field_evidence.json.gz", "rt", encoding="utf-8") as stream:
        manifest = json.load(stream)["branches"]
    batches = {name: validate_visits(name, branch, manifest[name])
               for name, branch in evidence["branches"].items()}
    score = validate_cable(batches["slurm8"], manifest["slurm8"]["source_paired_sha256"])

    check_scoring_diagnostics(evidence["branches"])
    print("Archived scoring: three repeat visits agree on five scoring inputs; zero AUROC flips.")
    print("UniAD sealed-receipt CPU verification: PASS")
    print(f"Cable slurm8 byte comparison: 200704 map bytes and 4 score bytes equal; score={score}")
    print(f"Receipt fields: {', '.join(evidence['scope']['receipt_fields'])}")
    for item in summaries:
        print(
            f"{item['branch']}: {item['categories']} classes, "
            f"{item['unique_images']} unique images, {item['visits']} visits, "
            f"{item['exact_unique']} exact unique comparisons, "
            f"{item['duplicate_visits']} duplicate visits"
        )
        print(
            f"  macro AUROC image={item['image_auroc_percent']:.6f}%, "
            f"pixel={item['pixel_auroc_percent']:.6f}%"
        )
        print(
            f"  delta vs paper image={item['paper_delta_image_pp']:+.6f} pp, "
            f"pixel={item['paper_delta_pixel_pp']:+.6f} pp"
        )


if __name__ == "__main__":
    main()
