"""Bind trusted local support data to the author runtimes without storing absolute paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .source_manifest import _digest


def bind(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular asset: {path}")
    return dict(bytes=path.stat().st_size, sha256=_digest(path))


def source(root: Path, revision: str) -> dict:
    """Inventory a trusted local checkout after the user verifies the revision."""
    import subprocess
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != revision:
        raise ValueError(f"Expected {revision}, found {commit}")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"]).returncode:
        raise ValueError("The tracked source files must match the specified commit.")
    listing = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
    files = [dict(path=n, **bind(root / n)) for n in sorted(listing) if n]
    if not files:
        raise ValueError("No tracked files.")
    return dict(commit=commit, files=files)


def build(kind: str, spec: dict, base: Path) -> dict:
    """Paths in the input JSON are relative to the JSON file."""
    def path(key):
        return base / spec[key]

    if kind == "source":
        return source(path("checkout"), spec["commit"])
    if kind == "rad":
        files = {f.name: bind(f) for f in sorted(path("bank").iterdir())}
        return dict(source=bind(path("source") / "AUTHOR_SOURCE_MANIFEST.json"),
                    bank=dict(files=files, integrity=bind(path("integrity"))),
                    weight=bind(path("weight")), class_order=spec["class_order"])
    if kind == "mhpatchcore":
        from .mhpatchcore_author_runtime import _RECIPE_PATH, _STATE_NAMES
        rows = [dict(category=folder.name, source_state={n: bind(folder / n) for n in sorted(_STATE_NAMES)})
                for folder in sorted(path("fitted").iterdir()) if folder.is_dir()]
        if not rows:
            raise ValueError("No fitted categories.")
        return {"methods": {"MHPatchCore": dict(rows=rows, backbone=bind(path("weight")),
                                                author_config=bind(path("source") / _RECIPE_PATH))}}
    if kind == "superadd":
        sources = {k: dict(manifest=bind(path(k) / "AUTHOR_SOURCE_MANIFEST.json"))
                   for k in ("author", "dinov3")}
        cases = {name: dict(state={k: bind(base / row[k]) for k in ("bank", "settings")})
                 for name, row in spec["cases"].items()}
        return dict(source_state=sources, cases=cases)
    if kind == "anomalydino":
        import numpy as np
        shape = np.load(path("array"), mmap_mode="r", allow_pickle=False).shape
        counts = spec["view_row_counts"]
        if len(shape) != 2 or len(counts) != 8 or sum(counts) != shape[0] or min(counts) < shape[1]:
            raise ValueError("Inconsistent support view counts.")
        return dict(category=spec["category"], model=spec["model"], bank_shape=shape,
                    view_row_counts=counts, view_order_degrees=list(range(0, 360, 45)),
                    artifacts={key: bind(path(key)) for key in ("array", "index")})
    if kind == "anovl":
        root = path("dataset_view").resolve(strict=True)
        rows = []
        for item in spec["examples"]:
            image = (root / item["id"]).resolve(strict=True)
            if (not image.is_relative_to(root) or item["category"] not in spec["class_order"]
                    or Path(item["id"]).is_absolute()):
                raise ValueError("Invalid support row.")
            rows.append(dict(id=item["id"], category=item["category"], bytes_sha256=_digest(image)))
        from importlib.metadata import version
        from .anovl_author_runtime import BRANCH_SETTINGS
        seed, deterministic = BRANCH_SETTINGS[spec["dataset"]]
        branch = dict(seed=seed, deterministic=deterministic,
                      dependency_versions={k: version(k) for k in ("torch", "torchvision", "numpy", "timm")},
                      input_order=dict(class_order=spec["class_order"]),
                      train_normal_support=dict(examples=rows))
        return {"branches": {spec["dataset"]: branch}}
    raise ValueError(f"Unsupported asset type: {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("source", "rad", "mhpatchcore", "superadd", "anomalydino", "anovl"))
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = build(args.kind, json.loads(args.spec.read_bytes()), args.spec.resolve().parent)
    encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    with args.output.open("xb") as stream:
        stream.write(encoded)
    print(_digest(args.output))


if __name__ == "__main__":
    main()
