"""Prepare a verified source tree from a local upstream checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def profiles() -> dict:
    return json.loads(Path(__file__).with_name("source_profiles.json").read_bytes())


def check_manifest(path: Path, expected: str) -> dict:
    """Accept only a packaged source profile or its original release digest."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected and not any(
        spec["previous_sha256"] == expected and spec["sha256"] == digest
        for spec in profiles().values()
    ):
        raise ValueError(f"Source manifest digest mismatch: {path}")
    return json.loads(data)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(profile: str, checkout: Path, destination: Path) -> Path:
    """Copy only the required files and publish the directory after verification."""
    spec = profiles()[profile]
    root = checkout.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        stage = Path(folder) / "assets"
        source = stage / "source"
        entries = {}
        for name in spec["paths"]:
            original = root / name
            if not original.resolve(strict=True).is_relative_to(root) or original.is_symlink():
                raise ValueError(f"Unexpected source link: {name}")
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            entry: dict = {"sha256": _digest(target)}
            if spec["include_size"]:
                entry["bytes"] = target.stat().st_size
            entries[name] = entry
        data = dict(spec["metadata"])
        if spec["layout"] == "list":
            data["files"] = [dict(path=k, **v) for k, v in entries.items()]
        else:
            data[spec["layout"]] = entries
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != spec["sha256"]:
            raise ValueError(f"{profile}: check the upstream revision, weights and file contents.")
        for name, expected in spec.get("tokenizers", {}).items():
            token = root / name
            if not token.resolve(strict=True).is_relative_to(root) or _digest(token) != expected:
                raise ValueError(f"Invalid tokenizer: {name}")
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(token, source / name)
        manifest = source / spec["filename"] if spec["filename"] else stage / "manifest.json"
        manifest.write_bytes(encoded)
        stage.rename(destination)
        return destination / manifest.relative_to(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(profiles()))
    parser.add_argument("checkout", type=Path, nargs="?")
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    if args.checkout is None and args.destination is None:
        print(json.dumps(profiles()[args.profile], indent=2))
    elif args.checkout is None or args.destination is None:
        parser.error("Supply both a checkout and a new destination.")
    else:
        print(prepare(args.profile, args.checkout, args.destination))


if __name__ == "__main__":
    main()
