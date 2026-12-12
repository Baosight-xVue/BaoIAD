"""Snapshot explicitly declared standalone deployment registration modules."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import hashlib
import importlib
import keyword
import os
from pathlib import Path
import shutil
import stat
import sys
from types import ModuleType
from typing import Any

_VERIFIED_SHA_ATTR = "__baoiad_deployment_sha256__"
_VERIFIED_FILE_ATTR = "__baoiad_deployment_source__"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _module_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value.isidentifier()
        or keyword.iskeyword(value)
        or "." in value
    ):
        raise ValueError(
            f"Standalone deployment module names must be bare Python identifiers: {value!r}"
        )
    return value


def _regular_python_file(value: str | os.PathLike[str], *, label: str) -> Path:
    path = Path(value).expanduser()
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{label} does not exist: {path}") from error
    if stat.S_ISLNK(mode):
        raise ValueError(f"{label} may not be a symbolic link: {path}")
    if not stat.S_ISREG(mode) or path.suffix != ".py":
        raise ValueError(f"{label} must be a regular .py file: {path}")
    return path.resolve(strict=True)


def snapshot_modules(
    spec: dict[str, str | os.PathLike[str]],
    staging: str | os.PathLike[str],
) -> dict[str, dict[str, str]]:
    """Copy declared single-file modules into ``staging/modules`` with hashes."""
    if not isinstance(spec, dict):
        raise TypeError("Standalone deployment module specification must be a dictionary.")
    names = [_module_name(name) for name in spec]
    root = Path(staging).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    modules_root = root / "modules"
    modules_root.mkdir(exist_ok=True)
    if modules_root.is_symlink() or not modules_root.is_dir():
        raise ValueError(f"Deployment module destination must be a regular directory: {modules_root}")

    metadata: dict[str, dict[str, str]] = {}
    for name in sorted(names):
        source = _regular_python_file(
            spec[name], label=f"Standalone deployment module {name!r}"
        )
        destination = modules_root / f"{name}.py"
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Deployment module destination already exists: {destination}")
        expected = _sha256(source)
        shutil.copyfile(source, destination)
        if _sha256(source) != expected or _sha256(destination) != expected:
            raise RuntimeError(f"Standalone deployment module changed while copied: {source}")
        metadata[name] = {
            "file": destination.relative_to(root).as_posix(),
            "sha256": expected,
        }
    return metadata


def _validated_metadata(
    root: Path, metadata: Mapping[str, Any]
) -> dict[str, tuple[Path, str]]:
    if not isinstance(metadata, Mapping):
        raise TypeError("Deployment module metadata must be a mapping.")
    names = [_module_name(name) for name in metadata]
    expected: dict[str, tuple[Path, str]] = {}
    for name in sorted(names):
        record = metadata[name]
        if not isinstance(record, Mapping) or set(record) != {"file", "sha256"}:
            raise ValueError(f"Invalid deployment module metadata for {name!r}.")
        relative = record["file"]
        digest = record["sha256"]
        if not isinstance(relative, str) or relative != f"modules/{name}.py":
            raise ValueError(f"Deployment module {name!r} has an invalid bundle path.")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"Deployment module {name!r} has an invalid SHA-256 digest.")
        candidate = root / relative
        source = _regular_python_file(
            candidate, label=f"Bundled deployment module {name!r}"
        )
        try:
            source.relative_to(root)
        except ValueError as error:
            raise ValueError(f"Deployment module {name!r} escapes the bundle root.") from error
        if _sha256(source) != digest:
            raise ValueError(f"Deployment module {name!r} changed or is corrupt.")
        expected[name] = (source, digest)
    return expected


def _module_filename(name: str, module: ModuleType) -> Path:
    filename = getattr(module, "__file__", None)
    if not isinstance(filename, (str, os.PathLike)):
        raise RuntimeError(f"Loaded deployment module {name!r} has no source file identity.")
    return Path(filename).expanduser()


def _retarget_verified_module(
    name: str, module: ModuleType, old_source: Path, new_source: Path
) -> None:
    old_text = os.fspath(old_source)
    new_text = os.fspath(new_source)
    spec = getattr(module, "__spec__", None)
    if spec is not None and getattr(spec, "origin", old_text) not in {None, old_text}:
        raise RuntimeError(
            f"Deployment module {name!r} has inconsistent cached source identity; "
            "use a separate process."
        )
    loaders = {
        id(loader): loader
        for loader in (getattr(module, "__loader__", None), getattr(spec, "loader", None))
        if loader is not None
    }.values()
    for loader in loaders:
        loader_path = getattr(loader, "path", old_text)
        if loader_path != old_text:
            raise RuntimeError(
                f"Deployment module {name!r} has inconsistent loader identity; "
                "use a separate process."
            )
    module.__file__ = new_text
    module.__cached__ = None
    if spec is not None:
        spec.origin = new_text
        spec.cached = None
    for loader in loaders:
        if hasattr(loader, "path"):
            loader.path = new_text
    setattr(module, _VERIFIED_FILE_ATTR, new_text)


def _accept_loaded_module(
    name: str, module: ModuleType, source: Path, digest: str
) -> None:
    verified = getattr(module, _VERIFIED_SHA_ATTR, None)
    if verified is not None and verified != digest:
        raise RuntimeError(
            f"Deployment module {name!r} is already loaded from incompatible source; "
            "use a separate process."
        )
    current = _module_filename(name, module)
    try:
        current_source = _regular_python_file(
            current, label=f"Loaded deployment module {name!r}"
        )
    except FileNotFoundError:
        if (
            getattr(module, _VERIFIED_SHA_ATTR, None) != digest
            or getattr(module, _VERIFIED_FILE_ATTR, None) != os.fspath(current)
        ):
            raise RuntimeError(
                f"Deployment module {name!r} is already loaded from unavailable or "
                "unverified source; use a separate process."
            )
        _retarget_verified_module(name, module, current, source)
        return
    if _sha256(current_source) != digest:
        raise RuntimeError(
            f"Deployment module {name!r} is already loaded from incompatible source; "
            "use a separate process."
        )
    setattr(module, _VERIFIED_SHA_ATTR, digest)
    setattr(module, _VERIFIED_FILE_ATTR, os.fspath(current_source))


@contextmanager
def activate_modules(
    root: str | os.PathLike[str], metadata: Mapping[str, Any]
) -> Iterator[dict[str, ModuleType]]:
    """Import hash-bound standalone modules without replacing loaded identities.

    Compatible modules remain in ``sys.modules`` after the context so registered
    classes keep a stable defining module. A mismatch is fail-closed and requires
    a fresh process because global registries cannot be rolled back safely.
    """
    bundle_root = Path(root).expanduser().resolve(strict=True)
    if not bundle_root.is_dir():
        raise ValueError(f"Deployment module root must be a directory: {bundle_root}")
    expected = _validated_metadata(bundle_root, metadata)
    active: dict[str, ModuleType] = {}
    for name, (_source, digest) in expected.items():
        loaded = sys.modules.get(name)
        if loaded is None:
            continue
        if not isinstance(loaded, ModuleType):
            raise RuntimeError(
                f"Deployment module {name!r} is already loaded from incompatible source; "
                "use a separate process."
            )
        _accept_loaded_module(name, loaded, _source, digest)
        active[name] = loaded

    modules_root = bundle_root / "modules"
    inserted_path = os.fspath(modules_root)
    sys.path.insert(0, inserted_path)
    try:
        importlib.invalidate_caches()
        previous_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            for name, (source, digest) in expected.items():
                module = active.get(name)
                if module is None:
                    module = importlib.import_module(name)
                    active[name] = module
                    imported = _regular_python_file(
                        _module_filename(name, module),
                        label=f"Imported deployment module {name!r}",
                    )
                    if imported != source or _sha256(imported) != digest:
                        raise RuntimeError(
                            f"Deployment module {name!r} did not import from its bundled file; "
                            "use a separate process."
                        )
                    setattr(module, _VERIFIED_SHA_ATTR, digest)
                    setattr(module, _VERIFIED_FILE_ATTR, os.fspath(imported))
        finally:
            sys.dont_write_bytecode = previous_bytecode
        yield active
    finally:
        for index, value in enumerate(sys.path):
            if value is inserted_path:
                sys.path.pop(index)
                break


__all__ = ["activate_modules", "snapshot_modules"]
