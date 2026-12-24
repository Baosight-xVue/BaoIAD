"""Standalone deployment module snapshot and activation contracts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest

from baoiad.deploy.modules import activate_modules, snapshot_modules


def _forget(name: str) -> None:
    sys.modules.pop(name, None)


def test_snapshot_and_activate_module_without_removing_stable_class_source(tmp_path):
    name = "_baoiad_snapshot_registration"
    _forget(name)
    source = tmp_path / "source.py"
    source.write_text("class Registered:\n    value = 17\n")
    staging = tmp_path / "bundle"

    metadata = snapshot_modules({name: source}, staging)

    assert metadata == {
        name: {
            "file": f"modules/{name}.py",
            "sha256": metadata[name]["sha256"],
        }
    }
    assert len(metadata[name]["sha256"]) == 64
    assert (staging / metadata[name]["file"]).read_bytes() == source.read_bytes()
    before = list(sys.path)
    try:
        with activate_modules(staging, metadata) as modules:
            registered = modules[name].Registered
            assert registered.value == 17
            assert Path(sys.path[0]) == (staging / "modules").resolve()
        assert sys.path == before
        assert sys.modules[name].Registered is registered
        assert not (staging / "modules" / "__pycache__").exists()
    finally:
        _forget(name)


@pytest.mark.parametrize("name", ["nested.module", "not-valid", "class", ""])
def test_snapshot_rejects_non_bare_module_names(tmp_path, name):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    with pytest.raises(ValueError, match="bare Python identifiers"):
        snapshot_modules({name: source}, tmp_path / "bundle")


def test_snapshot_rejects_non_python_and_symbolic_link_sources(tmp_path):
    text = tmp_path / "module.txt"
    text.write_text("VALUE = 1\n")
    with pytest.raises(ValueError, match=r"regular \.py"):
        snapshot_modules({"plain_module": text}, tmp_path / "plain")

    target = tmp_path / "target.py"
    target.write_text("VALUE = 1\n")
    link = tmp_path / "link.py"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are unavailable on this filesystem")
    with pytest.raises(ValueError, match="symbolic link"):
        snapshot_modules({"linked_module": link}, tmp_path / "linked")


def test_snapshot_detects_copy_race(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")

    def corrupt_copy(_source, destination):
        Path(destination).write_text("VALUE = 2\n")

    monkeypatch.setattr("baoiad.deploy.modules.shutil.copyfile", corrupt_copy)
    with pytest.raises(RuntimeError, match="changed while copied"):
        snapshot_modules({"raced_module": source}, tmp_path / "bundle")


def test_activate_reuses_only_compatible_loaded_module(tmp_path):
    name = "_baoiad_compatible_registration"
    _forget(name)
    source = tmp_path / "source.py"
    source.write_text("VALUE = 5\n")
    staging = tmp_path / "bundle"
    metadata = snapshot_modules({name: source}, staging)
    module = ModuleType(name)
    module.__file__ = str(source)
    module.VALUE = 5
    sys.modules[name] = module
    try:
        with activate_modules(staging, metadata) as modules:
            assert modules[name] is module
    finally:
        _forget(name)


def test_activate_retargets_same_module_after_staging_directory_is_renamed(tmp_path):
    name = "_baoiad_relocated_registration"
    _forget(name)
    source = tmp_path / "source.py"
    source.write_text("class Registered:\n    pass\n")
    staging = tmp_path / "staging"
    destination = tmp_path / "bundle"
    metadata = snapshot_modules({name: source}, staging)
    try:
        with activate_modules(staging, metadata) as first:
            module = first[name]
            registered = module.Registered
            old_file = module.__file__
        os.rename(staging, destination)
        assert not Path(old_file).exists()

        with activate_modules(destination, metadata) as second:
            assert second[name] is module
            assert second[name].Registered is registered
            assert Path(module.__file__) == (destination / metadata[name]["file"]).resolve()
            assert Path(module.__spec__.origin) == Path(module.__file__)
            assert Path(module.__loader__.path) == Path(module.__file__)
    finally:
        _forget(name)


def test_activate_rejects_incompatible_preloaded_module_without_path_leak(tmp_path):
    name = "_baoiad_incompatible_registration"
    _forget(name)
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    other = tmp_path / "other.py"
    other.write_text("VALUE = 2\n")
    staging = tmp_path / "bundle"
    metadata = snapshot_modules({name: source}, staging)
    module = ModuleType(name)
    module.__file__ = str(other)
    sys.modules[name] = module
    before = list(sys.path)
    try:
        with pytest.raises(RuntimeError, match="separate process"):
            with activate_modules(staging, metadata):
                pass
        assert sys.path == before
        assert sys.modules[name] is module
    finally:
        _forget(name)


def test_activate_rejects_tampering_and_invalid_metadata_paths(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    staging = tmp_path / "bundle"
    metadata = snapshot_modules({"tampered_module": source}, staging)
    (staging / metadata["tampered_module"]["file"]).write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="changed or is corrupt"):
        with activate_modules(staging, metadata):
            pass

    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 1\n")
    escaped = json.loads(json.dumps(metadata))
    escaped["tampered_module"]["file"] = "../outside.py"
    with pytest.raises(ValueError, match="invalid bundle path"):
        with activate_modules(staging, escaped):
            pass


def test_activate_rejects_bundled_module_symlink(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    staging = tmp_path / "bundle"
    metadata = snapshot_modules({"linked_bundle_module": source}, staging)
    bundled = staging / metadata["linked_bundle_module"]["file"]
    bundled.unlink()
    try:
        bundled.symlink_to(source)
    except OSError:
        pytest.skip("symbolic links are unavailable on this filesystem")
    with pytest.raises(ValueError, match="symbolic link"):
        with activate_modules(staging, metadata):
            pass


def test_padim_catalog_admits_hash_bound_checkpoint_loader_alias():
    from baoiad.deploy.catalog import get_capabilities

    assert get_capabilities("padim")["model_types"] == [
        "PaDiMDetector",
        "PaDiMCheckpointReference",
    ]
