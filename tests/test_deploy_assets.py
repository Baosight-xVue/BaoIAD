from pathlib import Path
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from baoiad.deploy.bundle import (
    _asset_manifest,
    _asset_paths,
    _asset_roots,
    _prepare_assets,
    _validate_asset_manifest,
    export_bundle,
)


def _project(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "baoiad").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='asset-test'\n")
    config = repo / "configs" / "method" / "config.py"
    config.parent.mkdir(parents=True)
    config.write_text("model=dict(type='Fake')\n")
    invocation = tmp_path / "invocation"
    invocation.mkdir()
    return repo, config, invocation


def test_repo_relative_directory_asset_is_resolved_and_manifested(tmp_path):
    repo, config, invocation = _project(tmp_path)
    model_dir = repo / ".refs" / "model"
    (model_dir / "nested").mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    (model_dir / "nested" / "weights.bin").write_bytes(b"weights")

    roots = _asset_roots(config, invocation)
    found = list(_asset_paths({"model_path": ".refs/model"}, roots))
    manifest = _asset_manifest(found[0][1])

    assert found == [(".refs/model", model_dir)]
    assert manifest["kind"] == "directory"
    assert set(manifest["files"]) == {"config.json", "nested/weights.bin"}
    assert len(manifest["sha256"]) == 64


def test_relative_asset_with_distinct_matches_is_rejected(tmp_path):
    repo, config, invocation = _project(tmp_path)
    (repo / "weights.pth").write_bytes(b"repo")
    (invocation / "weights.pth").write_bytes(b"invocation")

    roots = _asset_roots(config, invocation)
    with pytest.raises(ValueError, match="ambiguous"):
        list(_asset_paths({"checkpoint_path": "weights.pth"}, roots))


def test_missing_required_asset_fails_instead_of_being_omitted(tmp_path):
    _, config, invocation = _project(tmp_path)
    roots = _asset_roots(config, invocation)

    with pytest.raises(FileNotFoundError, match="Required model asset"):
        list(_asset_paths({"official_checkpoint": "missing.pth"}, roots))


def test_network_pretraining_identifiers_are_not_model_assets(tmp_path):
    _, config, invocation = _project(tmp_path)
    roots = _asset_roots(config, invocation)
    model = {
        "pretrained": "openai",
        "pretrained_backbone": "laion400m_e31",
        "init_cfg": {
            "type": "Pretrained",
            "checkpoint": "https://example.invalid/model.pth",
        },
    }

    assert list(_asset_paths(model, roots)) == []


def test_explicit_asset_replaces_missing_original_with_relocatable_tree(tmp_path):
    _, config, invocation = _project(tmp_path)
    replacement = invocation / "local-model"
    replacement.mkdir()
    (replacement / "model.safetensors").write_bytes(b"model")
    (replacement / "tokenizer.json").write_text("{}")
    staging = tmp_path / "staging"
    (staging / "assets").mkdir(parents=True)

    replacements, manifests = _prepare_assets(
        {"model_path": "/machine65/missing/model"},
        config,
        staging,
        explicit={"/machine65/missing/model": "local-model"},
        invocation_root=invocation,
    )

    relative = replacements["/machine65/missing/model"]
    copied = staging / relative
    assert copied.is_dir()
    assert (copied / "model.safetensors").read_bytes() == b"model"
    assert manifests["/machine65/missing/model"]["bundle_path"] == relative
    assert set(manifests["/machine65/missing/model"]["files"]) == {
        "model.safetensors",
        "tokenizer.json",
    }


def test_asset_tree_rejects_symbolic_links(tmp_path):
    target = tmp_path / "outside.bin"
    target.write_bytes(b"outside")
    tree = tmp_path / "tree"
    tree.mkdir()
    link = tree / "escape.bin"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are unavailable on this filesystem")

    with pytest.raises(ValueError, match="symbolic link"):
        _asset_manifest(tree)


def test_asset_manifest_rejects_unlisted_file_after_copy(tmp_path):
    _, config, invocation = _project(tmp_path)
    source = invocation / "model"
    source.mkdir()
    (source / "weights.bin").write_bytes(b"model")
    staging = tmp_path / "staging"
    (staging / "assets").mkdir(parents=True)
    _, manifests = _prepare_assets(
        {"model_path": str(source)}, config, staging, invocation_root=invocation
    )

    _validate_asset_manifest(staging, manifests)
    bundle_path = next(iter(manifests.values()))["bundle_path"]
    (staging / bundle_path / "unlisted.txt").write_text("unexpected")

    with pytest.raises(ValueError, match="unlisted files"):
        _validate_asset_manifest(staging, manifests)


def test_directory_assets_share_verified_payloads_across_bundles(tmp_path, monkeypatch):
    _, config, invocation = _project(tmp_path)
    source = invocation / "bank"
    (source / "nested").mkdir(parents=True)
    payload = source / "nested" / "patches.f32"
    payload.write_bytes(b"frozen bank")
    blob_store = tmp_path / "blobs"
    monkeypatch.setenv("BAOIAD_DEPLOY_BLOB_DIR", str(blob_store))

    copies = []
    for name in ("native", "torchscript"):
        root = tmp_path / name
        (root / "assets").mkdir(parents=True)
        replacements, manifests = _prepare_assets(
            {}, config, root, explicit={"bank": str(source)}, invocation_root=invocation
        )
        checked = _validate_asset_manifest(root, manifests)
        assert checked == {replacements["bank"] + "/nested/patches.f32": _asset_manifest(payload)["sha256"]}
        copies.append(root / replacements["bank"] / "nested" / "patches.f32")

    _, second = copies
    assert copies[0].samefile(second)
    assert second.samefile(blob_store / _asset_manifest(payload)["sha256"])
    assert not second.samefile(payload)
    assert not second.stat().st_mode & 0o222
    payload.write_bytes(b"updated source bank")
    assert second.read_bytes() == b"frozen bank"


def test_directory_assets_reject_cached_payload_with_wrong_hash(tmp_path, monkeypatch):
    _, config, invocation = _project(tmp_path)
    source = invocation / "bank"
    source.mkdir()
    payload = source / "patches.f32"
    payload.write_bytes(b"frozen bank")
    store = tmp_path / "blobs"
    store.mkdir()
    corrupt = store / _asset_manifest(payload)["sha256"]
    corrupt.write_bytes(b"wrong bytes")
    corrupt.chmod(0o444)
    monkeypatch.setenv("BAOIAD_DEPLOY_BLOB_DIR", str(store))
    staging = tmp_path / "staging"
    (staging / "assets").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="changed while it was copied"):
        _prepare_assets({}, config, staging, explicit={"bank": str(source)}, invocation_root=invocation)


def test_prepare_assets_detects_destination_changed_during_copy(
    tmp_path, monkeypatch
):
    _, config, invocation = _project(tmp_path)
    source = invocation / "weights.pth"
    source.write_bytes(b"source")
    staging = tmp_path / "staging"
    (staging / "assets").mkdir(parents=True)

    def corrupt_copy(_source, destination):
        Path(destination).write_bytes(b"corrupt")

    monkeypatch.setattr("baoiad.deploy.bundle.shutil.copyfile", corrupt_copy)

    with pytest.raises(RuntimeError, match="changed while it was copied"):
        _prepare_assets(
            {"checkpoint_path": str(source)},
            config,
            staging,
            invocation_root=invocation,
        )


def test_export_uses_explicit_missing_directory_before_native_build(
    tmp_path, monkeypatch
):
    _, config, invocation = _project(tmp_path)
    config.write_text(
        "model=dict(type='ReverseDistillation', "
        "model_path='/machine65/missing/vlm-model')\n"
    )
    checkpoint = tmp_path / "trained.pth"
    checkpoint.write_bytes(b"checkpoint")
    local_model = invocation / "vlm-model"
    local_model.mkdir()
    (local_model / "model.safetensors").write_bytes(b"model")
    (local_model / "tokenizer.json").write_text("{}")

    class FakeConfig:
        def __init__(self, value):
            self.value = dict(value)

        @classmethod
        def fromfile(cls, _path, **_kwargs):
            return cls({
                "model": {
                    "type": "ReverseDistillation",
                    "model_path": "/machine65/missing/vlm-model",
                }
            })

        @property
        def model(self):
            return self.value["model"]

        def get(self, key, default=None):
            return self.value.get(key, default)

        def merge_from_dict(self, options):
            self.value.update(options)

        def to_dict(self):
            return self.value

        def dump(self, path):
            Path(path).write_text("config = " + repr(self.value) + "\n")

    class FakeModel:
        def state_dict(self):
            return {}

    observed = {}

    def fake_build_native(_config, _checkpoint, **kwargs):
        observed["model_path"] = kwargs["cfg_options"]["model"]["model_path"]
        assert Path(observed["model_path"]).is_dir()
        return SimpleNamespace(
            cfg=FakeConfig(kwargs["cfg_options"]),
            model=FakeModel(),
            pipeline_cfg=[{"type": "LoadImage"}, {"type": "PackADInputs"}],
        )

    mmengine = ModuleType("mmengine")
    mmengine_config = ModuleType("mmengine.config")
    mmengine_config.Config = FakeConfig
    mmengine.config = mmengine_config
    native = ModuleType("baoiad.deploy.native")
    native.build_native = fake_build_native
    monkeypatch.setitem(sys.modules, "mmengine", mmengine)
    monkeypatch.setitem(sys.modules, "mmengine.config", mmengine_config)
    monkeypatch.setitem(sys.modules, "baoiad.deploy.native", native)

    destination = export_bundle(
        config,
        checkpoint,
        tmp_path / "bundle",
        method="rd",
        assets={"/machine65/missing/vlm-model": str(local_model)},
    )

    metadata = json.loads((destination / "bundle.json").read_text())
    assert json.loads(metadata["resolved_pipeline_config"]) == [
        {"type": "LoadImage"}, {"type": "PackADInputs"}
    ]
    import hashlib
    assert metadata["resolved_pipeline_sha256"] == hashlib.sha256(
        metadata["resolved_pipeline_config"].encode()
    ).hexdigest()
    manifest = metadata["asset_manifest"]["/machine65/missing/vlm-model"]
    assert Path(observed["model_path"]).parent.name == "assets"
    assert manifest["kind"] == "directory"
    assert set(manifest["files"]) == {"model.safetensors", "tokenizer.json"}
    assert (destination / manifest["bundle_path"] / "tokenizer.json").is_file()
    assert "/machine65/missing/vlm-model" not in (destination / "config.py").read_text()


def test_external_detector_python_configuration_is_portable_and_immutable(tmp_path):
    _, config, invocation = _project(tmp_path)
    source = invocation/'GroundingDINO_SwinT_OGC.py'
    source.write_text('modelname="groundingdino"\nnum_queries=900\n')
    staging=tmp_path/'bundle'
    (staging/'assets').mkdir(parents=True)
    replacements, manifests = _prepare_assets(
        {'grounding_dino_cfg': {'config_path': str(source)}}, config, staging,
        invocation_root=invocation)
    copied = staging/replacements[str(source)]
    source.unlink()
    assert 'num_queries=900' in copied.read_text()
    _validate_asset_manifest(staging, manifests)
    copied.write_text('num_queries=1\n')
    with pytest.raises(ValueError, match='changed'):
        _validate_asset_manifest(staging, manifests)


def test_patchcore_adapter_includes_release_source_and_manifests(tmp_path):
    from baoiad.deploy.bundle import _prepare_assets
    repo, config, invocation = _project(tmp_path)
    staging = tmp_path / 'staging'
    (staging / 'assets').mkdir(parents=True)
    (repo / 'source').mkdir()
    (repo / 'source' / 'encoder.py').write_text('# encoder')
    for name in ('author.json', 'index.json'):
        (repo / name).write_text('{}')
    model = dict(type='PatchCoreAmazonAuthorDeployDetector', author_source='source',
                 author_manifest='author.json', index_manifest='index.json')
    mapping, _ = _prepare_assets(model, config, staging, invocation_root=invocation)
    assert set(mapping) == {'source', 'author.json', 'index.json'}
    assert (staging / mapping['source'] / 'encoder.py').is_file()
