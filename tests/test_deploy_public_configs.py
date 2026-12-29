"""Public deployment configurations must resolve their own runtime modules."""
from pathlib import Path

import numpy as np
import pytest
from mmengine.config import Config

from baoiad.deploy.saaplus_author_worker import normalize_category
from baoiad.registry import MODELS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("config", [
    "anovl/anovl_author_deploy.py",
    "anomalydino/anomalydino_author_deploy.py",
    "ast/ast_paper_rgb_release.py",
    "glass/glass_author_release.py",
    "anomalyvfm/anomalyvfm_author_deploy.py",
    "saaplus/saaplus_author_release_deploy.py",
    "vlmad/vlmad_literal_author_deploy.py",
    "mhpatchcore/mhpatchcore_author_deploy.py",
])
def test_public_imports(config):
    cfg = Config.fromfile(ROOT / "configs" / config)
    assert MODELS.get(cfg.model.type) is not None


def test_saaplus_normalizes_over_whole_category():
    maps = [np.array([[2., 4.]]), np.array([[6., 10.]])]
    result = normalize_category(maps, maps[::-1])
    np.testing.assert_array_equal(result["image_scores"], [.25, 1.])
    np.testing.assert_array_equal(result["similarity_maps"], [[[.5, 1.]], [[0., .25]]])
    with pytest.raises(ValueError):
        normalize_category(maps, maps[:1])


def test_rad_bank_is_portable_and_detects_changed_bytes(tmp_path):
    from hashlib import sha256
    import json
    from baoiad.models.detectors.rad_author import _verified_bank

    folder = tmp_path / "bank"
    folder.mkdir()
    files = []
    for name, data in [("manifest.json", b"{}"), ("bank.bin", b"123")]:
        (folder / name).write_bytes(data)
        files.append(dict(name=name, bytes=len(data), sha256=sha256(data).hexdigest()))
    manifest = tmp_path / "files.json"
    manifest.write_text(json.dumps(dict(files=files)))
    checksum = sha256(manifest.read_bytes()).hexdigest()
    assert _verified_bank(folder, manifest, checksum) == folder.resolve()
    (folder / "bank.bin").write_bytes(b"321")
    with pytest.raises(ValueError, match="integrity"):
        _verified_bank(folder, manifest, checksum)


def test_saaplus_category_order_and_unique_images(tmp_path):
    from types import SimpleNamespace
    from baoiad.deploy.saaplus_author_runtime import SAAPlusAuthorCohortDeployDetector

    detector = SimpleNamespace(dataset="mvtec", grounding_digest="a" * 64)
    samples = []
    for name in ["second.png", "first.png"]:
        image = tmp_path / name
        image.write_bytes(name.encode())
        samples.append(SimpleNamespace(img_path=image, cls_name="bottle", gt_mask_path=None, gt_label=0))
    query = SAAPlusAuthorCohortDeployDetector._query
    assert [Path(row["image"]).name for row in query(detector, samples)["rows"]] == [
        "second.png", "first.png"]
    with pytest.raises(ValueError, match="Duplicate"):
        query(detector, samples + [samples[0]])
    samples[1].cls_name = "cable"
    with pytest.raises(ValueError, match="one category"):
        query(detector, samples)
