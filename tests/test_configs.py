"""Check the distinct contracts for runner and deployment configurations."""
from pathlib import Path

import pytest
from mmengine import Config


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(p for p in (ROOT / "configs").glob("*/*.py") if "_base_" not in p.parts)
BUNDLE_CONFIGS = {"dinomaly_author_release", "glass_author_release", "stfpm_author_release",
                  "uniad_author_release"}
EVALUATION_CONFIGS = {"anovl_author_mvtec", "anovl_author_visa", "dsr_author_release_mvtec",
                      "efficientad_s_256_mvtec_calibrated", "uninet_author_256_mvtec"}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT / "configs")))
def test_config_contract(path):
    cfg = Config.fromfile(path, import_custom_modules=False)
    assert cfg.model.type
    imports = cfg.get("custom_imports", {}).get("imports", ())
    # Core runner configs must be resolvable in the standard CPU installation.
    # Bundle configs may import code shipped with a specific author artifact.
    if all(name in {"baoiad", "baoiad.registration"} for name in imports):
        Config.fromfile(path)
    if path.stem.endswith("_deploy") or path.stem in BUNDLE_CONFIGS:
        # The deployment runner constructs preprocessing from the bundle.
        assert cfg.default_scope == "baoiad"
        return
    assert cfg.test_dataloader.dataset.type
    assert cfg.test_evaluator
    if not cfg.get("inference_only") and path.stem not in EVALUATION_CONFIGS:
        assert "train_dataloader" in cfg
