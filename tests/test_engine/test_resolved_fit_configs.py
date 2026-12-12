"""Check real resolved configs select the optimizer-free fitting lifecycle."""

from pathlib import Path

import pytest
from mmengine import Config


@pytest.mark.parametrize("method", ["mhpatchcore", "superadd", "rad", "fre_pca"])
def test_statistical_method_resolves_without_optimizer_or_merge_markers(method):
    config_path = Path(__file__).resolve().parents[2] / "configs" / method.split("_")[0] / f"{method}.py"
    cfg = Config.fromfile(config_path)
    assert dict(cfg.train_cfg) == {"type": "StatisticalFitLoop"}
    assert cfg.runner_type == "StatisticalFitRunner"
    assert cfg.optim_wrapper is None
    assert cfg.param_scheduler is None
    assert cfg.custom_hooks == []
    disabled = {
        "runtime_info": None,
        "timer": None,
        "sampler_seed": None,
        "logger": None,
        "param_scheduler": None,
        "checkpoint": None,
    }
    assert {key: cfg.default_hooks[key] for key in disabled} == disabled
    assert dict(cfg.default_hooks.visualization) == {
        "type": "ADVisualizationHook",
        "enable": False,
    }
