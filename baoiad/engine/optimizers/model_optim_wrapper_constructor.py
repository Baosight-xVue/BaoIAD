# SPDX-License-Identifier: Apache-2.0
"""MMEngine optimizer construction using each adapter's native parameter set."""

from copy import deepcopy

from mmengine.optim import OptimWrapper
from mmengine.registry import OPTIM_WRAPPER_CONSTRUCTORS as MM_CONSTRUCTORS

from baoiad.registry import OPTIM_WRAPPER_CONSTRUCTORS


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
@MM_CONSTRUCTORS.register_module()
class ModelOptimWrapperConstructor:
    def __init__(self, optim_wrapper_cfg, paramwise_cfg=None):
        if paramwise_cfg:
            raise ValueError("This constructor uses the method's exact native parameter groups.")
        self.cfg = deepcopy(optim_wrapper_cfg)

    def __call__(self, model):
        model = model.module if hasattr(model, "module") else model
        optimizer = model.configure_optimizers()
        expected = self.cfg.get("optimizer", {})
        for key, value in expected.items():
            if key == "type":
                if optimizer.__class__.__name__ != value:
                    raise ValueError(
                        f"Configured optimizer {value} differs from native {type(optimizer).__name__}."
                    )
            elif key in optimizer.defaults and optimizer.defaults[key] != value:
                raise ValueError(f"Configured {key}={value} differs from native {optimizer.defaults[key]}.")
        options = {
            key: value
            for key, value in self.cfg.items()
            if key not in {"optimizer", "type", "constructor", "paramwise_cfg"}
        }
        if self.cfg.get("type", "OptimWrapper") != "OptimWrapper":
            raise ValueError("Only the verified FP32 OptimWrapper is supported in this protocol.")
        return OptimWrapper(optimizer=optimizer, **options)
