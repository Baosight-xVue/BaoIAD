#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit statistical Adapter methods with BaoIAD's MMEngine lifecycle."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baoiad.checkpoint import checkpoint_loading_policy
from mmengine import Config
from baoiad.engine.fit_runner import FitRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--checkpoint", help="Load the model state at a fit pass boundary")
    parser.add_argument("--trusted-checkpoint", action="store_true",
                        help="Allow legacy pickle only for verified checkpoints")
    args = parser.parse_args()
    try:
        from importlib import import_module
        import_module('baoiad.registration')
        import_module('baoiad.adapters')
    except ImportError as exc:
        parser.error(f"Install the adapters extra with pip install '.[adapters]'. {exc}")
    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir
    cfg.optim_wrapper = None
    cfg.param_scheduler = None
    if args.data_root:
        for key in ("train_dataloader", "test_dataloader"):
            if cfg.get(key):
                cfg[key].dataset.data_root = args.data_root
    if args.checkpoint:
        cfg.load_from = args.checkpoint
    with checkpoint_loading_policy(args.trusted_checkpoint):
        runner = FitRunner.from_cfg(cfg)
        runner.train()
        runner.save_checkpoint(args.work_dir, filename="fitted.pth", save_optimizer=False, save_param_scheduler=False)
        if cfg.get("test_dataloader"):
            runner.test()


if __name__ == "__main__":
    main()
