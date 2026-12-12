#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit a statistical anomaly detector and evaluate its saved state."""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "--cpu" in sys.argv:
    from tools.runtime_options import select_cpu
    select_cpu()

from baoiad.checkpoint import checkpoint_loading_policy
from baoiad.runtime import configure_offline_mode
from mmengine.config import Config, DictAction
from baoiad.engine.statistical_fit_runner import StatisticalFitRunner
import baoiad.registration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--checkpoint", help="Load the model state at a fit pass boundary")
    parser.add_argument("--trusted-checkpoint", action="store_true",
                        help="Allow legacy pickle only for verified checkpoints")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    configure_offline_mode(args.offline)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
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
        runner = StatisticalFitRunner.from_cfg(cfg)
        runner.train()
        runner.save_checkpoint(args.work_dir, filename="fitted.pth", save_optimizer=False, save_param_scheduler=False)
        if cfg.get("test_dataloader"):
            metrics = runner.test()
            if metrics:
                print(" ".join(f"{key}: {value}" for key, value in metrics.items()))


if __name__ == "__main__":
    main()
