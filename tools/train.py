"""Training entry point."""

import argparse
import os
import sys
import time

# Ensure repo root is importable when invoked as `python tools/train.py`
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Check --cpu early before any torch import
if '--cpu' in sys.argv:
    from tools.runtime_options import select_cpu
    select_cpu()

from mmengine.config import Config, DictAction
from mmengine.runner import Runner


def parse_args():
    parser = argparse.ArgumentParser(description='Train an anomaly detector')
    parser.add_argument('config', help='Train config file path')
    parser.add_argument('--work-dir', help='Working directory to save logs and models')
    parser.add_argument('--protocol', choices=('author-reference', 'independent-fixed-last'),
                        help='Run the given reference recipe or train a supported fixed-last model without Test.')
    parser.add_argument('--data-root', help='Dataset root for independent-fixed-last.')
    parser.add_argument('--categories', nargs='+', help='Training categories for independent-fixed-last.')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    parser.add_argument('--cpu', action='store_true', help='Force CPU device')
    parser.add_argument(
        '--trusted-checkpoint',
        action='store_true',
        help='Allow legacy pickle checkpoints from a verified source (can execute code).',
    )
    parser.add_argument(
        '--offline',
        action='store_true',
        help='Disable model-hub and BaoIAD-managed downloads for this process.',
    )
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config options in key=value format.',
    )
    return parser.parse_args()


def _apply_runtime_overrides(cfg: Config) -> None:
    disable_compile = bool(
        cfg.get('runtime_disable_compile', False)
        or cfg.get('train_disable_compile', False)
        or cfg.get('benchmark_disable_compile', False)
    )
    if not disable_compile:
        return

    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    for key in ['compile', 'compile_cfg', 'compile_options']:
        cfg.pop(key, None)
    model_wrapper_cfg = cfg.get('model_wrapper_cfg', None)
    if isinstance(model_wrapper_cfg, dict):
        wrapper_type = str(model_wrapper_cfg.get('type', ''))
        if 'compile' in wrapper_type.lower():
            cfg.pop('model_wrapper_cfg', None)


def _apply_category_training_epochs(cfg: Config, overrides: dict) -> None:
    """Resolve per-class reference budgets before creating the training runner."""
    budgets = cfg.get('training_epochs_by_category')
    if not budgets:
        return

    categories = cfg.train_dataloader.dataset.get('cls_names')
    if not isinstance(categories, (list, tuple)) or len(categories) != 1:
        raise ValueError('This training recipe requires one category in train_dataloader.dataset.cls_names.')
    category = categories[0]
    if category not in budgets:
        raise ValueError(f'No training budget is configured for category {category!r}.')

    epochs = budgets[category]
    if 'train_cfg.max_epochs' not in overrides and 'max_epochs' not in overrides.get('train_cfg', {}):
        cfg.train_cfg.max_epochs = epochs
    # A shortened qualification run still starts on the reference cosine curve.
    if 'param_scheduler.0.T_max' not in overrides and 'param_scheduler' not in overrides:
        cfg.param_scheduler[0].T_max = epochs


def main():
    args = parse_args()

    if args.protocol == 'independent-fixed-last':
        if not (args.work_dir and args.data_root and args.categories):
            raise SystemExit('Independent training requires --work-dir, --data-root and --categories.')
        if args.cfg_options or args.resume or args.trusted_checkpoint:
            raise SystemExit('Independent training requires the frozen config and a fresh run.')
        from baoiad.independent_training import train_fixed_last
        train_fixed_last(args.config, args.data_root, args.categories, args.work_dir, offline=args.offline)
        return
    if args.data_root or args.categories:
        raise SystemExit('--data-root and --categories apply to independent-fixed-last; use --cfg-options for the reference recipe.')

    from baoiad.runtime import configure_offline_mode

    configure_offline_mode(args.offline)

    from baoiad import register_all_modules

    register_all_modules()

    cfg = Config.fromfile(args.config)
    from baoiad.config import apply_data_root_overrides

    apply_data_root_overrides(cfg)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    _apply_category_training_epochs(cfg, args.cfg_options or {})
    from tools.test_protocol_guard import enforce_training_protocol
    enforce_training_protocol(cfg, args.config, args.protocol)
    if (args.protocol == 'author-reference'
            and cfg.get('author_reference_seed_from_time', False)
            and 'randomness.seed' not in (args.cfg_options or {})
            and 'randomness' not in (args.cfg_options or {})
            and not (args.resume or cfg.get('resume', False))):
        # Resolve the launch seed before the Runner builds the model and loaders.
        cfg.randomness.seed = int(time.time())
    if args.work_dir:
        cfg.work_dir = args.work_dir
    _apply_runtime_overrides(cfg)

    from baoiad.checkpoint import checkpoint_loading_policy

    with checkpoint_loading_policy(args.trusted_checkpoint):
        from tools.runtime_options import check_launcher, resume_checkpoint
        check_launcher(cfg)
        checkpoint = resume_checkpoint(cfg.work_dir) if args.resume else None
        runner = Runner.from_cfg(cfg)
        if checkpoint:
            runner.resume(checkpoint)
        runner.train()


if __name__ == '__main__':
    main()
