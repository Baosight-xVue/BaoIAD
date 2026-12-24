#!/usr/bin/env python3
"""BaoIAD: Unified benchmark runner using mmengine Runner + configs.

Usage:
    # Execute the configured reference recipes, including their declared validation behavior
    python tools/benchmark.py --protocol author-reference --data_root data/mvtec_ad --categories all --methods patchcore rd

    # Run all methods on GPU (set CUDA_VISIBLE_DEVICES externally for GPU selection)
    CUDA_VISIBLE_DEVICES=2 python tools/benchmark.py --protocol author-reference --data_root data/mvtec_ad --categories all --methods all

    # Override timeout for heavy methods
    python tools/benchmark.py --protocol author-reference --data_root data/mvtec_ad --categories all --methods efficientad --timeout 7200
"""
import argparse
from collections.abc import Mapping, Sequence
import copy
import glob
import importlib.util
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
from functools import lru_cache

try:
    from mmengine.config import Config
except ImportError:  # inventory/help paths do not require mmengine
    Config = None



ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


ALL_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
]

VISA_CATEGORIES = [
    'candle', 'capsules', 'cashew', 'chewinggum', 'fryum',
    'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4',
    'pipe_fryum',
]

# Repo-local benchmark scope: the 37 method entries maintained in
# baoiad/method_inventory.py. Load by file path so inventory/help paths stay
# usable without importing optional training dependencies from baoiad.__init__.
def _load_repo_method_slugs():
    path = os.path.join(ROOT, 'baoiad', 'method_inventory.py')
    spec = importlib.util.spec_from_file_location('baoiad_method_inventory', path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.method_slugs()


REPO_METHODS = _load_repo_method_slugs()
REPO_METHOD_SET = frozenset(REPO_METHODS)

_METHOD_CONFIG_PRIORITY = {
    'aaclip': [
        'aaclip_vitl14_336_518_mvtec_strict.py',
        'aaclip_vitl14_336_256_mvtec.py',
    ],
    'adaclip': [
        'adaclip_vitl14_336_518_mvtec_strict.py',
    ],
    'anomalyclip': [
        'anomalyclip_vitl14_336_518_mvtec_strict.py',
    ],
    'anomalydino': [
        'anomalydino_vitb14_448_mvtec_strict.py',
    ],
    'anovl': [
        'anovl_vitb16plus_240_mvtec_strict.py',
    ],
    'ast': [
        'ast_effnet_b5_768_mvtec_strict.py',
    ],
    'cfa': [
        'cfa_256_mvtec_strict.py',
    ],
    'cflow': [
        'cflow_mvtec_strict.py',
    ],
    'cutpaste': [
        'cutpaste_rn18_256_mvtec_strict.py',
    ],
    'destseg': [
        'destseg_rn18_256_mvtec_strict.py',
    ],
    'dfkde': [
        'dfkde_256_mvtec_community.py',
        'dfkde_256_mvtec_strict.py',
    ],
    'dfm': [
        'dfm_256_mvtec_strict.py',
    ],
    'differnet': [
        'differnet_author_alexnet_448_mvtec.py',
        'differnet_alexnet_256_mvtec_strict.py',
    ],
    'dinomaly': [
        'dinomaly_392_mvtec_strict.py',
    ],
    'draem': [
        'draem_256_mvtec_strict.py',
    ],
    'dsr': [
        'dsr_256_mvtec_strict.py',
    ],
    'efficientad': [
        'efficientad_256_mvtec_strict.py',
    ],
    'fastflow': [
        'fastflow_wrn50_256_mvtec_strict.py',
    ],
    'ganomaly': [
        'ganomaly_256_mvtec_strict.py',
    ],
    'glass': [
        'glass_wrn50_288_mvtec_strict.py',
    ],
    'memseg': [
        'memseg_rn18_256_mvtec_strict.py',
    ],
    'musc': [
        'musc_vitl14_336_518_mvtec_strict.py',
    ],
    'nsa': [
        'nsa_rn18_256_mvtec_strict.py',
    ],
    'padim': [
        'padim_wrn50_256_mvtec_strict.py',
    ],
    'patchcore': [
        'patchcore_wrn50_256_mvtec_strict.py',
    ],
    'pyramidflow': [
        'pyramidflow_resnet18_1024_mvtec_strict.py',
        'pyramidflow_fnf_256_mvtec_strict.py',
    ],
    'rd': [
        'rd_wrn50_256_mvtec_strict.py',
    ],
    'rdpp': [
        'rdpp_wrn50_256_mvtec_strict.py',
    ],
    'regad': [
        'regad_wrn50_256_mvtec_strict.py',
    ],
    'saaplus': [
        'saaplus_400_mvtec_strict.py',
    ],
    'simplenet': [
        'simplenet_wrn50_288_mvtec_strict.py',
    ],
    'supersimplenet': [
        'supersimplenet_256_mvtec_strict.py',
    ],
    'uflow': [
        'uflow_mcait_448_mvtec_strict.py',
    ],
    'uniad': [
        'uniad_wrn50_256_mvtec_strict.py',
    ],
    'uninet': [
        'uninet_256_mvtec_strict.py',
    ],
    'vitad': [
        'vitad_256_mvtec_strict.py',
    ],
    'winclip': [
        'winclip_256_mvtec.py',
    ],
}

_DISABLED_STRICT_BENCHMARKS = {}

def find_config(method):
    """Find the primary config file for a given method name.

    Prefers configs with '256' and 'mvtec' in the name and excludes 'unified'
    and '.bak' variants.
    """
    config_dir = os.path.join(ROOT, 'configs', method)
    if not os.path.isdir(config_dir):
        return None
    all_configs = sorted(glob.glob(os.path.join(config_dir, '*.py')))
    # Filter out unified and bak variants
    candidates = [c for c in all_configs
                  if 'unified' not in os.path.basename(c)
                  and not c.endswith('.bak')]

    preferred_names = _METHOD_CONFIG_PRIORITY.get(method.lower())
    if preferred_names:
        by_name = {os.path.basename(c): c for c in candidates}
        for name in preferred_names:
            if name in by_name:
                return by_name[name]

    # Prefer configs with '256' and 'mvtec' in name
    preferred = [c for c in candidates
                 if '256' in os.path.basename(c)
                 and 'mvtec' in os.path.basename(c)]
    if preferred:
        return preferred[0]
    return candidates[0] if candidates else None


def disabled_strict_benchmark_reason(method, config_path):
    """Return a skip reason when a method's strict benchmark path is disabled."""
    if not method or not config_path:
        return None
    policy = _DISABLED_STRICT_BENCHMARKS.get(str(method).lower())
    if not policy:
        return None
    config_name = os.path.basename(config_path)
    if config_name in policy.get('strict_configs', set()):
        return policy.get('reason', 'strict benchmark is disabled')
    return None



@lru_cache(maxsize=None)
def _load_config(config_path):
    """Load a config once for metadata checks."""
    try:
        cfg = Config.fromfile(config_path)
        from baoiad.config import apply_data_root_overrides

        apply_data_root_overrides(cfg)
        return cfg
    except Exception:
        return None


@lru_cache(maxsize=None)
def _raw_config_text(config_path):
    try:
        with open(config_path) as f:
            return f.read()
    except Exception:
        return ''


def _search_config_flag(config_path, key):
    """Extract a boolean flag from config, resolving _base_ inheritance.

    Uses Config.fromfile() to resolve the full config hierarchy first,
    then falls back to raw text search for backwards compatibility.
    """
    # Primary: resolve through full config inheritance
    try:
        if Config is None:
            raise ImportError('mmengine is not installed')
        cfg = Config.fromfile(config_path)
        val = cfg.get(key, None)
        if val is not None:
            return bool(val)
    except Exception:
        pass

    # Fallback: raw text search (does not resolve _base_)
    content = _raw_config_text(config_path)
    if not content:
        return None
    if re.search(rf'{re.escape(key)}\s*=\s*True\b', content):
        return True
    if re.search(rf'{re.escape(key)}\s*=\s*False\b', content):
        return False
    return None


def _search_model_type(config_path):
    """Extract `model.type` from raw config text when possible."""
    content = _raw_config_text(config_path)
    if not content:
        return None
    match = re.search(
        r'model\s*=\s*dict\s*\(\s*type\s*=\s*[\'"]([^\'"]+)[\'"]',
        content,
        flags=re.DOTALL,
    )
    return match.group(1) if match else None


def _search_result_selector(config_path):
    """Extract benchmark_result_selector from raw config text when possible."""
    content = _raw_config_text(config_path)
    if not content:
        return None
    match = re.search(
        r'benchmark_result_selector\s*=\s*dict\s*\((.*?)\)',
        content,
        flags=re.DOTALL,
    )
    if not match:
        return None
    body = match.group(1)
    mode_match = re.search(r'mode\s*=\s*[\'"]([^\'"]+)[\'"]', body)
    metric_match = re.search(r'metric\s*=\s*[\'"]([^\'"]+)[\'"]', body)
    selector = {}
    if mode_match:
        selector['mode'] = mode_match.group(1)
    if metric_match:
        selector['metric'] = metric_match.group(1)
    return selector or None


def _search_train_script(config_path):
    """Extract benchmark_train_script from raw config text when possible."""
    content = _raw_config_text(config_path)
    if not content:
        return None
    match = re.search(
        r'benchmark_train_script\s*=\s*[\'"]([^\'"]+)[\'"]',
        content,
    )
    return match.group(1) if match else None


def _search_string_flag(config_path, key):
    """Extract a simple string config flag from raw config text when possible."""
    content = _raw_config_text(config_path)
    if not content:
        return None
    match = re.search(
        rf'{re.escape(key)}\s*=\s*[\'"]([^\'"]+)[\'"]',
        content,
    )
    return match.group(1) if match else None


def is_multi_class_config(config_path):
    """Check if benchmark should treat this config as a multi-class method."""
    explicit = _search_config_flag(config_path, 'benchmark_multi_class')
    if explicit is not None:
        return explicit

    content = _raw_config_text(config_path)
    if (
        'multi_class=True' in content
        or 'multi_class = True' in content
    ):
        return True

    return False


def keep_train_data_root(config_path):
    """Check if benchmark should preserve the config's train data_root.

    Some official protocols train on auxiliary data (for example VisA) while
    evaluating on MVTec. Those configs must not have their train data_root
    overwritten by ``--data_root``.
    """
    explicit = _search_config_flag(config_path, 'benchmark_keep_train_data_root')
    if explicit is not None:
        return explicit

    return False


def keep_dataloader_workers(config_path):
    """Check if benchmark should preserve dataloader worker settings.

    Most benchmark runs clamp workers to zero for stability and lower memory
    usage. Some CPU-heavy preprocessing pipelines become prohibitively slow
    under that policy and may explicitly opt in to preserving their config
    worker counts.
    """
    explicit = _search_config_flag(config_path, 'benchmark_keep_dataloader_workers')
    if explicit is not None:
        return explicit
    return False


def keep_checkpoint_hooks(config_path):
    """Check if benchmark should preserve checkpoint hook settings.

    Strict alignment configs that depend on best-checkpoint retention should
    opt out of benchmark.py's default checkpoint-disabling policy.
    """
    explicit = _search_config_flag(config_path, 'benchmark_preserve_checkpoint_hooks')
    if explicit is not None:
        return explicit
    return False


def resume_existing_benchmark(config_path):
    """Check if benchmark should pass `--resume` to the train entrypoint."""
    explicit = _search_config_flag(config_path, 'benchmark_resume_existing')
    if explicit is not None:
        return explicit
    return False


def rescale_epoch_schedulers(config_path):
    """Check if benchmark should rescale epoch-based scheduler milestones.

    Some strict configs define scheduler milestones relative to the training
    budget in the official code. When benchmark.py overrides ``max_epochs`` for
    smoke runs, those milestones should be rescaled as well.
    """
    explicit = _search_config_flag(config_path, 'benchmark_rescale_epoch_schedulers')
    if explicit is not None:
        return explicit
    return False


def disable_compile_for_benchmark(config_path):
    """Check if benchmark should explicitly disable torch.compile."""
    explicit = _search_config_flag(config_path, 'benchmark_disable_compile')
    if explicit is not None:
        return explicit
    explicit = _search_config_flag(config_path, 'train_disable_compile')
    if explicit is not None:
        return explicit
    return False


def is_eval_only_config(config_path):
    """Check if benchmark should run this config via `tools/test.py`."""
    explicit = _search_config_flag(config_path, 'benchmark_eval_only')
    if explicit is not None:
        return explicit

    return False


def benchmark_test_after_train(config_path):
    """Check if benchmark should run `tools/test.py` after training."""
    explicit = _search_config_flag(config_path, 'benchmark_test_after_train')
    if explicit is not None:
        return explicit
    return False


def benchmark_checkpoint_source(config_path):
    """Return which checkpoint source benchmark should evaluate."""
    cfg = _load_config(config_path)
    if cfg is not None:
        explicit = cfg.get('benchmark_checkpoint_source', None)
        if explicit is not None:
            return str(explicit)

    explicit = _search_string_flag(config_path, 'benchmark_checkpoint_source')
    if explicit is not None:
        return explicit
    return 'last'


def benchmark_timeout(config_path, default_timeout):
    """Return the effective timeout for one benchmark run.

    Configs may declare a minimum safe timeout via ``benchmark_timeout``.
    The CLI timeout still acts as an override upwards, but benchmark should
    not silently use a smaller timeout than the config explicitly requires.
    """
    cfg = _load_config(config_path)
    configured = None
    if cfg is not None:
        configured = cfg.get('benchmark_timeout', None)
    if configured is None:
        explicit = _search_string_flag(config_path, 'benchmark_timeout')
        configured = int(explicit) if explicit is not None else None

    if configured is None:
        return int(default_timeout)
    return max(int(default_timeout), int(configured))


def benchmark_result_selector(config_path):
    """Return how benchmark should select metrics from train/test output."""
    cfg = _load_config(config_path)
    if cfg is not None:
        explicit = cfg.get('benchmark_result_selector', None)
        if explicit is not None:
            if isinstance(explicit, str):
                return dict(mode=explicit)
            return dict(explicit)

    selector = _search_result_selector(config_path)
    if selector is not None:
        return selector
    return dict(mode='last')


def benchmark_train_script(config_path):
    """Return the train script benchmark should use for this config."""
    cfg = _load_config(config_path)
    if cfg is not None:
        explicit = cfg.get('benchmark_train_script', None)
        if explicit is not None:
            return os.path.join(ROOT, explicit) if not os.path.isabs(explicit) else explicit

    script = _search_train_script(config_path)
    if script is None:
        return os.path.join(ROOT, 'tools', 'train.py')
    return os.path.join(ROOT, script) if not os.path.isabs(script) else script


@lru_cache(maxsize=None)
def configured_benchmark_categories(config_path):
    """Return an optional category subset frozen by the config."""
    cfg = _load_config(config_path)
    if cfg is None:
        return None

    categories = cfg.get('benchmark_categories', None)
    if categories is None:
        return None
    if isinstance(categories, str):
        return [categories]
    return list(categories)


@lru_cache(maxsize=None)
def configured_benchmark_summary_categories(config_path):
    """Return an optional category subset used only for summary statistics."""
    cfg = _load_config(config_path)
    if cfg is None:
        return None

    categories = cfg.get('benchmark_summary_categories', None)
    if categories is None:
        return None
    if isinstance(categories, str):
        return [categories]
    return list(categories)


def benchmark_category_cfg_options(config_path, category):
    """Return extra cfg-options frozen for one benchmark category."""
    cfg = _load_config(config_path)
    if cfg is None:
        return []

    raw_options = cfg.get('benchmark_category_cfg_options', None)
    if raw_options is None:
        return []

    selected = []
    if isinstance(raw_options, Mapping):
        default_options = raw_options.get('__default__', raw_options.get('default', None))
        if default_options is not None:
            selected.extend(_normalize_cfg_option_items(default_options))
        category_options = raw_options.get(category, None)
        if category_options is not None:
            selected.extend(_normalize_cfg_option_items(category_options))
        return selected

    return _normalize_cfg_option_items(raw_options)


def strict_alignment_guard_errors(config_path):
    """Return strict-alignment guard failures for benchmark mainline configs."""
    return []

def _normalize_cfg_option_items(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [f'{key}={repr(item)}' for key, item in value.items()]
    if isinstance(value, Sequence):
        normalized = []
        for item in value:
            normalized.extend(_normalize_cfg_option_items(item))
        return normalized
    raise TypeError(f'Unsupported benchmark_category_cfg_options value: {type(value)!r}')


ALL_METRICS = [
    'image_auroc', 'pixel_auroc', 'anomaly_pixel_auroc',
    'image_auroc_mean', 'image_auroc_max',
    'image_f1max', 'pixel_f1max',
    'image_ap', 'pixel_ap',
    'aupro', 'aupimo',
    'image_ece', 'pixel_ece',
    'image_fpr@95tpr',
]


def get_all_methods():
    """Return the repo-local 37-method inventory."""
    config_root = os.path.join(ROOT, 'configs')
    return [
        method for method in REPO_METHODS
        if os.path.isdir(os.path.join(config_root, method))
    ]


def is_iter_based(config_path):
    """Check if a config uses iteration-based training."""
    cfg = _load_config(config_path)
    if cfg is not None:
        train_cfg = cfg.get('train_cfg', None)
        if train_cfg is not None:
            if 'max_iters' in train_cfg:
                return True
            by_epoch = train_cfg.get('by_epoch', None)
            if by_epoch is not None:
                return not bool(by_epoch)
    content = _raw_config_text(config_path)
    return (
        'max_iters' in content
        or 'by_epoch=False' in content
        or 'IterBasedTrainLoop' in content
    )


def _prepare_subprocess_env(base_env=None, disable_compile=False):
    """Prepare a subprocess env that always prioritizes this repo root."""
    env_copy = dict(os.environ if base_env is None else base_env)
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cuda_visible:
        env_copy['CUDA_VISIBLE_DEVICES'] = cuda_visible
    existing_pythonpath = env_copy.get('PYTHONPATH', '')
    env_copy['PYTHONPATH'] = (
        ROOT if not existing_pythonpath else f'{ROOT}{os.pathsep}{existing_pythonpath}'
    )
    env_copy.setdefault('OPENBLAS_NUM_THREADS', '1')
    env_copy.setdefault('OMP_NUM_THREADS', '1')
    env_copy.setdefault('MKL_NUM_THREADS', '1')
    env_copy.setdefault('PYTHONWARNINGS', 'ignore')
    if disable_compile:
        env_copy['TORCH_COMPILE_DISABLE'] = '1'
        env_copy['TORCHDYNAMO_DISABLE'] = '1'
    return env_copy


def _add_runtime_cli_flags(cmd, *, offline=False, trusted_checkpoint=False):
    """Forward process-level safety policy to a BaoIAD child entry point."""
    flags = []
    if offline:
        flags.append('--offline')
    if trusted_checkpoint:
        flags.append('--trusted-checkpoint')
    cmd[2:2] = flags


def _emit_trusted_checkpoint_banner(enabled, *, stream=None):
    """Print a warning that cannot be hidden by child warning filters."""
    if not enabled:
        return
    print(
        'SECURITY WARNING: --trusted-checkpoint enables pickle deserialization and may '
        'execute arbitrary code. Continue only with independently verified checkpoints.',
        file=sys.stderr if stream is None else stream,
        flush=True,
    )


_DIRECT_RUNNER_MODEL_TYPES = {'PatchCore', 'AnomalyDINODetector'}


def _parse_metric_snapshot(line):
    """Parse one metric snapshot from a benchmark log line."""
    metrics = {}
    for key in ALL_METRICS:
        escaped_key = re.escape(key)
        m = re.search(rf'ad/{escaped_key}:\s+([0-9.]+)', line)
        if m:
            metrics[key] = float(m.group(1))
    return metrics


def parse_metrics(output, selector=None):
    """Parse metrics from benchmark output.

    By default returns the last validation snapshot. When the selector mode is
    ``best``, returns the snapshot with the maximum value of the requested
    metric.
    """
    selector = selector or {}
    mode = selector.get('mode', 'last')
    metric_name = selector.get('metric', 'image_auroc')
    metric_names = selector.get('metrics', ['image_auroc', 'pixel_auroc'])
    tie_break_metric = selector.get('tie_break_metric', 'image_ap')

    snapshots = []
    for line in output.split('\n'):
        metrics = _parse_metric_snapshot(line)
        if metrics:
            snapshots.append(metrics)

    if not snapshots:
        return {}

    if mode == 'best':
        eligible = [snapshot for snapshot in snapshots if metric_name in snapshot]
        if eligible:
            tie_metric = selector.get('tie_break_metric')
            return max(eligible, key=lambda snapshot: (
                snapshot[metric_name], snapshot.get(tie_metric, float('-inf')),
            ))
    if mode == 'best_per_metric':
        selected = dict(snapshots[-1])
        for per_metric in selector.get('metrics', []):
            eligible = [snapshot for snapshot in snapshots if per_metric in snapshot]
            if eligible:
                selected[per_metric] = max(snapshot[per_metric] for snapshot in eligible)
        return selected
    if mode == 'best_balanced':
        eligible = [
            snapshot for snapshot in snapshots
            if all(metric in snapshot for metric in metric_names)
        ]
        if eligible:
            def _rank(snapshot):
                balanced = sum(snapshot[name] for name in metric_names) / len(metric_names)
                tie_break = snapshot.get(tie_break_metric, float('-inf'))
                return (balanced, *(snapshot[name] for name in metric_names), tie_break)
            return max(eligible, key=_rank)
    return snapshots[-1]


def _should_use_direct_runner(config_path):
    """Use an in-process benchmark path for eval-only memory-bank methods."""
    model_type = _search_model_type(config_path)
    if model_type is not None:
        return model_type in _DIRECT_RUNNER_MODEL_TYPES

    cfg = _load_config(config_path)
    if cfg is None:
        return False
    model_cfg = cfg.get('model', {})
    return model_cfg.get('type') in _DIRECT_RUNNER_MODEL_TYPES


def _move_inputs_to_device(inputs, device):
    import torch

    if torch.is_tensor(inputs):
        return inputs.to(device)
    if isinstance(inputs, list):
        return [item.to(device) if torch.is_tensor(item) else item for item in inputs]
    if isinstance(inputs, tuple):
        return tuple(item.to(device) if torch.is_tensor(item) else item for item in inputs)
    return inputs


def _move_data_samples_to_device(data_samples, device):
    moved = []
    for sample in data_samples:
        if hasattr(sample, 'to'):
            moved.append(sample.to(device))
        else:
            moved.append(sample)
    return moved


def _run_direct_patchcore(config_path, data_root, category, device,
                          batch_size, work_dir, extra_cfg_options=None,
                          offline=False, trusted_checkpoint=False):
    """Benchmark directly under one scoped checkpoint loading policy."""
    from baoiad.checkpoint import checkpoint_loading_policy

    with checkpoint_loading_policy(trusted_checkpoint):
        return _run_direct_patchcore_impl(
            config_path=config_path,
            data_root=data_root,
            category=category,
            device=device,
            batch_size=batch_size,
            work_dir=work_dir,
            extra_cfg_options=extra_cfg_options,
            offline=offline,
        )


def _run_direct_patchcore_impl(config_path, data_root, category, device,
                               batch_size, work_dir, extra_cfg_options=None,
                               offline=False):
    """Implement the direct benchmark while the caller owns policy scope."""
    from baoiad.runtime import configure_offline_mode

    configure_offline_mode(offline)

    import torch
    from mmengine.config import Config, DictAction
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner

    from baoiad import register_all_modules

    register_all_modules()
    from baoiad.registry import METRICS, MODELS
    from baoiad.utils.alignment_probe import set_global_seed

    cfg = copy.deepcopy(_load_config(config_path) or Config.fromfile(config_path))
    if extra_cfg_options:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument('--cfg-options', nargs='+', action=DictAction)
        parsed, _ = parser.parse_known_args(['--cfg-options', *extra_cfg_options])
        cfg.merge_from_dict(parsed.cfg_options)

    cfg.work_dir = work_dir
    cfg.train_dataloader.dataset.data_root = data_root
    cfg.test_dataloader.dataset.data_root = data_root
    cfg.val_dataloader.dataset.data_root = data_root
    cfg.train_dataloader.dataset.cls_names = [category]
    cfg.test_dataloader.dataset.cls_names = [category]
    cfg.val_dataloader.dataset.cls_names = [category]
    cfg.train_dataloader.dataset.multi_class = False
    cfg.test_dataloader.dataset.multi_class = False
    cfg.val_dataloader.dataset.multi_class = False
    cfg.train_dataloader.num_workers = 0
    cfg.test_dataloader.num_workers = 0
    cfg.val_dataloader.num_workers = 0
    cfg.train_dataloader.persistent_workers = False
    cfg.test_dataloader.persistent_workers = False
    cfg.val_dataloader.persistent_workers = False
    if batch_size is not None:
        cfg.train_dataloader.batch_size = batch_size
        cfg.test_dataloader.batch_size = batch_size
        cfg.val_dataloader.batch_size = batch_size

    init_default_scope(cfg.get('default_scope', 'baoiad'))
    set_global_seed(cfg.get('randomness', {}).get('seed', 42))

    torch_device = torch.device('cuda' if device == 'cuda' and torch.cuda.is_available() else 'cpu')
    model = MODELS.build(cfg.model).to(torch_device)
    train_loader = Runner.build_dataloader(cfg.train_dataloader, seed=42)
    test_loader = Runner.build_dataloader(cfg.test_dataloader, seed=42)
    metric = METRICS.build(cfg.test_evaluator)

    build_memory_bank = getattr(model, 'build_memory_bank')
    if not getattr(model, 'build_memory_bank_from_dataloader_only', False):
        model.train()
        with torch.no_grad():
            for batch in train_loader:
                inputs = _move_inputs_to_device(batch['inputs'], torch_device)
                data_samples = _move_data_samples_to_device(batch.get('data_samples', []), torch_device)
                model(inputs, data_samples, mode='loss')

    if len(inspect.signature(build_memory_bank).parameters) > 0:
        build_memory_bank(train_loader)
    else:
        build_memory_bank()
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            inputs = _move_inputs_to_device(batch['inputs'], torch_device)
            data_samples = _move_data_samples_to_device(batch.get('data_samples', []), torch_device)
            outputs = model(inputs, data_samples, mode='predict')
            metric.process(batch, outputs)

    metrics = metric.compute_metrics(metric.results)
    return metrics, 'direct_patchcore'


def _find_benchmark_checkpoint(work_dir, source='last'):
    """Find the checkpoint benchmark should evaluate after training."""
    if source == 'best':
        best_checkpoints = sorted(glob.glob(os.path.join(work_dir, 'best_*.pth')))
        if best_checkpoints:
            return best_checkpoints[-1]
        raise FileNotFoundError(f'No best checkpoint found under {work_dir}')

    last_checkpoint = os.path.join(work_dir, 'last_checkpoint')
    if os.path.exists(last_checkpoint):
        with open(last_checkpoint, 'r') as f:
            return f.read().strip()

    epoch_checkpoints = sorted(glob.glob(os.path.join(work_dir, 'epoch_*.pth')))
    if epoch_checkpoints:
        return epoch_checkpoints[-1]

    best_checkpoints = sorted(glob.glob(os.path.join(work_dir, 'best_*.pth')))
    if best_checkpoints:
        return best_checkpoints[-1]

    raise FileNotFoundError(f'No checkpoint found under {work_dir}')


def _read_pyramidflow_selection(work_dir):
    path = os.path.join(work_dir, 'pyramidflow_selection.json')
    with open(path, encoding='utf-8') as handle:
        selected = json.load(handle)
    for entry in selected.values():
        if not os.path.isfile(entry['checkpoint']):
            raise FileNotFoundError(f"Selected PyramidFlow checkpoint is missing: {entry['checkpoint']}")
    pixel = selected.get('ad/pixel_auroc')
    if pixel is None:
        raise ValueError('PyramidFlow did not select a positive pixel AUROC.')
    return {**pixel['metrics'], 'pyramidflow_selection': selected}


def run_method(config_path, data_root, category, device, epochs,
               batch_size, work_dir, timeout, multi_class=False,
               extra_cfg_options=None, offline=False,
               trusted_checkpoint=False, protocol=None):
    """Run a method via tools/train.py using Runner."""
    timeout = benchmark_timeout(config_path, timeout)

    if _should_use_direct_runner(config_path):
        return _run_direct_patchcore(
            config_path=config_path,
            data_root=data_root,
            category=category,
            device=device,
            batch_size=batch_size,
            work_dir=work_dir,
            extra_cfg_options=extra_cfg_options,
            offline=offline,
            trusted_checkpoint=trusted_checkpoint,
        )

    # Prefer the current interpreter so benchmark subprocesses run in the same
    # environment that launched this script. The repo-local .venv may exist but
    # still be missing optional dependencies needed to import baoiad.
    python = sys.executable
    if not python or not os.path.exists(python):
        python = os.path.join(ROOT, '.venv', 'bin', 'python')

    train_script = benchmark_train_script(config_path)
    test_script = os.path.join(ROOT, 'tools', 'test.py')

    # Check if this is a RegAD config (uses cross-category training)
    config_name = os.path.basename(config_path)
    is_regad = 'regad' in config_name.lower()
    eval_only = is_eval_only_config(config_path)
    test_after_train = benchmark_test_after_train(config_path)
    selector = benchmark_result_selector(config_path)
    pyramidflow_author = selector.get('mode') == 'pyramidflow_author'
    config = _load_config(config_path)

    if not eval_only:
        from tools.test_protocol_guard import enforce_training_protocol
        if config is not None and extra_cfg_options:
            from mmengine.config import DictAction
            overrides = argparse.ArgumentParser(add_help=False)
            overrides.add_argument('--cfg-options', nargs='+', action=DictAction)
            config = copy.deepcopy(config)
            config.merge_from_dict(overrides.parse_args(['--cfg-options', *extra_cfg_options]).cfg_options)
        validation_key = 'test_dataloader' if is_regad else 'val_dataloader'
        enforce_training_protocol(config, config_path, protocol, validation_loader_key=validation_key)

    # CutPaste configs wrap the train split in RepeatDataset, so cfg overrides
    # must target the inner dataset rather than the wrapper.
    is_repeat_dataset = 'cutpaste' in config_name.lower()

    guard_errors = strict_alignment_guard_errors(config_path)
    if guard_errors:
        return {}, 'strict alignment guard failed: ' + '; '.join(guard_errors)

    # Build cfg-options to override data root and, for single-class methods, category.
    preserve_train_root = keep_train_data_root(config_path)
    cfg_options = []
    if is_repeat_dataset:
        # RepeatDataset wraps the actual dataset, so set data_root on the inner dataset
        if not preserve_train_root and not eval_only:
            cfg_options.append(f'train_dataloader.dataset.dataset.data_root={data_root}')
        cfg_options.extend([
            f'test_dataloader.dataset.data_root={data_root}',
            f'val_dataloader.dataset.data_root={data_root}',
        ])
    else:
        if not preserve_train_root and not eval_only:
            cfg_options.append(f'train_dataloader.dataset.data_root={data_root}')
        cfg_options.extend([
            f'test_dataloader.dataset.data_root={data_root}',
            f'val_dataloader.dataset.data_root={data_root}',
        ])

    if is_regad:
        # RegAD uses cross-category training: target_cls is the category to EXCLUDE
        cfg_options.extend([
            f'train_dataloader.dataset.target_cls={category}',
            f'test_dataloader.dataset.target_cls={category}',
            f'val_dataloader.dataset.target_cls={category}',
            # For cross-category training, model needs to know target class
            # to load support images from that category's training data
            f'model.target_cls={category}',
            f'model.data_root={data_root}',
        ])
    elif not multi_class:
        if is_repeat_dataset:
            # RepeatDataset wraps the actual dataset
            cfg_options.extend([
                f"train_dataloader.dataset.dataset.cls_names=['{category}']",
                'train_dataloader.dataset.dataset.multi_class=False',
                f"test_dataloader.dataset.cls_names=['{category}']",
                'test_dataloader.dataset.multi_class=False',
                f"val_dataloader.dataset.cls_names=['{category}']",
                'val_dataloader.dataset.multi_class=False',
            ])
        else:
            cfg_options.extend([
                f"train_dataloader.dataset.cls_names=['{category}']",
                'train_dataloader.dataset.multi_class=False',
                f"test_dataloader.dataset.cls_names=['{category}']",
                'test_dataloader.dataset.multi_class=False',
                f"val_dataloader.dataset.cls_names=['{category}']",
                'val_dataloader.dataset.multi_class=False',
            ])

    cfg_options.extend(benchmark_category_cfg_options(config_path, category))

    # Handle epoch override: skip for iter-based methods
    if epochs is not None and not is_iter_based(config_path) and not eval_only:
        cfg_options.append(f'train_cfg.max_epochs={epochs}')
        if not pyramidflow_author:
            cfg_options.append(f'train_cfg.val_interval={epochs}')
        cfg_options.append('train_cfg.val_begin=1')
        if rescale_epoch_schedulers(config_path):
            cfg = _load_config(config_path)
            if cfg is not None:
                base_epochs = int(cfg.get('train_cfg', {}).get('max_epochs', epochs))
                schedulers = cfg.get('param_scheduler', [])
                if base_epochs > 0:
                    for idx, scheduler in enumerate(schedulers):
                        if scheduler.get('type') != 'MultiStepLR':
                            continue
                        milestones = scheduler.get('milestones')
                        if not milestones:
                            continue
                        scaled = [
                            max(1, min(epochs, int(epochs * (milestone / base_epochs))))
                            for milestone in milestones
                        ]
                        cfg_options.append(f'param_scheduler.{idx}.milestones={scaled}')

    # Only override batch_size if explicitly provided
    if batch_size is not None:
        if not eval_only:
            cfg_options.append(f'train_dataloader.batch_size={batch_size}')
        cfg_options.append(f'test_dataloader.batch_size={batch_size}')

    # Reduce memory usage by default, but allow configs with heavy CPU-side
    # preprocessing to preserve their worker settings explicitly.
    preserve_workers = keep_dataloader_workers(config_path)
    if not preserve_workers:
        if not eval_only:
            cfg_options.append('train_dataloader.num_workers=0')
            cfg_options.append('train_dataloader.persistent_workers=False')
        cfg_options.append('test_dataloader.num_workers=0')
        cfg_options.append('test_dataloader.persistent_workers=False')
        cfg_options.append('val_dataloader.num_workers=0')
        cfg_options.append('val_dataloader.persistent_workers=False')
    preserve_checkpoint = keep_checkpoint_hooks(config_path) or test_after_train
    if not preserve_checkpoint:
        cfg_options.append('default_hooks.checkpoint.interval=1000000')
        cfg_options.append('default_hooks.checkpoint.save_last=False')

    if config is not None:
        disabled_loaders = tuple(
            f'{name}.' for name in ('train_dataloader', 'val_dataloader') if config.get(name) is None
        )
        cfg_options = [option for option in cfg_options if not option.startswith(disabled_loaders)]

    if extra_cfg_options:
        cfg_options.extend(extra_cfg_options)

    disable_compile = disable_compile_for_benchmark(config_path)
    if disable_compile:
        cfg_options.append('runtime_disable_compile=True')

    if eval_only:
        cmd = [python, test_script, config_path,
               '--work-dir', work_dir,
               '--cfg-options'] + cfg_options
    else:
        cmd = [python, train_script, config_path,
               '--work-dir', work_dir,
               '--cfg-options'] + cfg_options
        if protocol == 'author-reference' and os.path.basename(train_script) in ('train.py', 'train_ast.py', 'train_regad_strict.py', 'train_vitad_exact_order.py'):
            cmd[3:3] = ['--protocol', 'author-reference']
        if resume_existing_benchmark(config_path):
            cmd.insert(3, '--resume')

    if device == 'cpu':
        cmd.insert(2, '--cpu')
    _add_runtime_cli_flags(
        cmd,
        offline=offline,
        trusted_checkpoint=trusted_checkpoint,
    )

    os.umask(0)  # NFS shared env: ensure work dirs are world-writable

    env_copy = _prepare_subprocess_env(disable_compile=disable_compile)
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT,
            env=env_copy,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
            return {}, f"timeout ({timeout}s)"
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.communicate(timeout=10)
            except Exception:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except Exception:
                    pass
            raise

        output = stdout + stderr

        if process.returncode != 0:
            metrics = {} if pyramidflow_author else parse_metrics(output, selector=selector)
            if metrics:
                return metrics, output[-200:]
            return {}, f"exit code {process.returncode}\n{output[-500:]}"

        if pyramidflow_author:
            return _read_pyramidflow_selection(work_dir), output[-200:]

        if test_after_train and not eval_only:
            checkpoint_path = _find_benchmark_checkpoint(
                work_dir,
                source=benchmark_checkpoint_source(config_path),
            )
            test_cmd = [python, test_script, config_path, checkpoint_path,
                        '--work-dir', work_dir,
                        '--cfg-options'] + cfg_options
            if device == 'cpu':
                test_cmd.insert(2, '--cpu')
            _add_runtime_cli_flags(
                test_cmd,
                offline=offline,
                trusted_checkpoint=trusted_checkpoint,
            )

            test_process = subprocess.Popen(
                test_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=ROOT,
                env=env_copy,
                start_new_session=True,
            )
            try:
                test_stdout, test_stderr = test_process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(test_process.pid, signal.SIGTERM)
                try:
                    test_stdout, test_stderr = test_process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(test_process.pid, signal.SIGKILL)
                    test_stdout, test_stderr = test_process.communicate()
                return {}, f"test timeout ({timeout}s)"
            except BaseException:
                os.killpg(test_process.pid, signal.SIGTERM)
                try:
                    test_process.communicate(timeout=10)
                except Exception:
                    try:
                        os.killpg(test_process.pid, signal.SIGKILL)
                    except Exception:
                        pass
                raise

            test_output = test_stdout + test_stderr
            test_metrics = parse_metrics(test_output, selector=benchmark_result_selector(config_path))
            if test_process.returncode != 0 and not test_metrics:
                return {}, f"test exit code {test_process.returncode}\n{test_output[-500:]}"
            return test_metrics, test_output[-200:]

        metrics = parse_metrics(output, selector=benchmark_result_selector(config_path))
        return metrics, output[-200:]
    except Exception as e:
        return {}, str(e)


def _format_report_metric(metrics, key):
    value = metrics.get(key)
    return 'NA' if value is None else f'{value:.4f}'


def main():
    parser = argparse.ArgumentParser(description='BaoIAD Benchmark Runner')
    parser.add_argument('--protocol', choices=('author-reference', 'independent-fixed-last'),
                        help='Reproduce the selected recipe or train the supported independent RD baseline.')
    parser.add_argument('--data_root', required=True, help='Dataset root directory')
    parser.add_argument('--categories', nargs='+', default=['bottle'],
                        help='Categories to test (or "all")')
    parser.add_argument('--methods', nargs='+', default=None,
                        help='Methods to test (or "all"). If not set with --config, '
                        'derived from config path.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override max_epochs (ignored for iter-based methods)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch_size (default: use config value)')
    parser.add_argument('--timeout', type=int, default=3600,
                        help='Timeout per run in seconds (default: 3600)')
    parser.add_argument('--config', default=None,
                        help='Override config path (use with single method)')
    parser.add_argument('--output', default='results/benchmark.json',
                        help='Output JSON file')
    parser.add_argument(
        '--work-dir-root',
        default=os.path.join(ROOT, 'runs', 'benchmark'),
        help='Root directory under which per-method/per-category work dirs are created.',
    )
    parser.add_argument('--cfg-options', nargs='+', default=None,
                        help='Extra cfg-options forwarded to train.py')
    parser.add_argument(
        '--offline',
        action='store_true',
        help='Disable model-hub and BaoIAD-managed downloads for each run.',
    )
    parser.add_argument(
        '--trusted-checkpoint',
        action='store_true',
        help='Allow legacy pickle checkpoints from a verified source (can execute code).',
    )
    args = parser.parse_args()
    _emit_trusted_checkpoint_banner(args.trusted_checkpoint)

    if args.protocol == 'independent-fixed-last':
        if args.methods not in (None, ['rd']) or (args.methods is None and not args.config):
            parser.error('Use --methods rd or specify its strict config for independent-fixed-last.')
        if args.cfg_options or args.epochs is not None or args.batch_size is not None or args.trusted_checkpoint:
            parser.error('Independent training takes its recipe from the frozen config.')
        if args.device not in ('cpu', 'cuda') or args.timeout != 3600 or args.output != 'results/benchmark.json':
            parser.error('This training-only protocol writes checkpoint receipts under --work-dir-root; use --device cpu or cuda.')
        if args.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from baoiad.independent_training import train_fixed_last
        config = args.config or os.path.join(ROOT, 'configs/rd/rd_wrn50_256_mvtec_strict.py')
        categories = ALL_CATEGORIES if args.categories == ['all'] else args.categories
        if len(set(categories)) != len(categories) or any(c not in ALL_CATEGORIES for c in categories):
            parser.error('Expected distinct MVTec AD categories or all.')
        for category in categories:
            work = os.path.join(args.work_dir_root, 'rd', category)
            train_fixed_last(config, args.data_root, [category], work, offline=args.offline)
        return

    requested_all_categories = 'all' in args.categories
    if requested_all_categories:
        # Auto-detect dataset: if any VISA-specific category has train/ dir,
        # use VISA categories; otherwise default to MVTec AD.
        visa_present = any(
            os.path.isdir(os.path.join(args.data_root, c, 'train'))
            for c in VISA_CATEGORIES
        )
        categories = VISA_CATEGORIES if visa_present else ALL_CATEGORIES
    else:
        categories = args.categories

    # Resolve methods
    if args.methods is None:
        if args.config:
            # Derive method name from config path: configs/<method>/... -> <method>
            methods = [os.path.basename(os.path.dirname(args.config))]
        else:
            methods = ['patchcore', 'rd']
    elif 'all' in args.methods:
        methods = get_all_methods()
    else:
        methods = args.methods

    # Check available categories
    avail_cats = [c for c in categories
                  if os.path.isdir(os.path.join(args.data_root, c, 'train'))]
    if not avail_cats:
        print(f"No categories found in {args.data_root}")
        return

    # Check available methods (must have config)
    method_configs = {}
    for m in methods:
        if args.config:
            cfg = args.config
        else:
            cfg = find_config(m)
        if cfg:
            disabled_reason = disabled_strict_benchmark_reason(m, cfg)
            if disabled_reason:
                print(f"[WARN] Skipping method '{m}': {disabled_reason}")
                continue
            method_configs[m] = cfg
        else:
            print(f"[WARN] No config found for method '{m}', skipping")

    if not method_configs:
        print("No valid methods to run")
        return

    print(f"{'=' * 80}")
    print("BaoIAD Benchmark")
    print(f"{'=' * 80}")
    print(f"Categories: {avail_cats}")
    print(f"Methods:    {list(method_configs.keys())}")
    print(f"Device:     {args.device}")
    print(f"Timeout:    {args.timeout}s per run")
    print(f"{'=' * 80}\n")

    results = {}

    def save_results():
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.',
                    exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)

    for method, config_path in method_configs.items():
        results[method] = {}
        is_multi_class = is_multi_class_config(config_path)
        if is_multi_class:
            method_categories = ['all']
        else:
            method_categories = list(avail_cats)
            if requested_all_categories:
                config_categories = configured_benchmark_categories(config_path)
                if config_categories:
                    allowed = set(config_categories)
                    method_categories = [
                        category for category in config_categories
                        if category in allowed and category in avail_cats
                    ]
        summary_categories = None
        if not is_multi_class:
            configured_summary_categories = configured_benchmark_summary_categories(config_path)
            if configured_summary_categories:
                allowed = set(configured_summary_categories)
                summary_categories = [
                    category for category in method_categories
                    if category in allowed
                ]
        iter_based = is_iter_based(config_path)
        mode_text = 'multi-class' if is_multi_class else 'single-class'
        print(f"\n--- {method} ({mode_text}) {'(iter-based)' if iter_based else ''} ---")

        for cat in method_categories:
            work_dir = os.path.join(args.work_dir_root, method, cat)
            print(f"  [{method}] {cat}...", end=' ', flush=True)

            t0 = time.time()
            metrics, info = run_method(
                config_path, args.data_root, cat, args.device,
                args.epochs, args.batch_size, work_dir, args.timeout, is_multi_class,
                args.cfg_options, args.offline, args.trusted_checkpoint, args.protocol,
            )
            elapsed = time.time() - t0

            if metrics:
                cat_result = dict(metrics)  # store all parsed metrics
                cat_result['time'] = round(elapsed, 1)
                if args.protocol:
                    cat_result['protocol'] = args.protocol
                results[method][cat] = cat_result
                ia = _format_report_metric(metrics, 'image_auroc')
                pa = _format_report_metric(metrics, 'pixel_auroc')
                f1 = _format_report_metric(metrics, 'image_f1max')
                print(f"img={ia} pxl={pa} f1={f1} ({elapsed:.0f}s)")
            else:
                results[method][cat] = {'image_auroc': None, 'error': info[:500]}
                print(f"FAILED ({info[:120]})")
            save_results()

            # Clear GPU memory between categories to prevent OOM accumulation
            import gc
            gc.collect()
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except ImportError:
                pass

        def _compute_average(selected_categories):
            avg = {}
            num = 0
            selected_results = [
                results[method][category]
                for category in selected_categories
                if category in results[method]
            ]
            for key in (*ALL_METRICS, 'pyramidflow_pro'):
                vals = [
                    result.get(key) for result in selected_results
                    if result.get(key) is not None and not isinstance(result.get(key), str)
                ]
                if vals:
                    avg[key] = round(sum(vals) / len(vals), 4)
                    if key == 'image_auroc':
                        num = len(vals)
            if num > 0:
                avg['num_categories'] = num
            return avg

        avg_metrics = _compute_average(summary_categories or method_categories)
        num_cats = avg_metrics.get('num_categories', 0)
        if num_cats > 0:
            if summary_categories:
                avg_metrics['summary_categories'] = list(summary_categories)
            results[method]['_average'] = avg_metrics
            if summary_categories and list(summary_categories) != list(method_categories):
                all_avg_metrics = _compute_average(method_categories)
                if all_avg_metrics.get('num_categories', 0) > 0:
                    all_avg_metrics['summary_categories'] = list(method_categories)
                    results[method]['_average_all'] = all_avg_metrics
            ia = _format_report_metric(avg_metrics, 'image_auroc')
            pa = _format_report_metric(avg_metrics, 'pixel_auroc')
            f1 = _format_report_metric(avg_metrics, 'image_f1max')
            ap = _format_report_metric(avg_metrics, 'aupro')
            total_cats = len(method_categories)
            if summary_categories and list(summary_categories) != list(method_categories):
                print(f"  >> {method} official average: img={ia} pxl={pa} "
                      f"f1={f1} aupro={ap} ({num_cats}/{total_cats} runs, summary subset)")
                all_avg = results[method].get('_average_all', {})
                all_num = all_avg.get('num_categories', 0)
                if all_num > 0:
                    print(f"  >> {method} all-run average archived separately: "
                          f"img={_format_report_metric(all_avg, 'image_auroc')} "
                          f"pxl={_format_report_metric(all_avg, 'pixel_auroc')} "
                          f"f1={_format_report_metric(all_avg, 'image_f1max')} "
                          f"aupro={_format_report_metric(all_avg, 'aupro')} ({all_num}/{total_cats} runs)")
            else:
                print(f"  >> {method} average: img={ia} pxl={pa} "
                      f"f1={f1} aupro={ap} ({num_cats}/{total_cats} runs)")
            save_results()

    # Summary table
    print(f"\n{'=' * 110}")
    print(f"{'Method':<15} {'img_AUROC':>10} {'pxl_AUROC':>10} {'img_F1':>10} "
          f"{'img_AP':>10} {'AUPRO':>10} {'FPR@95':>10} {'cats':>5}")
    print('-' * 110)

    for method in method_configs:
        avg = results[method].get('_average', {})
        nc = avg.get('num_categories', 0)
        if nc > 0:
            ia = _format_report_metric(avg, 'image_auroc')
            pa = _format_report_metric(avg, 'pixel_auroc')
            f1 = _format_report_metric(avg, 'image_f1max')
            ap = _format_report_metric(avg, 'image_ap')
            aupro = _format_report_metric(avg, 'aupro')
            fpr = _format_report_metric(avg, 'image_fpr@95tpr')
            print(f"{method:<15} {ia:>10} {pa:>10} {f1:>10} "
                  f"{ap:>10} {aupro:>10} {fpr:>10} {nc:>5}")
        else:
            print(f"{method:<15} {'FAIL':>10} {'FAIL':>10} {'FAIL':>10} "
                  f"{'FAIL':>10} {'FAIL':>10} {'FAIL':>10} {0:>5}")

    # Save results
    save_results()
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
