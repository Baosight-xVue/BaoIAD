"""Prospective MVTec RD evaluation: train on normals, freeze the last checkpoint, then test once."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from importlib.metadata import version
import platform

REPO = Path(__file__).resolve().parents[1]
RECIPE = Path('configs/rd/rd_wrn50_256_mvtec_strict.py')
PROTOCOL = 'baoiad-rd-mvtec-independent-fixed-last-v1'
CATEGORIES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut',
              'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')
EPOCHS = 200
EXTENSIONS = ('.png', '.jpg', '.bmp')
SOURCES = (RECIPE, 'configs/_base_/default_runtime.py', 'configs/_base_/datasets/mvtec_ad.py',
           'baoiad/models/detectors/reverse_distillation.py', 'baoiad/models/backbones/feature_extractor.py',
           'baoiad/models/backbones/raw_backbone.py', 'baoiad/datasets/mvtec_ad.py',
           'baoiad/engine/loops/ad_test_loop.py', 'baoiad/evaluation/ad_metric.py', 'baoiad/independent_training.py')


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _write(path, data):
    """Publish an immutable complete JSON record, even if another caller races."""
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _read(path):
    return json.loads(Path(path).read_text())


def _sources():
    return {str(name): _hash(REPO / name) for name in SOURCES}


def _environment():
    packages = ('mmengine', 'torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn')
    return {'python': platform.python_version(), 'packages': {name: version(name) for name in packages}}


def _categories(names):
    if isinstance(names, str):
        names = [names]
    names = list(names)
    if names == ['all']:
        return list(CATEGORIES)
    if not names or len(set(names)) != len(names) or not set(names) <= set(CATEGORIES):
        raise ValueError('Specify unique MVTec categories or all.')
    return names


def _check_recipe(config_path):
    if Path(config_path).resolve(strict=True) != (REPO / RECIPE).resolve(strict=True):
        raise ValueError(f'This independent protocol supports only {RECIPE}.')


def _inventory(root, cat, split):
    """Enumerate just this split using MVTecADDataset's formats and filename rules."""
    category = (root / cat).resolve(strict=True)
    if category.name != cat:
        raise ValueError(f'Mismatched category alias: {cat}')
    directory = root / cat / split
    if directory.resolve(strict=True) != category / split:
        raise ValueError(f'Mismatched {cat}/{split} directory')
    groups = sorted(p for p in directory.iterdir() if p.is_dir())
    if split == 'train' and [p.name for p in groups] != ['good']:
        raise ValueError(f'{cat}/train must contain exactly the good directory.')
    rows = []
    for group in groups:
        if group.resolve(strict=True) != category / split / group.name:
            raise ValueError(f'Defect directory escaped the frozen split: {group}')
        for image in sorted(group.iterdir()):
            if image.suffix.lower() not in EXTENSIONS:
                continue
            if image.resolve(strict=True).parent != group.resolve(strict=True) or not image.is_file():
                raise ValueError(f'Image escaped its category/split/group: {image}')
            row = {'relative_path': image.relative_to(root).as_posix(), 'sha256': _hash(image)}
            if split == 'test' and group.name != 'good':
                mask_root = root / cat / 'ground_truth' / group.name
                mask = mask_root / (image.stem + '_mask.png')
                if not mask.is_file():
                    mask = mask_root / (image.stem + '.png')
                if mask.resolve(strict=True).parent != category / 'ground_truth' / group.name or not mask.is_file():
                    raise ValueError(f'Missing or escaped Test mask for {image}')
                row.update(mask=mask.relative_to(root).as_posix(), mask_sha256=_hash(mask))
            rows.append(row)
    if not rows:
        raise ValueError(f'No supported images in {directory}')
    return rows


def _config(root, cat, work, phase):
    from mmengine.config import Config
    from copy import deepcopy

    source = Config.fromfile(str(REPO / RECIPE))
    if (source.model.type != 'ReverseDistillation' or source.train_cfg.type != 'EpochBasedTrainLoop'
            or source.train_cfg.max_epochs != EPOCHS or source.randomness.seed != 111
            or source.benchmark_result_selector != {'mode': 'last'}):
        raise ValueError('Unsupported RD model, loop, seed, budget, or reporting selector.')
    if phase not in ('train', 'test'):
        raise ValueError('Phase must be train or test.')
    loader = deepcopy(source[phase + '_dataloader'])
    stages = [step['type'] for step in loader.dataset.pipeline]
    if (loader.dataset.type != 'MVTecADDataset' or loader.dataset.split != phase
            or stages != ['LoadImage', 'LoadMask', 'ResizeAD', 'NormalizeAD', 'PackADInputs']
            or loader.sampler.type != 'DefaultSampler'
            or set(loader) - {'batch_size','num_workers','persistent_workers','sampler','dataset'}
            or set(loader.dataset) - {'type','data_root','split','multi_class','pipeline','cls_names'}):
        raise ValueError('Unsupported RD dataset, sampler, or transforms.')
    loader.dataset.update(data_root=str(root), cls_names=[cat], multi_class=False)
    # Build from an allowlist. The official reference aliases validation to Test.
    # No val loop, callback, benchmark selector or Test data enters the training runner.
    cfg = Config({k: deepcopy(source[k]) for k in ('model','default_scope','randomness','env_cfg','log_level')})
    cfg.work_dir = str(work)
    cfg.launcher = 'none'
    cfg.custom_hooks = []
    cfg.default_hooks = dict(checkpoint=None)
    cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
    cfg.train_cfg = cfg.train_dataloader = cfg.optim_wrapper = cfg.param_scheduler = None
    cfg.test_cfg = cfg.test_dataloader = cfg.test_evaluator = None
    cfg.load_from = None
    cfg.resume = False
    if phase == 'train':
        cfg.train_dataloader = loader
        cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=EPOCHS)
        cfg.optim_wrapper = deepcopy(source.optim_wrapper)
        cfg.param_scheduler = deepcopy(source.param_scheduler)
        cfg.default_hooks['checkpoint'] = dict(type='CheckpointHook', interval=EPOCHS,
            by_epoch=True, save_last=True, save_best=None, save_optimizer=False, save_param_scheduler=False,
            max_keep_ckpts=1, filename_tmpl='epoch_{}.pth')
    else:
        if source.test_cfg != {'type': 'ADTestLoop'} or source.test_evaluator != {'type': 'AnomalyDetectionMetric'}:
            raise ValueError('Unsupported final-test loop or evaluator.')
        cfg.test_dataloader = loader
        cfg.test_cfg = deepcopy(source.test_cfg)
        cfg.test_evaluator = deepcopy(source.test_evaluator)
        # All parameters and buffers are loaded strictly from the frozen checkpoint.
        cfg.model.backbone.pretrained = False
    return cfg


def _runtime(offline):
    from baoiad.runtime import configure_offline_mode
    configure_offline_mode(offline)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('This protocol uses one training process per experiment.')
    from baoiad import register_all_modules
    register_all_modules()


def _train_one(root, cat, output, expected_train):
    from mmengine.runner import Runner
    from baoiad.checkpoint import checkpoint_loading_policy
    cfg = _config(root, cat, output, 'train')
    with checkpoint_loading_policy(False):
        runner = Runner.from_cfg(cfg)
        from mmengine.hooks import Hook

        class TrainOnly(Hook):
            def before_val(self, runner):
                raise RuntimeError('Validation is disabled for fixed-last training.')

            def before_test(self, runner):
                raise RuntimeError('Test cannot run inside training.')

            def before_save_checkpoint(self, runner, checkpoint):
                import torch
                epoch, iteration = checkpoint['meta']['epoch'], checkpoint['meta']['iter']
                if epoch != EPOCHS or iteration != runner.iter:
                    raise RuntimeError('Checkpoint epoch/iteration differs from the frozen final state.')
                tensors = checkpoint['state_dict']
                if not tensors or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in tensors.items()):
                    raise RuntimeError('RD final weights must contain only named tensors.')
                # MMEngine training-history objects are unnecessary for final inference.
                # Persist the native final model weights with restricted-loadable metadata.
                checkpoint.clear()
                checkpoint.update(state_dict=tensors, meta=dict(protocol=PROTOCOL, epoch=epoch, iter=iteration))

        runner.register_hook(TrainOnly(), priority='HIGHEST')
        runner.train()
    expected_steps = EPOCHS * math.ceil(len(expected_train) / cfg.train_dataloader.batch_size)
    if runner.epoch != EPOCHS or runner.iter != expected_steps:
        raise RuntimeError(f'Incomplete fixed training horizon for {cat}.')
    final = output / f'epoch_{EPOCHS}.pth'
    if not final.is_file() or Path((output / 'last_checkpoint').read_text().strip()).resolve(strict=True) != final.resolve():
        raise RuntimeError('Last checkpoint is missing or does not match the fixed epoch.')
    if _inventory(root, cat, 'train') != expected_train:
        raise RuntimeError('Training files changed during the run.')
    return {'category': cat, 'epoch': EPOCHS, 'steps': runner.iter, 'checkpoint': final.name,
            'checkpoint_sha256': _hash(final), 'selection': 'fixed_last', 'validation_calls': 0, 'test_calls': 0}


def train_fixed_last(config_path, data_root, categories, work_dir, *, offline=False):
    """Create a fresh prospective training run and publish a freeze only after every category finishes."""
    _check_recipe(config_path)
    root = Path(data_root).resolve(strict=True)
    work = Path(work_dir).resolve()
    names = _categories(categories)
    if work == root or root in work.parents:
        raise ValueError('Keep the work directory outside the dataset.')
    _runtime(offline)
    plan = {'protocol': PROTOCOL, 'recipe': str(RECIPE), 'sources': _sources(), 'data_root': str(root),
            'environment': _environment(), 'categories': names, 'seed': 111, 'epochs': EPOCHS, 'selection': 'fixed_last',
            'train_images': {cat: _inventory(root, cat, 'train') for cat in names},
            'test_history': 'MVTec AD Test was used in historical BaoIAD experiments; this is a prospective fixed protocol.',
            'threshold_policy': 'Image and pixel F1-max are descriptive Test-label threshold sweeps. This protocol defines no operating threshold.'}
    work.mkdir(parents=True, exist_ok=False)
    _write(work / 'plan.json', plan)
    try:
        receipts = {}
        for cat in names:
            output = work / cat
            output.mkdir()
            record = _train_one(root, cat, output, plan['train_images'][cat])
            path = output / 'train.json'
            _write(path, record)
            receipts[cat] = _hash(path)
        if _sources() != plan['sources']:
            raise ValueError('Source identity changed during training.')
        _write(work / 'freeze.json', {'protocol': PROTOCOL, 'plan_sha256': _hash(work/'plan.json'),
            'category_receipts': receipts, 'selection': 'fixed_last', 'validation_calls': 0, 'test_calls': 0})
    except BaseException as exc:
        _write(work / 'train_failure.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    return work / 'freeze.json'


def _verified_plan(work):
    plan = _read(work / 'plan.json')
    freeze = _read(work / 'freeze.json')
    if (freeze.get('protocol') != PROTOCOL or plan.get('protocol') != PROTOCOL or plan['sources'] != _sources()
            or plan.get('environment') != _environment() or freeze['plan_sha256'] != _hash(work/'plan.json') or plan.get('epochs') != EPOCHS
            or plan.get('selection') != 'fixed_last' or plan.get('recipe') != str(RECIPE)
            or freeze.get('selection') != 'fixed_last' or freeze.get('test_calls') != 0 or freeze.get('validation_calls') != 0):
        raise ValueError('Fixed training plan, source identity, or freeze is invalid.')
    cats = _categories(plan['categories'])
    if set(freeze['category_receipts']) != set(cats):
        raise ValueError('Training freeze is incomplete.')
    checkpoints = {}
    for cat in cats:
        receipt = work / cat / 'train.json'
        if freeze['category_receipts'][cat] != _hash(receipt):
            raise ValueError(f'Changed training receipt for {cat}')
        record = _read(receipt)
        ck = work / cat / f'epoch_{EPOCHS}.pth'
        if (record['checkpoint'] != ck.name or record['category'] != cat or record['epoch'] != EPOCHS
                or record['validation_calls'] != 0 or record['test_calls'] != 0 or record['selection'] != 'fixed_last'
                or _hash(ck) != record['checkpoint_sha256']):
            raise ValueError(f'Unverified final checkpoint for {cat}')
        checkpoints[cat] = ck
    return plan, checkpoints


def _test_one(root, cat, output, checkpoint):
    from mmengine.runner import Runner
    from baoiad.checkpoint import checkpoint_loading_policy
    cfg = _config(root, cat, output, 'test')
    with checkpoint_loading_policy(False):
        runner = Runner.from_cfg(cfg)
        runner.load_checkpoint(str(checkpoint), strict=True)
        values = runner.test()
    return {k: float(v) if math.isfinite(float(v)) else None for k,v in values.items()}


def evaluate_frozen_test(train_work_dir, *, offline=False):
    """Evaluate the bound final models once. A partial Test attempt remains exposure-marked."""
    work = Path(train_work_dir).resolve(strict=True)
    plan, checkpoints = _verified_plan(work)
    root = Path(plan['data_root'])
    _runtime(offline)
    output = work/'final_test'
    output.mkdir(exist_ok=False)
    _write(output/'started.json', {'protocol': PROTOCOL, 'freeze_sha256': _hash(work/'freeze.json'),
                                   'test_history': plan['test_history']})
    try:
        registered_train_hashes = {row['sha256'] for rows in plan['train_images'].values() for row in rows}
        test_rows = {cat:_inventory(root, cat, 'test') for cat in checkpoints}
        if any(row['sha256'] in registered_train_hashes for rows in test_rows.values() for row in rows):
            raise ValueError('A final Test image duplicates a frozen training image.')
        _write(output/'test_inputs.json', test_rows)
        results = {}
        for cat, ck in checkpoints.items():
            directory = output/cat
            directory.mkdir()
            expected_ck = _read(work / cat / 'train.json')['checkpoint_sha256']
            if _hash(ck) != expected_ck:
                raise ValueError(f'Final checkpoint changed before {cat} evaluation.')
            metrics = _test_one(root, cat, directory, ck)
            if _inventory(root, cat, 'test') != test_rows[cat]:
                raise ValueError(f'Test cohort changed during {cat} evaluation.')
            if _hash(ck) != expected_ck:
                raise ValueError(f'Final checkpoint changed during {cat} evaluation.')
            record = {'category': cat, 'checkpoint_sha256': expected_ck, 'images': len(test_rows[cat]), 'metrics': metrics}
            _write(directory/'test.json', record)
            results[cat] = metrics
        # Use the evaluator's category-averaged keys. Exclude category-specific keys.
        common = set.intersection(*(set(values) for values in results.values()))
        macro = {k: mean(x[k] for x in results.values()) if all(x[k] is not None for x in results.values()) else None
                 for k in sorted(common) if k.count('/') <= 1 and not k.startswith(tuple(cat + '/' for cat in checkpoints))}
        _write(output/'complete.json', {'protocol': PROTOCOL, 'freeze_sha256': _hash(work/'freeze.json'),
            'test_inputs_sha256': _hash(output/'test_inputs.json'), 'test_history': plan['test_history'],
            'threshold_policy': plan['threshold_policy'], 'per_category': results, 'unweighted_category_mean': macro})
    except BaseException as exc:
        _write(output/'failure.json', {'error': f'{type(exc).__name__}: {exc}', 'test_exposure_started': True})
        raise
    return output/'complete.json'
