"""Prospective RD protocol checks using temporary files and no numerical model forward."""
from pathlib import Path

import pytest
from baoiad import independent_training as policy


def image(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def normals(root, cat='bottle'):
    image(root, f'{cat}/train/good/000.png', f'{cat}-train'.encode())


def test_registration_and_real_epoch_loop_are_train_only(tmp_path):
    from mmengine.runner import EpochBasedTrainLoop, Runner
    from mmengine.hooks import CheckpointHook
    root = tmp_path / 'images'
    normals(root)
    policy._runtime(True)
    cfg = policy._config(root, 'bottle', tmp_path/'runner', 'train')
    assert cfg.val_dataloader is cfg.test_dataloader is cfg.val_evaluator is cfg.test_evaluator is None
    assert cfg.val_cfg is cfg.test_cfg is None
    assert not cfg.custom_hooks and cfg.load_from is None and not cfg.resume
    # Exercise actual RD construction without downloading reference weights or invoking a forward.
    assert cfg.model.backbone.pretrained
    cfg.model.backbone.pretrained = False
    runner = Runner.from_cfg(cfg)
    assert type(runner.model).__name__ == 'ReverseDistillation'
    assert isinstance(runner.train_loop, EpochBasedTrainLoop)
    assert runner.max_epochs == 200 and runner.val_loop is None and runner.test_loop is None
    rows = [runner.train_dataloader.dataset.get_data_info(i) for i in range(len(runner.train_dataloader.dataset))]
    assert [(r['gt_label'], r['img_path']) for r in rows] == [(0, str(root/'bottle/train/good/000.png'))]
    save, = (hook for hook in runner.hooks if isinstance(hook, CheckpointHook))
    assert save.interval == 200 and not save.save_best and save.save_last
    assert not (root/'bottle/test').exists() and not (root/'bottle/ground_truth').exists()


def test_scope_and_alias_checks(tmp_path):
    with pytest.raises(ValueError, match='supports only'):
        policy._check_recipe(policy.REPO/'configs/rd/rd_wrn50_256_visa.py')
    with pytest.raises(ValueError):
        policy._categories(['bottle', 'bottle'])
    with pytest.raises(ValueError):
        policy._categories(['../escape'])
    root = tmp_path/'source'
    normals(root)
    image(root, 'bottle/train/crack/0.png', b'extra')
    with pytest.raises(ValueError, match='exactly the good'):
        policy._inventory(root, 'bottle', 'train')
    root = tmp_path/'other-source'
    normal = image(root, 'bottle/train/good/000.png', b'train')
    external = image(root, 'bottle/test/crack/000.png', b'test')
    normal.unlink()
    normal.symlink_to(external)
    with pytest.raises(ValueError, match='escaped'):
        policy._inventory(root, 'bottle', 'train')


def fake_finalize(root, cat, out, expected):
    ck = out/f'epoch_{policy.EPOCHS}.pth'
    ck.write_bytes(('frozen-' + cat).encode())
    return dict(category=cat, epoch=policy.EPOCHS, steps=200, checkpoint=ck.name,
                checkpoint_sha256=policy._hash(ck), selection='fixed_last', validation_calls=0, test_calls=0)


def test_freeze_and_single_final_reservation(tmp_path, monkeypatch):
    root, run = tmp_path/'data', tmp_path/'run'
    normals(root)
    normals(root, 'grid')
    monkeypatch.setattr(policy, '_train_one', fake_finalize)
    touched = []
    real_inventory = policy._inventory
    def tracked(root, cat, split):
        touched.append(split)
        return real_inventory(root,cat,split)
    monkeypatch.setattr(policy, '_inventory', tracked)
    freeze = policy.train_fixed_last(policy.REPO/policy.RECIPE, root, ['bottle','grid'], run)
    assert touched == ['train','train']
    assert policy._read(freeze)['test_calls'] == 0
    assert not (run/'final_test').exists()
    with pytest.raises(FileExistsError):
        policy.train_fixed_last(policy.REPO/policy.RECIPE, root, ['bottle'], run)
    for cat in ['bottle','grid']:
        image(root, f'{cat}/test/good/0.png', b'good-test')
        image(root, f'{cat}/test/crack/1.png', b'bad-test')
        image(root, f'{cat}/ground_truth/crack/1_mask.png', b'mask')
    calls = []
    def fake_eval(root, cat, output, checkpoint):
        calls.append((cat, checkpoint.read_bytes()))
        return {'ad/image_AUROC': 0.75, f'ad/{cat}/image_AUROC': 0.75}
    monkeypatch.setattr(policy, '_test_one', fake_eval)
    ck = run/'bottle/epoch_200.pth'
    ck.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checkpoint'):
        policy.evaluate_frozen_test(run)
    assert not (run/'final_test').exists()
    ck.write_bytes(b'frozen-bottle')
    result = policy._read(policy.evaluate_frozen_test(run))
    assert calls == [('bottle',b'frozen-bottle'),('grid',b'frozen-grid')]
    assert result['unweighted_category_mean'] == {'ad/image_AUROC': 0.75}
    assert 'historical' in result['test_history']
    with pytest.raises(FileExistsError):
        policy.evaluate_frozen_test(run)
    assert len(calls)==2


def test_incomplete_train_and_exposed_failure_preserved(tmp_path, monkeypatch):
    root=tmp_path/'data'
    normals(root)
    def fail(*args):
        raise RuntimeError('fixture failure')
    monkeypatch.setattr(policy, '_train_one', fail)
    failed=tmp_path/'failed'
    with pytest.raises(RuntimeError, match='fixture failure'):
        policy.train_fixed_last(policy.REPO/policy.RECIPE, root, ['bottle'], failed)
    assert (failed/'train_failure.json').exists() and not (failed/'freeze.json').exists()
    with pytest.raises(FileNotFoundError):
        policy.evaluate_frozen_test(failed)
    monkeypatch.setattr(policy, '_train_one', fake_finalize)
    run=tmp_path/'trained'
    policy.train_fixed_last(policy.REPO/policy.RECIPE, root, ['bottle'], run)
    image(root, 'bottle/test/good/0.png', b'bottle-train')
    monkeypatch.setattr(policy, '_test_one', fail)
    with pytest.raises(ValueError, match='duplicates'):
        policy.evaluate_frozen_test(run)
    assert policy._read(run/'final_test/failure.json')['test_exposure_started']
    assert not (run/'final_test/complete.json').exists()
    with pytest.raises(FileExistsError):
        policy.evaluate_frozen_test(run)


def test_final_runner_strict_load_before_test(tmp_path, monkeypatch):
    import torch
    from mmengine.runner import Runner
    from mmengine.model import BaseModel
    from baoiad.registry import MODELS

    @MODELS.register_module(force=True)
    class IndependentRDTestProbe(BaseModel):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(-1.0))
        def forward(self, *args, **kwargs):
            raise AssertionError('No numerical forward is authorized in this test.')

    root=tmp_path/'data'
    policy._runtime(True)
    config=policy._config
    def tiny_cfg(root,cat,work,phase):
        cfg=config(root,cat,work,phase)
        assert phase=='test' and cfg.train_cfg is None and cfg.val_cfg is None
        cfg.model=dict(type='IndependentRDTestProbe')
        return cfg
    monkeypatch.setattr(policy,'_config',tiny_cfg)
    observed=[]
    def witness(runner):
        observed.append(runner.model.weight.item())
        return {'ad/image_AUROC': 0.25}
    monkeypatch.setattr(Runner,'test',witness)
    ck=tmp_path/'final.pth'
    torch.save({'state_dict':{'wrong':torch.tensor(4.0)}},ck)
    with pytest.raises(RuntimeError):
        policy._test_one(root,'bottle',tmp_path/'unmatched',ck)
    assert not observed
    torch.save({'state_dict':{'weight':torch.tensor(4.0)}},ck)
    assert policy._test_one(root,'bottle',tmp_path/'matched',ck)=={'ad/image_AUROC':0.25}
    assert observed==[4.0]


def test_synthetic_real_train_freeze_test(tmp_path, monkeypatch):
    """Run the native 200-step schedule with a one-parameter model and invented pixels."""
    import torch
    from mmengine.model import BaseModel
    from PIL import Image
    from baoiad.registry import MODELS
    visited = []

    @MODELS.register_module(force=True)
    class IndependentToyLifecycle(BaseModel):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))
        def forward(self, inputs, data_samples=None, mode='tensor'):
            visited.append(mode)
            if mode == 'loss':
                return {'loss': self.weight.square()}
            assert mode == 'predict'
            for tensor, sample in zip(inputs, data_samples):
                feature = tensor[:1].float() + self.weight.detach()
                sample.pred_score = feature.max()
                sample.pred_anomaly_map = feature
            return data_samples

    root = tmp_path/'synthetic'
    def png(rel, gray):
        p = root/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB', (16,16), (gray,gray,gray)).save(p)
    png('bottle/train/good/a.png', 16)
    png('bottle/train/good/b.png', 32)
    original_cfg = policy._config
    def toy_cfg(*args):
        cfg = original_cfg(*args)
        phase = args[-1]
        cfg.model = dict(type='IndependentToyLifecycle')
        data = cfg[phase+'_dataloader']
        data.num_workers = 0
        data.persistent_workers = False
        return cfg
    monkeypatch.setattr(policy, '_config', toy_cfg)
    work=tmp_path/'run'
    freeze=policy.train_fixed_last(policy.REPO/policy.RECIPE,root,['bottle'],work,offline=True)
    assert visited == ['loss']*200 and not (work/'final_test').exists()
    assert policy._read(freeze)['test_calls']==0
    train=policy._read(work/'bottle/train.json')
    assert train['steps']==200 and train['epoch']==200 and train['checkpoint_sha256']==policy._hash(work/'bottle/epoch_200.pth')
    saved = torch.load(work/'bottle/epoch_200.pth', map_location='cpu', weights_only=True)
    assert set(saved) == {'meta','state_dict'} and saved['meta'] == {'protocol':policy.PROTOCOL,'epoch':200,'iter':200}
    # Create the Test split only after the checkpoint has already been frozen.
    png('bottle/test/good/a.png', 8)
    png('bottle/test/crack/b.png', 240)
    png('bottle/ground_truth/crack/b_mask.png',255)
    terminal=policy._read(policy.evaluate_frozen_test(work,offline=True))
    assert visited == ['loss']*200 + ['predict']*2
    metrics=terminal['per_category']['bottle']
    assert metrics['ad/image_auroc']==1.0 and metrics['ad/pixel_auroc']==1.0
    assert terminal['unweighted_category_mean']['ad/image_auroc']==metrics['ad/image_auroc']
    with pytest.raises(FileExistsError):
        policy.evaluate_frozen_test(work,offline=True)
