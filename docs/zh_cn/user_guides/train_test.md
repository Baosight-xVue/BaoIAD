# 训练与测试

下面的作者协议训练示例用测试集做验证。独立选轮次时应另划验证集。只加载来源可信的配置、制品包和权重。

## 统计拟合

FRE-PCA、MH-PatchCore、RAD 和 SuperADD 使用正常样本拟合统计量。RAD 在多个类别间共享特征库。以 MH-PatchCore 为例，运行以下命令。

```bash
python tools/fit.py configs/mhpatchcore/mhpatchcore.py \
    --work-dir work_dirs/mhpatchcore --data-root data/mvtec_ad
```

最后一轮拟合完成后，程序在工作目录保存 `fitted.pth`。如果配置中定义了测试数据加载器，程序会接着评估模型。

## 训练

### 基本训练

```bash
python tools/train.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py --protocol author-reference \
    --work-dir runs/patchcore
```

### 单类别训练

```bash
python tools/train.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py --protocol author-reference \
    --work-dir runs/patchcore_bottle \
    --cfg-options \
    train_dataloader.dataset.data_root=data/mvtec_ad \
    train_dataloader.dataset.cls_names="['bottle']" \
    train_dataloader.dataset.multi_class=False \
    val_dataloader.dataset.data_root=data/mvtec_ad \
    val_dataloader.dataset.cls_names="['bottle']" \
    val_dataloader.dataset.multi_class=False \
    test_dataloader.dataset.data_root=data/mvtec_ad \
    test_dataloader.dataset.cls_names="['bottle']" \
    test_dataloader.dataset.multi_class=False
```

## 测试

```bash
python tools/test.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py \
    "$(cat runs/patchcore/last_checkpoint)"
```

## 记忆库方法

PatchCore、PaDiM 等方法使用两阶段工作流：

1. **阶段 1**：训练（对记忆库方法而言，这通常只是特征提取）
2. **阶段 2**：通过 `MemoryBankHook` 构建记忆库

`MemoryBankHook` 在训练完成后、验证之前自动调用 `model.build_memory_bank()` 或 `model.fit()`。
