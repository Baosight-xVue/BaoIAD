# 注册与配置骨干网络

[PatchCore 配置](../../../configs/patchcore/patchcore_wrn50_256_mvtec_strict.py)通过 `MODELS` 注册表构造 [TIMMBackbone](../../../baoiad/models/backbones/timm_backbone.py)。以下代码对应配置中的 `model.backbone`。

```python
backbone = dict(
    type='TIMMBackbone',
    model_name='wide_resnet50_2',
    pretrained=True,
    features_only=True,
    out_indices=(2, 3),
    frozen=True,
)
```

替换骨干时先检查输出层的数量、通道和空间尺寸。若特征分布改变，需重新拟合依赖这些特征的统计量或特征库。
