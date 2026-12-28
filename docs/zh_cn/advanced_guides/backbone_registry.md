# 骨干网络注册

在 `baoiad.registry.MODELS` 中注册骨干网络，通过 `MODELS.build(cfg)` 构建实例。`TIMMBackbone` 和 `FeatureExtractor` 可返回多层特征。更换骨干网络时需同时核对权重来源、输出层、通道数及输入归一化。

[英文接口与示例](../../en/advanced_guides/backbone_registry.md)
