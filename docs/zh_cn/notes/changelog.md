# 更新日志

## v1.2.0

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。本版提供六种格式的网络组件导出、PatchCore ONNX 精确一致模式、自定义算子源码及[核验结果](../../../results/README.md)。

## v1.1.0 开发版本

历史标签 v1.0.0 的包版本为 0.1.0。保留的路径和命令行变化见[兼容性说明](../../alignment/v1_0_0_compatibility.json)。

### 兼容性与迁移说明

- 要求 Python 3.10 或更高版本；CI 支持环境使用 Python 3.10 和 3.12。
- 核心环境使用 `mmcv-lite>=2.0`，不依赖编译版 MMCV 算子。
- RegAD 默认保留确定性回退。设置 `strict_require_official_support_set=True` 后，程序会强制要求官方 support set，缺失时直接失败而不再回退。
- ViTAD 的精确顺序评估要求用户提供已验证的 `--order-file`；BaoIAD 不生成、也不再分发该上游文件。
- 权重默认受限加载。`--trusted-checkpoint` 仅能用于已验证的旧式 pickle 权重，因为加载这类文件可能执行代码。
- 旧元数据中未受支持的 `mamba`、`mmpretrain` 和 `faiss-gpu` 可选依赖已不再声明。请使用已支持的 CPU FAISS 可选依赖，或在跟随上游代码时显式安装方法专用依赖。
- 已打包路径改用本地 SciPy/torchvision 数据增强方案，因此不再声明旧的 `imgaug` 可选依赖。旧调用方应迁移到这些路径。

## v1.0.0 — 首次发布

BaoIAD 统一工业异常检测基准的首次发布，包含 37 个方法、10 个数据集适配器、统一评估流程和 MMEngine 架构。
