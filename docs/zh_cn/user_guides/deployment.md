# 部署与逐图核验

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。

## 查看导出范围

```bash
baoiad capabilities
baoiad export --help
baoiad predict --help
baoiad val --help
baoiad benchmark --help
```

先核对配置、权重和输入，再选择后端。导出组件由目标运行时调度，其余计算在宿主端完成。以 PatchCore 为例，编码器负责提取特征，宿主端保留索引、近邻检索和评分。Amazon WR50 配置支持 [ONNX 精确一致模式](patchcore_onnx.md)。

## 检查结果

按图像标识配对原生预测和部署预测。查看 `checked_outputs` 确认核验字段，并检查组件调用记录。分数通过时仍需逐像素检查异常图。比较出现偏差的第一个组件的输入和输出，可以区分组件内部计算与组件之间的数据传递问题。

- [网络组件与自定义算子](network_components.md)
- [逐图核验命令](verification.md)
- [各方法与格式的核验记录](../../../results/deployment.csv)

MuSc 作者版可导出 `backbone.visual_graph`，整类评分留在宿主端。SAA+ 作者版可导出 `sam.image_encoder`。AnoVL 使用 `baoiad.deploy.anovl_author_bundle` 的 `export_anovl` 和 `AnoVLAuthorBundle` 保留 CPU 端测试时适配。通用 CLI 的 `native_only` 不限制这个专用接口。
