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

先核对配置、权重和输入，再选择后端。导出组件由目标运行时调度，其余计算在宿主端完成。以 PatchCore 为例，编码器负责提取特征，宿主端保留索引、近邻检索和评分。Amazon WR50 配置支持 [ONNX 精确一致模式](../../../PATCHCORE_ONNX.md)。

## 检查结果

按图像标识配对原生预测和部署预测。查看 `checked_outputs` 确认核验字段，并检查组件调用记录。分数通过时仍需逐像素检查异常图。比较出现偏差的第一个组件的输入和输出，可以区分组件内部计算与组件之间的数据传递问题。

- [网络组件与自定义算子](../../../NETWORK_COMPONENTS.md)
- [逐图核验命令](../../../DEPLOYMENT_CHECKS.md)
- [各方法与格式的核验记录](../../../results/deployment.csv)
