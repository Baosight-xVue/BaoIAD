# PatchCore ONNX 双模式

标准模式为默认值，可显式指定 `--onnx-mode standard`。已有导出包仍按原方式加载。
精确模式仅支持 Amazon PatchCore WR50 的 encoder（layer2、layer3），Linux x86-64 CPU，
FP32，静态输入 1×3×224×224，2 线程。保留宿主端嵌入、FAISS 检索、评分和异常图生成。
标准模式不需要编译算子。

下面使用与原生模型相同的配置、权重、作者源码和索引。配置中的资产路径需可解析。
CAPTURE 指向一张训练正常图的 JSON 记录列表，INPUTS 是待核验图像列表。
在源码根目录使用 Bash 运行以下命令。准备匹配的 PyTorch CPU 推理环境、C++ 编译器与 ONNX Runtime 头文件。安装导出依赖后，按作者发布配置另备 WR50 权重和 FAISS 索引。

```bash
python -m pip install -e ".[export-onnx,faiss-cpu]"
base=(--method patchcore --config "$CFG" --checkpoint "$CKPT" --device cpu --threads 2)
graph=(--format onnx --component encoder --sample-manifest "$CAPTURE")
python -m baoiad export "${base[@]}" --format torch --output native
python -m baoiad export "${base[@]}" "${graph[@]}" --output standard

# ORT_INCLUDE 指向与当前 ONNX Runtime 匹配的 C API 头文件目录。
export BAOIAD_PATCHCORE_OP="$PWD/author_conv.so"
python -m baoiad.deploy.build_patchcore_op --include "$ORT_INCLUDE" --output "$BAOIAD_PATCHCORE_OP"
python -m baoiad export "${base[@]}" "${graph[@]}" --onnx-mode exact --output exact
for mode in exact standard; do
  python -m baoiad val --reference native --model "$mode" --source-manifest "$INPUTS" \
    --device cpu --threads 2 --batch-size 1 --atol 1e-6 --rtol 1e-5 --output "$mode.json"
done
```

精确模式从当前编码器导出未融合图，重写 43 处批归一化计算，在固定的 38 处卷积调用
基于 ATen 的 AuthorConvB1，另外 5 处保留普通 Conv。禁用 ORT 图优化。
加载时必须显式指定可信的本地动态库，校验其 SHA256。请保留原库和兼容的
PyTorch、ORT 环境，重新编译后若摘要变化需重新导出。通用 ONNX 推理器无法直接运行该图。
实测环境为 PyTorch 2.10.0+cu128（仅使用 CPU）、ORT 1.23.2、ONNX 1.23.2。
硬件、软件或输入发生变化时重新运行 val。检查 graph_calls.encoder 与图像数、
fields 各字段的 bitwise 与 max_abs。精确模式下 val 在未调用编码器或未逐位一致时返回 2，
标准模式仍执行原容差判据。模式名称表示核验目标，跨环境一致性须实测。
