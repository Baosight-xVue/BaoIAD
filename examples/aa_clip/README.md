# 用一张已封存的异常图定位部署分差

AA-CLIP 的 Image15 分支在推理批大小 32 时，对 Bottle 的 `broken_small/020.png` 产生了两张 518 × 518 的预测热图。本目录提供固定输入对应的原生输出和当时的 CoreML 输出。安装 NumPy 后，在仓库根目录运行：

```sh
python examples/aa_clip/compare.py
```

对每个像素计算 `abs(coreml - native) > 1e-6 + 1e-5 * abs(native)`。268,324 个像素中有 202 个超过容差，最大绝对误差为 0.00009918212890625。默认命令复现这次已知失败比较，核对数值成功时返回 0。要验收自己的同一样本输出，可以传入浮点类型和形状相同的数组：

```sh
python examples/aa_clip/compare.py --candidate your_prediction.npy
```

有像素超差时命令返回 1。图 2 的另一个实验把分割头固定在 CPU 上，逐步替换输入。四次实验记录的超差像素数为 206、25、170、0。操作数来源与原始记录摘要见 [case.json](case.json)。这里的脚本只重新计算两张随附热图的像素差；这张样本的结果不能给出整个 Bottle 类别的通过率。
