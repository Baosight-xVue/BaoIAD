# 用作者权重评估 SuperSimpleNet

以作者 ICPR 分支的 Carpet 类别为例，先准备 MVTec AD、该分支发布的 Carpet 权重，以及配置所用的 torchvision WRN-50-2 骨干权重缓存。ICPR 固定版源码为作者仓库提交 [`60d1e742`](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4)，该提交给出的作者权重归档是 [Google Drive 文件 `1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5`](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing)。按作者说明解压后，Carpet 权重的路径为 `weights/0/mvtec/carpet/weights.pt`，SHA-256 应为 `d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274`。

设置路径后先核对哈希，再运行单类推理：

```bash
export BAOIAD_DATA_ROOT=/path/to/datasets    # 包含 mvtec_ad/carpet/test
export SSN_CARPET_WEIGHT=/path/to/weights/0/mvtec/carpet/weights.pt
(
set -e
python - "$SSN_CARPET_WEIGHT" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

digest = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if digest != "d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274":
    raise SystemExit(f"Carpet 权重校验失败：SHA-256 {digest}")
PYTHON
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline --work-dir work_dirs/ssn_icpr_carpet \
  --cfg-options "model.release_checkpoint=$SSN_CARPET_WEIGHT"
)
```

上述命令使用 ICPR 第 0 次运行的权重评估 Carpet 类别的 117 张测试图，默认计算 BaoIAD 的 AU-PRO@0.30。若要使用作者的评分协议，请参阅 [SuperSimpleNet 配置说明](../../../configs/supersimplenet/README.md)。JIMS 版本需要单独的权重和配置。
