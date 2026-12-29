# 模型库

点击方法名查看原始出处、输入要求和评分方式，点击配置名打开对应的 Python 文件。[论文实验](../../results/README.md)覆盖其中 49 种方法，未包含 DFM 和 VLM-AD。

## 基础方法

`tools/benchmark.py --methods all` 选择以下 37 种方法。表中列出[基础清单](../../baoiad/method_inventory.py)中的配置，其他变体见各方法说明。运行前请查看[依赖和训练要求](../en/user_guides/method_caveats.md)。

### 自监督合成

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [GLASS](../../configs/glass/README.md) | `glass` | [MVTec AD](../../configs/glass/glass_wrn50_288_mvtec_strict.py) · [VisA](../../configs/glass/glass_wrn50_288_visa.py) |
| [DRAEM](../../configs/draem/README.md) | `draem` | [MVTec AD](../../configs/draem/draem_256_mvtec_strict.py) · [VisA](../../configs/draem/draem_256_visa.py) |
| [DSR](../../configs/dsr/README.md) | `dsr` | [MVTec AD](../../configs/dsr/dsr_256_mvtec_strict.py) · [VisA](../../configs/dsr/dsr_256_visa.py) |
| [CutPaste](../../configs/cutpaste/README.md) | `cutpaste` | [MVTec AD](../../configs/cutpaste/cutpaste_rn18_256_mvtec_strict.py) · [VisA](../../configs/cutpaste/cutpaste_rn18_256_visa.py) |
| [NSA](../../configs/nsa/README.md) | `nsa` | [MVTec AD](../../configs/nsa/nsa_rn18_256_mvtec_strict.py) · [VisA](../../configs/nsa/nsa_rn18_256_visa.py) |

### 重建与 ViT

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [Dinomaly](../../configs/dinomaly/README.md) | `dinomaly` | [MVTec AD](../../configs/dinomaly/dinomaly_392_mvtec_strict.py) · [VisA](../../configs/dinomaly/dinomaly_392_visa.py) |
| [ViTAD](../../configs/vitad/README.md) | `vitad` | [MVTec AD](../../configs/vitad/vitad_256_mvtec_strict.py) · [VisA](../../configs/vitad/vitad_256_visa.py) |
| [MemSeg](../../configs/memseg/README.md) | `memseg` | [MVTec AD](../../configs/memseg/memseg_rn18_256_mvtec_strict.py) · [VisA](../../configs/memseg/memseg_rn18_256_visa.py) |
| [UniAD](../../configs/uniad/README.md) | `uniad` | [MVTec AD](../../configs/uniad/uniad_wrn50_256_mvtec_strict.py) · [VisA](../../configs/uniad/uniad_wrn50_256_visa.py) |
| [GANomaly](../../configs/ganomaly/README.md) | `ganomaly` | [MVTec AD](../../configs/ganomaly/ganomaly_256_mvtec_strict.py) · [VisA](../../configs/ganomaly/ganomaly_256_visa.py) |

### 判别模型

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [SimpleNet](../../configs/simplenet/README.md) | `simplenet` | [MVTec AD](../../configs/simplenet/simplenet_wrn50_288_mvtec_strict.py) · [VisA](../../configs/simplenet/simplenet_wrn50_288_visa.py) |
| [SuperSimpleNet](../../configs/supersimplenet/README.md) | `supersimplenet` | [MVTec AD](../../configs/supersimplenet/supersimplenet_256_mvtec_strict.py) · [VisA](../../configs/supersimplenet/supersimplenet_256_visa.py) |
| [CFA](../../configs/cfa/README.md) | `cfa` | [MVTec AD](../../configs/cfa/cfa_256_mvtec_strict.py) · [VisA](../../configs/cfa/cfa_256_visa.py) |

### 知识蒸馏

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [RD++](../../configs/rdpp/README.md) | `rdpp` | [MVTec AD](../../configs/rdpp/rdpp_wrn50_256_mvtec_strict.py) · [VisA](../../configs/rdpp/rdpp_wrn50_256_visa.py) · [部署](../../configs/rdpp/rdpp_author_deploy.py) |
| [AST](../../configs/ast/README.md) | `ast` | [MVTec AD](../../configs/ast/ast_effnet_b5_768_mvtec_strict.py) · [VisA](../../configs/ast/ast_effnet_b5_768_visa.py) |
| [RD (RD4AD)](../../configs/rd/README.md) | `rd` | [MVTec AD](../../configs/rd/rd_wrn50_256_mvtec_strict.py) · [VisA](../../configs/rd/rd_wrn50_256_visa.py) |
| [EfficientAD](../../configs/efficientad/README.md) | `efficientad` | [MVTec AD](../../configs/efficientad/efficientad_256_mvtec_strict.py) · [VisA](../../configs/efficientad/efficientad_256_visa.py) |
| [DeSTSeg](../../configs/destseg/README.md) | `destseg` | [MVTec AD](../../configs/destseg/destseg_rn18_256_mvtec_strict.py) · [VisA](../../configs/destseg/destseg_rn18_256_visa.py) |

### 混合与统一模型

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [UniNet](../../configs/uninet/README.md) | `uninet` | [MVTec AD](../../configs/uninet/uninet_256_mvtec_strict.py) · [VisA](../../configs/uninet/uninet_256_visa.py) |

### 归一化流

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [U-Flow](../../configs/uflow/README.md) | `uflow` | [MVTec AD](../../configs/uflow/uflow_mcait_448_mvtec_strict.py) · [VisA](../../configs/uflow/uflow_mcait_448_visa.py) · [部署](../../configs/uflow/uflow_author_deploy.py) |
| [CFlow](../../configs/cflow/README.md) | `cflow` | [MVTec AD](../../configs/cflow/cflow_mvtec_strict.py) · [VisA](../../configs/cflow/cflow_visa.py) |
| [DifferNet](../../configs/differnet/README.md) | `differnet` | [MVTec AD](../../configs/differnet/differnet_alexnet_256_mvtec_strict.py) · [VisA](../../configs/differnet/differnet_alexnet_256_visa.py) |
| [FastFlow](../../configs/fastflow/README.md) | `fastflow` | [MVTec AD](../../configs/fastflow/fastflow_wrn50_256_mvtec_strict.py) · [VisA](../../configs/fastflow/fastflow_wrn50_256_visa.py) |
| [PyramidFlow](../../configs/pyramidflow/README.md) | `pyramidflow` | [MVTec AD 256](../../configs/pyramidflow/pyramidflow_fnf_256_mvtec_strict.py) · [MVTec AD 1024](../../configs/pyramidflow/pyramidflow_resnet18_1024_mvtec_strict.py) · [VisA](../../configs/pyramidflow/pyramidflow_resnet18_1024_visa.py) · [部署](../../configs/pyramidflow/pyramidflow_author_deploy.py) |

### 特征库与密度估计

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [PatchCore](../../configs/patchcore/README.md) | `patchcore` | [MVTec AD](../../configs/patchcore/patchcore_wrn50_256_mvtec_strict.py) · [VisA](../../configs/patchcore/patchcore_wrn50_256_visa.py) |
| [PaDiM](../../configs/padim/README.md) | `padim` | [MVTec AD](../../configs/padim/padim_wrn50_256_mvtec_strict.py) · [VisA](../../configs/padim/padim_wrn50_256_visa.py) |
| [DFM](../../configs/dfm/README.md) | `dfm` | [MVTec AD](../../configs/dfm/dfm_256_mvtec_strict.py) · [VisA](../../configs/dfm/dfm_256_visa.py) |
| [DFKDE](../../configs/dfkde/README.md) | `dfkde` | [MVTec AD](../../configs/dfkde/dfkde_256_mvtec_strict.py) · [VisA](../../configs/dfkde/dfkde_256_visa.py) |

### 视觉语言与基础模型

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [MuSc](../../configs/musc/README.md) | `musc` | [MVTec AD](../../configs/musc/musc_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/musc/musc_vitl14_336_518_visa.py) · [作者实现](../../configs/musc/musc_author_vitl14_336_518_mvtec.py) · [部署](../../configs/musc/musc_author_deploy.py) |
| [AA-CLIP](../../configs/aaclip/README.md) | `aaclip` | [MVTec AD 256](../../configs/aaclip/aaclip_vitl14_336_256_mvtec.py) · [MVTec AD 518](../../configs/aaclip/aaclip_vitl14_336_518_mvtec_strict.py) · [VisA 32-shot 阶段 1](../../configs/aaclip/aaclip_vitl14_336_518_visa_32shot_stage1.py) · [VisA 32-shot 阶段 2](../../configs/aaclip/aaclip_vitl14_336_518_visa_32shot_stage2.py) · [VisA 全样本 阶段 1](../../configs/aaclip/aaclip_vitl14_336_518_visa_fullshot_stage1.py) · [VisA 全样本 阶段 2](../../configs/aaclip/aaclip_vitl14_336_518_visa_fullshot_stage2.py) |
| [AnoVL](../../configs/anovl/README.md) | `anovl` | [MVTec AD](../../configs/anovl/anovl_vitb16plus_240_mvtec_strict.py) · [VisA](../../configs/anovl/anovl_vitb16plus_240_visa.py) |
| [AnomalyCLIP](../../configs/anomalyclip/README.md) | `anomalyclip` | [MVTec AD](../../configs/anomalyclip/anomalyclip_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/anomalyclip/anomalyclip_vitl14_336_518_visa.py) |
| [WinCLIP](../../configs/winclip/README.md) | `winclip` | [MVTec AD](../../configs/winclip/winclip_256_mvtec.py) · [VisA](../../configs/winclip/winclip_256_visa.py) |
| [AdaCLIP](../../configs/adaclip/README.md) | `adaclip` | [MVTec AD](../../configs/adaclip/adaclip_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/adaclip/adaclip_vitl14_336_518_visa.py) |
| [SAA+](../../configs/saaplus/README.md) | `saaplus` | [MVTec AD](../../configs/saaplus/saaplus_400_mvtec_strict.py) · [VisA](../../configs/saaplus/saaplus_400_visa.py) |

### 少样本与配准

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [AnomalyDINO](../../configs/anomalydino/README.md) | `anomalydino` | [MVTec AD](../../configs/anomalydino/anomalydino_vitb14_448_mvtec_strict.py) · [VisA](../../configs/anomalydino/anomalydino_vitb14_448_visa.py) |
| [RegAD](../../configs/regad/README.md) | `regad` | [MVTec AD](../../configs/regad/regad_wrn50_256_mvtec_strict.py) · [VisA](../../configs/regad/regad_wrn50_256_visa.py) |

## 可选适配方法

以下 14 种方法按配置路径运行。请先阅读[安装和拟合说明](../adapters.md)。部署配置依赖已训练的权重或拟合状态。

| 方法 | 标识 | 配置 |
| --- | --- | --- |
| [FRE](../../configs/fre/README.md) | `fre` | [自编码器](../../configs/fre/fre.py) · [B5 PCA · 456 px](../../configs/fre/fre_author_b5_pca_456_mvtec.py) · [ResNet PCA](../../configs/fre/fre_pca.py) |
| [MH-PatchCore](../../configs/mhpatchcore/README.md) | `mhpatchcore` | [三轮拟合](../../configs/mhpatchcore/mhpatchcore.py) · [部署](../../configs/mhpatchcore/mhpatchcore_author_deploy.py) |
| [RAD](../../configs/rad/README.md) | `rad` | [双类别](../../configs/rad/rad.py) · [部署](../../configs/rad/rad_author_shared_deploy.py) · [15 类共享库](../../configs/rad/rad_author_shared_mvtec.py) |
| [SuperADD](../../configs/superadd/README.md) | `superadd` | [记忆库](../../configs/superadd/superadd.py) · [MVTec AD 2 部署](../../configs/superadd/superadd_author_deploy.py) |
| [STFPM](../../configs/stfpm/README.md) | `stfpm` | [训练](../../configs/stfpm/stfpm.py) · [作者权重](../../configs/stfpm/stfpm_author_release.py) |
| [CS-Flow](../../configs/csflow/README.md) | `csflow` | [256 px](../../configs/csflow/csflow.py) · [768 px](../../configs/csflow/csflow_author_768.py) · [最大尺度异常图](../../configs/csflow/csflow_author_largest.py) |
| [PatchFlow](../../configs/patchflow/README.md) | `patchflow` | [训练](../../configs/patchflow/patchflow.py) · [图像级 AUROC](../../configs/patchflow/patchflow_author_768_mvtec.py) · [像素级 AUROC](../../configs/patchflow/patchflow_author_768_mvtec_pixel.py) · [部署](../../configs/patchflow/patchflow_author_deploy.py) |
| [INP-Former](../../configs/inpformer/README.md) | `inpformer` | [单类别](../../configs/inpformer/inpformer.py) · [多类别部署](../../configs/inpformer/inpformer_author_multiclass_deploy.py) |
| [GeneralAD](../../configs/generalad/README.md) | `generalad` | [训练](../../configs/generalad/generalad.py) · [部署](../../configs/generalad/generalad_author_deploy.py) |
| [L2BT](../../configs/l2bt/README.md) | `l2bt` | [MVTec AD](../../configs/l2bt/l2bt.py) · [VisA 部署](../../configs/l2bt/l2bt_author_deploy.py) |
| [FoundAD](../../configs/foundad/README.md) | `foundad` | [每类一张支持图像](../../configs/foundad/foundad.py) |
| [CFM](../../configs/cfm/README.md) | `cfm` | [默认入口](../../configs/cfm/cfm.py) · [RGB + XYZ](../../configs/cfm/cfm_rgbxyz.py) |
| [AnomalyVFM](../../configs/anomalyvfm/README.md) | `anomalyvfm` | [零样本推理](../../configs/anomalyvfm/anomalyvfm.py) · [部署](../../configs/anomalyvfm/anomalyvfm_author_deploy.py) |
| [VLM-AD](../../configs/vlmad/README.md) | `vlmad` | [仅解码生成部分](../../configs/vlmad/vlmad.py) · [解码完整序列](../../configs/vlmad/vlmad_literal_author_deploy.py) |
