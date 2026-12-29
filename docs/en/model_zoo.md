# Model zoo

Select a method for its sources, inputs and scoring rules, or open a Python configuration directly. The [paper results](../../results/README.md) cover 49 methods, excluding DFM and VLM-AD.

## Core methods

`tools/benchmark.py --methods all` selects these 37 methods. The tables list the configurations in the [core inventory](../../baoiad/method_inventory.py). Each method page lists further variants. Check the [dependencies and training requirements](user_guides/method_caveats.md) before starting a run.

### Self-supervised synthesis

| Method | Identifier | Configurations |
| --- | --- | --- |
| [GLASS](../../configs/glass/README.md) | `glass` | [MVTec AD](../../configs/glass/glass_wrn50_288_mvtec_strict.py) · [VisA](../../configs/glass/glass_wrn50_288_visa.py) |
| [DRAEM](../../configs/draem/README.md) | `draem` | [MVTec AD](../../configs/draem/draem_256_mvtec_strict.py) · [VisA](../../configs/draem/draem_256_visa.py) |
| [DSR](../../configs/dsr/README.md) | `dsr` | [MVTec AD](../../configs/dsr/dsr_256_mvtec_strict.py) · [VisA](../../configs/dsr/dsr_256_visa.py) |
| [CutPaste](../../configs/cutpaste/README.md) | `cutpaste` | [MVTec AD](../../configs/cutpaste/cutpaste_rn18_256_mvtec_strict.py) · [VisA](../../configs/cutpaste/cutpaste_rn18_256_visa.py) |
| [NSA](../../configs/nsa/README.md) | `nsa` | [MVTec AD](../../configs/nsa/nsa_rn18_256_mvtec_strict.py) · [VisA](../../configs/nsa/nsa_rn18_256_visa.py) |

### Reconstruction / ViT

| Method | Identifier | Configurations |
| --- | --- | --- |
| [Dinomaly](../../configs/dinomaly/README.md) | `dinomaly` | [MVTec AD](../../configs/dinomaly/dinomaly_392_mvtec_strict.py) · [VisA](../../configs/dinomaly/dinomaly_392_visa.py) |
| [ViTAD](../../configs/vitad/README.md) | `vitad` | [MVTec AD](../../configs/vitad/vitad_256_mvtec_strict.py) · [VisA](../../configs/vitad/vitad_256_visa.py) |
| [MemSeg](../../configs/memseg/README.md) | `memseg` | [MVTec AD](../../configs/memseg/memseg_rn18_256_mvtec_strict.py) · [VisA](../../configs/memseg/memseg_rn18_256_visa.py) |
| [UniAD](../../configs/uniad/README.md) | `uniad` | [MVTec AD](../../configs/uniad/uniad_wrn50_256_mvtec_strict.py) · [VisA](../../configs/uniad/uniad_wrn50_256_visa.py) |
| [GANomaly](../../configs/ganomaly/README.md) | `ganomaly` | [MVTec AD](../../configs/ganomaly/ganomaly_256_mvtec_strict.py) · [VisA](../../configs/ganomaly/ganomaly_256_visa.py) |

### Discriminative

| Method | Identifier | Configurations |
| --- | --- | --- |
| [SimpleNet](../../configs/simplenet/README.md) | `simplenet` | [MVTec AD](../../configs/simplenet/simplenet_wrn50_288_mvtec_strict.py) · [VisA](../../configs/simplenet/simplenet_wrn50_288_visa.py) |
| [SuperSimpleNet](../../configs/supersimplenet/README.md) | `supersimplenet` | [MVTec AD](../../configs/supersimplenet/supersimplenet_256_mvtec_strict.py) · [VisA](../../configs/supersimplenet/supersimplenet_256_visa.py) |
| [CFA](../../configs/cfa/README.md) | `cfa` | [MVTec AD](../../configs/cfa/cfa_256_mvtec_strict.py) · [VisA](../../configs/cfa/cfa_256_visa.py) |

### Knowledge distillation

| Method | Identifier | Configurations |
| --- | --- | --- |
| [RD++](../../configs/rdpp/README.md) | `rdpp` | [MVTec AD](../../configs/rdpp/rdpp_wrn50_256_mvtec_strict.py) · [VisA](../../configs/rdpp/rdpp_wrn50_256_visa.py) · [Deployment](../../configs/rdpp/rdpp_author_deploy.py) |
| [AST](../../configs/ast/README.md) | `ast` | [MVTec AD](../../configs/ast/ast_effnet_b5_768_mvtec_strict.py) · [VisA](../../configs/ast/ast_effnet_b5_768_visa.py) |
| [RD (RD4AD)](../../configs/rd/README.md) | `rd` | [MVTec AD](../../configs/rd/rd_wrn50_256_mvtec_strict.py) · [VisA](../../configs/rd/rd_wrn50_256_visa.py) |
| [EfficientAD](../../configs/efficientad/README.md) | `efficientad` | [MVTec AD](../../configs/efficientad/efficientad_256_mvtec_strict.py) · [VisA](../../configs/efficientad/efficientad_256_visa.py) |
| [DeSTSeg](../../configs/destseg/README.md) | `destseg` | [MVTec AD](../../configs/destseg/destseg_rn18_256_mvtec_strict.py) · [VisA](../../configs/destseg/destseg_rn18_256_visa.py) |

### Hybrid / unified

| Method | Identifier | Configurations |
| --- | --- | --- |
| [UniNet](../../configs/uninet/README.md) | `uninet` | [MVTec AD](../../configs/uninet/uninet_256_mvtec_strict.py) · [VisA](../../configs/uninet/uninet_256_visa.py) |

### Normalizing flow

| Method | Identifier | Configurations |
| --- | --- | --- |
| [U-Flow](../../configs/uflow/README.md) | `uflow` | [MVTec AD](../../configs/uflow/uflow_mcait_448_mvtec_strict.py) · [VisA](../../configs/uflow/uflow_mcait_448_visa.py) · [Deployment](../../configs/uflow/uflow_author_deploy.py) |
| [CFlow](../../configs/cflow/README.md) | `cflow` | [MVTec AD](../../configs/cflow/cflow_mvtec_strict.py) · [VisA](../../configs/cflow/cflow_visa.py) |
| [DifferNet](../../configs/differnet/README.md) | `differnet` | [MVTec AD](../../configs/differnet/differnet_alexnet_256_mvtec_strict.py) · [VisA](../../configs/differnet/differnet_alexnet_256_visa.py) |
| [FastFlow](../../configs/fastflow/README.md) | `fastflow` | [MVTec AD](../../configs/fastflow/fastflow_wrn50_256_mvtec_strict.py) · [VisA](../../configs/fastflow/fastflow_wrn50_256_visa.py) |
| [PyramidFlow](../../configs/pyramidflow/README.md) | `pyramidflow` | [MVTec AD 256](../../configs/pyramidflow/pyramidflow_fnf_256_mvtec_strict.py) · [MVTec AD 1024](../../configs/pyramidflow/pyramidflow_resnet18_1024_mvtec_strict.py) · [VisA](../../configs/pyramidflow/pyramidflow_resnet18_1024_visa.py) · [Deployment](../../configs/pyramidflow/pyramidflow_author_deploy.py) |

### Feature-memory / density

| Method | Identifier | Configurations |
| --- | --- | --- |
| [PatchCore](../../configs/patchcore/README.md) | `patchcore` | [MVTec AD](../../configs/patchcore/patchcore_wrn50_256_mvtec_strict.py) · [VisA](../../configs/patchcore/patchcore_wrn50_256_visa.py) |
| [PaDiM](../../configs/padim/README.md) | `padim` | [MVTec AD](../../configs/padim/padim_wrn50_256_mvtec_strict.py) · [VisA](../../configs/padim/padim_wrn50_256_visa.py) |
| [DFM](../../configs/dfm/README.md) | `dfm` | [MVTec AD](../../configs/dfm/dfm_256_mvtec_strict.py) · [VisA](../../configs/dfm/dfm_256_visa.py) |
| [DFKDE](../../configs/dfkde/README.md) | `dfkde` | [MVTec AD](../../configs/dfkde/dfkde_256_mvtec_strict.py) · [VisA](../../configs/dfkde/dfkde_256_visa.py) |

### Vision-language / foundation

| Method | Identifier | Configurations |
| --- | --- | --- |
| [MuSc](../../configs/musc/README.md) | `musc` | [MVTec AD](../../configs/musc/musc_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/musc/musc_vitl14_336_518_visa.py) · [Author implementation](../../configs/musc/musc_author_vitl14_336_518_mvtec.py) · [Deployment](../../configs/musc/musc_author_deploy.py) |
| [AA-CLIP](../../configs/aaclip/README.md) | `aaclip` | [MVTec AD 256](../../configs/aaclip/aaclip_vitl14_336_256_mvtec.py) · [MVTec AD 518](../../configs/aaclip/aaclip_vitl14_336_518_mvtec_strict.py) · [VisA 32-shot stage 1](../../configs/aaclip/aaclip_vitl14_336_518_visa_32shot_stage1.py) · [VisA 32-shot stage 2](../../configs/aaclip/aaclip_vitl14_336_518_visa_32shot_stage2.py) · [VisA full-shot stage 1](../../configs/aaclip/aaclip_vitl14_336_518_visa_fullshot_stage1.py) · [VisA full-shot stage 2](../../configs/aaclip/aaclip_vitl14_336_518_visa_fullshot_stage2.py) |
| [AnoVL](../../configs/anovl/README.md) | `anovl` | [MVTec AD](../../configs/anovl/anovl_vitb16plus_240_mvtec_strict.py) · [VisA](../../configs/anovl/anovl_vitb16plus_240_visa.py) |
| [AnomalyCLIP](../../configs/anomalyclip/README.md) | `anomalyclip` | [MVTec AD](../../configs/anomalyclip/anomalyclip_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/anomalyclip/anomalyclip_vitl14_336_518_visa.py) |
| [WinCLIP](../../configs/winclip/README.md) | `winclip` | [MVTec AD](../../configs/winclip/winclip_256_mvtec.py) · [VisA](../../configs/winclip/winclip_256_visa.py) |
| [AdaCLIP](../../configs/adaclip/README.md) | `adaclip` | [MVTec AD](../../configs/adaclip/adaclip_vitl14_336_518_mvtec_strict.py) · [VisA](../../configs/adaclip/adaclip_vitl14_336_518_visa.py) |
| [SAA+](../../configs/saaplus/README.md) | `saaplus` | [MVTec AD](../../configs/saaplus/saaplus_400_mvtec_strict.py) · [VisA](../../configs/saaplus/saaplus_400_visa.py) |

### Few-shot / registration

| Method | Identifier | Configurations |
| --- | --- | --- |
| [AnomalyDINO](../../configs/anomalydino/README.md) | `anomalydino` | [MVTec AD](../../configs/anomalydino/anomalydino_vitb14_448_mvtec_strict.py) · [VisA](../../configs/anomalydino/anomalydino_vitb14_448_visa.py) |
| [RegAD](../../configs/regad/README.md) | `regad` | [MVTec AD](../../configs/regad/regad_wrn50_256_mvtec_strict.py) · [VisA](../../configs/regad/regad_wrn50_256_visa.py) |

## Optional adapters

Run these 14 methods by configuration path. See [installation and fitting](../adapters.md) first. Deployment configurations expect trained weights or fitted state.

| Method | Identifier | Configurations |
| --- | --- | --- |
| [FRE](../../configs/fre/README.md) | `fre` | [Autoencoder](../../configs/fre/fre.py) · [B5 PCA · 456 px](../../configs/fre/fre_author_b5_pca_456_mvtec.py) · [ResNet PCA](../../configs/fre/fre_pca.py) |
| [MH-PatchCore](../../configs/mhpatchcore/README.md) | `mhpatchcore` | [Three-pass fit](../../configs/mhpatchcore/mhpatchcore.py) · [Deployment](../../configs/mhpatchcore/mhpatchcore_author_deploy.py) |
| [RAD](../../configs/rad/README.md) | `rad` | [Two categories](../../configs/rad/rad.py) · [Deployment](../../configs/rad/rad_author_shared_deploy.py) · [15-category bank](../../configs/rad/rad_author_shared_mvtec.py) |
| [SuperADD](../../configs/superadd/README.md) | `superadd` | [Memory bank](../../configs/superadd/superadd.py) · [MVTec AD 2 deployment](../../configs/superadd/superadd_author_deploy.py) |
| [STFPM](../../configs/stfpm/README.md) | `stfpm` | [Training](../../configs/stfpm/stfpm.py) · [Author checkpoint](../../configs/stfpm/stfpm_author_release.py) |
| [CS-Flow](../../configs/csflow/README.md) | `csflow` | [256 px](../../configs/csflow/csflow.py) · [768 px](../../configs/csflow/csflow_author_768.py) · [Largest map](../../configs/csflow/csflow_author_largest.py) |
| [PatchFlow](../../configs/patchflow/README.md) | `patchflow` | [Training](../../configs/patchflow/patchflow.py) · [Image AUROC](../../configs/patchflow/patchflow_author_768_mvtec.py) · [Pixel AUROC](../../configs/patchflow/patchflow_author_768_mvtec_pixel.py) · [Deployment](../../configs/patchflow/patchflow_author_deploy.py) |
| [INP-Former](../../configs/inpformer/README.md) | `inpformer` | [Single category](../../configs/inpformer/inpformer.py) · [Multiclass deployment](../../configs/inpformer/inpformer_author_multiclass_deploy.py) |
| [GeneralAD](../../configs/generalad/README.md) | `generalad` | [Training](../../configs/generalad/generalad.py) · [Deployment](../../configs/generalad/generalad_author_deploy.py) |
| [L2BT](../../configs/l2bt/README.md) | `l2bt` | [MVTec AD](../../configs/l2bt/l2bt.py) · [VisA deployment](../../configs/l2bt/l2bt_author_deploy.py) |
| [FoundAD](../../configs/foundad/README.md) | `foundad` | [One shot per category](../../configs/foundad/foundad.py) |
| [CFM](../../configs/cfm/README.md) | `cfm` | [Default](../../configs/cfm/cfm.py) · [RGB + XYZ](../../configs/cfm/cfm_rgbxyz.py) |
| [AnomalyVFM](../../configs/anomalyvfm/README.md) | `anomalyvfm` | [Zero-shot inference](../../configs/anomalyvfm/anomalyvfm.py) · [Deployment](../../configs/anomalyvfm/anomalyvfm_author_deploy.py) |
| [VLM-AD](../../configs/vlmad/README.md) | `vlmad` | [Generated tokens](../../configs/vlmad/vlmad.py) · [Full sequence](../../configs/vlmad/vlmad_literal_author_deploy.py) |
