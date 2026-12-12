# Model Zoo

Select a method to find its paper, implementation source and configurations. For export options, see the [deployment guide](user_guides/deployment.md).

| **Self-supervised synthesis** | **Reconstruction / ViT** | **Discriminative** |
| --- | --- | --- |
| [GLASS](../../configs/glass/README.md) (ECCV'2024)<br>[DRAEM](../../configs/draem/README.md) (ICCV'2021)<br>[DSR](../../configs/dsr/README.md) (ECCV'2022)<br>[CutPaste](../../configs/cutpaste/README.md) (CVPR'2021)<br>[NSA](../../configs/nsa/README.md) (ECCV'2022) | [Dinomaly](../../configs/dinomaly/README.md) (CVPR'2025)<br>[ViTAD](../../configs/vitad/README.md) (AAAI'2024)<br>[MemSeg](../../configs/memseg/README.md) (EAAI'2023)<br>[UniAD](../../configs/uniad/README.md) (NeurIPS'2022)<br>[GANomaly](../../configs/ganomaly/README.md) (ACCV'2018)<br>[INP-Former](../../configs/inpformer/README.md) (CVPR'2025) | [SimpleNet](../../configs/simplenet/README.md) (CVPR'2023)<br>[SuperSimpleNet](../../configs/supersimplenet/README.md) (ICPR'2024)<br>[CFA](../../configs/cfa/README.md) (IEEE Access'2022)<br>[GeneralAD](../../configs/generalad/README.md) (ECCV'2024) |

| **Knowledge distillation** | **Hybrid / multimodal** | **Normalizing flow** |
| --- | --- | --- |
| [RD++](../../configs/rdpp/README.md) (CVPR'2023)<br>[AST](../../configs/ast/README.md) (WACV'2023)<br>[RD](../../configs/rd/README.md) (CVPR'2022)<br>[EfficientAD](../../configs/efficientad/README.md) (WACV'2024)<br>[DeSTSeg](../../configs/destseg/README.md) (CVPR'2023)<br>[L2BT](../../configs/l2bt/README.md) (IEEE Access'2025)<br>[STFPM](../../configs/stfpm/README.md) (BMVC'2021) | [UniNet](../../configs/uninet/README.md) (CVPR'2025)<br>[CFM](../../configs/cfm/README.md) (CVPR'2024) | [U-Flow](../../configs/uflow/README.md) (JMIV'2024)<br>[CFlow](../../configs/cflow/README.md) (WACV'2022)<br>[DifferNet](../../configs/differnet/README.md) (WACV'2021)<br>[FastFlow](../../configs/fastflow/README.md) (arXiv'2021)<br>[PyramidFlow](../../configs/pyramidflow/README.md) (CVPR'2023)<br>[CSFlow](../../configs/csflow/README.md) (WACV'2022)<br>[PatchFlow](../../configs/patchflow/README.md) (arXiv'2026) |

| **Feature-memory / density** | **Vision-language / foundation** | **Few-shot / registration** |
| --- | --- | --- |
| [PatchCore](../../configs/patchcore/README.md) (CVPR'2022)<br>[PaDiM](../../configs/padim/README.md) (ICPR'2021)<br>[DFM](../../configs/dfm/README.md) (ICPR'2021)<br>[DFKDE](../../configs/dfkde/README.md) (Anomalib / ICIP'2022)<br>[FRE-PCA](../../configs/fre/README.md) (BMVC'2023)<br>[MH-PatchCore](../../configs/mhpatchcore/README.md) (arXiv'2026)<br>[RAD](../../configs/rad/README.md) (ICML'2026)<br>[SuperADD](../../configs/superadd/README.md) (VAND Challenge'2026) | [MuSc](../../configs/musc/README.md) (ICLR'2024)<br>[AA-CLIP](../../configs/aaclip/README.md) (CVPR'2025)<br>[AnoVL](../../configs/anovl/README.md) (arXiv'2023)<br>[AnomalyCLIP](../../configs/anomalyclip/README.md) (ICLR'2024)<br>[WinCLIP](../../configs/winclip/README.md) (CVPR'2023)<br>[AdaCLIP](../../configs/adaclip/README.md) (ECCV'2024)<br>[SAA+](../../configs/saaplus/README.md) (arXiv'2023)<br>[AnomalyVFM](../../configs/anomalyvfm/README.md) (CVPR'2026)<br>[VLM-AD](../../configs/vlmad/README.md) (Anomalib) | [AnomalyDINO](../../configs/anomalydino/README.md) (WACV'2025)<br>[RegAD](../../configs/regad/README.md) (ECCV'2022)<br>[FoundAD](../../configs/foundad/README.md) (ICLR'2026) |

See [installation](get_started.md) and [benchmarking](user_guides/benchmark.md) for dependencies and data requirements.

## Benchmark configurations

Use the name in the first column with `--methods`. To override the default, pass a file with `--config`. See [method requirements](user_guides/method_caveats.md) for dependencies and special training scripts.

| Method | Default configuration | VisA |
| --- | --- | --- |
| `aaclip` | [`aaclip_vitl14_336_518_mvtec_strict.py`](../../configs/aaclip/aaclip_vitl14_336_518_mvtec_strict.py) | [VisA](../../configs/aaclip/aaclip_vitl14_336_518_visa_32shot_stage1.py) |
| `adaclip` | [`adaclip_vitl14_336_518_mvtec_strict.py`](../../configs/adaclip/adaclip_vitl14_336_518_mvtec_strict.py) | [VisA](../../configs/adaclip/adaclip_vitl14_336_518_visa.py) |
| `anomalyclip` | [`anomalyclip_vitl14_336_518_mvtec_strict.py`](../../configs/anomalyclip/anomalyclip_vitl14_336_518_mvtec_strict.py) | [VisA](../../configs/anomalyclip/anomalyclip_vitl14_336_518_visa.py) |
| `anomalydino` | [`anomalydino_vitb14_448_mvtec_strict.py`](../../configs/anomalydino/anomalydino_vitb14_448_mvtec_strict.py) | [VisA](../../configs/anomalydino/anomalydino_vitb14_448_visa.py) |
| `anomalyvfm` | [`anomalyvfm.py`](../../configs/anomalyvfm/anomalyvfm.py) | — |
| `anovl` | [`anovl_vitb16plus_240_mvtec_strict.py`](../../configs/anovl/anovl_vitb16plus_240_mvtec_strict.py) | [VisA](../../configs/anovl/anovl_vitb16plus_240_visa.py) |
| `ast` | [`ast_effnet_b5_768_mvtec_strict.py`](../../configs/ast/ast_effnet_b5_768_mvtec_strict.py) | [VisA](../../configs/ast/ast_effnet_b5_768_visa.py) |
| `cfa` | [`cfa_256_mvtec_strict.py`](../../configs/cfa/cfa_256_mvtec_strict.py) | [VisA](../../configs/cfa/cfa_256_visa.py) |
| `cflow` | [`cflow_mvtec_strict.py`](../../configs/cflow/cflow_mvtec_strict.py) | [VisA](../../configs/cflow/cflow_visa.py) |
| `cfm` | [`cfm_rgbxyz.py`](../../configs/cfm/cfm_rgbxyz.py) | — |
| `csflow` | [`csflow.py`](../../configs/csflow/csflow.py) | — |
| `cutpaste` | [`cutpaste_rn18_256_mvtec_strict.py`](../../configs/cutpaste/cutpaste_rn18_256_mvtec_strict.py) | [VisA](../../configs/cutpaste/cutpaste_rn18_256_visa.py) |
| `destseg` | [`destseg_rn18_256_mvtec_strict.py`](../../configs/destseg/destseg_rn18_256_mvtec_strict.py) | [VisA](../../configs/destseg/destseg_rn18_256_visa.py) |
| `dfkde` | [`dfkde_256_mvtec_community.py`](../../configs/dfkde/dfkde_256_mvtec_community.py) | [VisA](../../configs/dfkde/dfkde_256_visa.py) |
| `dfm` | [`dfm_256_mvtec_strict.py`](../../configs/dfm/dfm_256_mvtec_strict.py) | [VisA](../../configs/dfm/dfm_256_visa.py) |
| `differnet` | [`differnet_author_alexnet_448_mvtec.py`](../../configs/differnet/differnet_author_alexnet_448_mvtec.py) | [VisA](../../configs/differnet/differnet_alexnet_256_visa.py) |
| `dinomaly` | [`dinomaly_392_mvtec_strict.py`](../../configs/dinomaly/dinomaly_392_mvtec_strict.py) | [VisA](../../configs/dinomaly/dinomaly_392_visa.py) |
| `draem` | [`draem_256_mvtec_strict.py`](../../configs/draem/draem_256_mvtec_strict.py) | [VisA](../../configs/draem/draem_256_visa.py) |
| `dsr` | [`dsr_256_mvtec_strict.py`](../../configs/dsr/dsr_256_mvtec_strict.py) | [VisA](../../configs/dsr/dsr_256_visa.py) |
| `efficientad` | [`efficientad_256_mvtec_strict.py`](../../configs/efficientad/efficientad_256_mvtec_strict.py) | [VisA](../../configs/efficientad/efficientad_256_visa.py) |
| `fastflow` | [`fastflow_wrn50_256_mvtec_strict.py`](../../configs/fastflow/fastflow_wrn50_256_mvtec_strict.py) | [VisA](../../configs/fastflow/fastflow_wrn50_256_visa.py) |
| `foundad` | [`foundad.py`](../../configs/foundad/foundad.py) | — |
| `fre` | [`fre_pca.py`](../../configs/fre/fre_pca.py) | — |
| `ganomaly` | [`ganomaly_256_mvtec_strict.py`](../../configs/ganomaly/ganomaly_256_mvtec_strict.py) | [VisA](../../configs/ganomaly/ganomaly_256_visa.py) |
| `generalad` | [`generalad.py`](../../configs/generalad/generalad.py) | — |
| `glass` | [`glass_wrn50_288_mvtec_strict.py`](../../configs/glass/glass_wrn50_288_mvtec_strict.py) | [VisA](../../configs/glass/glass_wrn50_288_visa.py) |
| `inpformer` | [`inpformer.py`](../../configs/inpformer/inpformer.py) | — |
| `l2bt` | [`l2bt.py`](../../configs/l2bt/l2bt.py) | — |
| `memseg` | [`memseg_rn18_256_mvtec_strict.py`](../../configs/memseg/memseg_rn18_256_mvtec_strict.py) | [VisA](../../configs/memseg/memseg_rn18_256_visa.py) |
| `mhpatchcore` | [`mhpatchcore.py`](../../configs/mhpatchcore/mhpatchcore.py) | — |
| `musc` | [`musc_vitl14_336_518_mvtec_strict.py`](../../configs/musc/musc_vitl14_336_518_mvtec_strict.py) | [VisA](../../configs/musc/musc_vitl14_336_518_visa.py) |
| `nsa` | [`nsa_rn18_256_mvtec_strict.py`](../../configs/nsa/nsa_rn18_256_mvtec_strict.py) | [VisA](../../configs/nsa/nsa_rn18_256_visa.py) |
| `padim` | [`padim_wrn50_256_mvtec_strict.py`](../../configs/padim/padim_wrn50_256_mvtec_strict.py) | [VisA](../../configs/padim/padim_wrn50_256_visa.py) |
| `patchcore` | [`patchcore_wrn50_256_mvtec_strict.py`](../../configs/patchcore/patchcore_wrn50_256_mvtec_strict.py) | [VisA](../../configs/patchcore/patchcore_wrn50_256_visa.py) |
| `patchflow` | [`patchflow.py`](../../configs/patchflow/patchflow.py) | — |
| `pyramidflow` | [`pyramidflow_resnet18_1024_mvtec_strict.py`](../../configs/pyramidflow/pyramidflow_resnet18_1024_mvtec_strict.py) | [VisA](../../configs/pyramidflow/pyramidflow_resnet18_1024_visa.py) |
| `rad` | [`rad.py`](../../configs/rad/rad.py) | — |
| `rd` | [`rd_wrn50_256_mvtec_strict.py`](../../configs/rd/rd_wrn50_256_mvtec_strict.py) | [VisA](../../configs/rd/rd_wrn50_256_visa.py) |
| `rdpp` | [`rdpp_wrn50_256_mvtec_strict.py`](../../configs/rdpp/rdpp_wrn50_256_mvtec_strict.py) | [VisA](../../configs/rdpp/rdpp_wrn50_256_visa.py) |
| `regad` | [`regad_wrn50_256_mvtec_strict.py`](../../configs/regad/regad_wrn50_256_mvtec_strict.py) | [VisA](../../configs/regad/regad_wrn50_256_visa.py) |
| `saaplus` | [`saaplus_400_mvtec_strict.py`](../../configs/saaplus/saaplus_400_mvtec_strict.py) | [VisA](../../configs/saaplus/saaplus_400_visa.py) |
| `simplenet` | [`simplenet_wrn50_288_mvtec_strict.py`](../../configs/simplenet/simplenet_wrn50_288_mvtec_strict.py) | [VisA](../../configs/simplenet/simplenet_wrn50_288_visa.py) |
| `stfpm` | [`stfpm.py`](../../configs/stfpm/stfpm.py) | — |
| `superadd` | [`superadd.py`](../../configs/superadd/superadd.py) | — |
| `supersimplenet` | [`supersimplenet_256_mvtec_strict.py`](../../configs/supersimplenet/supersimplenet_256_mvtec_strict.py) | [VisA](../../configs/supersimplenet/supersimplenet_256_visa.py) |
| `uflow` | [`uflow_mcait_448_mvtec_strict.py`](../../configs/uflow/uflow_mcait_448_mvtec_strict.py) | [VisA](../../configs/uflow/uflow_mcait_448_visa.py) |
| `uniad` | [`uniad_wrn50_256_mvtec_strict.py`](../../configs/uniad/uniad_wrn50_256_mvtec_strict.py) | [VisA](../../configs/uniad/uniad_wrn50_256_visa.py) |
| `uninet` | [`uninet_256_mvtec_strict.py`](../../configs/uninet/uninet_256_mvtec_strict.py) | [VisA](../../configs/uninet/uninet_256_visa.py) |
| `vitad` | [`vitad_256_mvtec_strict.py`](../../configs/vitad/vitad_256_mvtec_strict.py) | [VisA](../../configs/vitad/vitad_256_visa.py) |
| `vlmad` | [`vlmad.py`](../../configs/vlmad/vlmad.py) | — |
| `winclip` | [`winclip_256_mvtec.py`](../../configs/winclip/winclip_256_mvtec.py) | [VisA](../../configs/winclip/winclip_256_visa.py) |
