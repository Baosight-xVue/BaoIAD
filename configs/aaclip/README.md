## AACLIP

> AACLIP: Attentive-Affinitive CLIP for Zero-Shot Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2503.06661)
- **Implementation source**: [upstream repository](https://github.com/Mwxinnn/AA-CLIP); revision: `53db195f230442aa118c246876c94ba1c76139cc`
- **Category**: Vision-Language
- **Backbone**: OpenCLIP-ViT/L-14

AACLIP learns attentive-affinitive visual and textual prompts to align CLIP features for zero-shot anomaly detection. The key innovation is the attentive affinitive module that captures both global semantic alignment and local patch-level anomaly cues through cross-attention between visual and textual features. During training, AACLIP optimizes the prompt parameters on normal images to align normal representations while separating anomalous patterns. At inference, the learned prompts are applied to CLIP to compute anomaly scores from the discrepancy between visual and textual embeddings.

### Configs

| Config | Description |
|--------|-------------|
| [`aaclip_author_deploy.py`](aaclip_author_deploy.py) | Inference with the Text5 and Image15 or Image20 checkpoints |
| [`aaclip_vitl14_336_256_mvtec.py`](aaclip_vitl14_336_256_mvtec.py) | MVTec AD |
| [`aaclip_vitl14_336_518_mvtec_strict.py`](aaclip_vitl14_336_518_mvtec_strict.py) | MVTec AD reference configuration |
| [`aaclip_vitl14_336_518_visa_32shot_stage1.py`](aaclip_vitl14_336_518_visa_32shot_stage1.py) | VisA, Stage 1, 32-shot |
| [`aaclip_vitl14_336_518_visa_32shot_stage2.py`](aaclip_vitl14_336_518_visa_32shot_stage2.py) | VisA, Stage 2, 32-shot |
| [`aaclip_vitl14_336_518_visa_fullshot_stage1.py`](aaclip_vitl14_336_518_visa_fullshot_stage1.py) | VisA, Stage 1, full-shot |
| [`aaclip_vitl14_336_518_visa_fullshot_stage2.py`](aaclip_vitl14_336_518_visa_fullshot_stage2.py) | VisA, Stage 2, full-shot |

For the 32-shot split, place the sample list at `data/visa/metadata/visa_32shot_seed111.jsonl`. Use `--work-dir work_dirs/aaclip/32shot/stage1` for the first stage, or `work_dirs/aaclip/fullshot/stage1` for full-shot training. Stage 2 loads `epoch_5.pth` from that directory. Override `model.text_adapter_ckpt` to use a different file.
