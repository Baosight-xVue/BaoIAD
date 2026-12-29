## VLM-AD

- **Adapter**: [Anomalib VLM-AD](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/vlm_ad) · [Setup](../../docs/adapters.md)
- **Model**: [LLaVA-NeXT](https://llava-vl.github.io/blog/2024-01-30-llava-next/) with Vicuna-7B

VLM-AD is Anomalib's prompt for visual anomaly classification. The model
answers `YES` for an anomaly or `NO` for a normal image, then explains its
decision. The default config queries one image at a time without training
or reference images. It returns a label and text only.

For local CUDA inference, install `.[adapters,local-vlm]` and place the
[model snapshot](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/tree/c916e6cdcd760b4cecd1dd4907f84ac649f93b23)
under `assets/hf/llava-hf/llava-v1.6-vicuna-7b-hf/<revision>/` inside
`BAOIAD_ARTIFACT_ROOT` (default `./artifacts`). Use the revision in `vlmad.py`.

### Configurations

| Config | Description |
|--------|-------------|
| [`vlmad.py`](vlmad.py) | Read only the generated reply. Reject replies that do not start with `YES` or `NO`. |
| [`vlmad_literal_author_deploy.py`](vlmad_literal_author_deploy.py) | Reproduce Anomalib's Hugging Face behavior. The label is positive only if the full decoded text, including the prompt, starts with `Y`. |

Full-sequence deployment requires Transformers 4.48.3. Set
`model.model_path` to the snapshot directory and `model.model_binding` to
the JSON manifest with the model name, revision, Anomalib commit, prompts,
Transformers version and SHA-256 hashes of the 14 model files.
