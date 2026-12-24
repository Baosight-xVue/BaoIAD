## DifferNet

> Same Same But DifferNet: Unsupervised Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2008.12577)
- **Implementation source**: [upstream repository](https://github.com/marco-rudolph/differnet); revision: `9bdf02686297a093fb206ffeba64b1c0e78182b6`
- **Category**: Normalizing Flow
- **Backbone**: AlexNet

DifferNet fits a normalizing flow to multi-scale AlexNet features of normal images.
The released image-level evaluator averages squared latent values across features and views.

The strict MVTec config records a random-view Test observation every eight training
epochs, reports the final observation and saves only the final checkpoint. The
independent test entry evaluates fixed views. An explicit benchmark epoch override
reduces the training-time observations to one at the requested final epoch.

### Configs

| Config | Description |
|--------|-------------|
| [`differnet_author_alexnet_448_mvtec.py`](differnet_author_alexnet_448_mvtec.py) | Default MVTec benchmark, author permutation and image-level evaluation |
| [`differnet_alexnet_256_mvtec_strict.py`](differnet_alexnet_256_mvtec_strict.py) | Historical MVTec checkpoint configuration |
| [`differnet_alexnet_256_visa.py`](differnet_alexnet_256_visa.py) | VisA |

The author configuration uses each flow block's MT19937 permutation and
constructs the flow without a random shape probe. Its training and
random-view observer loaders share the PyTorch RNG in the main process. Use the existing configuration
to load older BaoIAD checkpoints built with PCG64 permutations. The author
configuration verifies permutation buffers when it loads a checkpoint.

For the original 448 px AlexNet eight-block model, convert the tensor archive
written by the author's `save_weights` with
`python tools/convert_differnet_author_checkpoint.py <author_weights.pt> <bao_checkpoint.pth>`.
The converter regenerates the fixed layer permutations with the author's
per-block seeds. Load the result with `tools/test.py` and the author config.

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.9461±0.0014 | 0.7366±0.0005 | 0.2333±0.0028 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.8947 | 0.8038 | 0.8698 | 0.1077 | 0.9026 | 0.0620 | 0.2325 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 627.49 | 1.6 | 256 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Normalizing flow** family. The [implementation provenance and reproducibility record](../../docs/alignment/differnet.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **historical evidence**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->
