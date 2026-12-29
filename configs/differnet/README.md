## DifferNet

- **Paper**: [Same Same But DifferNet: Semi-Supervised Defect Detection with Normalizing Flows](https://arxiv.org/abs/2008.12577)
- **Implementation source**: [marco-rudolph/differnet](https://github.com/marco-rudolph/differnet) (`9bdf02686297a093fb206ffeba64b1c0e78182b6`)
- **Category**: Normalizing flow
- **Backbone**: AlexNet

DifferNet fits a normalizing flow to multi-scale AlexNet features of normal images.
The released image-level evaluator averages squared latent values across features and views.

Every eight epochs, the MVTec AD training loop evaluates random views of
the test split. It reports the final evaluation and saves the last checkpoint.
A benchmark epoch override moves evaluation to the requested final epoch.
Standalone testing uses 64 fixed views.

### Configurations

| Config | Description |
|--------|-------------|
| [`differnet_author_alexnet_448_mvtec.py`](differnet_author_alexnet_448_mvtec.py) | Default MVTec benchmark, author permutation and image-level evaluation |
| [`differnet_alexnet_256_mvtec_strict.py`](differnet_alexnet_256_mvtec_strict.py) | MVTec AD with PCG64 permutations for older checkpoints |
| [`differnet_alexnet_256_visa.py`](differnet_alexnet_256_visa.py) | VisA |

The author configuration builds each block with an MT19937 permutation
and checks the permutation buffers at load time. Training and evaluation
draw rotations and sample order from the same PyTorch random stream in
the main process. Use the PCG64 configuration for checkpoints built with
those permutations.

For the original 448 px AlexNet eight-block model, convert the tensor archive
written by the author's `save_weights` with
`python tools/convert_differnet_author_checkpoint.py <author_weights.pt> <bao_checkpoint.pth>`.
The converter regenerates the fixed layer permutations with the author's
per-block seeds. Load the result with `tools/test.py` and the author config.
