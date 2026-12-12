# GANomaly on CPU

From the repository root, run

```bash
python examples/ganomaly/quick_demo.py
```

The demo generates four normal training images and two test images. It trains GANomaly for two updates, reloads the checkpoint, exports native PyTorch and TorchScript bundles, then compares their predictions on CPU. No dataset or pretrained weights are required.

Each run creates a directory under `work_dirs/ganomaly_demo/`. Use `--output-root` to change the parent directory.

| Output | What to check |
| --- | --- |
| `train/epoch_1.pth` | Checkpoint used for both exports |
| `native-bundle/` and `torchscript-bundle/` | Reloadable models |
| `torchscript-parity.json` | Both images should pass at `atol=1e-6` and `rtol=1e-5` |
| `intentional-negative-parity.json` | The checker should reject a score increased by 0.1 in memory |

Open the [notebook](ganomaly_cpu.ipynb) to plot the predicted anomaly maps and adjust the comparison tolerances. The notebook runs the demo in a new directory.
