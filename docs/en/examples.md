# CPU examples

Both examples generate their own images and run without pretrained weights. After [installation](get_started.md), run the commands from the repository root.

## Train and export GANomaly

```bash
python examples/ganomaly/quick_demo.py
```

The [demo](../../examples/ganomaly/README.md) trains on four normal images and reloads the checkpoint. Open `torchscript-parity.json` in the new run directory under `work_dirs/ganomaly_demo/` to check scores and maps for both test images. The [notebook](../../examples/ganomaly/ganomaly_cpu.ipynb) lets you inspect individual pixels.

## Register a detector

```bash
PYTHON_BIN=python bash examples/custom_method/run_demo.sh
```

The [color detector](../../examples/custom_method/reference_color.py) returns an image score and a pixel map for each input. The script runs `tools/test.py` and checks all four outputs. To try your own detector, follow the [registration and configuration steps](../../examples/custom_method/README.md).
