# Visualization

BaoIAD provides visualization tools for anomaly detection results: an automatic hook for test-time visualization and standalone scripts for generating paper-quality figures.

## ADVisualizationHook

The [`ADVisualizationHook`](../../../baoiad/visualization/ad_visualization_hook.py) automatically saves composite visualizations during the test stage. It is registered in the default runtime config ([`configs/_base_/default_runtime.py`](../../../configs/_base_/default_runtime.py)) but **disabled by default**:

```python
# configs/_base_/default_runtime.py
default_hooks = dict(
    ...
    visualization=dict(type='ADVisualizationHook', enable=False),
)
```

### Enabling Visualization

**Option 1**: Enable in your config:

```python
default_hooks = dict(
    visualization=dict(type='ADVisualizationHook', enable=True),
)
```

**Option 2**: Enable via command-line override:

```bash
python tools/test.py <config> <checkpoint> \
    --cfg-options default_hooks.visualization.enable=True
```

### Hook Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enable` | `bool` | `False` | Master switch. No-op unless `True`. |
| `interval` | `int` | `1` | Visualize every N batches. |
| `max_samples` | `int` | `0` | Maximum images to save. `0` means unlimited. |
| `show_gt` | `bool` | `True` | Include ground truth mask in the output. |
| `score_threshold` | `float` | `0.5` | Threshold for the binary prediction panel. |
| `save_dir` | `str` | `None` | Output directory. Defaults to `<work_dir>/vis/`. |

### Output Format

Each saved image is a composite PNG with four panels:

```
[Title bar: Score | GT label | ANOMALY/NORMAL judgement]
[Original] [GT Mask] [Anomaly Heatmap] [Thresholded Prediction]
[                  Jet Colorbar                           ]
```

- **Original**: The input image.
- **GT Mask**: Ground truth defect mask (red regions). Shows a "No GT" label if unavailable.
- **Anomaly Heatmap**: Jet-colormap overlay of the anomaly score map on the image, with ground truth contours outlined in blue.
- **Thresholded Prediction**: Binary prediction mask at `score_threshold`, anomaly regions in red.

Files are named by the source image filename (e.g. `000.png`) or by sequential index (`000000.png`) if the filename is unavailable.

## ADVisualizer

The [`ADVisualizer`](../../../baoiad/visualization/ad_visualizer.py) provides the rendering engine used by the hook. It can also be used directly in Python:

```python
from baoiad.visualization.ad_visualizer import ADVisualizer

vis = ADVisualizer(name='demo')

# Single sample
vis.save_result(
    'output.png',
    image,           # (H, W, 3) uint8 BGR
    anomaly_map,     # (H, W) float
    gt_mask=gt,      # (H, W) binary, optional
    pred_score=0.87,
    gt_label=1,
    threshold=0.5,
)

# Batch grid
grid = vis.draw_batch(
    images,          # list of (H, W, 3)
    anomaly_maps,    # list of (H, W)
    gt_masks=gt_masks,
    pred_scores=scores,
    max_images=8,
    ncols=4,
)
```

The visualizer uses the standard MMEngine `Visualizer` interface and stores results via the `LocalVisBackend`.

## Comparing predictions on MVTec AD

Place MVTec AD under `data/mvtec_ad` and make the Wide ResNet-50 weights available to timm.
The scripts use `cuda:0` by default and write to `outputs/visualizations/`.

| Command | Output |
| --- | --- |
| `python -m scripts.gen_vis_multi_model` | `patchcore_padim.png` compares PatchCore and PaDiM on bottle, hazelnut and tile. |
| `python -m scripts.gen_vis_real` | `patchcore.png` shows PatchCore results for the same categories. |

Each script fits the model on normal training images for each category. The panels show the input, ground truth, anomaly heatmap and predicted mask.
