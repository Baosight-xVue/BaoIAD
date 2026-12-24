# Add a custom method (CPU demo)

This example shows the complete BaoIAD extension path with the repository's
real MMEngine registries and standard `tools/test.py` entry point:

1. register a model with `@MODELS.register_module()`;
2. return one `ADDataSample` per image with `pred_score` and
   `pred_anomaly_map`;
3. select the model and dataset in a Python config;
4. run the standard BaoIAD test loop on CPU; and
5. write a score, anomaly-map PNG, and visualization PNG for every sample.

The bundled `ReferenceColorDetector` is deliberately small and has no learned
weights. The generated images are synthetic. Its metrics and scores are only an
interface sanity check; **they are not BaoIAD benchmark or paper results**.

## Run

From the repository root, in an environment where BaoIAD is installed:

```bash
PYTHON_BIN=python bash examples/custom_method/run_demo.sh
```

The script executes the same explicit commands you can run separately:

```bash
python examples/custom_method/make_demo_data.py
python tools/test.py examples/custom_method/demo_config.py \
  --cpu --offline --work-dir work_dirs/custom_method_demo
python examples/custom_method/verify_demo.py
```

No checkpoint, accelerator, dataset download, or network access is required.

## Outputs

The standard run writes per-sample artifacts under:

```text
work_dirs/custom_method_demo/predictions/
├── scores.json
├── anomaly_maps/widget/{good,crack}/*.png
└── visualizations/widget/{good,crack}/*.png
```

Each row in `scores.json` contains the input path, ground-truth demo label,
image-level `pred_score`, and paths to its anomaly map and three-panel
visualization. The JSON also carries `scientific_result: false` so these
synthetic outputs cannot be confused with benchmark evidence.

## Adapt this to your own algorithm

Keep the public contract used in `reference_color.py`:

```python
@MODELS.register_module()
class MyDetector(BaseADModel):
    def forward(self, inputs, data_samples=None, mode="predict"):
        # anomaly_maps: [N, H, W], image_scores: [N]
        return build_predict_results(
            data_samples=data_samples,
            img_scores=image_scores,
            score_maps=anomaly_maps,
        )
```

Then import your module through `custom_imports` and set
`model = dict(type="MyDetector", ...)` in a config. For a trained method, add
your real training config/checkpoint loading and preserve the preprocessing,
score definition, and evaluation protocol used to produce any reported result.
