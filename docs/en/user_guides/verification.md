# Verify deployed predictions

Compare one model state and one ordered input list. For a detector that exports its encoder and returns both a score and a map, run the following command. Change the component and field names to match your model.

```bash
python -m baoiad val --reference native --model exported \
  --source-manifest inputs.json --device cpu --threads 2 --batch-size 1 \
  --require-graph encoder --field pred_score --field pred_anomaly_map \
  --require-bitwise --output comparison.json
```

For tolerance checks remove `--require-bitwise`. Keep `--field` to require particular outputs. New bundles also record the fields observed during export. Strict mode requires the full numeric field set and compares the returned bytes, shapes and dtypes. This does not establish the precision of values converted inside a detector.

By default each validation batch must execute the named graphs, or all registered graphs if none are named. Use `--reload-only` exclusively to compare two native copies. Supply unique string `input_id` values or use the resolved paths. Repeated paths require `--allow-repeats` with a distinct ID for every visit. Compare `count` with `unique_inputs` and check the ordered input list against the dataset before reporting category coverage.

For batched inference, return the visit ID or image path with each prediction. BaoIAD restores input order when the keys identify each visit uniquely. If the model supplies neither, it must preserve batch order. A grouped scorer must return a separate sample object for each visit.

## AnomalyCLIP

Use a trusted FP32 source bundle. The OpenVINO example expects the 518×518 author configuration and batch size one. Keep the returned manifest digest outside the bundle. Only allow trusted host libraries and check all hashes before loading a CUDA extension.

```python
from baoiad.deploy.anomalyclip_openvino import export

approved_manifest = export("native", "clip-ir", trusted=True)
```

```python
import torch
from baoiad.deploy.anomalyclip_openvino import policy
from baoiad.deploy.bundle import DeploymentBundle

torch.set_num_threads(2)
candidate = DeploymentBundle(
    "clip-ir", device="cpu", trusted=True,
    extension_policy=policy(approved_manifest),
)
```

```python
from baoiad.deploy.bundle import DeploymentBundle

cuda_policy = {
    "format": "onnx", "device": "cuda:0",
    "manifest": approved_manifest_sha256,
    "graph": "graph/0/graph.onnx", "graph_sha256": approved_graph_sha256,
    "extensions": [(packed_library_path, packed_sha256),
                   (visual_library_path, visual_sha256)],
}
candidate = DeploymentBundle(
    "clip-onnx", device="cuda:0", trusted=True,
    extension_policy=cuda_policy,
)
```

## SAA+

Set `model.model_path` to a trusted directory with the author checkout in `source/`, compiled GroundingDINO extension in `extension/`, GroundingDINO and SAM checkpoints in `weights/` and the WRN checkpoint under `torch/hub/checkpoints/`. Set `BAOIAD_SAAPLUS_PYTHON` to the worker interpreter and `CUDA_VISIBLE_DEVICES` to one compatible GPU. The original environment checks (Python 3.9.25, CUDA 11.3 and sm80) are available through `model.pinned_runtime=True`. Other environments require a compatible extension and fresh validation. The deployment config uses `segment-anything` in the parent process to run `sam.image_encoder` over a local Unix socket. The worker keeps the remaining author pipeline. Use `model.export_encoder=False` only for native execution. Use a calibration input with nonconstant maps. Constant or nonfinite category maps are rejected. Use `model.dataset=mvtec` or `visa_public`. Provide the whole category once in the intended order. Category normalization depends on every image in that list. An optional `model.grounding_sha256` pins the expected checkpoint.

## Model assets

Use local, trusted author checkouts under `third_party/` or configure explicit paths. For AdaCLIP the default KMeans seed is 111. To match a specific recorded random stream, supply `model.historical_rng` and select its category. Validate the predictions again after any state change.

RAD, MH-PatchCore and SuperADD accept a trusted `model.scope_sha256` for a different asset manifest. The AnoVL exporter and loader both take `scope_sha256`. The Amazon PatchCore runtime accepts `model.index_manifest_sha256`. Supply digests from a trusted source independent of the bundle. A different manifest still has to match the method's file formats, architecture and category requirements.

See [Preparing local assets](https://github.com/Baosight-xVue/BaoIAD/blob/v1.2.0/docs/assets.md) for source and fitted-state manifests.
