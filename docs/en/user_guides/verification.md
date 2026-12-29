# Verify deployed predictions

Compare one model state and one ordered input list. For a detector that exports its encoder and returns both a score and a map, run the following command. Change the component and field names to match your model.

```bash
python -m baoiad val --reference native --model exported \
  --source-manifest inputs.json --device cpu --threads 2 --batch-size 1 \
  --require-graph encoder --field pred_score --field pred_anomaly_map \
  --require-bitwise --output comparison.json
```

Check graph calls, pair images by ID and inspect both fields. Remove `--require-bitwise` for tolerance checks. Use independent processes and the same seeds when a method retains state. Keep repeated visits separate from the number of unique images.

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

Set `model.model_path` to a trusted directory with the author checkout in `source/`, compiled GroundingDINO extension in `extension/`, GroundingDINO and SAM checkpoints in `weights/` and the WRN checkpoint under `torch/hub/checkpoints/`. Set `BAOIAD_SAAPLUS_PYTHON` to the separate Python 3.9.25 environment. Select one compatible CUDA device. Use `model.dataset=mvtec` or `visa_public`. Provide the whole category once in the intended order. Category normalization depends on every image in that list. An optional `model.grounding_sha256` pins the expected checkpoint.

## Model assets

Use local, trusted author checkouts under `third_party/` or configure explicit paths. For AdaCLIP the default KMeans seed is 111. To match a specific recorded random stream, supply `model.historical_rng` and select its category. Validate the predictions again after any state change.

RAD, MH-PatchCore and SuperADD accept a trusted `model.scope_sha256` for a different asset manifest. The AnoVL exporter and loader both take `scope_sha256`. The Amazon PatchCore runtime accepts `model.index_manifest_sha256`. Supply digests from a trusted source independent of the bundle. A different manifest still has to match the method's file formats, architecture and category requirements.
