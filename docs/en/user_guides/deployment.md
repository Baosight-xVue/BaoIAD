# Deployment

The deployment catalog lists candidate graph boundaries for 51 methods. The paper evaluates 49 of them, excluding DFM and VLM-AD. For the Amazon PatchCore WR50 ONNX profile, see [PatchCore ONNX](patchcore_onnx.md). X2Paddle 1.6.0 needs onnx.mapping for conversion. Use ONNX 1.17.0 in a separate converter environment and set BAOIAD_PADDLE_CONVERTER_PYTHON to its absolute Python executable path.

## Unified command surface

The unified CLI is organized around five commands:

```text
baoiad capabilities   # inspect method requirements and candidate targets
baoiad export         # build a portable bundle from a config and trained state
baoiad predict        # run original transforms and method-native prediction
baoiad val            # compare native and deployed per-sample outputs
baoiad benchmark      # measure a concrete bundle on a named device/runtime
```

Use `baoiad <command> --help` as the option-level authority.  The deployment
catalog is also available without optional training packages:

```python
from baoiad.deploy.catalog import get_capabilities

all_methods = get_capabilities()          # list of 51 JSON-safe records
patchcore = get_capabilities("patchcore") # one record by slug or display name
```

Each record includes `model_types`, the exact registered `cfg.model.type`
identity accepted for that method, and `graph_components`, candidate
`nn.Module.get_submodule()` paths taken from the detector implementation.
Export refuses a method/config identity mismatch.  An empty component list is
intentional for native-only methods such as VLM-AD, where no tensor subgraph
preserves the published output contract.

This page defines the architecture and claim boundaries.  It does not publish
throughput, latency, parity, or hardware-support numbers without a receipt from
an actual validation run.

## What an export bundle contains

A deployable anomaly detector is more than neural-network weights.  A BaoIAD
bundle may contain:

- the source config identity and checkpoint metadata;
- one or more converted graph files;
- the original resize, crop, normalization, and sample-packing contract;
- fitted non-gradient state such as memory banks, PCA bases, Gaussian
  statistics, centroids, support embeddings, or score quantiles;
- prompts, class names, tokenization assets, and source-bound adapter state for
  vision-language methods;
- a manifest describing input/output fields and the native scoring wrapper;
- validation receipts, when validation has actually run on a named backend and
  device.

`predict` executes the original transform and output contract.  Conversion is
not allowed to substitute generic ImageNet preprocessing or an approximate
score reduction.

## Deployment strategies

The catalog assigns each method a strategy based on its implemented detector
architecture.

| Strategy | Meaning | Typical methods |
|---|---|---|
| `full_graph_candidate` | Backbone, learned head, and tensor scoring are candidates for one graph. | RD, DRAEM, FastFlow, STFPM |
| `mixed_graph_native_scoring` | Neural feature extraction can be converted, while original fitted/statistical scoring remains native. | PatchCore, PaDiM, DFM, FRE-PCA, RAD |
| `staged_graphs_native_orchestration` | Multiple graph candidates are coordinated by BaoIAD's original runtime logic. | AA-CLIP, AnomalyCLIP, CFM |
| `native_only` | The general tensor-export path would change the method contract; retain the original runtime. | MuSc, AnoVL, SAA+, VLM-AD |

`native_only` is explicit, not a failed or hidden export.  It is used where a
static per-image graph cannot preserve the implementation's defining behavior:

- **MuSc** performs transductive scoring over a category-level unlabeled test
  group.
- **AnoVL** runs gradient-based test-time adaptation for each prediction.
- **SAA+** orchestrates GroundingDINO, SAM, saliency features, prompts, boxes,
  masks, and Python-side selection.
- **VLM-AD** runs a multimodal generator and response parser and returns a
  binary label plus explanation rather than a numeric anomaly score/map.

## Execution requirements

Each catalog record exposes one or more requirements:

| Requirement | Contract |
|---|---|
| `single` | A prediction can be evaluated for one sample at a time. |
| `fit_state` | Normal/support data must first produce fitted state which is bundled with the export. |
| `transductive_group` | Prediction semantics require a stable group of test samples. |
| `test_time_gradients` | Inference requires autograd and optimizer steps. |
| `rgbxyz` | Input is paired organized RGB and XYZ data, not an RGB image alone. |
| `vlm` | Text/prompt/tokenizer or multimodal-generator assets are part of the method contract. |

These requirements prevent a convenient but scientifically different runtime
from being presented under the original method name.

## Candidate targets versus validated targets

The catalog can list candidates such as native PyTorch, `torch.export`, ONNX
Runtime, OpenVINO, TensorRT, and Core ML.  Candidate status means only that the
method has a proposed graph boundary.  It does **not** mean:

- the graph exported successfully;
- all required operators lowered on that runtime;
- the target device loaded the artifact;
- per-sample score and map outputs matched native BaoIAD;
- measured speed or memory is available.

A backend becomes validated only after `val` records a receipt binding the
method, config, checkpoint/state hashes, data cohort, transforms, backend,
device, output fields, tolerances, and per-sample comparison.  Benchmark
measurements remain explicitly unverified until they are bound to that same
validated identity.

## Validation levels

Validation is field-aware rather than a single success flag:

1. **Load** — bundle manifest and state hashes resolve.
2. **Shape** — required input and output fields have the expected structure.
3. **Numerical parity** — native and deployed outputs are compared sample by
   sample for every field the original method publishes.
4. **Task parity** — metrics are recomputed from the compared outputs on a
   frozen cohort; Test data is not used to tune export options or thresholds.
5. **Hardware receipt** — runtime and physical-device metadata are attached to
   the preceding checks.

Image scores and pixel maps are checked separately.  Classification-only or
map-only methods retain that narrower native output contract; a missing native
field is documented instead of fabricated.

## Benchmark scope

`benchmark` is a deployment benchmark, not a replacement for the research
benchmark runner.  It can measure any concrete bundle on a named runtime and
device, which is useful during bring-up.  That output is a measurement, not a
verified hardware result.  A publishable hardware result additionally binds
the measurement to a successful parity receipt for the same bundle identity.
Reports should include warm-up policy, batch size, input shape, precision,
sample count, latency distribution, throughput, peak memory, and the parity
receipt when one exists.  BaoIAD does not infer hardware support or performance
from an export file's existence.

## Choosing a target

Start with `capabilities` and preserve the strategy selected for the method.
For tensor-forward methods, try a full graph.  For memory/statistical methods,
convert the neural feature extractor and package the exact fitted scoring
state.  For staged vision-language or RGBXYZ methods, convert components only
when the native orchestration and input contract remain intact.  For native-only
methods, deploy the native runtime and validate that runtime directly.


## Commands with user-trained state

Use a compatible original resolved config and its checkpoint. A checkpoint from
another architecture or source version is rejected rather than partially loaded.
The sample used to trace a component should be a normal training/calibration image.

```bash
python -m baoiad export --method patchcore --config /runs/fit/config.py --checkpoint /runs/fit/last.pth --output /deploy/native
python -m baoiad export --method patchcore --config /runs/fit/config.py --checkpoint /runs/fit/last.pth --sample /data/train/good/000.png --format onnx --output /deploy/onnx
python -m baoiad val --model /deploy/onnx --reference /deploy/native --source /data/qualification --output /reports/onnx-parity.json
python -m baoiad benchmark --model /deploy/onnx --source /data/qualification --warmup 3 --runs 30 --output /reports/onnx-timing.json
python -m baoiad predict --model /deploy/onnx --source /data/inputs --output /predictions/run1
```

For a fixed-batch deployment graph, set `--batch-size` to the deployed batch
size and `--reference-batch-size` to the original evaluation batch size. The
parity report records both values and compares outputs for the same samples.

`--trusted-checkpoint` is an explicit option for trusted legacy pickle files.
An asset unavailable at its source path can be supplied as
`--asset /original/model/path=/local/model/path`; files and directory trees are
copied into the bundle and hashed. Constructor-required assets must be available
before the strict checkpoint restoration. Optional upstream source packages
remain runtime dependencies; the bundle does not embed the Python environment.

| Backend | Extra | `--device` | Native scoring |
|---|---|---|---|
| PyTorch | base dependencies | `cpu`, `cuda:N` | same device |
| ONNX Runtime CPU | `export-onnx` | `cpu` | CPU |
| ONNX Runtime CUDA | `export-onnx-cuda` | `cuda:N` | CUDA |
| TensorRT CUDA 12 | `export-tensorrt` | `cuda:N` | CUDA |
| OpenVINO | `export-openvino` | `cpu`, `openvino:GPU`, `openvino:NPU` | CPU |
| Core ML | `export-coreml` | `cpu`, `cpu_and_gpu`, `cpu_and_ne`, `all` | CPU |
| Apple Core AI | `export-coreai` | `cpu`, `all` | CPU |
| TorchScript | PyTorch | `cpu` or `cuda:N` | Same device as scoring |
| PaddlePaddle | Paddle Inference and X2Paddle | `cpu` | CPU |

Install CPU and CUDA ONNX Runtime in separate environments because both provide
the `onnxruntime` import. TensorRT requires a matching NVIDIA driver and CUDA
runtime; build the engine on its target device. Core ML execution requires macOS.
Core ML compute units express permitted execution units, not proof that every
operator ran on the Neural Engine. OpenVINO devices must exist on the target host.

Paddle graph export uses `--format paddle` with fixed batch, FP32 and CPU.
The runtime needs `paddlepaddle`. Conversion also needs X2Paddle and a
compatible ONNX version. When those dependencies live in a separate
environment, set `BAOIAD_PADDLE_CONVERTER_PYTHON` to that environment's
absolute Python executable. The bundle records the Paddle program and
parameters, the ONNX conversion input and the output order. Run `val` on
the intended cohort before deploying the bundle.

Use `--format coreai` to export fixed-shape FP32 component graphs as
`.aimodel` assets. Conversion needs `coreai-torch` on Python 3.11 or later.
Set `BAOIAD_COREAI_CONVERTER_PYTHON` to an isolated converter executable when
the BaoIAD environment uses a different interpreter. The converter consumes a
temporary PyTorch export from the same PyTorch release and records its SDK
versions in the bundle. Run `predict`, `val`, and `benchmark` on Apple Silicon
with macOS 27 or later and `USE_OS_COREAI=1`. The `cpu` mode restricts
specialization to CPU and `all` uses the OS runtime's default specialization.
An asset built on Linux still needs target-device validation.

The exporter captures eligible catalog neural stages through one original
prediction and exports each stage separately. Tensor lists/dictionaries are
transported without changing values; unsupported or unexercised boundaries are
listed in `native_remaining_components`. `--component teacher,student` explicitly
filters declared stages. The metadata records mixed execution as
`network_backend_with_native_scoring`; a catalog `full_graph_candidate` is a
conversion opportunity, not proof that all native scoring is a standalone graph. INT8 is rejected until a calibration contract exists. NCNN and RKNN
are not implemented by this adapter.

Fixed-shape adaptive average pooling that performs exact integer upsampling is
lowered to spatial repetition on the **export copy** only. This makes, for
example, the PatchCore neck's `14x14 -> 28x28` boundary exportable without changing
the original model. `operator_lowerings` records each observed shape and
`fixed_spatial_shape_contract` records its restriction. Dynamic batch does not
enable dynamic spatial shapes. Other pooling shapes retain the original operator
and may still fail conversion; a failed conversion is not silently omitted.

## Interpreting timing and validation

The timing report distinguishes component runtime round-trip from the complete
source-to-prediction call. It records warmup/repeat counts, batch size, source
identities, mean/P50/P95 latency, amortized latency per image, throughput, bundle
size, process lifetime RSS peak and, where applicable, PyTorch allocator peak.
The latter excludes allocations made by external runtime libraries. Filesystem
cache and concurrent workloads are uncontrolled; shared-server smoke timings do
not qualify as publication latency results. For native components, synchronization
hooks add overhead and are disclosed in the report. Export/build time is a
separate measurement.

`val` compares all native `pred_*` fields in the same sample order. Exact equality
requires matching shapes, dtypes and values. Tolerance matching is reported
separately. A caller-supplied fixed threshold additionally reports alarm flips;
a flip fails the CLI validation even when scores lie within numeric tolerance.
The command does not select thresholds or checkpoints and does not compute
research dataset AUROC. Timing alone is `measurement_only`; bind a successful
parity report and actual hardware identity before claiming verified deployment.


## Custom registration modules and structured inputs

A resolved training config can reference a standalone Python registration file
in addition to installed packages. Declare each such file explicitly, for example
`--module fastflow_artifacts=/source/fastflow_artifacts.py`. BaoIAD snapshots it
with its hash and activates the same module when the bundle is reopened. The
single-file format does not vendor an entire dependency environment. A same-named
module with different already-loaded source is rejected; use separate processes
for incompatible versions.

For paired RGB/XYZ data, use `--source-manifest inputs.json` instead of `--source`.
The JSON contains one record or a list, for example
`[{"img_path":"rgb/000.png","xyz_path":"xyz/000.npy","cls_name":"bagel"}]`.
Paths are relative to that manifest. Use `--sample-manifest` for a structured
normal training/calibration export input. Original paired preprocessing and
validity checks still run.

`--threads 2` applies the same CPU thread budget to native PyTorch, ORT and
OpenVINO CPU. Runtime options are written into reports. FP32 CUDA inference
explicitly disables TF32 in the native reference and ORT; the native flags are
restored when the prediction returns. TensorRT FP32 export also clears TF32.
This arithmetic policy is separate from stored weight dtype and is recorded in
the bundle. A changed arithmetic policy requires a fresh comparison receipt.


## Related guides

- [Check scores, anomaly maps and graph calls](verification.md)
- [Export a network component](network_components.md)
- [Results by method and format](../../../results/deployment.csv)
