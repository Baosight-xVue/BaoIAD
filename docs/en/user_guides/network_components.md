# Export a network component

Select an encoder, teacher or decoder after restoring its weights. The example uses random weights to check the interface. Install PyTorch and OpenVINO and use a new output directory.

```python
import torch
from torch import nn
from baoiad.deploy.network_blocks import export_component, load_component

torch.set_num_threads(1)
encoder = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 4, 1),
).eval()
digest = export_component(
    encoder, (1, 3, 32, 32), "encoder-ov",
    method="example", component="encoder", format="openvino",
)
runner = load_component("encoder-ov", expected_sha256=digest, trusted=True)
image = torch.randn(1, 3, 32, 32)
with torch.inference_mode():
    expected = encoder(image)
    observed = runner(image)
    assert torch.equal(expected.contiguous().view(torch.int32),
                       observed.contiguous().view(torch.int32))
print(runner.receipt())
```

The graph schedules custom operators that run PyTorch ATen blocks. ONNX Runtime, OpenVINO, Paddle and Core ML use CPU blocks, while TensorRT uses CUDA. Ship the weights, graph, operator descriptions and runtime together. Keep the digest separately and only load trusted artifacts.

## Runtime extensions

```bash
python -m baoiad.deploy.network_blocks.build onnx local-ops --include "$ORT_INCLUDE"
python -m baoiad.deploy.network_blocks.build paddle local-ops
python -m baoiad.deploy.network_blocks.build coreml local-ops
python -m baoiad.deploy.network_blocks.build tensorrt local-ops --arch sm_80
```

Export a graph for each input shape, including a shorter final batch. During inference check the receipt for each call and verify [per-image results](verification.md) using identical inputs. Host-side preprocessing, retrieval and scoring remain part of the prediction path. The example alone does not measure accuracy or throughput.
