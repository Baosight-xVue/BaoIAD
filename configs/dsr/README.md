## DSR

- **Paper**: [DSR -- A dual subspace re-projection network for surface anomaly detection](https://arxiv.org/abs/2208.01521)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Reconstruction
- **Backbone**: Two-scale vector-quantized autoencoder

DSR reconstructs images from quantized features at two resolutions. The segmentation
network produces a coarse probability map, which a second network refines for
localization. The image score comes from the peak of the smoothed coarse map.

### Configurations

| Config | Description |
|--------|-------------|
| [`dsr_256_mvtec_strict.py`](dsr_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`dsr_256_visa.py`](dsr_256_visa.py) | VisA |

The [author-release config](dsr_author_release_mvtec.py) evaluates the original
six released components. It uses OpenCV BGR input, the coarse 21×21 pooled
image score, and the center 224×224 crop of the refined map. Use author source
revision `672bfb81434fd2a6c5ef00db858cef8834c54f28` on `PYTHONPATH` and extract
the original checkpoint archive before conversion. Run these commands from
the BaoIAD checkout.

```sh
export PYTHONPATH="/path/to/DSR_anomaly_detection:$PWD:${PYTHONPATH}"
python tools/convert_dsr_author_release.py /path/to/checkpoints bottle bottle-release.pth
python tools/test.py configs/dsr/dsr_author_release_mvtec.py bottle-release.pth \
  --cfg-options test_dataloader.dataset.data_root=/path/to/mvtec_ad
```

Use matching category weights and `test_dataloader.dataset.cls_names` when
evaluating a different category. On CUDA this config uses deterministic cuDNN
with convolution TF32 enabled and requires matmul TF32 to be disabled.
