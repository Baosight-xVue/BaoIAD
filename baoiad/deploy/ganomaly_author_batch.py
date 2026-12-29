"""Training-statistics GANomaly generator graph and explicit BN state updates."""

from __future__ import annotations

import copy
from hashlib import sha256

from PIL import Image
import torch
from torch import Tensor, nn
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from baoiad.models.detectors.ganomaly import GanomalyDetector, Generator, _pad_nextpow2
from baoiad.models.predict_utils import build_predict_results
from baoiad.registry import MODELS, TRANSFORMS


BatchMoments = tuple[Tensor, Tensor]
_ENCODER_BLOCKS = ("input_layers", "extra_layers", "pyramid_features", "final_conv_layer")
_DECODER_BLOCKS = ("latent_input", "inverse_pyramid", "extra_layers", "final_layers")


@TRANSFORMS.register_module()
class GanomalyAuthorBatchInput:
    """Restore the original grayscale or RGB preprocessing from bound raw pixels."""

    def __init__(self, dataset: str) -> None:
        profiles = {
            "mnist": ("L", (0.1307,), (0.3081,)),
            "cifar10": ("RGB", (0.5,) * 3, (0.5,) * 3),
        }
        self.mode, mean, std = profiles[dataset]
        self.pipeline = Compose([Resize(32), ToTensor(), Normalize(mean, std)])

    def __call__(self, row):
        with Image.open(row["img_path"]) as image:
            if image.mode != self.mode:
                raise ValueError(f"GANomaly requires a lossless {self.mode} raster.")
            row["ori_shape"] = (image.height, image.width)
            tensor = self.pipeline(image).contiguous()
        expected = row.get("input_sha256")
        if expected and sha256(tensor.numpy().tobytes()).hexdigest() != expected:
            raise ValueError(f"GANomaly preprocessed input identity differs for {row['img_path']}.")
        row["img"] = tensor
        row["img_shape"] = tuple(tensor.shape[-2:])
        return row


class _BatchNormMoments(nn.Module):
    """Use batch statistics irrespective of the graph exporter's eval mode."""

    def __init__(self, norm: nn.BatchNorm2d, native_kernel: bool) -> None:
        super().__init__()
        if not norm.track_running_stats:
            raise ValueError("Author GANomaly requires tracked batch normalization state")
        self.weight = norm.weight
        self.bias = norm.bias
        self.eps = norm.eps
        self.channels = norm.num_features
        self.native_kernel = native_kernel

    def forward(self, value: Tensor) -> tuple[Tensor, BatchMoments]:
        if self.native_kernel:
            # Fresh buffers with momentum=1 expose the batch's exact native
            # mean and unbiased variance without mutating the frozen model.
            mean = value.new_zeros((self.channels,))
            variance = value.new_zeros((self.channels,))
            output = torch.nn.functional.batch_norm(
                value, mean, variance, self.weight, self.bias,
                training=True, momentum=1.0, eps=self.eps,
            )
            return output, (mean, variance)

        mean = value.mean(dim=(0, 2, 3), keepdim=True)
        centered = value - mean
        variance = centered.square().mean(dim=(0, 2, 3), keepdim=True)
        output = centered * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            output = output * self.weight.reshape(1, -1, 1, 1)
        if self.bias is not None:
            output = output + self.bias.reshape(1, -1, 1, 1)

        # The normalized activation uses population variance. The running
        # variance update instead consumes the unbiased estimate.
        count = value.shape[0] * value.shape[2] * value.shape[3]
        unbiased = variance.reshape(-1) * (count / (count - 1))
        return output, (mean.reshape(-1), unbiased)


class _AuthorStage(nn.Module):
    """Reuse the native stage's layers in its original execution order."""

    def __init__(
        self, stage: nn.Module, name: str, block_names: tuple[str, ...], native_kernel: bool,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        paths = []
        for block_name in block_names:
            block = getattr(stage, block_name)
            if block is None:
                continue
            path = f"{name}.{block_name}"
            layers = (
                [(f"{path}.{key}", layer) for key, layer in block.named_children()]
                if isinstance(block, nn.Sequential)
                else [(path, block)]
            )
            for layer_path, layer in layers:
                if type(layer) is nn.BatchNorm2d:
                    paths.append(layer_path)
                    layer = _BatchNormMoments(layer, native_kernel)
                self.layers.append(layer)
        self.batch_norm_paths = tuple(paths)

    def forward(self, value: Tensor) -> tuple[Tensor, list[BatchMoments]]:
        moments = []
        for layer in self.layers:
            if isinstance(layer, _BatchNormMoments):
                value, observed = layer(value)
                moments.append(observed)
            else:
                value = layer(value)
        return value, moments


class GanomalyAuthorBatch(nn.Module):
    """Expose the original generator outputs plus per-layer BN batch moments.

    The graph consumes one exact author batch of already-preprocessed images.
    Its training-statistics math assumes FP32 and at least two observations
    per normalization channel. The caller keeps the accepted grouping and
    chooses the graph for the actual batch size, including a short tail.
    """

    def __init__(self, generator: Generator, *, native_kernel: bool = False) -> None:
        super().__init__()
        if type(generator) is not Generator:
            raise TypeError("Expected a native BaoIAD GANomaly Generator")
        source_paths = tuple(
            name for name, layer in generator.named_modules()
            if isinstance(layer, nn.BatchNorm2d)
        )
        frozen = copy.deepcopy(generator).eval()
        self.encoder1 = _AuthorStage(frozen.encoder1, "encoder1", _ENCODER_BLOCKS, native_kernel)
        self.decoder = _AuthorStage(frozen.decoder, "decoder", _DECODER_BLOCKS, native_kernel)
        self.encoder2 = _AuthorStage(frozen.encoder2, "encoder2", _ENCODER_BLOCKS, native_kernel)
        self.batch_norm_paths = (
            self.encoder1.batch_norm_paths + self.decoder.batch_norm_paths
            + self.encoder2.batch_norm_paths
        )
        if not self.batch_norm_paths or self.batch_norm_paths != source_paths:
            raise ValueError("Unexpected GANomaly generator batch normalization layout")

    def forward(
        self, images: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[BatchMoments, ...]]:
        latent_input, input_moments = self.encoder1(images)
        generated, decoder_moments = self.decoder(latent_input)
        latent_reconstruction, reconstruction_moments = self.encoder2(generated)
        moments = tuple(input_moments + decoder_moments + reconstruction_moments)
        return generated, latent_input, latent_reconstruction, moments


@torch.no_grad()
def next_author_running_buffers(
    generator: Generator,
    batch_norm_paths: tuple[str, ...],
    moments: tuple[BatchMoments, ...],
) -> dict[str, Tensor]:
    """Return the next BN buffers for the host to commit after a batch.

    The independently loaded host generator supplies the prior state. It is
    intact when this function returns, so the caller can commit an entire
    validated transition before processing the next batch.
    """
    paths = tuple(
        name for name, layer in generator.named_modules()
        if type(layer) is nn.BatchNorm2d and layer.track_running_stats
    )
    if not paths or paths != batch_norm_paths or len(paths) != len(moments):
        raise ValueError("Batch moments do not match the GANomaly generator layout")

    next_buffers = {}
    for path, (mean, variance) in zip(paths, moments, strict=True):
        norm = generator.get_submodule(path)
        old_mean = norm.running_mean
        old_variance = norm.running_var
        if mean.shape != old_mean.shape or variance.shape != old_variance.shape:
            raise ValueError(f"Unexpected batch-moment shape for {path}")
        count = norm.num_batches_tracked + 1
        factor = norm.momentum if norm.momentum is not None else 1.0 / count.item()
        next_buffers[f"{path}.running_mean"] = (
            factor * mean.to(old_mean) + (1.0 - factor) * old_mean
        )
        next_buffers[f"{path}.running_var"] = (
            factor * variance.to(old_variance) + (1.0 - factor) * old_variance
        )
        next_buffers[f"{path}.num_batches_tracked"] = count
    return next_buffers


@MODELS.register_module()
class GanomalyAuthorDeployDetector(GanomalyDetector):
    """Preserve author batch statistics and cohort scores in the bundle CLI."""

    requires_full_test_postprocess = True

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if not self.author_batchnorm_eval:
            raise ValueError("Author batch deployment requires training-statistics BatchNorm.")
        self.author_batch_graph = None
        self._deployment_pending = []

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.author_batch_graph = None
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.author_batch_graph = GanomalyAuthorBatch(self.generator, native_kernel=True)
        self._author_batch_norm_paths = self.author_batch_graph.batch_norm_paths
        return result

    @torch.no_grad()
    def forward(self, inputs, data_samples=None, mode="predict"):
        if mode != "predict" or self.training or self.author_batch_graph is None:
            raise ValueError("Author deployment requires a restored detector in evaluation mode.")
        inputs = self._prepare_inputs(inputs)
        _, latent_in, latent_out, moments = self.author_batch_graph(_pad_nextpow2(inputs))
        updates = next_author_running_buffers(self.generator, self._author_batch_norm_paths, moments)
        buffers = dict(self.generator.named_buffers())
        for name, value in updates.items():
            buffers[name].copy_(value)
        scores = (latent_in - latent_out).pow(2).mean(dim=1).reshape(-1)
        empty_maps = scores.new_zeros((len(scores), 1, *inputs.shape[-2:]))
        samples = build_predict_results(data_samples, scores, empty_maps)
        self._deployment_pending.append((samples, scores.detach()))
        return samples

    @torch.no_grad()
    def score_all(self):
        pending, self._deployment_pending = self._deployment_pending, []
        if not pending:
            raise ValueError("GANomaly requires a complete score cohort.")
        scores = torch.cat([batch_scores for _, batch_scores in pending])
        if scores.numel() == 1:
            # A single-image calibration capture has only a raw score.
            return
        low, high = scores.amin(), scores.amax()
        # A degenerate group does not provide a meaningful calibrated score.
        if not bool(high > low):
            raise ValueError("GANomaly cohort min–max requires nonconstant scores.")
        for sample, score in zip(
            (sample for samples, _ in pending for sample in samples),
            (scores - low) / (high - low),
            strict=True,
        ):
            sample.pred_normalized_score = float(score)
