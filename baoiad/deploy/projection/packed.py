"""Map a non-overlapping patch convolution or token linear map to a pointwise projection.

This is a view of the learned weights. There is no computation of the original
projection while the runtime is mounted. The original module remains in the
model so feature hooks, device placement and subsequent layers stay intact.
"""
from __future__ import annotations

import math
from typing import Callable

import torch


class PackedProjection:
    """A shape-preserving adapter for image patch or token projections."""

    def __init__(self, layer, name: str, *, layout: str, grid, output_dtype=torch.float32, reduction=0):
        if layer.training or not name or output_dtype not in (torch.float32, torch.float16):
            raise ValueError("A named eval-mode layer and a supported output dtype are required.")
        self.name, self.layer = name, layer
        self.layout, self.output_dtype = layout, output_dtype
        self.grid = tuple(map(int, grid))
        if len(self.grid) != 2 or min(self.grid) < 1:
            raise ValueError("A positive spatial grid is required.")
        if layer.weight.dtype not in (torch.float16, torch.float32):
            raise TypeError("Expected FP16 or FP32 weights.")
        w = layer.weight.detach().cpu().float()
        if layout == "tokens":
            if not isinstance(layer, torch.nn.Linear) or w.ndim != 2:
                raise TypeError("Token projection requires Linear.")
            self.patch = 1
            self.channels = layer.in_features
        elif layout in ("chw", "hwc4"):
            if (type(layer) is not torch.nn.Conv2d or layer.kernel_size != layer.stride
                    or layer.dilation != (1, 1) or layer.padding != (0, 0) or layer.groups != 1
                    or layer.kernel_size[0] != layer.kernel_size[1]):
                raise TypeError("Expected non-overlapping square patches, unit dilation and no padding.")
            self.patch = layer.kernel_size[0]
            self.channels = layer.in_channels
            if layout == "hwc4":
                if self.channels != 3:
                    raise ValueError("The aligned HWC layout is only for RGB.")
                w = torch.nn.functional.pad(w.permute(0, 2, 3, 1), (0, 1))
        else:
            raise ValueError("Unknown patch layout.")
        w = w.reshape(w.size(0), -1, 1, 1)
        # Never advance the caller's CPU or GPU random number generator.
        conv = torch.nn.Conv2d(w.size(1), w.size(0), 1, bias=layer.bias is not None, device="meta")
        conv.weight = torch.nn.Parameter(w, requires_grad=False)
        if layer.bias is not None:
            conv.bias = torch.nn.Parameter(layer.bias.detach().cpu().float(), requires_grad=False)
        if reduction not in (0, 4, 8) or (reduction and output_dtype != torch.float16):
            raise ValueError("A grouped reduction returns FP16.")
        conv._baoiad_reduction = reduction
        self.pointwise = conv.eval()
        self.selection = {name: [[w.size(1), *self.grid]]}

    def get_submodule(self, name):
        if name != self.name:
            raise ValueError(f"Unexpected component {name}.")
        return self.pointwise

    def _run(self, x):
        if x.ndim < 2 or x.shape[0] < 1 or x.requires_grad or x.dtype not in (torch.float16, torch.float32):
            raise ValueError("Invalid image patch input.")
        if not getattr(self.pointwise, "_baoiad_projection", False):
            raise RuntimeError("A target projection must be active.")
        n, (h, w) = x.size(0), self.grid
        if self.layout == "tokens":
            if list(x.shape[1:]) != [math.prod(self.grid), self.channels]:
                raise ValueError("Unexpected token dimensions.")
            matrix = x.transpose(1, 2).reshape(n, self.channels, h, w)
        else:
            p = self.patch
            if list(x.shape[1:]) != [self.channels, h*p, w*p]:
                raise ValueError("Unexpected patch image size.")
            matrix = x.reshape(n, self.channels, h, p, w, p)
            if self.layout == "chw":
                matrix = matrix.permute(0, 1, 3, 5, 2, 4)
            else:
                matrix = torch.nn.functional.pad(matrix.permute(0, 3, 5, 2, 4, 1), (0, 1))
                matrix = matrix.permute(0, 1, 2, 5, 3, 4)
            matrix = matrix.reshape(n, -1, h, w)
        result = self.pointwise(matrix.float()).to(self.output_dtype)
        if self.layout == "tokens":
            result = result.flatten(2).transpose(1, 2).contiguous()
        return result

    def mount(self, factory: Callable):
        """Install an explicit runtime and bind the learned patch layer to its output."""
        if getattr(self.layer, "_baoiad_projection", False) or "forward" in self.layer.__dict__:
            raise RuntimeError("Refusing to override an existing adapter.")
        owner = factory(self)
        if not getattr(self.pointwise, "_baoiad_projection", False):
            owner.close()
            raise RuntimeError("The runtime did not mount the learned operation.")
        owner.scope["packing"] = dict(layout=self.layout, grid=list(self.grid), kernel=self.patch,
                                       raw_channels=self.channels, output_dtype=str(self.output_dtype))
        try:
            owner._attach(self.layer, self._run, owner._cleanup)
        except BaseException:
            owner.close()
            raise
        return owner
