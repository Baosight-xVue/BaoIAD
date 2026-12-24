"""OpenVINO IR operators for the released AnomalyCLIP B1 CPU protocol.

FP32 weights are constants of the IR. The CPU plugin schedules the operators
and evaluates the residuals. Host operators use individual PyTorch kernels,
without access to a checkpoint, detector, image ID or previous prediction.
"""
from pathlib import Path

import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F

from .ast import _ASTOperation

_TOKENS = (1370, 1, 1024)
_NORM = ((1024,), (1024,))
_ATTN = (_TOKENS, *_NORM, (3072, 1024), (3072,), (1024, 1024), (1024,))
_HEAD = ((1024, 768), (1, 2, 768))


class _ClipOp(_ASTOperation):
    def validate_and_infer_types(self):
        if self.get_input_size() != len(self.shapes):
            raise ValueError("Unexpected number of AnomalyCLIP operator inputs.")
        for i, shape in enumerate(self.shapes):
            if self.get_input_element_type(i) != ov.Type.f32 or tuple(self.get_input_shape(i)) != shape:
                raise ValueError(f"Expected FP32 input {i} of shape {shape}.")
        self.output_shape(list(self.result))


class BaoClipTokens(_ClipOp):
    shapes = ((1, 3, 518, 518), (1024, 3, 14, 14), (1024,), (1370, 1024), *_NORM)
    result = _TOKENS

    def compute(self, inputs):
        x, w, cls, pos, gain, bias = self.tensors(inputs)
        patches = F.conv2d(x, w, stride=14).flatten(2).transpose(1, 2)
        tokens = torch.cat([cls + x.new_zeros(1, 1, 1024), patches], 1)
        return F.layer_norm(tokens + pos, (1024,), gain, bias).transpose(0, 1)


class BaoClipAttention(_ClipOp):
    shapes = _ATTN
    result = _TOKENS

    def compute(self, inputs):
        x, gain, bias, qkv, offset, proj, out = self.tensors(inputs)
        x = F.layer_norm(x, (1024,), gain, bias)
        return F.multi_head_attention_forward(
            x, x, x, 1024, 16, qkv, offset, None, None, False, 0.0, proj, out,
            training=False, need_weights=False,
        )[0]


class BaoClipDualAttention(_ClipOp):
    shapes = _ATTN
    result = (2, *_TOKENS)

    def compute(self, inputs):
        x, gain, bias, qkv, offset, proj, out = self.tensors(inputs)
        x = F.layer_norm(x, (1024,), gain, bias).transpose(0, 1)
        z = F.linear(x, qkv, offset).reshape(1, 1370, 3, 16, 64)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)

        def project(a, b):
            weights = ((a @ b.transpose(-2, -1)) * 0.125).softmax(dim=-1)
            ctx = (weights @ v).transpose(1, 2).reshape(1, 1370, 1024)
            return F.linear(ctx, proj, out).transpose(0, 1)

        return torch.stack((project(q, k), project(v, v)))


class BaoClipMLP(_ClipOp):
    shapes = (_TOKENS, *_NORM, (4096, 1024), (4096,), (1024, 4096), (1024,))
    result = _TOKENS

    def compute(self, inputs):
        x, gain, bias, w1, b1, w2, b2 = self.tensors(inputs)
        x = F.linear(F.layer_norm(x, (1024,), gain, bias), w1, b1)
        return F.linear(x * torch.sigmoid(1.702 * x), w2, b2)


class BaoClipImageScore(_ClipOp):
    shapes = (_TOKENS, *_HEAD)
    result = (1,)

    def compute(self, inputs):
        x, proj, text = self.tensors(inputs)
        img = x[0] @ proj
        img = img / img.norm(dim=-1, keepdim=True)
        return ((img @ text.permute(0, 2, 1)) / 0.07).softmax(-1)[:, 0, 1]


class BaoClipPatchMap(_ClipOp):
    shapes = (_TOKENS, *_NORM, *_HEAD)
    result = (1, 518, 518)

    def compute(self, inputs):
        y, gain, bias, proj, text = self.tensors(inputs)
        patches = F.layer_norm(y.transpose(0, 1), (1024,), gain, bias) @ proj
        patches = patches / patches.norm(dim=-1, keepdim=True)
        sim = (patches.unsqueeze(2) * text.reshape(1, 1, 2, 768)).sum(-1)
        sm = (sim / 0.07).softmax(-1)[:, 1:].reshape(1, 37, 37, 2)
        sm = F.interpolate(sm.permute(0, 3, 1, 2), 518, mode="bilinear", align_corners=False)
        sm = sm.permute(0, 2, 3, 1)
        anomaly = (sm[..., 1] + 1 - sm[..., 0]) / 2.0
        return torch.stack([anomaly]).sum(dim=0)


def export_author_graph(graph, directory):
    """Write a fixed FP32 author_graph IR and return the required host op names."""
    from openvino import opset13 as ops

    vis = graph.visual
    blocks = vis.transformer.resblocks
    if graph.training or len(blocks) != 24 or vis.num_heads != 16:
        raise ValueError("Expected the released 24-block, 16-head graph in eval mode.")
    if type(graph).__name__ != "_AnomalyCLIPAuthorGraph" or not (
        vis.conv1.stride == (14, 14) and vis.conv1.padding == (0, 0) and vis.conv1.bias is None
    ):
        raise ValueError("Unsupported AnomalyCLIP input projection.")
    names = set()

    def const(w):
        if w.dtype != torch.float32 or w.device.type != "cpu" or not torch.isfinite(w).all():
            raise ValueError("Expected finite FP32 CPU weights.")
        return ops.constant(w.detach().contiguous().numpy())

    def pair(module):
        if isinstance(module, torch.nn.LayerNorm) and module.eps != 1e-5:
            raise ValueError("Unexpected layer norm epsilon.")
        return const(module.weight), const(module.bias)

    def stage(cls, *args):
        names.add(cls.__name__)
        return cls(list(args))

    image = ops.parameter([1, 3, 518, 518], dtype=np.float32, name="input")
    image.output(0).get_tensor().set_names({"input"})
    x = stage(BaoClipTokens, image, const(vis.conv1.weight), const(vis.class_embedding),
              const(vis.positional_embedding), *pair(vis.ln_pre))
    y = None
    zero = ops.constant(np.int64(0))
    one = ops.constant(np.int64(1))
    for i, block in enumerate(blocks):
        attn = block.attn
        if attn.num_heads != 16 or block.attn_mask is not None or type(block.mlp.gelu).__name__ != "QuickGELU":
            raise ValueError(f"Unsupported block {i}.")
        if i < 5:
            if not isinstance(attn, torch.nn.MultiheadAttention) or attn.batch_first:
                raise ValueError(f"Wrong attention layout in block {i}.")
            delta = stage(BaoClipAttention, x, *pair(block.ln_1), const(attn.in_proj_weight),
                          const(attn.in_proj_bias), *pair(attn.out_proj))
        else:
            if attn.scale != 0.125:
                raise ValueError("Unexpected dual attention scale.")
            dual = stage(BaoClipDualAttention, x, *pair(block.ln_1), *pair(attn.qkv), *pair(attn.proj))
            delta = ops.gather(dual, zero, zero)
            y = ops.add(x if y is None else y, ops.gather(dual, one, zero))
        x = ops.add(x, delta)
        x = ops.add(x, stage(BaoClipMLP, x, *pair(block.ln_2), *pair(block.mlp.c_fc), *pair(block.mlp.c_proj)))

    head = const(vis.proj), const(graph.released_prompt_features)
    score = stage(BaoClipImageScore, x, *head)
    amap = stage(BaoClipPatchMap, y, *pair(vis.ln_post), *head)
    for i, node in enumerate([score, amap]):
        node.output(0).get_tensor().set_names({f"output_{i}"})
    model = ov.Model([score.output(0), amap.output(0)], [image], "AnomalyCLIP")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    ov.serialize(model, str(directory / "graph.xml"), str(directory / "graph.bin"))
    return sorted(names)
