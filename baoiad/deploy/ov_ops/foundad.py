"""CPU arithmetic of individual FoundAD operations in an OpenVINO graph."""

import numpy as np
import torch
from torch.nn import functional as F

from .ast import _ASTOperation


def parameter(operation, index):
    return np.asarray(operation.input_value(index).get_node().get_data())


class FoundADLinear(_ASTOperation):
    def validate_and_infer_types(self):
        x = list(self.get_input_shape(0))
        weight = list(self.get_input_shape(1))
        if not (len(weight) == 2 and x[-1] == weight[-1]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (list(self.get_input_shape(2)) == weight[:1]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([*x[:-1], weight[0]])

    def compute(self, inputs):
        x, weight, bias = self.tensors(inputs)
        return F.linear(x, weight, bias)


class FoundADNorm(_ASTOperation):
    def validate_and_infer_types(self):
        x = list(self.get_input_shape(0))
        if not (all((list(self.get_input_shape(i)) == x[-1:] for i in (1, 2)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(x)

    def compute(self, inputs):
        x, weight, bias = self.tensors(inputs[:3])
        eps = float(inputs[3].data.item())
        return F.layer_norm(x, x.shape[-1:], weight, bias, eps)


class FoundADAttention(_ASTOperation):
    def validate_and_infer_types(self):
        batch, tokens, triple_width = self.get_input_shape(0)
        if not (triple_width % 3 == 0):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([batch, tokens, triple_width // 3])

    def compute(self, inputs):
        x, = self.tensors(inputs[:1])
        heads = int(inputs[1].data.item())
        batch, tokens, channels = x.shape
        width = channels // 3
        q, k, v = [t.transpose(1, 2) for t in x.reshape(batch, tokens, 3, heads, width // heads).unbind(2)]
        if len(inputs) == 4:
            sin, cos = self.tensors(inputs[2:])
            prefix = tokens - sin.shape[-2]
            if not (prefix > 0 and sin.shape == cos.shape):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")

            def rotate(operand):
                patches = operand[:, :, prefix:, :]
                left, right = patches.chunk(2, dim=-1)
                transformed = patches * cos + torch.cat((-right, left), dim=-1) * sin
                return torch.cat((operand[:, :, :prefix, :], transformed), dim=-2)

            q, k = rotate(q), rotate(k)
            result = F.scaled_dot_product_attention(q, k, v)
        else:
            if not (len(inputs) == 3):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            scale = float(inputs[2].data.item())
            scores = (q * scale) @ k.transpose(-2, -1)
            result = scores.softmax(dim=-1) @ v
        return result.transpose(1, 2).reshape(batch, tokens, width)


class FoundADGelu(_ASTOperation):
    def validate_and_infer_types(self):
        self.output_shape(list(self.get_input_shape(0)))

    def compute(self, inputs):
        x, = self.tensors(inputs[:1])
        mode = "tanh" if int(inputs[1].data.item()) else "none"
        return F.gelu(x, approximate=mode)


class FoundADResidual(_ASTOperation):
    def validate_and_infer_types(self):
        x = list(self.get_input_shape(0))
        if not (list(self.get_input_shape(1)) == x):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if self.get_input_size() == 3:
            if not (list(self.get_input_shape(2)) == x[-1:]):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(x)

    def compute(self, inputs):
        x, residual, *scale = self.tensors(inputs)
        return x + (residual * scale[0] if scale else residual)


EXTENSIONS = (FoundADLinear, FoundADNorm, FoundADAttention, FoundADGelu, FoundADResidual)
