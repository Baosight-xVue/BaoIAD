"""Author U-Flow CaiT kernel fragments for OpenVINO CPU graphs."""

import openvino as ov
import torch
import torch.nn.functional as F

from .ast import _ASTOperation


class UFlowAuthorCaitPatch(_ASTOperation):
    def validate_and_infer_types(self):
        x, w, b = [list(self.get_input_shape(i)) for i in range(3)]
        if not (x[1:] in ([3, 448, 448], [3, 224, 224])):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (w[1:] == [3, 16, 16] and b == [w[0]] and (w[0] in (384, 768))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([x[0], w[0], x[2] // 16, x[3] // 16])

    def compute(self, inputs):
        x, w, b = self.tensors(inputs)
        return F.conv2d(x, w, b, stride=16)


class UFlowAuthorCaitBicubic(_ASTOperation):
    def validate_and_infer_types(self):
        x = list(self.get_input_shape(0))
        if not (x[1:] == [3, 448, 448]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([x[0], 3, 224, 224])

    def compute(self, inputs):
        x, = self.tensors(inputs)
        return F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=True)


class UFlowAuthorCaitNorm(_ASTOperation):
    def validate_and_infer_types(self):
        x, weight, bias = [list(self.get_input_shape(i)) for i in range(3)]
        if not (len(x) == 3 and weight == bias == [x[-1]]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(x)

    def compute(self, inputs):
        x, weight, bias = self.tensors(inputs)
        return F.layer_norm(x, (x.shape[-1],), weight, bias, 1e-6)


class UFlowAuthorCaitBlock(_ASTOperation):
    def validate_and_infer_types(self):
        if not (self.get_input_size() == 19):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        shape = list(self.get_input_shape(0))
        if not (shape[1:] in ([196, 384], [784, 768])):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(19)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(shape)

    def compute(self, inputs):
        x, *p = self.tensors(inputs)
        batch, length, width = x.shape
        heads = width // 48
        normalized = F.layer_norm(x, (width,), p[0], p[1], 1e-6)
        qkv = F.linear(normalized, p[2], p[3]).reshape(batch, length, 3, heads, 48).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * (48 ** -0.5), qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        attn = F.linear(attn.permute(0, 2, 3, 1), p[4], p[5]).permute(0, 3, 1, 2)
        attn = attn.softmax(dim=-1)
        attn = F.linear(attn.permute(0, 2, 3, 1), p[6], p[7]).permute(0, 3, 1, 2)
        attended = (attn @ v).transpose(1, 2).reshape(batch, length, width)
        attended = F.linear(attended, p[8], p[9])
        residual = x + p[10] * attended
        hidden = F.layer_norm(residual, (width,), p[11], p[12], 1e-6)
        hidden = F.gelu(F.linear(hidden, p[13], p[14]), approximate="none")
        return residual + p[17] * F.linear(hidden, p[15], p[16])


class UFlowAuthorCoupling(_ASTOperation):
    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        if not (len(shape) == 4 and shape[1:] in ([384, 14, 14], [816, 28, 28])):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.get_input_size() == 8):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(8)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(shape)
        self.set_output_type(1, ov.Type.f32, ov.PartialShape(shape[:1]))

    def compute(self, inputs):
        value, weight1, bias1, weight2, bias2, scale, offset, permutation = self.tensors(inputs)
        value = value.contiguous(memory_format=torch.channels_last)
        left, right = value.chunk(2, dim=1)
        hidden = F.conv2d(left, weight1, bias1, padding=weight1.shape[-1] // 2).relu()
        affine = 0.1 * F.conv2d(hidden, weight2, bias2, padding=weight2.shape[-1] // 2)
        shift, bias = affine.chunk(2, dim=1)
        log_scale = 2.0 * shift.tanh()
        joined = torch.cat((left, right * log_scale.exp() + bias), dim=1)
        scale = 0.1 * F.softplus(scale, beta=0.5)
        projected = F.conv2d(joined * scale + offset, permutation)
        jacobian = log_scale.sum(dim=(1, 2, 3)) + value.shape[2] * value.shape[3] * scale.log().sum()
        return projected, jacobian

    def evaluate(self, outputs, inputs):
        with torch.no_grad():
            for port, value in zip(outputs, self.compute(inputs), strict=True):
                port.data[:] = value.contiguous().numpy()
        return True


class UFlowAuthorUpsample(_ASTOperation):
    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        if not (shape[1:] == [192, 14, 14] and list(self.get_input_shape(1)) == [192, 1, 2, 2]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([shape[0], 48, 28, 28])

    def compute(self, inputs):
        value, weight = self.tensors(inputs)
        value = value.contiguous(memory_format=torch.channels_last)
        return F.conv_transpose2d(value, weight, stride=2, groups=48)


EXTENSIONS = (UFlowAuthorCaitPatch, UFlowAuthorCaitBicubic, UFlowAuthorCaitNorm, UFlowAuthorCaitBlock,
              UFlowAuthorCoupling, UFlowAuthorUpsample)
