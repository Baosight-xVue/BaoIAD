"""Source EfficientNet arithmetic as individual OpenVINO CPU operations."""

import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F


class _ASTOperation(ov.Op):
    def __init__(self, inputs=None):
        super().__init__(self, inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        with torch.no_grad():
            value = self.compute(inputs).contiguous()
        outputs[0].data[:] = value.numpy()
        return True

    @staticmethod
    def tensors(inputs):
        return [torch.from_numpy(np.ascontiguousarray(t.data)) for t in inputs]

    def output_shape(self, dimensions):
        self.set_output_type(0, ov.Type.f32, ov.PartialShape(dimensions))


class ASTAuthorConv(_ASTOperation):
    def validate_and_infer_types(self):
        count = self.get_input_size()
        if not (count in (3, 4)):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        x, w = (list(self.get_input_shape(i)) for i in range(2))
        stride, pad, group = self.input_value(count - 1).get_node().get_data()
        if not (len(x) == len(w) == 4 and w[1] * group == x[1]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(count - 1)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if count == 4:
            if not (list(self.get_input_shape(2)) == [w[0]]):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        height, width = ((n + 2 * pad - k) // stride + 1 for n, k in zip(x[2:], w[2:], strict=True))
        self.output_shape([x[0], w[0], int(height), int(width)])

    def compute(self, inputs):
        x, w, *bias = self.tensors(inputs[:-1])
        stride, pad, group = map(int, inputs[-1].data)
        return F.conv2d(x, w, bias[0] if bias else None, stride=stride, padding=pad, groups=group)


class ASTAuthorBatchNorm(_ASTOperation):
    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        if not (self.get_input_size() == 5 and len(shape) == 4):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(5)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((list(self.get_input_shape(i)) == [shape[1]] for i in range(1, 5)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(shape)

    def compute(self, inputs):
        x, gamma, beta, mean, variance = self.tensors(inputs)
        return F.batch_norm(x, mean, variance, gamma, beta, training=False, eps=1e-3)


class ASTAuthorSigmoid(_ASTOperation):
    def validate_and_infer_types(self):
        if not (self.get_input_size() == 1 and self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(list(self.get_input_shape(0)))

    def compute(self, inputs):
        x, = self.tensors(inputs)
        return torch.sigmoid(x)


class ASTAuthorGlobalAverage(_ASTOperation):
    def validate_and_infer_types(self):
        if not (self.get_input_size() == 1 and self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        shape = list(self.get_input_shape(0))
        if not (len(shape) == 4):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([*shape[:2], 1, 1])

    def compute(self, inputs):
        x, = self.tensors(inputs)
        return F.adaptive_avg_pool2d(x, 1)


EXTENSIONS = (ASTAuthorConv, ASTAuthorBatchNorm, ASTAuthorSigmoid, ASTAuthorGlobalAverage)
