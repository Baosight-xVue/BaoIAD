'Training-statistics GANomaly CPU operators for the frozen OpenVINO graphs.'
import numpy as np
import openvino as ov
import torch
from torch.nn import functional as F


from .ast import _ASTOperation


class GanomalyAuthorConv(_ASTOperation):

    def validate_and_infer_types(self):
        (x, w) = [list(self.get_input_shape(i)) for i in (0, 1)]
        if not (len(x) == len(w) == 4 and x[1] == w[1] and (w[2] == w[3])):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        (stride, pad) = map(int, self.input_value(self.get_input_size() - 1).get_node().get_data())
        if not self.get_input_size() in (3, 4):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape([x[0], w[0], *((d + 2 * pad - w[2]) // stride + 1 for d in x[2:])])

    def compute(self, inputs):
        (x, w, *bias) = self.tensors(inputs[:-1])
        (stride, pad) = map(int, inputs[-1].data)
        return F.conv2d(x, w, bias[0] if bias else None, stride=stride, padding=pad)


class GanomalyAuthorTranspose(_ASTOperation):

    def validate_and_infer_types(self):
        (x, w) = [list(self.get_input_shape(i)) for i in (0, 1)]
        if not (len(x) == len(w) == 4 and x[1] == w[0] and (w[2] == w[3])):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        (stride, pad, extend) = map(int, self.input_value(self.get_input_size() - 1).get_node().get_data())
        if not self.get_input_size() in (3, 4):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape([x[0], w[1], *((d - 1) * stride - 2 * pad + w[2] + extend for d in x[2:])])

    def compute(self, inputs):
        (x, w, *bias) = self.tensors(inputs[:-1])
        (stride, pad, extend) = map(int, inputs[-1].data)
        return F.conv_transpose2d(x, w, bias[0] if bias else None, stride=stride, padding=pad, output_padding=extend)


class GanomalyAuthorMoments(_ASTOperation):

    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        if not (len(shape) == 4 and self.get_input_size() == 3):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        if not list(self.get_input_shape(1)) == list(self.get_input_shape(2)) == [shape[1]]:
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape(shape)
        for i in (1, 2):
            self.set_output_type(i, ov.Type.f32, ov.PartialShape(shape[1:2]))

    def compute(self, inputs):
        (x, gamma, beta) = self.tensors(inputs)
        mean = x.new_zeros(x.shape[1])
        variance = x.new_zeros(x.shape[1])
        y = F.batch_norm(x, mean, variance, gamma, beta, training=True, momentum=1.0, eps=1e-05)
        return (y, mean, variance)

    def evaluate(self, outputs, inputs):
        with torch.no_grad():
            for (port, value) in zip(outputs, self.compute(inputs), strict=True):
                port.data[:] = value.contiguous().numpy()
        return True


class GanomalyAuthorActivation(_ASTOperation):

    def validate_and_infer_types(self):
        if not self.get_input_size() == 2:
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape(list(self.get_input_shape(0)))

    def compute(self, inputs):
        (x,) = self.tensors(inputs[:1])
        kind = int(np.asarray(inputs[1].data).item())
        if kind == 0:
            return x.relu()
        if kind == 1:
            return F.leaky_relu(x, negative_slope=0.2)
        if not kind == 2:
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        return x.tanh()
