"""Author CPU kernels for DeSTSeg's fixed-shape OpenVINO graphs."""

import openvino as ov
import torch.nn.functional as F

from .ast import _ASTOperation


class DeSTSegAuthorBatchNorm(_ASTOperation):
    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        if not (len(shape) == 4 and self.get_input_size() == 5):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((list(self.get_input_shape(i)) == [shape[1]] for i in range(1, 5)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(5)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape(shape)

    def compute(self, inputs):
        x,gamma,beta,mean,variance = self.tensors(inputs)
        return F.batch_norm(x,mean,variance,gamma,beta,training=False,eps=1e-5)


class DeSTSegAuthorResize(_ASTOperation):
    def validate_and_infer_types(self):
        shape = list(self.get_input_shape(0))
        dims = list(self.input_value(1).get_node().get_data())
        if not (len(shape) == len(dims) == 4 and shape[:2] == dims[:2]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([int(n) for n in dims])

    def compute(self, inputs):
        x, = self.tensors(inputs[:1])
        return F.interpolate(x,size=tuple(map(int,inputs[1].data[2:])),mode="bilinear",align_corners=False)


class DeSTSegAuthorAtrous(_ASTOperation):
    def validate_and_infer_types(self):
        a,b = (list(self.get_input_shape(i)) for i in (0,1))
        rate = int(self.input_value(2).get_node().get_data().item())
        if not (len(a) == len(b) == 4 and a[1] == b[1] and (b[2:] == [3, 3])):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (rate in (6, 12, 18)):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in (0, 1)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.output_shape([a[0],b[0],*a[2:]])

    def compute(self, inputs):
        x,w = self.tensors(inputs[:2])
        rate = int(inputs[2].data.item())
        return F.conv2d(x,w,padding=rate,dilation=rate)
