"""OpenVINO CPU implementation of DifferNet's signed 64-view AlexNet Conv+Bias."""

import numpy as np
import openvino as ov
import torch
from torch.nn.functional import conv2d


class DifferNetAuthorAlexNetConv64(ov.Op):
    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def metadata(self):
        config = self.input_value(3).get_node()
        if not (config.get_type_name() == 'Constant'):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        stride,pad,kernel = map(int,config.get_data())
        if not ((stride, pad, kernel) in {(4, 2, 11), (1, 2, 5), (1, 1, 3)}):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        return stride,pad,kernel

    def validate_and_infer_types(self):
        stride,pad,kernel = self.metadata()
        batch,channels,height,width = self.get_input_shape(0)
        outputs,weight_channels,kh,kw = self.get_input_shape(1)
        if not (batch == 64 and channels == weight_channels and ((kh, kw) == (kernel, kernel))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (list(self.get_input_shape(2)) == [1, outputs, 1, 1]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(3)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        shape = [batch,outputs,(height+2*pad-kernel)//stride+1,(width+2*pad-kernel)//stride+1]
        self.set_output_type(0,ov.Type.f32,ov.PartialShape(shape))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        image,weights,bias = (torch.from_numpy(np.ascontiguousarray(x.data)) for x in inputs[:3])
        stride,pad,_ = map(int,inputs[3].data)
        with torch.inference_mode():
            value = conv2d(image,weights,bias.reshape(-1),stride=stride,padding=pad)
            outputs[0].data[...] = value.numpy()
        return True


class DifferNetAuthorLinear64(ov.Op):
    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        batch,depth = self.get_input_shape(0)
        width,k = self.get_input_shape(1)
        if not (batch == 64 and depth == k):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (list(self.get_input_shape(2)) in ([width], [1, width])):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(3)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape([batch,width]))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        image,weight,bias = (torch.from_numpy(np.ascontiguousarray(x.data)) for x in inputs)
        with torch.inference_mode():
            outputs[0].data[...] = torch.nn.functional.linear(image,weight,bias.reshape(-1)).numpy()
        return True


class DifferNetFlowUnaryOp(ov.Op):
    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        shape = self.get_input_shape(0)
        if not (list(shape) == [64, 384] and self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape(shape))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        x = torch.from_numpy(np.ascontiguousarray(inputs[0].data))
        with torch.inference_mode():
            outputs[0].data[...] = type(self).arithmetic(x).numpy()
        return True


class DifferNetAuthorAtan64(DifferNetFlowUnaryOp):
    arithmetic = staticmethod(torch.atan)


class DifferNetAuthorExp64(DifferNetFlowUnaryOp):
    arithmetic = staticmethod(torch.exp)


class DifferNetAuthorScalarDivision64(ov.Op):
    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        shape = self.get_input_shape(0)
        if not (list(shape) == [64, 384]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.input_value(1).get_node().get_type_name() == 'Constant'):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (list(self.get_input_shape(1)) == [1]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.get_input_element_type(0) == self.get_input_element_type(1) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape(shape))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        x = torch.from_numpy(np.ascontiguousarray(inputs[0].data))
        scale = float(inputs[1].data[0])
        with torch.inference_mode():
            outputs[0].data[...] = torch.div(x, scale).numpy()
        return True


class DifferNetAuthorProductSum64(ov.Op):
    """Match separate Float32 product and sum at the author's coupling update."""

    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        shape = self.get_input_shape(0)
        if not (list(shape) == [64, 384]):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_shape(i) == shape for i in (1, 2)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(3)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape(shape))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        exponent, activations, offset = (torch.from_numpy(np.ascontiguousarray(v.data)) for v in inputs)
        with torch.inference_mode():
            output = torch.add(torch.mul(exponent,activations),offset)
            outputs[0].data[...] = output.numpy()
        return True
