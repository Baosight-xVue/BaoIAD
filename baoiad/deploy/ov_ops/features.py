"""Registered OpenVINO operators for legacy FP32 CPU batch-one components."""
import numpy as np
import openvino as ov
import torch
from torch.nn import functional as F


def constant(input_port):
    node = input_port.get_node()
    if not (node.get_type_name() == 'Constant'):
        raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
    return np.array(node.get_data(), copy=False)


class PatchCoreAuthorConvB1(ov.Op):
    """Reference CPU conv only, using tensor inputs from the OpenVINO graph."""

    calls = 0

    def __init__(self, inputs=None):
        super().__init__(self, inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        n, c, h, w = self.get_input_shape(0)
        out, ci, kh, kw = self.get_input_shape(1)
        pad, stride = (int(q) for q in constant(self.input_value(2)))
        if not (n == 1 and c == ci and (kh == kw == 2 * pad + 1) and (stride in (1, 2))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.get_input_element_type(0) == self.get_input_element_type(1) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0, ov.Type.f32, ov.PartialShape([1,out,(h-1)//stride+1,(w-1)//stride+1]))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        image, kernel, params = [np.asarray(item.data) for item in inputs]
        pad, stride = map(int, params)
        with torch.no_grad():
            output = F.conv2d(torch.from_numpy(np.ascontiguousarray(image)),
                              torch.from_numpy(np.ascontiguousarray(kernel)),
                              stride=stride, padding=pad).detach().numpy()
        outputs[0].data[:] = output
        type(self).calls += 1
        return True


class PatchCoreAuthorBNFma(ov.Op):
    """Use source FP32 BN coefficients and round its affine only once."""

    calls = 0

    def __init__(self, inputs=None):
        super().__init__(self, inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        shape = self.get_input_shape(0)
        n, c, _, _ = shape
        if not (n == 1):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(3)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((list(self.get_input_shape(i)) == [1, c, 1, 1] for i in (1, 2)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0, ov.Type.f32, ov.PartialShape(shape))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        image, scale, offset = [np.asarray(item.data) for item in inputs]
        n, c, h, w = image.shape
        # FP64 preserves the product of the two FP32 operands before the addition.
        result = image.astype(np.float64) * scale + offset
        if not (result.shape == (n, c, h, w)):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        outputs[0].data[:] = result.astype(np.float32)
        type(self).calls += 1
        return True


class SimpleNetAuthorLinearB1(ov.Op):
    """Locally use the source FP32 linear kernel with the original signed matrix and bias."""

    calls = 0

    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        n,c = self.get_input_shape(0)
        out,ci = self.get_input_shape(1)
        if not (n == 1296 and c == ci and ((out, c) in ((1536, 1536), (1024, 1536), (1, 1024)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(self.get_input_size())))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if self.get_input_size()==3:
            if not (list(self.get_input_shape(2)) == [out]):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape([n,out]))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        x,w,*bias = [torch.from_numpy(np.ascontiguousarray(v.data)) for v in inputs]
        outputs[0].data[:] = F.linear(x,w,bias[0] if bias else None).numpy()
        type(self).calls += 1
        return True


class SuperSimpleNetResizeB1(ov.Op):
    """Author CPU bilinear resize, aligned corners and fixed 64x64 output."""

    calls = 0

    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        n,c,h,w = self.get_input_shape(0)
        if not (n == 1 and (c, h, w) in ((512, 32, 32), (1024, 16, 16))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        if not (self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        self.set_output_type(0,ov.Type.f32,ov.PartialShape([1,c,64,64]))

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def evaluate(self, outputs, inputs):
        x = torch.from_numpy(np.ascontiguousarray(inputs[0].data))
        outputs[0].data[:] = F.interpolate(x,size=(64,64),mode="bilinear",align_corners=True).numpy()
        type(self).calls += 1
        return True


class SuperSimpleNetAveragePoolB1(ov.Op):
    """Author CPU 3×3 padded average including zero padding."""

    calls = 0

    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def validate_and_infer_types(self):
        shape = self.get_input_shape(0)
        if not (list(shape) == [1, 1536, 64, 64] and self.get_input_element_type(0) == ov.Type.f32):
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
        outputs[0].data[:] = F.avg_pool2d(x,3,1,1,count_include_pad=True).numpy()
        type(self).calls += 1
        return True
