'Fixed-B1 DRAEM reconstruction primitives for OpenVINO CPU.'
import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F


class _SourceOperation(ov.Op):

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

    @staticmethod
    def input_tensors(inputs):
        return [torch.from_numpy(np.ascontiguousarray(x.data)) for x in inputs]


class DRAEMAuthorReconConvB1(_SourceOperation):
    """Run one original source convolution and its optional inference BN."""

    def validate_and_infer_types(self):
        count = self.get_input_size()
        if not count in (3, 7):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        (x, w, b) = (list(self.get_input_shape(i)) for i in range(3))
        if not (len(x) == len(w) == 4 and x[0] == 1 and (x[1] == w[1]) and (w[2:] == [3, 3]) and (b == [w[0]])):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        if not all((self.get_input_element_type(i) == ov.Type.f32 for i in range(count))):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        if count == 7:
            if not all((list(self.get_input_shape(i)) == b for i in range(3, 7))):
                raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.set_output_type(0, ov.Type.f32, ov.PartialShape([1, w[0], *x[2:]]))

    def evaluate(self, outputs, inputs):
        (x, w, b, *affine) = self.input_tensors(inputs)
        with torch.no_grad():
            y = F.conv2d(x, w, b, padding=1)
            if affine:
                (scale, shift, mean, var) = affine
                y = F.batch_norm(y, mean, var, scale, shift, training=False, eps=1e-05)
        outputs[0].data[:] = y.contiguous().numpy()
        return True


class DRAEMAuthorResizeB1(_SourceOperation):
    """Use the author's bilinear FP32 2x align-corners kernel."""

    def validate_and_infer_types(self):
        x = list(self.get_input_shape(0))
        if not (len(x) == 4 and x[0] == 1 and (self.get_input_element_type(0) == ov.Type.f32)):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.set_output_type(0, ov.Type.f32, ov.PartialShape([*x[:2], x[2] * 2, x[3] * 2]))

    def evaluate(self, outputs, inputs):
        (x,) = self.input_tensors(inputs)
        with torch.no_grad():
            y = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        outputs[0].data[:] = y.contiguous().numpy()
        return True
