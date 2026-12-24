"UniNet's author CPU transposed convolution for the original decoder."
import openvino as ov
import torch.nn.functional as F


from .ast import _ASTOperation


class UniNetAuthorTranspose(_ASTOperation):

    def validate_and_infer_types(self):
        count = self.get_input_size()
        if not count in (2, 3):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        (value, weights) = (list(self.get_input_shape(i)) for i in (0, 1))
        if not (len(value) == len(weights) == 4 and value[1] == weights[0] and (weights[2:] == [2, 2])):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        if not all((self.get_input_element_type(i) == ov.Type.f32 for i in range(count))):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        if count == 3:
            if not list(self.get_input_shape(2)) == [weights[1]]:
                raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape([value[0], weights[1], 2 * value[2], 2 * value[3]])

    def compute(self, inputs):
        (x, w, *bias) = self.tensors(inputs)
        return F.conv_transpose2d(x, w, bias[0] if bias else None, stride=2)
