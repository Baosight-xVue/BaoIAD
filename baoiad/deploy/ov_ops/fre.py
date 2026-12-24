'Restore the fused CPU SiLU primitive used by the signed FRE-PCA feature extractor.'
import openvino as ov
import torch.nn.functional as F


from .ast import _ASTOperation


class FREAuthorSilu(_ASTOperation):

    def validate_and_infer_types(self):
        if not (self.get_input_size() == 1 and self.get_input_element_type(0) == ov.Type.f32):
            raise ValueError('Input or weight layout is incompatible with the registered operator.')
        self.output_shape(list(self.get_input_shape(0)))

    def compute(self, inputs):
        (x,) = self.tensors(inputs)
        return F.silu(x)
