"""Opt-in INP-Former FP32 CPU operator for an independently approved native library."""
import ctypes as ct
from functools import lru_cache

import numpy as np
import openvino as ov

from ..bundle import file_sha256

BATCHES = (16, 15, 14, 12, 10, 7, 6, 5, 4, 3)
FLOAT = ct.POINTER(ct.c_float)
SIZE = ct.POINTER(ct.c_int64)


@lru_cache(maxsize=1)
def arithmetic(path, expected_digest):
    if file_sha256(path) != expected_digest:
        raise ValueError("The approved INP-Former kernel changed.")
    library = ct.CDLL(str(path))
    fn = library.baoiad_inpformer_paddle_math
    fn.argtypes = [ct.c_int, ct.c_int, ct.POINTER(FLOAT), ct.POINTER(SIZE), ct.POINTER(ct.c_int),
                  FLOAT, ct.POINTER(ct.c_char), ct.c_size_t]
    fn.restype = ct.c_int
    return fn


class InpformerAuthorCore(ov.Op):
    library = None
    digest = None

    def __init__(self, inputs=None):
        super().__init__(self,inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def visit_attributes(self, visitor):
        return True

    def clone_with_new_inputs(self, inputs):
        return type(self)(inputs)

    def has_evaluate(self):
        return True

    def validate_and_infer_types(self):
        count = self.get_input_size() - 1
        kind = int(self.input_value(count).get_node().get_data().item())
        x, *params = [tuple(self.get_input_shape(i)) for i in range(count)]
        if not (all((self.get_input_element_type(i) == ov.Type.f32 for i in range(count)))):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        b = x[0]
        if not (b in BATCHES):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        token, prefixed, prototype = (b,784,768), (b,789,768), (b,6,768)
        if kind == 0:
            if not (x == (b, 3, 392, 392) and params == [(768, 3, 14, 14), (768,), (1, 1, 768), (1, 785, 768), (1, 4, 768)]):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            result = prefixed
        elif kind == 1:
            if not (x == prefixed and len(params) == 14):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            result = x
        else:
            if not (x == token):
                raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            if kind == 2:
                if not (params in ([token] * 3, [token] * 7)):
                    raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            elif kind == 3:
                if not (len(params) == 15 and params[0] == (6, 768)):
                    raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            elif kind == 4:
                if not (len(params) == 4):
                    raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            else:
                if not (kind == 5 and len(params) == 16 and (params[0] == prototype) and (params[-1] == (12, 1, 1))):
                    raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
            result = prototype if kind == 3 else x
        self.set_output_type(0,ov.Type.f32,ov.PartialShape(result))

    def evaluate(self, outputs, inputs):
        kind = int(inputs[-1].data.item())
        arrays = [np.ascontiguousarray(tensor.data) for tensor in inputs[:-1]]
        dims = [(ct.c_int64*a.ndim)(*a.shape) for a in arrays]
        n = len(arrays)
        source = (FLOAT*n)(*(a.ctypes.data_as(FLOAT) for a in arrays))
        dimensions = (SIZE*n)(*dims)
        ranks = (ct.c_int*n)(*(a.ndim for a in arrays))
        output = np.asarray(outputs[0].data)
        if not (output.dtype == np.float32 and output.flags.c_contiguous and output.flags.writeable):
            raise ValueError("Input or weight layout is incompatible with this OpenVINO operator.")
        failure = ct.create_string_buffer(1024)
        code = arithmetic(self.library, self.digest)(kind,n,source,dimensions,ranks,output.ctypes.data_as(FLOAT),failure,len(failure))
        if code:
            raise RuntimeError(f"INP-Former operator {kind}: {failure.value.decode()}")
        return True
    

def bind(library, digest):
    """Bind the class per graph package without changing other live models."""
    if file_sha256(library) != digest:
        raise ValueError("Unexpected INP-Former arithmetic library.")
    return type("InpformerAuthorCore", (InpformerAuthorCore,),
                {"library": library, "digest": digest})
