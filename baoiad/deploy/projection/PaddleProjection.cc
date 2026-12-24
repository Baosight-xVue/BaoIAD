// SPDX-License-Identifier: Apache-2.0
#include "FusedProjection.hpp"
#include "paddle/extension.h"

namespace {
using Shape = std::vector<int64_t>;
using Type = paddle::DataType;

baoiad::Geometry geometry(const Shape& xs,const Shape& ws,const Shape& bs,int stride,int pad,int bias) {
    for (auto& shape : {xs,ws,bs}) for (auto d : shape)
        PD_CHECK(d>0 && d<=INT32_MAX,"Static FP32 geometry required");
    PD_CHECK(xs.size()==4 && ws.size()==4 && ws[0]==ws[1] && xs[1]==ws[2] &&
             bs==Shape({1,1,1,ws[3]}) && (bias==0 || bias==1 || bias==4 || bias==8 || bias==33),"Invalid projection geometry");
    baoiad::Geometry d{int(xs[0]),int(xs[1]),int(xs[2]),int(xs[3]),int(ws[0]),int(ws[3]),stride,pad,bias&~1};
    d.check();
    return d;
}

std::vector<Shape> infer_shape(const Shape& x,const Shape& w,const Shape& b,int stride,int pad,int bias) {
    auto d=geometry(x,w,b,stride,pad,bias);
    return {{d.n,d.o,d.oh(),d.ow()}};
}

std::vector<Type> infer_dtype(Type x,Type w,Type b) {
    PD_CHECK(x==Type::FLOAT32 && w==x && b==x,"FP32 required");
    return {x};
}

std::vector<paddle::Tensor> forward(const paddle::Tensor& x, const paddle::Tensor& w,const paddle::Tensor& b,
                                    int stride, int pad, int bias) {
    PD_CHECK(x.is_cpu() && w.is_cpu() && b.is_cpu(),"CPU tensors required");
    const auto d=geometry(x.shape(),w.shape(),b.shape(),stride,pad,bias);
    const auto dtype=infer_dtype(x.dtype(),w.dtype(),b.dtype()).front();
    auto y=paddle::empty({d.n,d.o,d.oh(),d.ow()},dtype,x.place());
    baoiad::project(d,x.data<float>(),w.data<float>(),(bias&1)?b.data<float>():nullptr,
                     y.mutable_data<float>(x.place()));
    return {y};
}
}
PD_BUILD_OP(baoiad_fp32_projection)
    .Inputs({"Image","Weight","Bias"})
    .Outputs({"Features"})
    .Attrs({"stride: int","pad: int","use_bias: int"})
    .SetKernelFn(PD_KERNEL(forward))
    .SetInferShapeFn(PD_INFER_SHAPE(infer_shape))
    .SetInferDtypeFn(PD_INFER_DTYPE(infer_dtype));
