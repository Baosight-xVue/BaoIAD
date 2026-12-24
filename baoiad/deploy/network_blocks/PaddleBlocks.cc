#include <paddle/extension.h>
#include "Binding.h"
namespace {
using Shape=std::vector<int64_t>;
using Type=paddle::DataType;
std::vector<Shape> shapes(const Shape& x,int slot,int tag,int nin,int nout) {
 PD_CHECK(valid(slot,tag,nin,nout) && x==Shape({nin}),"Invalid network block");
 return {{nout}};
}
std::vector<Type> dtypes(Type x) {
 PD_CHECK(x==Type::FLOAT32,"Only FP32 boundaries supported");return {x};
}
std::vector<paddle::Tensor> forward(const paddle::Tensor& x,int slot,int tag,int nin,int nout){
 PD_CHECK(x.is_cpu(),"CPU block required");
 const auto shape=shapes(x.shape(),slot,tag,nin,nout).front();auto y=paddle::empty(shape,dtypes(x.dtype()).front(),x.place());
 PD_CHECK(!execute(slot,tag,nin,nout,x.data<float>(),y.mutable_data<float>(x.place())),"Baoiad network block error");
 return {y};
}
}
PD_BUILD_OP(baoiad_aten_block)
 .Inputs({"Data"}).Outputs({"Features"})
 .Attrs({"slot: int","tag: int","nin: int","nout: int"})
 .SetKernelFn(PD_KERNEL(forward))
 .SetInferShapeFn(PD_INFER_SHAPE(shapes))
 .SetInferDtypeFn(PD_INFER_DTYPE(dtypes));
