// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "FusedProjection.hpp"
#include "onnxruntime_c_api.h"

namespace {
constexpr char domain_name[] = "com.baoiad.projection";
#define RETURN_IF_ERROR(expr) do { if (auto status = (expr)) return status; } while(false)
using Shape = std::array<std::int64_t,4>;

OrtStatus* input(const OrtApi& api, OrtKernelContext* context, std::size_t slot, Shape& shape, const float*& data) {
    const OrtValue* value = nullptr;
    RETURN_IF_ERROR(api.KernelContext_GetInput(context,slot,&value));
    OrtTensorTypeAndShapeInfo* information = nullptr;
    RETURN_IF_ERROR(api.GetTensorTypeAndShape(value,&information));
    std::size_t rank = 0;
    auto status = api.GetDimensionsCount(information,&rank);
    if (!status && rank == shape.size()) status = api.GetDimensions(information,shape.data(),shape.size());
    api.ReleaseTensorTypeAndShapeInfo(information);
    if (status) return status;
    if (rank != shape.size()) return api.CreateStatus(ORT_INVALID_ARGUMENT,"Expected a four-dimensional projection tensor");
    const void* raw = nullptr;
    RETURN_IF_ERROR(api.GetTensorData(value,&raw));
    data = static_cast<const float*>(raw);
    return nullptr;
}

struct Kernel {
    const OrtApi* api;
    std::int64_t stride;
    std::int64_t pad;
    std::int64_t has_bias;
};

OrtStatus* ORT_API_CALL compute(void* opaque,OrtKernelContext* context) {
    const auto& kernel = *static_cast<const Kernel*>(opaque);
    const auto& api = *kernel.api;
    const float *x=nullptr,*w=nullptr,*bias=nullptr;
    Shape xs{},ws{},bs{};
    RETURN_IF_ERROR(input(api,context,0,xs,x));
    RETURN_IF_ERROR(input(api,context,1,ws,w));
    RETURN_IF_ERROR(input(api,context,2,bs,bias));
    for (auto a : {xs,ws,bs}) for (auto size : a)
        if (size < 1 || size > INT32_MAX)
            return api.CreateStatus(ORT_INVALID_ARGUMENT,"Invalid projection tensor dimension");
    if (ws[0]!=ws[1] || ws[2]!=xs[1] || bs!=Shape{1,1,1,ws[3]})
        return api.CreateStatus(ORT_INVALID_ARGUMENT,"Projection shapes do not agree");
    try {
        baoiad::Geometry d{int(xs[0]),int(xs[1]),int(xs[2]),int(xs[3]),int(ws[0]),int(ws[3]),
                           int(kernel.stride),int(kernel.pad),int(kernel.has_bias)&~1};
        d.check();
        const Shape os{d.n,d.o,d.oh(),d.ow()};
        OrtValue* output=nullptr;
        RETURN_IF_ERROR(api.KernelContext_GetOutput(context,0,os.data(),os.size(),&output));
        void* dst=nullptr;
        RETURN_IF_ERROR(api.GetTensorMutableData(output,&dst));
        baoiad::project(d,x,w,(kernel.has_bias&1)?bias:nullptr,static_cast<float*>(dst));
        return nullptr;
    } catch (const std::exception& error) {
        return api.CreateStatus(ORT_RUNTIME_EXCEPTION,error.what());
    }
}

const OrtCustomOp convolution=[] {
    OrtCustomOp op{};
    op.version=ORT_API_VERSION;
    op.CreateKernelV2=[](const OrtCustomOp*,const OrtApi* api,const OrtKernelInfo* info,void** state)->OrtStatus* {
        std::int64_t stride=0,pad=0,has_bias=0;
        RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,"stride",&stride));
        RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,"pad",&pad));
        RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,"has_bias",&has_bias));
        if (stride<1 || stride>128 || pad<0 || pad>128 || (has_bias!=0 && has_bias!=1 && has_bias!=4 && has_bias!=8 && has_bias!=33))
            return api->CreateStatus(ORT_INVALID_ARGUMENT,"Invalid convolution attributes");
        *state=new Kernel{api,stride,pad,has_bias};
        return nullptr;
    };
    op.KernelComputeV2=compute;
    op.KernelDestroy=[](void* state) { delete static_cast<Kernel*>(state); };
    op.GetName=[](const OrtCustomOp*)->const char* { return "FusedProjection"; };
    op.GetExecutionProviderType=[](const OrtCustomOp*)->const char* { return "CPUExecutionProvider"; };
    op.GetInputTypeCount=[](const OrtCustomOp*)->std::size_t { return 3; };
    op.GetOutputTypeCount=[](const OrtCustomOp*)->std::size_t { return 1; };
    auto fp32=[](const OrtCustomOp*,std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    op.GetInputType=fp32;
    op.GetOutputType=fp32;
    auto required=[](const OrtCustomOp*,std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    op.GetInputCharacteristic=required;
    op.GetOutputCharacteristic=required;
    op.GetInputMemoryType=[](const OrtCustomOp*,std::size_t) { return OrtMemTypeDefault; };
    op.GetStartVersion=[](const OrtCustomOp*) { return 1; };
    op.GetEndVersion=[](const OrtCustomOp*) { return 1; };
    return op;
}();

class Domain {
public:
    OrtCustomOpDomain* handle=nullptr;
    const OrtApi* api=nullptr;
    ~Domain() { if (handle) api->ReleaseCustomOpDomain(handle); }
};
}  // namespace

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base) {
    const auto api=base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL,"Required ONNX Runtime custom operator API is unavailable");
    static Domain domain;
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (!domain.handle) {
        OrtCustomOpDomain* created=nullptr;
        RETURN_IF_ERROR(api->CreateCustomOpDomain(domain_name,&created));
        if (auto status=api->CustomOpDomain_Add(created,&convolution)) {
            api->ReleaseCustomOpDomain(created);
            return status;
        }
        domain.api=api;
        domain.handle=created;
    }
    return api->AddCustomOpDomain(options,domain.handle);
}
