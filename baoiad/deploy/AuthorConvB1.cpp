#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

#include <ATen/Functions.h>
#include <ATen/core/grad_mode.h>
#include "onnxruntime_c_api.h"

namespace {
constexpr char domain_name[] = "com.baoiad.patchcore";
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
    if (rank != shape.size()) return api.CreateStatus(ORT_INVALID_ARGUMENT,"Expected a four-dimensional original PatchCore tensor");
    const void* raw = nullptr;
    RETURN_IF_ERROR(api.GetTensorData(value,&raw));
    data = static_cast<const float*>(raw);
    return nullptr;
}

struct Kernel {
    const OrtApi* api;
    std::int64_t stride;
    std::int64_t pad;
};

OrtStatus* ORT_API_CALL compute(void* opaque,OrtKernelContext* context) {
    const auto& kernel = *static_cast<const Kernel*>(opaque);
    const auto& api = *kernel.api;
    const float *x=nullptr,*w=nullptr;
    Shape x_shape{},w_shape{};
    RETURN_IF_ERROR(input(api,context,0,x_shape,x));
    RETURN_IF_ERROR(input(api,context,1,w_shape,w));
    if (x_shape[0] != 1 || x_shape[1] != w_shape[1] ||
        w_shape[2] != w_shape[3] || w_shape[2] != 2 * kernel.pad + 1)
        return api.CreateStatus(ORT_INVALID_ARGUMENT,"Unexpected signed PatchCore convolution dimensions");
    Shape output_shape{1,w_shape[0],(x_shape[2] - 1) / kernel.stride + 1,
                                   (x_shape[3] - 1) / kernel.stride + 1};
    OrtValue* output = nullptr;
    RETURN_IF_ERROR(api.KernelContext_GetOutput(context,0,output_shape.data(),output_shape.size(),&output));
    void* destination = nullptr;
    RETURN_IF_ERROR(api.GetTensorMutableData(output,&destination));
    try {
        at::NoGradGuard guard;
        const auto data=at::from_blob(const_cast<float*>(x),x_shape);
        const auto weights=at::from_blob(const_cast<float*>(w),w_shape);
        constexpr std::array<std::int64_t,2> unit{1,1};
        const std::array<std::int64_t,2> step{kernel.stride,kernel.stride};
        const std::array<std::int64_t,2> padding{kernel.pad,kernel.pad};
        const auto result=at::conv2d(data,weights,std::nullopt,step,padding,unit,1).contiguous();
        std::memcpy(destination,result.const_data_ptr<float>(),result.nbytes());
        return nullptr;
    } catch (const std::exception& error) {
        return api.CreateStatus(ORT_RUNTIME_EXCEPTION,error.what());
    }
}

const OrtCustomOp convolution=[] {
    OrtCustomOp op{};
    op.version=ORT_API_VERSION;
    op.CreateKernelV2=[](const OrtCustomOp*,const OrtApi* api,const OrtKernelInfo* info,void** state)->OrtStatus* {
        std::int64_t stride=0,pad=0;
        RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,"stride",&stride));
        RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,"pad",&pad));
        if ((stride != 1 && stride != 2) || (pad != 0 && pad != 1 && pad != 3))
            return api->CreateStatus(ORT_INVALID_ARGUMENT,"Unexpected signed PatchCore convolution attributes");
        *state=new Kernel{api,stride,pad};
        return nullptr;
    };
    op.KernelComputeV2=compute;
    op.KernelDestroy=[](void* state) { delete static_cast<Kernel*>(state); };
    op.GetName=[](const OrtCustomOp*)->const char* { return "AuthorConvB1"; };
    op.GetExecutionProviderType=[](const OrtCustomOp*)->const char* { return "CPUExecutionProvider"; };
    op.GetInputTypeCount=[](const OrtCustomOp*)->std::size_t { return 2; };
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
