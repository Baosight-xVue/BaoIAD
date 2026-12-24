#include "Binding.h"
#include "onnxruntime_c_api.h"
#include <mutex>
namespace {
constexpr char domain_name[]="com.baoiad.blocks";
#define RETURN_IF_ERROR(expr) do { if(auto s=(expr))return s; }while(false)
struct Kernel { const OrtApi* api; int id,code,len,out; };
OrtStatus* ORT_API_CALL compute(void* state,OrtKernelContext* ctx){
 const auto& k=*static_cast<const Kernel*>(state);
 const auto& api=*k.api;
 const OrtValue* x=nullptr; OrtValue* y=nullptr;
 RETURN_IF_ERROR(api.KernelContext_GetInput(ctx,0,&x));
 OrtTensorTypeAndShapeInfo* info=nullptr;
 RETURN_IF_ERROR(api.GetTensorTypeAndShape(x,&info));
 size_t n=0;
 auto status=api.GetTensorShapeElementCount(info,&n);
 api.ReleaseTensorTypeAndShapeInfo(info);
 if(status)return status;
 if(n!=size_t(k.len))return api.CreateStatus(ORT_INVALID_ARGUMENT,"Invalid block input size");
 const void* src=nullptr;void* dst=nullptr;int64_t shape[1]={k.out};
 RETURN_IF_ERROR(api.GetTensorData(x,&src));
 RETURN_IF_ERROR(api.KernelContext_GetOutput(ctx,0,shape,1,&y));
 RETURN_IF_ERROR(api.GetTensorMutableData(y,&dst));
 if(execute(k.id,k.code,k.len,k.out,(const float*)src,(float*)dst))return api.CreateStatus(ORT_RUNTIME_EXCEPTION,"ATen block execution failed");
 return nullptr;
}
const OrtCustomOp block=[]{
 OrtCustomOp op{};op.version=ORT_API_VERSION;
 op.CreateKernelV2=[](const OrtCustomOp*,const OrtApi* api,const OrtKernelInfo* info,void** state)->OrtStatus*{
  int64_t v[4];int i=0;
  for(const char* key:{"slot","tag","input_size","output_size"}){
   RETURN_IF_ERROR(api->KernelInfoGetAttribute_int64(info,key,&v[i]));
   if(v[i]<0 || v[i]>INT32_MAX)return api->CreateStatus(ORT_INVALID_ARGUMENT,"Invalid block attribute");
   ++i;
  }
  if(!valid(v[0],v[1],v[2],v[3]))return api->CreateStatus(ORT_INVALID_ARGUMENT,"Invalid block descriptor");
  *state=new Kernel{api,int(v[0]),int(v[1]),int(v[2]),int(v[3])};return nullptr;
 };
 op.KernelComputeV2=compute;
 op.KernelDestroy=[](void* v){delete static_cast<Kernel*>(v);};
 op.GetName=[](const OrtCustomOp*)->const char*{return "AtenBlock";};
 op.GetExecutionProviderType=[](const OrtCustomOp*)->const char*{return "CPUExecutionProvider";};
 op.GetInputTypeCount=[](const OrtCustomOp*)->size_t{return 1;};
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
        if (auto status=api->CustomOpDomain_Add(created,&block)) {
            api->ReleaseCustomOpDomain(created);
            return status;
        }
        domain.api=api;
        domain.handle=created;
    }
    return api->AddCustomOpDomain(options,domain.handle);
}
