// SPDX-License-Identifier: Apache-2.0
// TensorRT 10.8 plugin, builder, and deserializing inference session. Caller supplies CUDA kernels.
#include "Binding.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace baoiad_trt {
using namespace nvinfer1;
constexpr auto typeName="BaoIADATenBlock";
constexpr auto version="1";
struct Config {
    int slot,tag,nin,nout;
    bool valid() const {return ::valid(slot,tag,nin,nout);}
};
static_assert(sizeof(Config)==4*sizeof(int));
class Log final: public ILogger {
    void log(Severity severity, char const* msg) noexcept override {
        if (severity<=Severity::kERROR) std::fprintf(stderr,"TensorRT: %s\n",msg);
    }
};
Log logger;
class NetworkBlock final : public IPluginV2DynamicExt {
    Config d;
public:
    explicit NetworkBlock(Config config):d(config) {}
    char const* getPluginType() const noexcept override {return typeName;}
    char const* getPluginVersion() const noexcept override {return version;}
    int32_t getNbOutputs() const noexcept override {return 1;}
    int32_t initialize() noexcept override {return d.valid()?0:1;}
    void terminate() noexcept override {}
    void destroy() noexcept override {delete this;}
    void setPluginNamespace(char const*) noexcept override {}
    char const* getPluginNamespace() const noexcept override {return "";}
    NetworkBlock* clone() const noexcept override {return new(std::nothrow) NetworkBlock(d);}
    size_t getSerializationSize() const noexcept override {return sizeof(d);}
    void serialize(void* buffer) const noexcept override {std::memcpy(buffer,&d,sizeof(d));}
    DataType getOutputDataType(int32_t,DataType const*,int32_t) const noexcept override {
        return DataType::kFLOAT;
    }
    DimsExprs getOutputDimensions(int32_t index,DimsExprs const*,int32_t n,IExprBuilder& b) noexcept override {
        DimsExprs out{};
        if (index!=0 || n!=1 || !d.valid()) {out.nbDims=-1;return out;}
        out.nbDims=1;out.d[0]=b.constant(d.nout);return out;
    }
    bool supportsFormatCombination(int32_t i,PluginTensorDesc const* a,int32_t n,int32_t m) noexcept override {
        return n==1 && m==1 && i>=0 && i<2 && a[i].type==DataType::kFLOAT &&
               a[i].format==TensorFormat::kLINEAR;
    }
    void configurePlugin(DynamicPluginTensorDesc const*,int32_t,
                         DynamicPluginTensorDesc const*,int32_t) noexcept override {}
    size_t getWorkspaceSize(PluginTensorDesc const*,int32_t,PluginTensorDesc const*,int32_t)
        const noexcept override {return 0;}
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,
                    void const* const* x,void* const* y,void*,cudaStream_t stream) noexcept override {
        if (in[0].dims.nbDims!=1 || in[0].dims.d[0]!=d.nin ||
            out[0].dims.nbDims!=1 || out[0].dims.d[0]!=d.nout) return 1;
        return execute(d.slot,d.tag,d.nin,d.nout,static_cast<const float*>(x[0]),static_cast<float*>(y[0]),stream);
    }
};
class Creator final : public IPluginCreator {
    PluginField field{"geometry",nullptr,PluginFieldType::kINT32,4};
    PluginFieldCollection fields{1,&field};
public:
    char const* getPluginName() const noexcept override {return typeName;}
    char const* getPluginVersion() const noexcept override {return version;}
    PluginFieldCollection const* getFieldNames() noexcept override {return &fields;}
    IPluginV2* createPlugin(char const* name,PluginFieldCollection const* f) noexcept override {
        if (!f || f->nbFields!=1 || !f->fields || !f->fields->name ||
            std::strcmp(f->fields->name,"geometry") || f->fields->type!=PluginFieldType::kINT32 ||
            f->fields->length!=4) return nullptr;
        return deserializePlugin(name,f->fields->data,sizeof(Config));
    }
    IPluginV2* deserializePlugin(char const*,void const* src,size_t size) noexcept override {
        Config d{};
        if (size!=sizeof(d) || !src) return nullptr;
        std::memcpy(&d,src,size);
        return d.valid()? new(std::nothrow) NetworkBlock(d):nullptr;
    }
    void setPluginNamespace(char const*) noexcept override {}
    char const* getPluginNamespace() const noexcept override {return "";}
};
REGISTER_TENSORRT_PLUGIN(Creator);

void check(bool ok, const char* message) {if (!ok) throw std::runtime_error(message);}
void gpu(cudaError_t res) {if (res!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(res));}
template<class T> auto own(T* p) {
    check(p!=nullptr,"TensorRT allocation or serialization failed");
    return std::unique_ptr<T>(p);
}
struct Session {
    std::unique_ptr<IRuntime> rt;
    std::unique_ptr<ICudaEngine> net;
    std::unique_ptr<IExecutionContext> ctx;
    cudaStream_t stream=nullptr;
    float* x=nullptr;
    float* y=nullptr;
    size_t nin=0,nout=0;
    ~Session(){
        if (stream) cudaStreamSynchronize(stream);
        ctx.reset();
        if (x) cudaFree(x);
        if (y) cudaFree(y);
        if (stream) cudaStreamDestroy(stream);
    }
};

Config config(const int* dims) {
    Config d{};
    std::memcpy(&d,dims,sizeof(d));
    check(d.valid(),"Invalid network descriptor");
    return d;
}
} // namespace baoiad_trt
using namespace baoiad_trt;


extern "C" void* baoiad_trt_build(const int* dims,int count,size_t* size) {
    try {
        check(dims && count>0 && count<10000,"Invalid block count");
        Config d=config(dims);
        auto builder=own(createInferBuilder(logger));
        auto network=own(builder->createNetworkV2(0));
        auto cfg=own(builder->createBuilderConfig());
        cfg->clearFlag(BuilderFlag::kTF32);
        cfg->setBuilderOptimizationLevel(0);
        cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE,64U<<20);

        Dims dim{};dim.nbDims=1;dim.d[0]=d.nin;
        auto out=network->addInput("image",DataType::kFLOAT,dim);
        std::vector<std::unique_ptr<NetworkBlock>> plugins;
        for (int i=0;i<count;++i) {
            d=config(dims+i*4);
            plugins.emplace_back(new NetworkBlock(d));
            auto layer=network->addPluginV2(&out,1,*plugins.back());
            check(layer && layer->getOutput(0),"Cannot add ATen network block");
            char name[96];std::snprintf(name,sizeof(name),"block_%d_%d",d.slot,d.tag);
            layer->setName(name);
            out=layer->getOutput(0);
        }
        out->setName("features");network->markOutput(*out);
        auto plan=own(builder->buildSerializedNetwork(*network,*cfg));
        auto data=new unsigned char[plan->size()];
        std::memcpy(data,plan->data(),plan->size());
        *size=plan->size();return data;
    } catch (const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return nullptr;}
}
extern "C" void baoiad_trt_release(unsigned char* mem) {delete[] mem;}
extern "C" void* baoiad_trt_open(const int* dims,const void* plan,size_t size) {
    try {
        Config d=config(dims);
        auto session=std::make_unique<Session>();
        auto& s=*session;
        s.rt=own(createInferRuntime(logger));
        s.net=own(s.rt->deserializeCudaEngine(plan,size));
        check(s.net->getNbIOTensors()==2 &&
              s.net->getTensorIOMode("image")==TensorIOMode::kINPUT &&
              s.net->getTensorIOMode("features")==TensorIOMode::kOUTPUT &&
              s.net->getTensorDataType("image")==DataType::kFLOAT &&
              s.net->getTensorDataType("features")==DataType::kFLOAT &&

              s.net->getTensorShape("image").nbDims==1 &&
              s.net->getTensorShape("features").nbDims==1 &&
              s.net->getTensorShape("image").d[0]==d.nin &&
              s.net->getTensorShape("features").d[0]==d.nout,
              "Unexpected TensorRT graph I/O");
        s.ctx=own(s.net->createExecutionContext());
        int low=0,high=0;
        gpu(cudaDeviceGetStreamPriorityRange(&low,&high));
        gpu(cudaStreamCreateWithPriority(&s.stream,cudaStreamNonBlocking,low));
        s.nin=sizeof(float)*d.nin;
        s.nout=sizeof(float)*d.nout;
        gpu(cudaMalloc(&s.x,s.nin));gpu(cudaMalloc(&s.y,s.nout));
        check(s.ctx->setTensorAddress("image",s.x) && s.ctx->setTensorAddress("features",s.y),
              "Failed to bind TensorRT buffers");
        return session.release();
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return nullptr;}
}
extern "C" int baoiad_trt_run(Session* s,const float* x,float* y) {
    try {
        gpu(cudaMemcpyAsync(s->x,x,s->nin,cudaMemcpyHostToDevice,s->stream));
        check(s->ctx->enqueueV3(s->stream),"TensorRT enqueue failed");
        gpu(cudaMemcpyAsync(y,s->y,s->nout,cudaMemcpyDeviceToHost,s->stream));
        gpu(cudaStreamSynchronize(s->stream));
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
extern "C" void baoiad_trt_close(Session* s) {delete s;}
extern "C" int baoiad_trt_version() {return getInferLibVersion();}
extern "C" const char* baoiad_trt_device() {
    static cudaDeviceProp prop{};
    int index=0;
    if (cudaGetDevice(&index)!=cudaSuccess || cudaGetDeviceProperties(&prop,index)!=cudaSuccess) return nullptr;
    return prop.name;
}

extern "C" int device_copy(void* out, const void* in, size_t bytes, cudaStream_t stream) {
    return int(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToDevice,stream));
}
