// SPDX-License-Identifier: Apache-2.0
// TensorRT 10.8 plugin, builder, and deserializing inference session. No PyTorch.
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
constexpr auto typeName="BaoIADProjectionFP32";
constexpr auto version="1";
struct Config {
    int c,h,w,k,o,s,p,bias;
    __host__ __device__ int oh() const {return (h+2*p-k)/s+1;}
    __host__ __device__ int ow() const {return (w+2*p-k)/s+1;}
    bool valid() const {
        return c>0 && c<=4096 && o>0 && o<=8192 && k>0 && k<=128 && s>0 && s<=128 &&
               p>=0 && p<=128 && h>0 && h<=16384 && w>0 && w<=16384 &&
               h+2*p>=k && w+2*p>=k && (bias==0 || bias==1 ||
                   (bias==33 && c==3 && k==s && p==0 && k%2==0 && h%k==0 && w%k==0 && o%16==0) ||
                   ((bias==4 || bias==8) && k==1 && s==1 && p==0 && c%16==0 && o%16==0)) &&
               1LL*c*h*w<=INT32_MAX && 1LL*o*oh()*ow()<=INT32_MAX &&
               1LL*k*k*c*o<=INT32_MAX && 1LL*k*k*c<=262144;
    }
};
static_assert(sizeof(Config)==8*sizeof(int32_t));
class Log final: public ILogger {
    void log(Severity severity, char const* msg) noexcept override {
        if (severity<=Severity::kERROR) std::fprintf(stderr,"TensorRT: %s\n",msg);
    }
};
Log logger;
__device__ int exponent(float x) {return (__float_as_uint(x)>>23)&255;}
__device__ float half_value(float x) {return __half2float(__float2half_rn(x));}
template<int group>
__device__ float grouped(Config d, int pos, int channel, float const* x, float const* weight) {
    float value=0;
    for (int k=0;k<d.c;k+=group) {
        float terms[group];
        int power=max(exponent(value),27);
        #pragma unroll
        for (int j=0;j<group;++j) {
            const float a=half_value(x[(k+j)*d.h*d.w+pos]);
            const float b=half_value(weight[(k+j)*d.o+channel]);
            terms[j]=__fmul_rn(a,b);
            if (terms[j]!=0) power=max(power,max(exponent(a),113)+max(exponent(b),113)-127);
        }
        const float factor=__uint_as_float((278-power)<<23);
        int sum=__float2int_rz(__fmul_rn(value,factor));
        #pragma unroll
        for (int j=0;j<group;++j) sum+=__float2int_rz(__fmul_rn(terms[j],factor));
        value=__fmul_rn(__int2float_rz(sum),__uint_as_float((power-24)<<23));
    }
    return half_value(value);
}
__device__ float tf32(float v) {return __uint_as_float((__float_as_uint(v)+0x1000u)&0xffffe000u);}
__device__ float patch(Config d,int pos,int col,float const* x,float const* weights) {
    const int y=(pos/d.ow())*d.k, z=(pos%d.ow())*d.k;
    float acc=0;
    for (int t=0;t<d.k*d.k*3;t+=4) {
        float terms[4];
        int power=max(exponent(acc),27);
        #pragma unroll
        for (int i=0;i<4;++i) {
            int idx=t+i;
            const float a=tf32(x[((idx%3)*d.h+y+idx/(3*d.k))*d.w+z+(idx/3)%d.k]);
            const float b=tf32(weights[idx*d.o+col]);
            terms[i]=__fmul_rn(a,b);
            if (terms[i]!=0) power=max(power,exponent(a)+exponent(b)-127);
        }
        const float factor=__uint_as_float((278-power)<<23);
        int sum=__float2int_rz(__fmul_rn(acc,factor));
        #pragma unroll
        for (int i=0;i<4;++i) sum+=__float2int_rz(__fmul_rn(terms[i],factor));
        acc=__fmul_rn(__int2float_rz(sum),__uint_as_float((power-24)<<23));
    }
    return acc;
}
__global__ void project(Config d, float const* image, float const* weight,
                         float const* bias, float* output) {
    unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    int pixels=d.oh()*d.ow();
    if (index>=static_cast<unsigned>(pixels*d.o)) return;
    int channel=index%d.o, pos=index/d.o;
    if (d.bias==33) {
        output[channel*pixels+pos]=__fadd_rn(patch(d,pos,channel,image,weight),bias[channel]);
        return;
    }
    if (d.bias==4 || d.bias==8) {
        output[channel*pixels+pos]=(d.bias==4 ? grouped<4>(d,pos,channel,image,weight)
                                              : grouped<8>(d,pos,channel,image,weight));
        return;
    }
    int iy=(pos/d.ow())*d.s-d.p, ix=(pos%d.ow())*d.s-d.p;
    float sum=0.0f;
    int offset=channel;
    for (int i=0;i<d.k;++i) {
        for (int j=0;j<d.k;++j) {
            bool inside=(iy+i>=0 && ix+j>=0 && iy+i<d.h && ix+j<d.w);
            for (int z=0;z<d.c;++z) {
                float value=inside ? image[(z*d.h+iy+i)*d.w+ix+j] : 0.0f;
                sum=__fmaf_rn(value,weight[offset],sum);
                offset+=d.o;
            }
        }
    }
    output[channel*pixels+pos]=d.bias ? __fadd_rn(sum,bias[channel]) : sum;
}
bool shape(Dims const& a,int n,int c,int h,int w) {
    return a.nbDims==4 && a.d[0]==n && a.d[1]==c && a.d[2]==h && a.d[3]==w;
}
class Projection final : public IPluginV2DynamicExt {
    Config d;
public:
    explicit Projection(Config config):d(config) {}
    char const* getPluginType() const noexcept override {return typeName;}
    char const* getPluginVersion() const noexcept override {return version;}
    int32_t getNbOutputs() const noexcept override {return 1;}
    int32_t initialize() noexcept override {return d.valid()?0:1;}
    void terminate() noexcept override {}
    void destroy() noexcept override {delete this;}
    void setPluginNamespace(char const*) noexcept override {}
    char const* getPluginNamespace() const noexcept override {return "";}
    Projection* clone() const noexcept override {return new(std::nothrow) Projection(d);}
    size_t getSerializationSize() const noexcept override {return sizeof(d);}
    void serialize(void* buffer) const noexcept override {std::memcpy(buffer,&d,sizeof(d));}
    DataType getOutputDataType(int32_t,DataType const*,int32_t) const noexcept override {
        return DataType::kFLOAT;
    }
    DimsExprs getOutputDimensions(int32_t index,DimsExprs const*,int32_t n,IExprBuilder& b) noexcept override {
        DimsExprs out{};
        if (index!=0 || n!=3 || !d.valid()) {out.nbDims=-1;return out;}
        out.nbDims=4;
        out.d[0]=b.constant(1);out.d[1]=b.constant(d.o);
        out.d[2]=b.constant(d.oh());out.d[3]=b.constant(d.ow());
        return out;
    }
    bool supportsFormatCombination(int32_t i,PluginTensorDesc const* a,int32_t n,int32_t m) noexcept override {
        return n==3 && m==1 && i>=0 && i<4 && a[i].type==DataType::kFLOAT &&
               a[i].format==TensorFormat::kLINEAR;
    }
    void configurePlugin(DynamicPluginTensorDesc const*,int32_t,
                         DynamicPluginTensorDesc const*,int32_t) noexcept override {}
    size_t getWorkspaceSize(PluginTensorDesc const*,int32_t,PluginTensorDesc const*,int32_t)
        const noexcept override {return 0;}
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,
                    void const* const* x,void* const* y,void*,cudaStream_t stream) noexcept override {
        if (!shape(in[0].dims,1,d.c,d.h,d.w) || !shape(in[1].dims,d.k,d.k,d.c,d.o)
                || !shape(in[2].dims,1,1,1,d.o) || !shape(out[0].dims,1,d.o,d.oh(),d.ow())) return 1;
        const auto blocks=(1LL*d.o*d.oh()*d.ow()+255)/256;
        project<<<blocks,256,0,stream>>>(d,static_cast<float const*>(x[0]),
            static_cast<float const*>(x[1]),static_cast<float const*>(x[2]),static_cast<float*>(y[0]));
        return cudaPeekAtLastError()==cudaSuccess ? 0:1;
    }
};
class Creator final : public IPluginCreator {
    PluginField field{"geometry",nullptr,PluginFieldType::kINT32,8};
    PluginFieldCollection fields{1,&field};
public:
    char const* getPluginName() const noexcept override {return typeName;}
    char const* getPluginVersion() const noexcept override {return version;}
    PluginFieldCollection const* getFieldNames() noexcept override {return &fields;}
    IPluginV2* createPlugin(char const* name,PluginFieldCollection const* f) noexcept override {
        if (!f || f->nbFields!=1 || !f->fields || !f->fields->name ||
            std::strcmp(f->fields->name,"geometry") || f->fields->type!=PluginFieldType::kINT32 ||
            f->fields->length!=8) return nullptr;
        return deserializePlugin(name,f->fields->data,sizeof(Config));
    }
    IPluginV2* deserializePlugin(char const*,void const* src,size_t size) noexcept override {
        Config d{};
        if (size!=sizeof(d) || !src) return nullptr;
        std::memcpy(&d,src,size);
        return d.valid()? new(std::nothrow) Projection(d):nullptr;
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
    check(d.valid(),"Invalid projection geometry");
    return d;
}
} // namespace baoiad_trt
using namespace baoiad_trt;

extern "C" void* baoiad_trt_build(const int* dims,const float* weights,const float* bias,size_t* size) {
    try {
        Config d=config(dims);
        Projection plugin(d);
        auto builder=own(createInferBuilder(logger));
        auto network=own(builder->createNetworkV2(0));
        auto cfg=own(builder->createBuilderConfig());
        cfg->clearFlag(BuilderFlag::kTF32);
        cfg->setBuilderOptimizationLevel(0);
        cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE,64U<<20);
        auto x=network->addInput("image",DataType::kFLOAT,Dims4(1,d.c,d.h,d.w));
        auto w=network->addConstant(Dims4(d.k,d.k,d.c,d.o),Weights{DataType::kFLOAT,weights,1LL*d.k*d.k*d.c*d.o});
        auto b=network->addConstant(Dims4(1,1,1,d.o),Weights{DataType::kFLOAT,bias,d.o});
        check(x && w && b,"Cannot create projection inputs");
        ITensor* args[]={x,w->getOutput(0),b->getOutput(0)};
        auto layer=network->addPluginV2(args,3,plugin);
        check(layer && layer->getOutput(0),"Cannot create projection plugin");
        layer->setName("learned_image_projection");
        auto out=layer->getOutput(0);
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
              shape(s.net->getTensorShape("image"),1,d.c,d.h,d.w) &&
              shape(s.net->getTensorShape("features"),1,d.o,d.oh(),d.ow()),
              "Unexpected TensorRT graph I/O");
        s.ctx=own(s.net->createExecutionContext());
        int low=0,high=0;
        gpu(cudaDeviceGetStreamPriorityRange(&low,&high));
        gpu(cudaStreamCreateWithPriority(&s.stream,cudaStreamNonBlocking,low));
        s.nin=sizeof(float)*d.c*d.h*d.w;
        s.nout=sizeof(float)*d.o*d.oh()*d.ow();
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
