// Custom block interface. No Python function pointer is read from the graph.
// The trusted caller installs a process-local dispatch table before inference.
#pragma once
#include <atomic>
#include <cstdint>
namespace {
using Dispatch=int(*)(int,int,int,int,const float*,float*,void*);
std::atomic<Dispatch> dispatch{nullptr};
inline bool valid(int id,int code,int len,int out){
 return id>=0 && id<1000000 && code>0 && len>0 && out>0;
}
inline int execute(int id,int code,int len,int out,const float* x,float* y,void* stream=nullptr){
 auto fn=dispatch.load();
 if(!fn||!x||!y||!valid(id,code,len,out))return 1;
 return fn(id,code,len,out,x,y,stream);
}
}
extern "C" __attribute__((visibility("default"))) void baoiad_bind_blocks(Dispatch fn){dispatch.store(fn);}
