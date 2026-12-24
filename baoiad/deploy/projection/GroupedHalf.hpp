// SPDX-License-Identifier: Apache-2.0
// Groupwise arithmetic for a learned pointwise map of packed image patches.
// FP16 operands are carried losslessly in FP32 buffers. The tested layouts
// are explicit policies, not a claim about other CUDA kernels or devices.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace baoiad { namespace grouped {
#if defined(__AVX512F__)
using V = __m512;
using I = __m512i;
constexpr int width=16;
inline V read(const float* p) {return _mm512_loadu_ps(p);}
inline void write(float* p,V v) {_mm512_storeu_ps(p,v);}
inline V splat(float x) {return _mm512_set1_ps(x);}
inline I fill(int v) {return _mm512_set1_epi32(v);}
inline V half(V v) {
    return _mm512_cvtph_ps(_mm512_cvtps_ph(v,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
}
inline V times(V a,V b) {return _mm512_mul_ps(a,b);}
inline I exponent(V v) {return _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v),23),fill(255));}
inline I maximum(I a,I b) {return _mm512_max_epi32(a,b);}
inline I add(I a,I b) {return _mm512_add_epi32(a,b);}
inline I sub(I a,I b) {return _mm512_sub_epi32(a,b);}
inline V power(I i) {return _mm512_castsi512_ps(_mm512_slli_epi32(i,23));}
inline I align(V v,V factor) {return _mm512_cvttps_epi32(times(v,factor));}
inline V truncate(I v) {return _mm512_cvt_roundepi32_ps(v,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);}
inline I nonzero(V v,I choice,I other) {
    return _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(v,splat(0),_CMP_NEQ_OQ),other,choice);
}
#elif defined(__aarch64__)
using V = float32x4_t;
using I = int32x4_t;
constexpr int width=4;
inline V read(const float* p) {return vld1q_f32(p);}
inline void write(float* p,V v) {vst1q_f32(p,v);}
inline V splat(float x) {return vdupq_n_f32(x);}
inline I fill(int v) {return vdupq_n_s32(v);}
inline V half(V v) {return vcvt_f32_f16(vcvt_f16_f32(v));}
inline V times(V a,V b) {return vmulq_f32(a,b);}
inline I exponent(V v) {return vandq_s32(vshrq_n_s32(vreinterpretq_s32_f32(v),23),fill(255));}
inline I maximum(I a,I b) {return vmaxq_s32(a,b);}
inline I add(I a,I b) {return vaddq_s32(a,b);}
inline I sub(I a,I b) {return vsubq_s32(a,b);}
inline V power(I i) {return vreinterpretq_f32_s32(vshlq_n_s32(i,23));}
inline I align(V v,V factor) {return vcvtq_s32_f32(times(v,factor));}
inline V truncate(I v) {
    const auto mag=vabsq_s32(v);
    const auto rhs=maximum(sub(fill(8),vclzq_s32(mag)),fill(0));
    const auto rounded=vcvtq_f32_s32(vshlq_s32(vshlq_s32(mag,vnegq_s32(rhs)),rhs));
    return vbslq_f32(vcltq_s32(v,fill(0)),vnegq_f32(rounded),rounded);
}
inline I nonzero(V v,I choice,I other) {return vbslq_s32(vceqzq_f32(v),other,choice);}
#else
#error "Grouped FP16 projection requires AArch64 NEON or AVX512F"
#endif

// Each block aligns the old accumulator and all products to a common
// exponent. Products and the new accumulator are truncated toward zero.
template<int group,bool raw=true,bool tf=false>
inline V accumulate(V acc,const float* input,const float* weights,int outputs) {
    static_assert(group==4 || group==8, "expected four or eight terms");
    V products[group];
    I exp=maximum(exponent(acc),fill(27));
    for (int i=0;i<group;++i) {
        const auto lhs=splat(input[i]);
        const auto rhs=read(weights+i*outputs);
        products[i]=times(lhs,rhs);
        if constexpr (raw) {
            auto base=tf?exponent(lhs):maximum(exponent(lhs),fill(113));
            auto term=add(sub(base,fill(127)),tf?exponent(rhs):maximum(exponent(rhs),fill(113)));
            exp=nonzero(products[i],maximum(exp,term),exp);
        } else {
            exp=maximum(exp,exponent(products[i]));
        }
    }
    const auto factor=power(sub(fill(278),exp));
    I z=align(acc,factor);
    for (int i=0;i<group;++i) z=add(z,align(products[i],factor));
    return times(truncate(z),power(sub(exp,fill(24))));
}

template<int group,bool raw=true>
inline void project(int rows,int depth,int outputs,const float* x,const float* w,float* y) {
    if (!x || !w || !y || rows<1 || depth<group || depth>4096 || outputs<width || outputs>8192 ||
        outputs%width || depth%group || 1LL*rows*std::max(depth,outputs)>INT32_MAX)
        throw std::invalid_argument("Unsupported grouped projection");
    std::vector<float> kernel(depth*outputs),values(depth),result(outputs);
    for (int i=0;i<depth*outputs;i+=width) write(kernel.data()+i,half(read(w+i)));
    for (int row=0;row<rows;++row) {
        for (int i=0;i<depth;++i) values[i]=x[i*rows+row];
        if (depth%width) throw std::invalid_argument("Expected aligned patch width");
        for (int i=0;i<depth;i+=width) write(values.data()+i,half(read(values.data()+i)));
        for (int j=0;j<outputs;j+=width) {
            V acc=splat(0);
            for (int t=0;t<depth;t+=group)
                acc=accumulate<group,raw>(acc,values.data()+t,kernel.data()+t*outputs+j,outputs);
            write(result.data()+j,half(acc));
        }
        for (int j=0;j<outputs;++j) y[j*rows+row]=result[j];
    }
}
inline float tf32(float v) {
    std::uint32_t u;
    std::memcpy(&u,&v,sizeof(u));
    u=(u+0x1000u)&0xffffe000u;
    std::memcpy(&v,&u,sizeof(v));
    return v;
}

// Non-overlapping RGB patch projection. Channel groups follow H,W,C.
// The source SM80 path uses groups of four products and adds FP32 bias last.
inline void patch_tf32(int h,int w,int patch,int outputs,const float* x,const float* weights,
                       const float* bias,float* y) {
    if (!x || !weights || !bias || !y || patch<1 || patch>128 || h%patch || w%patch ||
        outputs%width || (3*patch*patch)%4)
        throw std::invalid_argument("Unsupported TF32 projection");
    const int oh=h/patch, ow=w/patch, depth=3*patch*patch;
    std::vector<float> kernel(depth*outputs), values(depth), row(outputs);
    for (int i=0;i<depth*outputs;++i) kernel[i]=tf32(weights[i]);
    for (int py=0;py<oh;++py) for (int px=0;px<ow;++px) {
        int at=0;
        for (int ky=0;ky<patch;++ky) for (int kx=0;kx<patch;++kx) for (int c=0;c<3;++c)
            values[at++]=tf32(x[(c*h+py*patch+ky)*w+px*patch+kx]);
        for (int j=0;j<outputs;j+=width) {
            V acc=splat(0);
            for (int t=0;t<depth;t+=4)
                acc=accumulate<4,true,true>(acc,values.data()+t,kernel.data()+t*outputs+j,outputs);
            write(row.data()+j,acc);
        }
        for (int j=0;j<outputs;++j) y[(j*oh+py)*ow+px]=row[j]+bias[j];
    }
}
}} // namespace baoiad::grouped
