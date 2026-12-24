// SPDX-License-Identifier: Apache-2.0
// Self-contained FP32 convolution for image stems and patch projections.
// Native input/output: NCHW. Learned weights: HWIO. Bias is applied last.
// No framework calls, precomputed features, or data-dependent calibration.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#if defined(__AVX512F__) || defined(__aarch64__)
#include "GroupedHalf.hpp"
#define BAOIAD_HAS_GROUPED_PROJECTION 1
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace baoiad {
struct Geometry {
    int n, c, h, w, k, o, stride, pad;
    // Serialized last integer in the v1 ABI. 0/1 select FP32 without/with
    // bias. 4/8 select grouped FP16. 33 selects TF32 products with FP32 bias.
    int reduction = 0;
    int oh() const { return (h + 2 * pad - k) / stride + 1; }
    int ow() const { return (w + 2 * pad - k) / stride + 1; }
    void check() const {
        if (reduction==32 && (c!=3 || k!=stride || pad!=0 || o%16 || n!=1 || k<1 || k>128 ||
                              (k%2)!=0 || h%k || w%k))
            throw std::invalid_argument("Invalid TF32 patch projection");
        if (reduction && reduction!=32 && ((reduction!=4 && reduction!=8) || c%16 || o%16 || n!=1 ||
                          stride!=1 || pad!=0 || k!=1))
            throw std::invalid_argument("Invalid grouped patch projection");
        if (n < 1 || n > 256 || c < 1 || c > 4096 || h < 1 || h > 16384 ||
            w < 1 || w > 16384 || k < 1 || k > 128 || o < 1 || o > 8192 ||
            stride <= 0 || stride > 128 || pad < 0 || pad > 128 ||
            h + 2 * pad < k || w + 2 * pad < k ||
            1LL * n*c*h*w > INT32_MAX || 1LL*n*o*oh()*ow() > INT32_MAX ||
            1LL * k*k*c*o > INT32_MAX || 1LL*k*k*c > 262144)
            throw std::invalid_argument("Unsupported projection dimensions");
    }
};

#if defined(__AVX512F__)
using Vec = __m512;
constexpr int lanes=16;
inline Vec load(const float* p) { return _mm512_loadu_ps(p); }
inline void store(float* p, Vec x) { _mm512_storeu_ps(p,x); }
inline Vec update(Vec a, Vec b, float x) { return _mm512_fmadd_ps(_mm512_set1_ps(x), b, a); }
#elif defined(__aarch64__)
using Vec = float32x4_t;
constexpr int lanes=4;
inline Vec load(const float* p) { return vld1q_f32(p); }
inline void store(float* p, Vec x) { vst1q_f32(p,x); }
inline Vec update(Vec a, Vec b, float x) { return vfmaq_n_f32(a,b,x); }
#else
using Vec = float;
constexpr int lanes=1;
inline Vec load(const float* p) { return *p; }
inline void store(float* p, Vec x) { *p=x; }
inline Vec update(Vec a, Vec b, float x) { return std::fma(b,x,a); }
#endif

// Vectorize along output channels, never across the ordered reduction.
template <int rows, int cols>
inline void block(const float* values, int depth, const float* weights, int outputs,
                  float* result) {
    Vec sums[rows][cols]={};
    for (int t=0; t<depth; ++t) {
        Vec kernel[cols];
        for (int j=0; j<cols; ++j) kernel[j]=load(weights+t*outputs+j*lanes);
        for (int r=0; r<rows; ++r)
            for (int j=0; j<cols; ++j)
                sums[r][j]=update(sums[r][j],kernel[j],values[t*rows+r]);
    }
    for (int r=0; r<rows; ++r)
        for (int j=0; j<cols; ++j)
            store(result+r*cols*lanes+j*lanes,sums[r][j]);
}

inline void project(const Geometry& d, const float* x, const float* w, const float* bias, float* y) {
    d.check();
    if (!x || !w || !y) throw std::invalid_argument("Missing projection data");
    if (d.reduction) {
#ifdef BAOIAD_HAS_GROUPED_PROJECTION
        if (d.reduction==32) {
            grouped::patch_tf32(d.h,d.w,d.k,d.o,x,w,bias,y);
            return;
        }
        if (bias) throw std::invalid_argument("Grouped projection has no bias");
        if (d.reduction==4) grouped::project<4>(d.h*d.w,d.c,d.o,x,w,y);
        else grouped::project<8>(d.h*d.w,d.c,d.o,x,w,y);
        return;
#else
        throw std::runtime_error("Grouped projection requires AVX512F or AArch64");
#endif
    }
    constexpr int m=4, cols=4, tile=lanes*cols;
    const int oh=d.oh(), ow=d.ow(), pixels=oh*ow, depth=d.k*d.k*d.c;
    std::vector<float> values(m*depth);
    alignas(64) float partial[m*tile];
    for (int b=0; b<d.n; ++b) {
        for (int pos=0; pos<pixels; pos+=m) {
            const int available=std::min(pixels-pos,m);
            for (int a=0; a<m; ++a) {
                const int iy=(pos+a)/ow*d.stride-d.pad, ix=(pos+a)%ow*d.stride-d.pad;
                int t=0;
                for (int i=0; i<d.k; ++i) for (int j=0; j<d.k; ++j) {
                    const bool valid=a<available && iy+i>=0 && iy+i<d.h && ix+j>=0 && ix+j<d.w;
                    for (int c=0; c<d.c; ++c, ++t)
                        values[t*m+a]=valid ? x[((b*d.c+c)*d.h+iy+i)*d.w+ix+j] : 0.0f;
                }
            }
            int channel=0;
            for (; channel+lanes<=d.o;) {
                const int width=channel+tile<=d.o ? tile : lanes;
                if (width==tile)
                    block<m,cols>(values.data(),depth,w+channel,d.o,partial);
                else
                    block<m,1>(values.data(),depth,w+channel,d.o,partial);
                for (int j=0; j<width; ++j) {
                    const int oc=channel+j;
                    float* dst=y+(b*d.o+oc)*pixels+pos;
                    for (int a=0; a<available; ++a) {
                        const float v=partial[a*width+j];
                        dst[a]=bias ? v+bias[oc] : v;
                    }
                }
                channel+=width;
            }
            for (; channel<d.o; ++channel) {
                for (int a=0; a<available; ++a) {
                    float v=0;
                    for (int t=0; t<depth; ++t)
                        v=std::fma(values[t*m+a],w[t*d.o+channel],v);
                    y[(b*d.o+channel)*pixels+pos+a]=bias ? v+bias[channel] : v;
                }
            }
        }
    }
}
}  // namespace baoiad
