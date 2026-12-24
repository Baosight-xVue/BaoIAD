// SPDX-License-Identifier: Apache-2.0
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include "FusedProjection.hpp"
#include <atomic>
#include <cstring>

namespace {
std::atomic<uint64_t> evaluations{0};
using Shape = NSArray<NSNumber *>*;

BOOL fail(NSError **error, NSString *why) {
    if (error)
        *error = [NSError errorWithDomain:@"BaoIADProjectionFP32" code:1
                                userInfo:@{NSLocalizedDescriptionKey:why}];
    return NO;
}

bool matches(Shape a, int channels, int h, int w) {
    const auto rank=a.count;
    if (rank < 3 || rank > 5) return false;
    for (NSUInteger i=0; i<rank-3; ++i) if (a[i].integerValue != 1) return false;
    return a[rank-3].integerValue==channels && a[rank-2].integerValue==h &&
           a[rank-1].integerValue==w;
}

// Core ML can use padded channel and row strides, including for small feature grids.
void transfer(MLMultiArray *tensor, float *dense, bool write) {
    Shape shape=tensor.shape;
    Shape strides=tensor.strides;
    const auto n=shape.count;
    if (tensor.dataType!=MLMultiArrayDataTypeFloat32 || n<3 || n!=strides.count)
        throw std::invalid_argument("Expected FP32 NCHW projection data");
    const auto c=shape[n-3].integerValue, h=shape[n-2].integerValue, w=shape[n-1].integerValue;
    const auto sc=strides[n-3].integerValue, sy=strides[n-2].integerValue, sx=strides[n-1].integerValue;
    auto data=static_cast<float*>(tensor.dataPointer);
    if (sx<1 || sy<1 || sc<1 || !data) throw std::invalid_argument("Bad Core ML tensor strides");
    for (NSInteger channel=0; channel<c; ++channel)
        for (NSInteger row=0; row<h; ++row) {
            auto line=data+channel*sc+row*sy;
            if (sx==1)
                std::memcpy(write?line:dense, write?dense:line, w*sizeof(float));
            else
                for (NSInteger col=0; col<w; ++col) {
                    if (write) line[col*sx]=dense[col]; else dense[col]=line[col*sx];
                }
            dense+=w;
        }
}
}

extern "C" int baoiad_grouped_abi() {return 1;}
extern "C" uint64_t baoiad_coreml_calls() {return evaluations.load();}

@interface BaoIADProjectionFP32 : NSObject<MLCustomLayer>
@end

@implementation BaoIADProjectionFP32 {
    baoiad::Geometry _d;
    bool _bias;
    NSArray<NSData *> *_parameters;
}

- (instancetype)initWithParameterDictionary:(NSDictionary<NSString*,id> *)parameters error:(NSError **)error {
    self=[super init];
    if (!self) return nil;
    for (NSString *key in @[@"channels",@"height",@"width",@"kernel",@"outputs",@"stride",@"pad",@"bias"])
        if (![parameters[key] isKindOfClass:NSNumber.class]) {
            fail(error,@"Expected integer layer parameters"); return nil;
        }
    _d={1,[parameters[@"channels"] intValue],[parameters[@"height"] intValue],
        [parameters[@"width"] intValue],[parameters[@"kernel"] intValue],
        [parameters[@"outputs"] intValue],[parameters[@"stride"] intValue],[parameters[@"pad"] intValue]};
    _bias=[parameters[@"bias"] boolValue];
    _d.reduction=[parameters[@"reduction"] intValue];
    try { _d.check(); }
    catch(const std::exception& e) { fail(error,[NSString stringWithUTF8String:e.what()]); return nil; }
    return self;
}

- (BOOL)setWeightData:(NSArray<NSData *> *)weights error:(NSError **)error {
    if (weights.count!=2 || weights[0].length!=sizeof(float)*_d.o*_d.k*_d.k*_d.c
            || weights[1].length!=sizeof(float)*_d.o)
        return fail(error,@"Wrong FP32 weight lengths");
    _parameters=[weights copy];
    return YES;
}

- (NSArray<NSArray<NSNumber *> *> *)outputShapesForInputShapes:(NSArray<NSArray<NSNumber *> *> *)inputs
                                                        error:(NSError **)error {
    if (inputs.count!=1 || !matches(inputs[0],_d.c,_d.h,_d.w)) {
        fail(error,@"Expected one NCHW image with frozen spatial dimensions"); return nil;
    }
    NSMutableArray *result=[inputs[0] mutableCopy];
    const auto n=result.count;
    result[n-3]=@(_d.o);result[n-2]=@(_d.oh());result[n-1]=@(_d.ow());
    return @[result];
}

- (BOOL)evaluateOnCPUWithInputs:(NSArray<MLMultiArray *> *)inputs
                        outputs:(NSArray<MLMultiArray *> *)outputs error:(NSError **)error {
    if (inputs.count!=1 || outputs.count!=1 || _parameters.count!=2 ||
        !matches(inputs[0].shape,_d.c,_d.h,_d.w) || !matches(outputs[0].shape,_d.o,_d.oh(),_d.ow()))
        return fail(error,@"Invalid projection tensor or layer state");
    try {
        std::vector<float> x(_d.c*_d.h*_d.w), y(_d.o*_d.oh()*_d.ow());
        transfer(inputs[0],x.data(),false);
        baoiad::project(_d,x.data(),static_cast<const float*>(_parameters[0].bytes),
                        _bias?static_cast<const float*>(_parameters[1].bytes):nullptr,y.data());
        transfer(outputs[0],y.data(),true);
        ++evaluations;
    } catch (const std::exception& e) {
        return fail(error,[NSString stringWithUTF8String:e.what()]);
    }
    return YES;
}
@end
