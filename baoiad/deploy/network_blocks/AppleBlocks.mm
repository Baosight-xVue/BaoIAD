#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include "Binding.h"
#include <vector>
#include <cstring>
namespace {
using Shape=NSArray<NSNumber*>*;
BOOL fail(NSError **err,NSString* what){
 if(err)*err=[NSError errorWithDomain:@"BaoIADBlock" code:1 userInfo:@{NSLocalizedDescriptionKey:what}];
 return NO;
}
bool ok(Shape dims,int len){
 if(!dims.count || dims.lastObject.longLongValue!=len)return false;
 for(NSUInteger i=0;i+1<dims.count;++i)if(dims[i].longLongValue!=1)return false;
 return true;
}
bool good(MLMultiArray* t,int n){
 return t.dataType==MLMultiArrayDataTypeFloat32 && ok(t.shape,n) && t.strides.lastObject.integerValue==1 && t.dataPointer;
}
}
@interface BaoIADATenBlock : NSObject<MLCustomLayer>
@end
@implementation BaoIADATenBlock {
 int _slot,_tag,_nin,_nout;
}
- (instancetype)initWithParameterDictionary:(NSDictionary<NSString*,id>*)p error:(NSError**)error {
 self=[super init];
 if(!self)return nil;
 for (NSString* k in @[@"slot",@"tag",@"nin",@"nout"])
   if (![p[k] isKindOfClass:NSNumber.class]){ fail(error,@"Network block descriptor"); return nil; }
 _slot=[p[@"slot"] intValue];_tag=[p[@"tag"] intValue];_nin=[p[@"nin"] intValue];_nout=[p[@"nout"] intValue];
 if(!valid(_slot,_tag,_nin,_nout)){fail(error,@"Bad block ID");return nil;}
 return self;
}
- (BOOL)setWeightData:(NSArray<NSData*>*)weights error:(NSError**)error {
 return weights.count==0 ? YES:fail(error,@"Expected external parameters");
}
- (NSArray<Shape>*)outputShapesForInputShapes:(NSArray<Shape>*)shapes error:(NSError**)error {
 if(shapes.count!=1 || !ok(shapes[0],_nin)){fail(error,@"Unexpected input shape");return nil;}
 NSMutableArray* dst=[shapes[0] mutableCopy];dst[dst.count-1]=@(_nout);
 return @[dst];
}
- (BOOL)evaluateOnCPUWithInputs:(NSArray<MLMultiArray*>*)x outputs:(NSArray<MLMultiArray*>*)y error:(NSError**)err {
 if(x.count!=1 || y.count!=1 || !good(x[0],_nin) || !good(y[0],_nout))return fail(err,@"Unexpected array shape or stride");
 if(execute(_slot,_tag,_nin,_nout,(const float*)x[0].dataPointer,(float*)y[0].dataPointer))return fail(err,@"Block execution failed");
 return YES;
}
@end
