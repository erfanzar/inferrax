// Run from the source tree after building with clang -O2 -fobjc-arc
// -framework Foundation -framework Metal tools/gyro_qsa.m -o /tmp/gyro_qsa
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>

static NSString *section(NSString *src, NSString *start, NSString *end) {
    NSUInteger offset = [src rangeOfString:start].location;
    NSString *tail = [src substringFromIndex:offset];
    return [tail substringToIndex:NSMaxRange([tail rangeOfString:end])];
}
static float sample(void) { return (float)rand()/(float)RAND_MAX-0.5f; }

int main(void) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSString *a = [NSString stringWithContentsOfFile:@"native/attention.metal"
                                           encoding:NSUTF8StringEncoding error:nil];
    NSString *p = [NSString stringWithContentsOfFile:@"native/prefill.metal"
                                           encoding:NSUTF8StringEncoding error:nil];
    if (!queue || !a || !p) return 1;
    NSString *src = [@[@"#include <metal_stdlib>", @"#include <metal_tensor>",
        @"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
        @"using namespace metal;", section(a,@"struct AttentionShape {",@"};"),
        section(a,@"struct QsaShape {",@"};"),section(a,@"struct QsaRunParams {",@"};"),
        section(a,@"inline float logistic(",@"}"),
        section(p,@"kernel void prefill_gqa_qsa_sparse_nax(",@"\n}")] componentsJoinedByString:@"\n"];
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { NSLog(@"%@",err); return 2; }
    id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"prefill_gqa_qsa_sparse_nax"] error:&err];
    if (!pipe) { NSLog(@"%@",err); return 3; }
    enum { n=8, heads=24, dim=256, top=512, maxPos=32768, span=4*dim };
    uint32_t shape[12]={2,heads,dim,dim,0,2}, qsa[4]={4,128,4,top}, stop=0;
    id<MTLBuffer> kv=[dev newBufferWithLength:(maxPos+n)*span*2 options:0];
    id<MTLBuffer> queries=[dev newBufferWithLength:n*heads*dim*2*4 options:0];
    id<MTLBuffer> out=[dev newBufferWithLength:n*heads*dim*4 options:0];
    id<MTLBuffer> sel=[dev newBufferWithLength:n*top*4 options:0];
    if(!kv || !queries || !out || !sel)return 4;
    __fp16 *x=kv.contents;
    float *q=queries.contents, *y=out.contents;
    uint32_t *blocks=sel.contents;
    srand(38);
    for(unsigned i=0;i<(maxPos+n)*span;i++) x[i]=sample();
    for(unsigned i=0;i<n*heads*2*dim;i++) q[i]=sample()*3.f;
    for(unsigned test=0; test<2; test++){
        unsigned pos=test?maxPos:2046;
        uint32_t params[8]={pos,n,0,(pos+n)/4};
        for(unsigned t=0;t<n;t++)
            for(unsigned j=0;j<top;j++) blocks[t*top+j]=((pos+t+1)/4-1)-j*((pos+t+1)/4/top);
        memset(y,255,out.length);
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBytes:shape length:sizeof(shape) atIndex:0];
        [enc setBytes:qsa length:sizeof(qsa) atIndex:1];
        [enc setBytes:params length:sizeof(params) atIndex:2];
        [enc setBuffer:kv offset:0 atIndex:3];
        [enc setBuffer:queries offset:0 atIndex:4];
        [enc setBuffer:sel offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        [enc setBytes:&stop length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n,2,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return 5;}
        double err2=0, norm=0, worst=0;
        for(unsigned t=0;t<n;t++)for(unsigned h=0;h<heads;h++){
            unsigned length=pos+t+1, full=length/4, last=MIN(full,top)*4;
            float *qh=q+(t*heads+h)*2*dim;
            double total=0, sum[dim]={0};
            for(unsigned j=0;j<last+length%4;j++){
                unsigned token=j>=last?full*4+j-last:(full>top?blocks[t*top+j/4]*4+j%4:j);
                __fp16 *k=x+token*span+(h/12)*dim;
                double score=0;
                for(unsigned z=0;z<dim;z++)score+=(double)k[z]*qh[z];
                double w=exp(score/16.0);
                total+=w;
                for(unsigned z=0;z<dim;z++)sum[z]+=w*k[2*dim+z];
            }
            for(unsigned z=0;z<dim;z++){
                double ref=sum[z]/total/(1.+exp(-qh[dim+z]));
                double d=y[(t*heads+h)*dim+z]-ref;
                norm+=ref*ref;err2+=d*d;worst=fmax(worst,fabs(d));
            }
        }
        double rel=sqrt(err2/norm);
        printf("pos=%u relative L2=%.7g max abs=%.7g\n",pos,rel,worst);
        if(!isfinite(rel)||rel>0.001||worst>0.0001)return 6;
    }
    return 0;
  }
}
