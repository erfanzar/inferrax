// Run from the source tree after building with clang -O2 -fobjc-arc
// -framework Foundation -framework Metal tools/gyro_split.m -o /tmp/gyro_split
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
    if (!queue || !a) return 1;
    NSString *src=[@[@"#include <metal_stdlib>", @"using namespace metal;",
        section(a,@"struct AttentionShape {",@"};"),section(a,@"struct AttentionWindow {",@"};"),
        section(a,@"struct TreeMeta {",@"};"),section(a,@"struct QsaShape {",@"};"),
        section(a,@"struct QsaRunParams {",@"};"),section(a,@"inline float logistic(",@"}"),
        section(a,@"inline ulong gqa_scale_offset(",@"\n}"),section(a,@"inline ulong gqa_kv_i8_stride(",@"\n}"),
        section(a,@"inline char gqa_nibble(",@"\n}"),section(a,@"inline char4 gqa_v4(",@"\n}"),
        section(a,@"template <uint N, typename Vec>\ninline void gqa_qsa_sparse_split_multi_impl(",@"\n}"),
        section(a,@"kernel void gqa_qsa_sparse_split_multi(",@"\n}"),
        section(a,@"kernel void gqa_flash_reduce(",@"\n}")] componentsJoinedByString:@"\n"];
    NSError *err=nil;
    id<MTLLibrary> lib=[dev newLibraryWithSource:src options:nil error:&err];
    if(!lib){ NSLog(@"%@",err);return 2; }
    id<MTLComputePipelineState> part=[dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"gqa_qsa_sparse_split_multi"] error:&err];
    id<MTLComputePipelineState> reduce=[dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"gqa_flash_reduce"] error:&err];
    if(!part||!reduce||part.maxTotalThreadsPerThreadgroup<384)return 3;
    enum {H=24,D=256,N=7,Stride=784,Max=32771,U=519};
    uint32_t shape[12]={2,H,D,D,0,4},qsa[4]={4,128,4,512},stop=0,usize=U;
    struct {uint32_t enabled,count,pad[2];char meta[32];uint16_t mask[16];char rest[288];}
        tree={.enabled=1,.count=N,.mask={1,3,5,11,21,43,85}};
#define BUF(len) [dev newBufferWithLength:(len) options:MTLResourceStorageModeShared]
    id<MTLBuffer> kv=BUF((Max+N)*Stride),query=BUF(N*H*D*8),entries=BUF(U*8);
    id<MTLBuffer> scratch=BUF(N*H*32*260*4),out=BUF(N*H*D*4),dummy=BUF(16);
    if(!kv||!query||!entries||!scratch||!out||!dummy)return 4;
    int8_t *x=kv.contents;
    float *q=query.contents,*y=out.contents;
    uint32_t *blocks=entries.contents;
    srand(3802);
    for(int i=0;i<Max+N;i++){
        int8_t *r=x+i*Stride;
        for(int j=0;j<768;j++) r[j]=(int8_t)(rand()%256-128);
        __fp16 *sc=(__fp16*)(r+768);
        for(int j=0;j<4;j++)sc[j]=(j<2?.008f:.12f)*(1.f+sample());
    }
    for(int i=0;i<N*H*D*2;i++)q[i]=sample()*4;
    for(int round=0;round<2;round++){
        uint32_t pos=round?Max:3076,splits=round?16:32;
        uint32_t p[8]={pos,N,0,0,0,splits,0,getenv("TEST_FP32_QK")!=NULL},window[6]={N,0,0,0,0,splits};
        // Each token selects 512 of 519 blocks. Last seven exclusions wrap.
        for(int i=0;i<U;i++){
            blocks[2*i]=i*(round?15:1);
            blocks[2*i+1]=0;
            for(int t=0;t<N;t++)if((i+t)%U<512)blocks[2*i+1]|=1u<<t;
        }
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
#define B(i,b) [e setBuffer:b offset:0 atIndex:i]
#define C(i,c) [e setBytes:&c length:sizeof(c) atIndex:i]
        [e setComputePipelineState:part];
        C(0,shape);C(1,qsa);C(2,p);B(3,kv);B(4,query);B(5,entries);B(6,scratch);C(7,stop);C(8,usize);C(9,tree);
        [e dispatchThreadgroups:MTLSizeMake(2,splits,(N+1)/2) threadsPerThreadgroup:MTLSizeMake(384,1,1)];
        [e setComputePipelineState:reduce];
        C(0,shape);B(3,query);B(7,out);B(8,scratch);C(9,stop);C(10,window);B(11,dummy);B(12,dummy);C(13,stop);
        [e dispatchThreadgroups:MTLSizeMake(H,N,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.error){NSLog(@"%@",cb.error);return 5;}
        double sum=0,ref=0,mx=0;
        for(int t=0;t<N;t++)for(int h=0;h<H;h++){
            int g=h/12;
            float *z=q+(t*H+h)*2*D;
            double acc[D]={0},weight=0;
            for(int i=0;i<4*U+(int)(pos%4)+N;i++){
                int row;
                if(i<4*U){
                    if(!(blocks[2*(i/4)+1]&(1u<<t)))continue;
                    row=4*blocks[2*(i/4)]+i%4;
                }else{
                    row=pos-pos%4+i-4*U;
                    if(row>=(int)pos&&!(tree.mask[t]&(1u<<(row-pos))))continue;
                }
                int8_t *r=x+row*Stride;
                __fp16 *sc=(__fp16*)(r+768);
                double dot=0;
                for(int d=0;d<D;d++)dot+=(double)z[d]*r[g*D+d];
                double w=exp(dot*sc[g]/16.);
                weight+=w;
                for(int d=0;d<D;d++){
                    int v=((uint8_t)r[512+g*128+d/2]>>(4*(d%2)))&15;
                    acc[d]+=w*sc[2+g]*(v>=8?v-16:v);
                }
            }
            for(int d=0;d<D;d++){
                double val=acc[d]/weight/(1+exp(-z[D+d]));
                double delta=y[(t*H+h)*D+d]-val;
                sum+=delta*delta;ref+=val*val;mx=fmax(mx,fabs(delta));
            }
        }
        printf("pos=%u splits=%u relative L2=%.8g max abs=%.8g\n",pos,splits,sqrt(sum/ref),mx);
        if(!isfinite(sum)||sqrt(sum/ref)>.002||mx>.001)return 6;
    }
    return 0;
  }
}
