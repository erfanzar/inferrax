// Build from the repository root on an M5 with the macOS 26 SDK:
// clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/gyro_tiles.m -o /tmp/tiles
// /tmp/tiles "$MODEL/codebook.bin"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>

static int compare(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSString *source = [NSString stringWithContentsOfFile:@"native/gyro.metal"
                                               encoding:NSUTF8StringEncoding error:nil];
    NSData *book = [NSData dataWithContentsOfFile:@(argv[1])];
    if (!queue || !source || book.length != 8192) return 2;
    enum { groups = 64, rows = groups*16, plane = groups*435200 };
    id<MTLBuffer> buf[9];
    size_t sizes[] = {3*plane, rows*2560*4, rows*4, 8192, rows*2560*4, 12,
                      rows*2560*4, 3*640*2560*2, (rows+4)*4};
    for (int i=0; i<9; ++i) {
        buf[i] = [device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
        if (!buf[i]) return 3;
    }
    memcpy(buf[3].contents, book.bytes, book.length);
    uint32_t *off = buf[5].contents, *ids = buf[2].contents, *slots = buf[8].contents;
    off[0] = 0; off[1] = plane; off[2] = 2*plane; slots[0] = groups;
    // Exercise scrambled ranks, a shared expert, nonuniform tails and empty dispatches.
    for (int i=0; i<rows; i++) {
        int slot = (i*19)%rows;
        ids[slot] = i<16 ? 512 : i/16;
        slots[4+i] = (i%16 <= i/16%16 || i<16) ? slot : UINT32_MAX;
    }
    srand(47);
    for (int i=0; i<rows*2560; ++i) {
        ((float*)buf[1].contents)[i] = (rand()/(float)RAND_MAX-.5f)*.05f;
        ((float*)buf[6].contents)[i] = (rand()/(float)RAND_MAX-.5f)*.04f;
    }
    for (int i=0; i<sizes[7]/2; ++i)
        ((uint16_t*)buf[7].contents)[i] = (i%5 ? 0xbce0 : 0x3de0);
    uint8_t *w = buf[0].contents;
    for (int i=0; i<sizes[0]; i+=34) {
        *(uint16_t*)(w+i) = 0x3000+(rand()&1023);
        for (int j=2; j<34; j++) w[i+j]=rand();
    }
    float *ref = malloc(sizes[4]);
    if (!ref) return 3;
    for (NSString *name in @[@"gyro_batch_gu", @"gyro_batch_dn"]) {
        int width = [name hasSuffix:@"gu"] ? 640 : 2560;
        for (int mpp=0; mpp<2; mpp++) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            opts.preprocessorMacros = @{@"GYRO_MPP":@(mpp)};
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:source options:opts error:&err];
            if (!lib) { NSLog(@"%@",err); return 4; }
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:
                [lib newFunctionWithName:name] error:&err];
            if (!pipe) { NSLog(@"%@",err); return 4; }
            memset(buf[4].contents, 0, sizes[4]);
            double times[9];
            for (int turn=0; turn<10; ++turn) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipe];
                for (int i=0; i<9; i++) [enc setBuffer:buf[i] offset:0 atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(width/32,groups+2,1)
                    threadsPerThreadgroup:MTLSizeMake(mpp?32:128,1,1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@",cb.error); return 5; }
                if (turn) times[turn-1]=(cb.GPUEndTime-cb.GPUStartTime)*1000;
            }
            qsort(times,9,sizeof(double),compare);
            float *v = buf[4].contents;
            if (!mpp) memcpy(ref,v,sizes[4]);
            double norm=0, diff=0;
            for (int i=0; i<rows*width; ++i) {
                norm += ref[i]*ref[i];
                diff += (v[i]-ref[i])*(v[i]-ref[i]);
            }
            double rel = sqrt(diff/norm);
            printf("%s MPP=%d P50=%.4f ms relative L2=%.8g\n",name.UTF8String,mpp,times[4],rel);
            if (!isfinite(rel) || rel>1e-4) return 6;
        }
    }
    // Reuse the synthetic planes to compare every element from the small
    // verification kernels. Use different sentinels to detect missing writes.
    for (int i=0; i<16*11; ++i) ids[i] = i%11 ? (i*7)%groups : 512;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&err];
    if (!lib) { NSLog(@"%@",err); return 7; }
    // Triangular repetition covers every hit count 1..8, with shuffled ranks.
    for (unsigned t=0; t<8; ++t) for (unsigned j=0; j<10; ++j)
        ids[11*t+1+(j+3*t)%10] = t<=j ? j : 10+t*(t-1)/2+j;
    id<MTLComputePipelineState> hits = [device newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"gyro_hits"] error:&err];
    if (!hits) { NSLog(@"%@",err); return 8; }
    for (NSString *stage in @[@"gu", @"down"]) {
        BOOL down = [stage isEqualToString:@"down"];
        int width = down ? 2560 : 640;
        id<MTLComputePipelineState> pipes[3];
        for (int dual=0; dual<3; dual++) {
            NSString *name = [NSString stringWithFormat:@"gyro_%@_%@",dual?@"dual":@"res",stage];
            if (dual==2) name=down?@"gyro_small_dn":@"gyro_small_gu";
            pipes[dual] = [device newComputePipelineStateWithFunction:
                [lib newFunctionWithName:name] error:&err];
            if (!pipes[dual]) { NSLog(@"%@",err); return 8; }
        }
        for (int n=1; n<=16; ++n) {
            size_t len = n*11*width*sizeof(float);
            for (int dual=0; dual<(n<=8 ? 3 : 2); ++dual) {
                memset(buf[4].contents, dual ? 0xFF : 0, len);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (dual==2) {
                    uint32_t count=n*11;
                    [enc setComputePipelineState:hits];
                    [enc setBuffer:buf[2] offset:0 atIndex:0];
                    [enc setBuffer:buf[8] offset:0 atIndex:1];
                    [enc setBytes:&count length:sizeof(count) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setBuffer:buf[8] offset:0 atIndex:8];
                }
                [enc setComputePipelineState:pipes[dual]];
                for (int i=0; i<8; i++) [enc setBuffer:buf[i] offset:0 atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(dual && down ? width/2 : width,11,n)
                    threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@",cb.error); return 9; }
                if (!dual) memcpy(ref,buf[4].contents,len);
                else if (memcmp(ref,buf[4].contents,len)) {
                    NSLog(@"%@ output differs at count=%d",stage,n);
                    return 10;
                }
            }
        }
        printf("%s dual (1..16) and grouped (1..8) match original bitwise\n",stage.UTF8String);
    }
    free(ref);
    return 0;
  }
}
