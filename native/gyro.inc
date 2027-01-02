@interface IRGyro : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> gu,rotate,down;
    id<MTLBuffer> lut, signs, layers[48];
}
@end
@implementation IRGyro
@end
void *gyro_create(const char *src,size_t len,const void *lut,const void *signs) {
    @autoreleasepool {
        IRGyro *o=[IRGyro new];
        o->device=MTLCreateSystemDefaultDevice();
        o->queue=[o->device newCommandQueue];
        NSError *err=nil;
        NSString *source=[[NSString alloc] initWithBytes:src length:len encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib=[o->device newLibraryWithSource:source options:nil error:&err];
        if(!lib){ NSLog(@"Gyro: %@",err);return NULL; }
        o->gu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_gu"] error:&err];
        o->rotate=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_rotate"] error:&err];
        o->down=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_down"] error:&err];
        o->lut=[o->device newBufferWithBytes:lut length:8192 options:0];
        o->signs=[o->device newBufferWithBytes:signs length:2560 options:0];
        if(!o->queue||!o->gu||!o->rotate||!o->down||!o->lut||!o->signs){ NSLog(@"Gyro: %@",err);return NULL; }
        return (__bridge_retained void*)o;
    }
}
void gyro_drop(void *obj){ (void)CFBridgingRelease(obj); }

int gyro_eval(void *obj,NSUInteger layer,void *ptr,size_t len,const uint32_t *offset,
              const float *x,const uint32_t *ids,size_t n,float *out){
    @autoreleasepool {
        IRGyro *o=(__bridge IRGyro*)obj;
        if(!o->layers[layer]) o->layers[layer]=[o->device newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> input=[o->device newBufferWithBytes:x length:n*2560*4 options:0];
        id<MTLBuffer> routes=[o->device newBufferWithBytes:ids length:n*40 options:0];
        id<MTLBuffer> mid=[o->device newBufferWithLength:n*640*40 options:0];
        id<MTLBuffer> result=[o->device newBufferWithLength:n*2560*40 options:0];
        id<MTLCommandBuffer> cmd=[o->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!input||!routes||!mid||!result||!o->layers[layer]||!enc)return 0;
        [enc setComputePipelineState:o->gu];
        [enc setBuffer:o->layers[layer] offset:0 atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:routes offset:0 atIndex:2];
        [enc setBuffer:o->lut offset:0 atIndex:3];
        [enc setBuffer:mid offset:0 atIndex:4];
        [enc setBytes:offset length:12 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(640,10,n) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:o->rotate];
        [enc setBuffer:mid offset:0 atIndex:0];
        [enc setBuffer:o->signs offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n*50,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:o->down];
        [enc setBuffer:o->layers[layer] offset:0 atIndex:0];
        [enc setBuffer:mid offset:0 atIndex:1];
        [enc setBuffer:result offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2560,10,n) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){ NSLog(@"Gyro: %@",cmd.error);return 0; }
        memcpy(out,result.contents,n*2560*40);
        return 1;
    }
}
