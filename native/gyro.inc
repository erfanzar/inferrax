@interface IRGyro : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> gu,rotate,down,sel,inp,rgu,rdn,rrot,pair,pgu,pdn,reset,group,bgu,bdn;
    id<MTLComputePipelineState> hits, smallGu, smallDn;
    BOOL mpp, dualDown;
    id<MTLBuffer> scratch;
    id<MTLBuffer> lut, signs, layers[48], shared[48];
    uint32_t offsets[48][3];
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
        MTLCompileOptions *opts=nil;
        if(getenv("IR_GYRO_MPP") && getenv("IR_GYRO_SLAB")){
            if(@available(macOS 26.0,*)){
                if([o->device supportsFamily:MTLGPUFamilyApple10]){
                    opts=[MTLCompileOptions new];
                    opts.languageVersion=MTLLanguageVersion4_0;
                    opts.preprocessorMacros=@{@"GYRO_MPP": @1};
                    o->mpp=YES;
                }
            }
        }
        id<MTLLibrary> lib=[o->device newLibraryWithSource:source options:opts error:&err];
        if(o->mpp && !lib){
            NSLog(@"Gyro MPP failed, using simdgroup fallback: %@",err);
            o->mpp=NO;
            lib=[o->device newLibraryWithSource:source options:nil error:&err];
        }
        if(!lib){ NSLog(@"Gyro: %@",err);return NULL; }
        o->gu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_gu"] error:&err];
        o->rotate=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_rotate"] error:&err];
        o->down=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_down"] error:&err];
        o->sel=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_select"] error:&err];
        o->inp=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_input"] error:&err];
        o->rgu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_res_gu"] error:&err];
        o->rdn=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_res_down"] error:&err];
        const char *dual=getenv("IR_GYRO_DUAL");
        if(dual && !getenv("IR_GYRO_FAST")){
            BOOL dualGu=!strcmp(dual,"gu") || !strcmp(dual,"both");
            o->dualDown=!strcmp(dual,"down") || !strcmp(dual,"both");
            if(dualGu)o->rgu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_dual_gu"] error:&err];
            if(o->dualDown)o->rdn=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_dual_down"] error:&err];
            NSLog(@"Gyro dual gu=%d down=%d",dualGu,o->dualDown);
        }
        const char *group=getenv("IR_GYRO_GROUP");
        if(group && dual && !strcmp(dual,"both") && !getenv("IR_GYRO_FAST") &&
           (!strcmp(group,"gu") || !strcmp(group,"down") || !strcmp(group,"both"))){
            o->hits=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_hits"] error:&err];
            if(strcmp(group,"down"))o->smallGu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_small_gu"] error:&err];
            if(strcmp(group,"gu"))o->smallDn=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_small_dn"] error:&err];
            if(!o->hits || (strcmp(group,"down") && !o->smallGu) || (strcmp(group,"gu") && !o->smallDn)){
                NSLog(@"Gyro group pipeline: %@",err);
                return NULL;
            }
            NSLog(@"Gyro group 3..8: %s",group);
        }
        o->rrot=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_res_rotate"] error:&err];
        if(getenv("IR_GYRO_FAST")){
            o->pair=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_pairs"] error:&err];
            o->pgu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_pair_gu"] error:&err];
            o->pdn=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_pair_down"] error:&err];
            if(!o->pair||!o->pgu||!o->pdn)return NULL;
        }
        if(getenv("IR_GYRO_SLAB")){
            o->reset=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_reset"] error:&err];
            o->group=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_group"] error:&err];
            o->bgu=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_batch_gu"] error:&err];
            o->bdn=[o->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gyro_batch_dn"] error:&err];
            if(o->mpp)NSLog(@"Gyro: MPP register tiles enabled");
            if(!o->reset||!o->group||!o->bgu||!o->bdn)return NULL;
        }
        o->lut=[o->device newBufferWithBytes:lut length:8192 options:0];
        o->signs=[o->device newBufferWithBytes:signs length:12800 options:0];
        if(!o->sel||!o->inp||!o->rgu||!o->rdn||!o->rrot||!o->queue||!o->gu||!o->rotate||!o->down||!o->lut||!o->signs){ NSLog(@"Gyro: %@",err);return NULL; }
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
int gyro_bind(void *obj,size_t i,void *ptr,size_t len,const uint32_t *offset,const void *const *weights){
    @autoreleasepool {
        IRGyro *o=(__bridge IRGyro*)obj;
        if(i>=48)return 0;
        if(!o->layers[i])o->layers[i]=[o->device newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
        if(!o->shared[i]){
            const size_t bytes=2560*640*2;
            o->shared[i]=[o->device newBufferWithLength:3*bytes options:MTLResourceStorageModeShared];
            if(!o->shared[i])return 0;
            for(int j=0;j<3;j++)memcpy((uint8_t*)o->shared[i].contents+j*bytes,weights[j],bytes);
            memcpy(o->offsets[i],offset,12);
        }
        return o->layers[i]!=nil;
    }
}
