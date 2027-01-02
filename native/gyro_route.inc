// Use the enclosing attention command and staging lifetime. No extra queue or CPU wait.
static void encode_gyro(EmlxLinear *linear, id<MTLComputeCommandEncoder> e,
                        CachedExperts *cache,const RoutePlan *route,ExpertPlan *p,size_t n, ProfCtx *prof, id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> *ref,
                        id<MTLBuffer> logits,id<MTLBuffer> sh,id<MTLBuffer> inj,id<MTLBuffer> x,
                        id<MTLBuffer> invalid,size_t err_off) {
    IRGyro *o=(__bridge IRGyro*)cache->gyro;
    size_t j=cache->gyro_layer;
    bool batch=n>=64;
    id<MTLBuffer> s=batch?o->scratch:linear->staging;

    [e setComputePipelineState:o->sel];
    [e setBuffer:logits offset:route->jobs[6].result atIndex:0];
    [e setBuffer:sh offset:route->jobs[7].result atIndex:1];
    [e setBuffer:s offset:p->ids atIndex:2];
    [e setBuffer:s offset:p->scores atIndex:3];
    [e setBuffer:invalid offset:err_off atIndex:4];
    [e setBuffer:inj offset:route->jobs[3].result atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e setComputePipelineState:o->inp];
    [e setBuffer:x offset:route->jobs[6].input atIndex:0];
    [e setBuffer:o->signs offset:0 atIndex:1];
    [e setBuffer:s offset:p->table atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(n*20,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    staging_barrier(linear,e);
    if(prof && prof->detailed){prof_stage(prof,cmd,ref,ProfMoeGateUp);e=*ref;}
    bool pair=(!batch && n>1 && o->pair!=nil);
    size_t tiles=(n*11+15)/16+513;
    if(batch){
        uint32_t rows=(uint32_t)n;
        [e setComputePipelineState:o->reset];
        [e setBuffer:s offset:p->selected atIndex:0];
        [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [e setComputePipelineState:o->group];
        [e setBuffer:s offset:p->ids atIndex:0];
        [e setBuffer:s offset:p->selected atIndex:1];
        [e setBytes:&rows length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(513,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e setBuffer:s offset:p->selected atIndex:8];
    }
    bool small=n>=3 && n<=8 && o->hits!=nil;
    if(pair || small){
        uint32_t slots=(uint32_t)(11*n);
        [e setComputePipelineState:small?o->hits:o->pair];
        [e setBuffer:s offset:p->ids atIndex:0];
        [e setBuffer:s offset:p->selected atIndex:1];
        [e setBytes:&slots length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(slots,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        staging_barrier(linear,e);
        [e setBuffer:s offset:p->selected atIndex:8];
    }
    [e setComputePipelineState:batch?o->bgu:(pair?o->pgu:(small && o->smallGu?o->smallGu:o->rgu))];
    [e setBuffer:o->layers[j] offset:0 atIndex:0];
    [e setBuffer:s offset:p->table atIndex:1];
    [e setBuffer:s offset:p->ids atIndex:2];
    [e setBuffer:o->lut offset:0 atIndex:3];
    [e setBuffer:s offset:p->hidden atIndex:4];
    [e setBytes:o->offsets[j] length:12 atIndex:5];
    [e setBuffer:x offset:route->jobs[6].input atIndex:6];
    [e setBuffer:o->shared[j] offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(batch?20:640,batch?tiles:11,batch?1:n) threadsPerThreadgroup:MTLSizeMake(batch&&!o->mpp?128:32,1,1)];
    staging_barrier(linear,e);
    [e setComputePipelineState:o->rrot];
    [e setBuffer:s offset:p->hidden atIndex:0];
    [e setBuffer:o->signs offset:0 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(n*55,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    staging_barrier(linear,e);
    if(prof && prof->detailed){
        prof_stage(prof,cmd,ref,ProfMoeDown);e=*ref;
        [e setBuffer:s offset:p->ids atIndex:2];
        [e setBuffer:o->lut offset:0 atIndex:3];
        [e setBytes:o->offsets[j] length:12 atIndex:5];
        [e setBuffer:o->shared[j] offset:0 atIndex:7];
    }
    if(pair || small)[e setBuffer:s offset:p->selected atIndex:8];
    [e setComputePipelineState:batch?o->bdn:(pair?o->pdn:(small && o->smallDn?o->smallDn:o->rdn))];
    [e setBuffer:o->layers[j] offset:0 atIndex:0];
    [e setBuffer:s offset:p->hidden atIndex:1];
    [e setBuffer:s offset:p->output atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(batch?80:(o->dualDown?1280:2560),batch?tiles:11,batch?1:n) threadsPerThreadgroup:MTLSizeMake(batch&&!o->mpp?128:32,1,1)];
    staging_barrier(linear,e);
}
