// Use the enclosing attention command and staging lifetime. No extra queue or CPU wait.
static void encode_gyro(EmlxLinear *linear, id<MTLComputeCommandEncoder> e,
                        CachedExperts *cache,const RoutePlan *route,ExpertPlan *p,size_t n, ProfCtx *prof, id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> *ref) {
    IRGyro *o=(__bridge IRGyro*)cache->gyro;
    size_t j=cache->gyro_layer;
    id<MTLBuffer> s=linear->staging;
    memset((uint8_t*)s.contents+p->status,0,8);
    [e setComputePipelineState:o->sel];
    [e setBuffer:s offset:route->jobs[6].result atIndex:0];
    [e setBuffer:s offset:route->jobs[7].result atIndex:1];
    [e setBuffer:s offset:p->ids atIndex:2];
    [e setBuffer:s offset:p->scores atIndex:3];
    [e setBuffer:s offset:p->status+4 atIndex:4];
    [e setBuffer:s offset:route->jobs[3].result atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e setComputePipelineState:o->inp];
    [e setBuffer:s offset:route->jobs[6].input atIndex:0];
    [e setBuffer:o->signs offset:0 atIndex:1];
    [e setBuffer:s offset:p->table atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(n*20,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    staging_barrier(linear,e);
    if(prof && prof->detailed){prof_stage(prof,cmd,ref,ProfMoeGateUp);e=*ref;}
    bool pair=(n>1 && o->pair!=nil);
    if(pair){
        uint32_t slots=(uint32_t)(11*n);
        [e setComputePipelineState:o->pair];
        [e setBuffer:s offset:p->ids atIndex:0];
        [e setBuffer:s offset:p->selected atIndex:1];
        [e setBytes:&slots length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(slots,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        staging_barrier(linear,e);
        [e setBuffer:s offset:p->selected atIndex:8];
    }
    [e setComputePipelineState:pair?o->pgu:o->rgu];
    [e setBuffer:o->layers[j] offset:0 atIndex:0];
    [e setBuffer:s offset:p->table atIndex:1];
    [e setBuffer:s offset:p->ids atIndex:2];
    [e setBuffer:o->lut offset:0 atIndex:3];
    [e setBuffer:s offset:p->hidden atIndex:4];
    [e setBytes:o->offsets[j] length:12 atIndex:5];
    [e setBuffer:s offset:route->jobs[6].input atIndex:6];
    [e setBuffer:o->shared[j] offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(640,11,n) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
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
    if(pair)[e setBuffer:s offset:p->selected atIndex:8];
    [e setComputePipelineState:pair?o->pdn:o->rdn];
    [e setBuffer:o->layers[j] offset:0 atIndex:0];
    [e setBuffer:s offset:p->hidden atIndex:1];
    [e setBuffer:s offset:p->output atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(2560,11,n) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    staging_barrier(linear,e);
}
