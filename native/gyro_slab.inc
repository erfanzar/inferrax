// Limit prefill scratch to 160 MiB. Prefill uses a serial Metal encoder.
static bool gyro_slab(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                      const PrefillPreMoeDesc *desc, EmlxPrefillArena *a,size_t m,size_t off) {
    CachedExperts cache={.shape={2560,640,512,10,1,0},.gyro=desc->gyro,.gyro_layer=desc->gyro_layer};
    IRGyro *o=(__bridge IRGyro*)cache.gyro;
    if(!o->scratch)o->scratch=[o->device newBufferWithLength:160u<<20 options:MTLResourceStorageModePrivate];
    if(!o->scratch || !o->group || enc.dispatchType!=MTLDispatchTypeSerial)return false;
    const uint32_t zero=0;
    for(size_t r=0;r<m;){
        size_t n=MIN(m-r,(size_t)1024);
        if(n<256)n=MIN(n,(size_t)16);
        id<MTLBuffer> s=n>=64?o->scratch:linear->staging;
        size_t top=s.length;
        ExpertPlan p={0};
        if(!plan_cached(&cache,n,0,top,&top,&p))return false;
        RoutePlan route={0};
        route.jobs[6].result=r*512*4;
        route.jobs[7].result=(off+r)*4;
        route.jobs[6].input=r*2560*4;
        route.jobs[3].result=(off+r)*16;
        encode_gyro(linear,enc,&cache,&route,&p,n,NULL,nil,NULL,
                    a->router_logits,a->sh_scale_all,a->inj_all,a->x_slab,a->invalid_flag,0);
        [enc setComputePipelineState:linear->pipelines[ResidentCombine]];
        [enc setBytes:&cache.shape length:sizeof(ResidentMoE) atIndex:0];
        [enc setBuffer:s offset:p.output atIndex:1];
        [enc setBuffer:s offset:p.scores atIndex:2];
        [enc setBuffer:a->inj_all offset:route.jobs[3].result atIndex:3];
        [enc setBuffer:a->res_all offset:(off+r)*4*2560*4 atIndex:4];
        [enc setBytes:&zero length:4 atIndex:5];
        [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n*2560,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        staging_barrier(linear,enc);
        r+=n;
    }
    return true;
}
