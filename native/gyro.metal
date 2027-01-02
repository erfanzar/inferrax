#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#ifndef GYRO_MPP
#define GYRO_MPP 0
#endif
#if GYRO_MPP
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

inline half4 gyro_point(device const half2 *lut,uint key){
    uint h=key*0x9e3779b1u;
    return half4(lut[h>>21],lut[(h>>10)&2047]);
}

// A SIMD group evaluates one row. Each lane owns a circular 15-bit state.
inline float tq_dot(device const uchar *w, device const float4 *x,
                    device const half2 *lut, uint lane, uint blocks) {
    float v=0;
    for(uint b=0;b<blocks;b++,w+=34) {
        uint state=(uint(w[2+((lane+31)&31)])<<8)|uint(w[2+lane]);
        float4 point=float4(gyro_point(lut,state&32767u));
        v+=float(*((device const half*)w))*dot(point,x[b*32+lane]);
    }
    return simd_sum(v);
}
kernel void gyro_gu(device const uchar *plane [[buffer(0)]], device const float4 *x [[buffer(1)]],
 device const uint *ids [[buffer(2)]], device const half2 *lut [[buffer(3)]],
 device float *mid [[buffer(4)]], constant uint *offset [[buffer(5)]],
 uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i=g.z*10+g.y;
    uint j=(ids[i]*640+g.x)*680;
    float a=tq_dot(plane+offset[0]+j,x+g.z*640,lut,l,20);
    float b=tq_dot(plane+offset[1]+j,x+g.z*640,lut,l,20);
    if(!l) mid[i*640+g.x]=a*b/(1+exp(-a));
}
kernel void gyro_rotate(device float *x [[buffer(0)]],device const float *signs [[buffer(1)]],
 uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup float v[128];
    float a=x[i]*signs[i%640];
    for(uint h=1;h<128;h*=2) {
        v[l]=a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a=((l&h)?-a:a)+v[l^h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    x[i]=a*0.088388347648f;
}
kernel void gyro_down(device const uchar *plane [[buffer(0)]], device const float4 *mid [[buffer(1)]],
 device const uint *ids [[buffer(2)]], device const half2 *lut [[buffer(3)]],
 device float *out [[buffer(4)]], constant uint *offset [[buffer(5)]],
 uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i=g.z*10+g.y;
    uint j=(ids[i]*2560+g.x)*170;
    float d=tq_dot(plane+offset[2]+j,mid+i*160,lut,l,5);
    if(!l) out[i*2560+g.x]=d;
}

// A single SIMD group ranks 16 logits per lane, breaking ties by expert ID.
kernel void gyro_select(device const float *logits [[buffer(0)]], device const float *shared [[buffer(1)]],
 device uint *ids [[buffer(2)]],device float *scores [[buffer(3)]],device atomic_uint *errors [[buffer(4)]],device float *inject [[buffer(5)]],
 uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
 float v[16],top[10];
 bool bad=false;
 for(uint j=0;j<16;j++){v[j]=logits[r*512+j*32+lane];bad|=!isfinite(v[j]);}
 if(simd_any(bad)||!isfinite(shared[r])) {
    if(!lane)atomic_fetch_or_explicit(errors,1u<<(r&31),memory_order_relaxed);
 }
 if(lane<4) {
    uint i=r*4+lane;
    inject[i]=2.f/(1.f+exp(-0.25f*inject[i]));
 }
 uint base=r*11;
 if(!lane){ids[base]=512;scores[base]=1.f/(1.f+exp(-shared[r]));}
 for(uint k=0;k<10;k++){
    float best=-INFINITY;uint id=lane;
    for(uint j=0;j<16;j++)if(v[j]>best){best=v[j];id=j*32+lane;}
    top[k]=simd_max(best);
    uint win=simd_min(best==top[k]?id:512u);
    win=min(win,511u);
    if(lane==(win&31)) v[win>>5]=-INFINITY;
    if(!lane)ids[base+1+k]=win;
 }
 if(!lane){
    float norm=0,first=top[0];
    for(uint k=0;k<10;k++){top[k]=exp(top[k]-first);norm+=top[k];}
    for(uint k=0;k<10;k++)scores[base+1+k]=top[k]/norm;
 }
}
kernel void gyro_input(device const float *x [[buffer(0)]],device const float *signs [[buffer(1)]],
 device float *rot [[buffer(2)]],uint i [[thread_position_in_grid]],uint l [[thread_index_in_threadgroup]]) {
    threadgroup float v[128];
    float a=x[i]*signs[640+i%2560];
    for(uint h=1;h<128;h*=2){
        v[l]=a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a=((l&h)?-a:a)+v[l^h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    rot[i]=a*0.088388347648f;
}
inline float shared_dot(device const ushort4 *w,device const float4 *x,uint lane,uint blocks){
 float a=0;
 for(uint j=lane;j<blocks;j+=32){
    float4 z=as_type<float4>(uint4(w[j])<<16);
    a+=dot(z,x[j]);
 }
 return simd_sum(a);
}
kernel void gyro_res_gu(device const uchar *plane [[buffer(0)]],device const float4 *rot [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *mid [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const float4 *x [[buffer(6)]],device const ushort4 *shared [[buffer(7)]],
 uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 float a,b;
 if(!g.y){
    a=shared_dot(shared+g.x*640,x+g.z*640,l,640);
    b=shared_dot(shared+(640+g.x)*640,x+g.z*640,l,640);
 }else{
    uint j=(ids[i]*640+g.x)*680;
    a=tq_dot(plane+offset[0]+j,rot+g.z*640,lut,l,20);
    b=tq_dot(plane+offset[1]+j,rot+g.z*640,lut,l,20);
 }
 if(!l)mid[i*640+g.x]=a*b/(1+exp(-a));
}
kernel void gyro_res_down(device const uchar *plane [[buffer(0)]],device const float4 *mid [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *out [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const ushort4 *shared [[buffer(7)]],
 uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 float d;
 if(!g.y)d=shared_dot(shared+2*640*640+g.x*160,mid+i*160,l,160);
 else d=tq_dot(plane+offset[2]+(ids[i]*2560+g.x)*170,mid+i*160,lut,l,5);
 if(!l)out[i*2560+g.x]=d;
}
// Decode two output rows per SIMD group, sharing the activation load.
// A lane fetches one byte per block and obtains the previous byte by shuffle.
inline float4 unpack_gyro(device const uchar *q,device const half2 *lut,uint l){
    uint v=q[2+l];
    uint prev=simd_shuffle(v,ushort((l+31)&31));

    return float4(gyro_point(lut,((prev<<8)|v)&32767u));
}
template<uint B>
inline float2 dual_dot(device const uchar *p, device const uchar *q, device const float4 *x,
                       device const half2 *lut,uint l){
 float2 acc=0;

 for(uint j=0;j<B;j++,p+=34,q+=34){
    float4 v=x[j*32+l];
    float4 a=unpack_gyro(p,lut,l),b=unpack_gyro(q,lut,l);
    acc+=float2(float(*(device const half*)p)*dot(a,v),float(*(device const half*)q)*dot(b,v));
 }
 return simd_sum(acc);
}
kernel void gyro_dual_gu(device const uchar *plane [[buffer(0)]],device const float4 *rot [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *mid [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const float4 *x [[buffer(6)]],device const ushort4 *shared [[buffer(7)]],
 uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 float a,b;
 if(!g.y){
    a=shared_dot(shared+g.x*640,x+g.z*640,l,640);
    b=shared_dot(shared+(640+g.x)*640,x+g.z*640,l,640);
 }else{
    uint j=(ids[i]*640+g.x)*680;
    float2 v=dual_dot<20>(plane+offset[0]+j,plane+offset[1]+j,rot+g.z*640,lut,l);
    a=v.x;b=v.y;

 }
 if(!l)mid[i*640+g.x]=a*b/(1+exp(-a));
}
kernel void gyro_dual_down(device const uchar *plane [[buffer(0)]],device const float4 *mid [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *out [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const ushort4 *shared [[buffer(7)]],
 uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 float2 v;
 if(!g.y){
    v.x=shared_dot(shared+2*640*640+g.x*320,mid+i*160,l,160);
    v.y=shared_dot(shared+2*640*640+g.x*320+160,mid+i*160,l,160);
 }else{
    device const uchar *p=plane+offset[2]+(ids[i]*2560+g.x*2)*170;
    v=dual_dot<5>(p,p+170,mid+i*160,lut,l);
 }
 if(!l)((device float2*)out)[i*1280+g.x]=v;

}
kernel void gyro_res_rotate(device float *x [[buffer(0)]],device const float *signs [[buffer(1)]],
 uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    if((i/640)%11==0)return;
    threadgroup float v[128];
    float a=x[i]*signs[i%640];
    for(uint h=1;h<128;h*=2) {
        v[l]=a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a=((l&h)?-a:a)+v[l^h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    x[i]=a*0.088388347648f;
}

// Pair repeated routes. Each expert occurs at most once per token.
kernel void gyro_pairs(device const uint *ids [[buffer(0)]],device int *peer [[buffer(1)]],
 constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]){
 uint before=0,id=ids[i];
 int next=int(i);
 if(i%11){
    for(uint j=0;j<i;j++)before+=uint(ids[j]==id);
    if(before&1u)next=-1;
    else for(uint j=i+1;j<n;j++)if(ids[j]==id){next=int(j);break;}
 }
 peer[i]=next;
}
inline float2 tq_pair(device const uchar *w,device const float4 *a,device const float4 *b,
                      device const half2 *lut,uint lane,uint blocks){
 float2 acc=0;
 for(uint i=0;i<blocks;i++,w+=34){
    uint q=w[lane+2],prev=simd_shuffle_up(q,1);
    uint state=(((lane?prev:uint(w[33]))<<8)|q)&32767u;
    float4 v=float4(gyro_point(lut,state));
    uint u=i*32+lane;
    acc+=float(*((device const half*)w))*float2(dot(v,a[u]),dot(v,b[u]));
 }
 return simd_sum(acc);
}

kernel void gyro_pair_gu(device const uchar *plane [[buffer(0)]],device const float4 *rot [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *mid [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const float4 *x [[buffer(6)]],device const ushort4 *shared [[buffer(7)]],
 device const int *peer [[buffer(8)]], uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 if(peer[i]<0)return;
 uint other=uint(peer[i]);
 float a,b;
 if(!g.y){
    a=shared_dot(shared+g.x*640,x+g.z*640,l,640);
    b=shared_dot(shared+(640+g.x)*640,x+g.z*640,l,640);
 }else{
    uint j=(ids[i]*640+g.x)*680;
    if(other!=i){
        float2 ga=tq_pair(plane+offset[0]+j,rot+g.z*640,rot+(other/11)*640,lut,l,20);
        float2 up=tq_pair(plane+offset[1]+j,rot+g.z*640,rot+(other/11)*640,lut,l,20);
        float2 val=ga*up/(1+exp(-ga));
        if(!l){mid[i*640+g.x]=val.x;mid[other*640+g.x]=val.y;}
        return;
    }
    a=tq_dot(plane+offset[0]+j,rot+g.z*640,lut,l,20);
    b=tq_dot(plane+offset[1]+j,rot+g.z*640,lut,l,20);
 }
 if(!l)mid[i*640+g.x]=a*b/(1+exp(-a));
}

kernel void gyro_pair_down(device const uchar *plane [[buffer(0)]],device const float4 *mid [[buffer(1)]],
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
 device float *out [[buffer(4)]],constant uint *offset [[buffer(5)]],
 device const ushort4 *shared [[buffer(7)]],
 device const int *peer [[buffer(8)]], uint3 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
 uint i=g.z*11+g.y;
 if(peer[i]<0)return;
 uint other=uint(peer[i]);
 float d;
 if(!g.y)d=shared_dot(shared+2*640*640+g.x*160,mid+i*160,l,160);
 else if(other!=i){
    float2 val=tq_pair(plane+offset[2]+(ids[i]*2560+g.x)*170,mid+i*160,mid+other*160,lut,l,5);
    if(!l){out[i*2560+g.x]=val.x;out[other*2560+g.x]=val.y;}
    return;
 }
 else d=tq_dot(plane+offset[2]+(ids[i]*2560+g.x)*170,mid+i*160,lut,l,5);
 if(!l)out[i*2560+g.x]=d;
}

// Prefill groups sixteen tokens that use the same expert, including the shared path.
// Sorting only changes work assignment. Results are scattered back to rank order.
kernel void gyro_reset(device atomic_uint *count [[buffer(0)]]) {
    atomic_store_explicit(count,0,memory_order_relaxed);
}
kernel void gyro_group(device const uint *ids [[buffer(0)]], device atomic_uint *counter [[buffer(1)]],
 constant uint &n [[buffer(2)]], uint j [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint slots[1024],base;
    threadgroup atomic_uint used;
    if(!l)atomic_store_explicit(&used,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=l;i<n*11;i+=256){
        if(ids[i]==j){
            uint k=atomic_fetch_add_explicit(&used,1,memory_order_relaxed);
            if(k<1024)slots[k]=i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint size=min(atomic_load_explicit(&used,memory_order_relaxed),1024u);
    if(!l)base=atomic_fetch_add_explicit(counter,(size+15)/16,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *groups=(device uint*)counter;
    for(uint k=l;k<((size+15)/16)*16;k+=256)
        groups[4+base*16+k]=k<size?slots[k]:0xffffffffu;
}

// One 16-token by 32-output tile. Consume each trellis block once per tile.
// Gate/up share the same 16x128 activation tile and accumulate in FP32.
template<bool GU>
inline void gyro_slab_mm(device const uchar *plane,device const float4 *x,
 device const uint *ids,device const half2 *lut,device float *y,constant uint *off,
 device const float4 *raw,device const ushort4 *sh,device const uint *groups,
 uint3 g,uint tid,uint sg,uint lane,threadgroup half *a,threadgroup half *w,threadgroup float *c){
    if(g.y>=groups[0])return;
    device const uint *slots=groups+4+16*g.y;
    uint expert=ids[slots[0]],row0=g.x*32;
    constexpr uint B=GU?20:5;
    constexpr uint N=GU?640:2560;
    constexpr uint P=GU?2:1;
#if GYRO_MPP
    // One SIMD group per 16x32 tile. Only the gathered activations use
    // threadgroup memory. Decode each trellis point into four adjacent
    // elements of the 64x32 MPP right operand on Apple GPU family 10.
    constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(
        16,32,64,false,true,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc,execution_simdgroup> op;
    auto lhs=tensor<threadgroup half,dextents<int,2>,tensor_inline>(a,dextents<int,2>(64,16));
    auto rhs=op.template get_right_input_cooperative_tensor<half,half,float>();
    auto acc0=op.template get_destination_cooperative_tensor<decltype(lhs),decltype(lhs),float>();
    auto acc1=op.template get_destination_cooperative_tensor<decltype(lhs),decltype(lhs),float>();
    for(ushort i=0;i<acc0.get_capacity();i++)if(acc0.is_valid_element(i)){
        acc0[i]=0.f;
        if(GU)acc1[i]=0.f;
    }
    for(uint block=0;block<B;block++){
        for(uint sub=0;sub<2;sub++){
            for(uint i=lane;i<256;i+=32){
                uint slot=slots[i/16];
                uint ix=((GU?slot/11:slot)*B+block)*32+sub*16+i%16;
                ((threadgroup half4*)a)[i]=slot==0xffffffffu?half4(0):half4((GU&&expert==512)?raw[ix]:x[ix]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for(uint p=0;p<P;p++){
                #pragma clang loop unroll(full)
                for(ushort i=0;i<64;i+=4){
                    auto coord=rhs.get_multidimensional_index(i);
                    uint ix=(row0+uint(coord[1]))*B+block;
                    uint u=uint(coord[0])/4+sub*16;
                    half4 weight;
                    if(expert==512){
                        weight=half4(as_type<float4>(uint4(sh[(GU?p:2)*640*640+ix*32+u])<<16));
                    }else{
                        device const uchar *q=plane+off[GU?p:2]+(expert*N*B+ix)*34;
                        uint key=((uint(q[2+((u+31)&31)])<<8)|uint(q[2+u]))&32767;
                        weight=gyro_point(lut,key)*(*((device const half*)q));
                    }
                    rhs[i]=weight.x;rhs[i+1]=weight.y;rhs[i+2]=weight.z;rhs[i+3]=weight.w;
                }
                if(!p)op.run(lhs,rhs,acc0);
                else op.run(lhs,rhs,acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    simdgroup_float8x8 acc[P][2];
    for(uint p=0;p<P;p++)for(uint t=0;t<2;t++)
        acc[p][t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint block=0;block<B;block++){
        for(uint t=sg;t<16;t+=4){
            uint slot=slots[t];
            float4 v=0;
            if(slot!=0xffffffffu){
                uint i=((GU?slot/11:slot)*B+block)*32+lane;
                v=(GU && expert==512)?raw[i]:x[i];
            }
            ((threadgroup half4*)a)[t*32+lane]=half4(v);
        }
        for(uint p=0;p<P;p++){
            for(uint r=sg;r<32;r+=4){
                uint ix=(row0+r)*B+block;
                half4 weight;
                if(expert==512){
                    uint i=(GU?p:2)*640*640+ix*32+lane;
                    weight=half4(as_type<float4>(uint4(sh[i])<<16));
                }else{
                    device const uchar *q=plane+off[GU?p:2]+(expert*N*B+ix)*34;
                    uint key=((uint(q[2+((lane+31)&31)])<<8)|uint(q[2+lane]))&32767;
                    weight=gyro_point(lut,key)*(*((device const half*)q));
                }
                ((threadgroup half4*)w)[(p*32+r)*32+lane]=weight;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<128;k+=8){
            simdgroup_half8x8 lhs[2];
            for(uint t=0;t<2;t++)simdgroup_load(lhs[t],a+1024*t+k,128);
            for(uint p=0;p<P;p++){
                simdgroup_half8x8 rhs;
                simdgroup_load(rhs,w+p*4096+sg*1024+k,128,ulong2(0,0),true);
                for(uint t=0;t<2;t++)
                    simdgroup_multiply_accumulate(acc[p][t],lhs[t],rhs,acc[p][t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
#if GYRO_MPP
    auto out=tensor<threadgroup float,extents<int,32,16>,tensor_inline>(c,extents<int,32,16>());
    acc0.store(out);
    if(GU){
        auto up=tensor<threadgroup float,extents<int,32,16>,tensor_inline>(c+512,extents<int,32,16>());
        acc1.store(up);
    }
#else
    for(uint p=0;p<P;p++)for(uint t=0;t<2;t++)
        simdgroup_store(acc[p][t],c+p*512+t*256+sg*8,32);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<512;i+=(GYRO_MPP?32:128)){
        uint slot=slots[i/32];
        if(slot!=0xffffffffu){
            float z=c[i];
            if(GU)z=z*c[i+512]/(1.f+exp(-z));
            y[slot*N+row0+i%32]=z;
        }
    }
}
#define GYRO_SLAB_KERNEL(NAME,GU) \
kernel void NAME(device const uchar *plane [[buffer(0)]],device const float4 *x [[buffer(1)]], \
 device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],device float *y [[buffer(4)]], \
 constant uint *off [[buffer(5)]],device const float4 *raw [[buffer(6)]],device const ushort4 *sh [[buffer(7)]], \
 device const uint *groups [[buffer(8)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
    threadgroup half a[GYRO_MPP?1024:2048],w[GYRO_MPP?1:(GU?8192:4096)];threadgroup float c[GU?1024:512]; \
    gyro_slab_mm<GU>(plane,x,ids,lut,y,off,raw,sh,groups,g,tid,sg,lane,a,w,c); \
}
GYRO_SLAB_KERNEL(gyro_batch_gu,true)
GYRO_SLAB_KERNEL(gyro_batch_dn,false)

// Small verification windows only. The existing selected scratch has 24 bytes
// per entry. Each routed expert is unique within a token, so at most 8 hits.
struct GyroHits { uchar count, slot[8]; };
kernel void gyro_hits(device const uint *ids [[buffer(0)]], device GyroHits *hits [[buffer(1)]],
                      constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint id=ids[i], count=0;
    if(i%11) {
        for(uint k=0;k<i;k++) if(ids[k]==id){ hits[i].count=0; return; }
        for(uint k=i;k<n;k++) if(ids[k]==id && count<8) hits[i].slot[count++]=uchar(k);
    }
    hits[i].count=uchar(count);
}

// Keep the original dual_dot accumulation order for every activation.
template<bool GU, uint N>
inline void hit_dot(device const uchar *p, device const uchar *q, device const float4 *x,
                    device const half2 *lut, device float *out, device const GyroHits &hits,
                    uint col, uint l) {
    float2 acc[N]={};
    uint slot[N];
    for(uint k=0;k<N;k++) slot[k]=hits.slot[k];
    for(uint j=0;j<(GU?20u:5u);j++,p+=34,q+=34) {
        float4 a=unpack_gyro(p,lut,l),b=unpack_gyro(q,lut,l);
        float sa=float(*(device const half*)p),sb=float(*(device const half*)q);
        for(uint k=0;k<N;k++){
            float4 v=x[(GU?(slot[k]/11)*640:slot[k]*160)+j*32+l];
            acc[k]+=float2(sa*dot(a,v),sb*dot(b,v));
        }
    }
    for(uint k=0;k<N;k++){
        float2 v=simd_sum(acc[k]);
        if(!l){
            if(GU)out[slot[k]*640+col]=v.x*v.y/(1+exp(-v.x));
            else ((device float2*)out)[slot[k]*1280+col]=v;
        }
    }
}

template<bool GU>
kernel void gyro_small(device const uchar *plane [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]],device const half2 *lut [[buffer(3)]],
    device float *out [[buffer(4)]],constant uint *offset [[buffer(5)]],
    device const float4 *raw [[buffer(6)]],device const ushort4 *shared [[buffer(7)]],
    device const GyroHits *hits [[buffer(8)]],uint3 g [[threadgroup_position_in_grid]],
    uint l [[thread_index_in_simdgroup]]) {
    uint i=g.z*11+g.y;
    if(!g.y){
        if(GU){
            float a=shared_dot(shared+g.x*640,raw+g.z*640,l,640);
            float b=shared_dot(shared+(640+g.x)*640,raw+g.z*640,l,640);
            if(!l)out[i*640+g.x]=a*b/(1+exp(-a));
        }else{
            device const ushort4 *s=shared+2*640*640+g.x*320;
            float2 v=float2(shared_dot(s,x+i*160,l,160),shared_dot(s+160,x+i*160,l,160));
            if(!l)((device float2*)out)[i*1280+g.x]=v;
        }
        return;
    }
    uint n=hits[i].count;
    if(!n)return;
    uint start=ids[i]*435200+g.x*(GU?680:340);
    device const uchar *p=plane+offset[GU?0:2]+start;
    device const uchar *q=GU?plane+offset[1]+start:p+170;
#define HIT(N) case N: hit_dot<GU,N>(p,q,x,lut,out,hits[i],g.x,l);break
    switch(n){HIT(1);HIT(2);HIT(3);HIT(4);HIT(5);HIT(6);HIT(7);HIT(8);}
#undef HIT
}
template [[host_name("gyro_small_gu")]] kernel decltype(gyro_small<true>) gyro_small<true>;
template [[host_name("gyro_small_dn")]] kernel decltype(gyro_small<false>) gyro_small<false>;
