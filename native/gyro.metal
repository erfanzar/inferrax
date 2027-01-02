#include <metal_stdlib>
using namespace metal;

// A SIMD group evaluates one row. Each lane owns a circular 15-bit state.
inline float tq_dot(device const uchar *w, device const float4 *x,
                    device const half2 *lut, uint lane, uint blocks) {
    float v=0;
    for(uint b=0;b<blocks;b++,w+=34) {
        uint state=(uint(w[2+((lane+31)&31)])<<8)|uint(w[2+lane]);
        uint s=(state&32767u)*0x9e3779b1u;
        float4 point=float4(float2(lut[s>>21]),float2(lut[(s>>10)&2047]));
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
    if(!lane)atomic_fetch_or_explicit(errors,1u<<r,memory_order_relaxed);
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
    uint hash=state*0x9e3779b1u;
    float4 v=float4(float2(lut[hash>>21]),float2(lut[(hash>>10)&2047]));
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
