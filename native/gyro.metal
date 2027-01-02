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
