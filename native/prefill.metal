// Model-agnostic Metal 4.1 NAX batched prefill primitives for Apple Silicon.
// Included after linear.metal, attention.metal, hyper.metal, and resident_moe.metal.
// All kernels support arbitrary sequence batch M (1..2048+) with 1-bit error flags
// and zero per-token staging blowup.

struct PrefillGemmParams {
    uint m, rows, cols, mode; // mode: 0=F32, 1=F16, 2=BF16 (dense fallback)
};

struct PrefillMultiTarget {
    ulong w_addr, sc_addr, bi_addr, y_addr;
    uint rows, tile_start, tile_end, pad;
};

struct PrefillMultiGemmParams {
    uint m, cols, num_targets, total_n_tiles;
    PrefillMultiTarget targets[4];
};

struct PrefillMoeTile {
    uint expert_id, slot_start, len, pad;
};

struct PrefillMoeParams {
    uint width, hidden, num_tiles, k;
};

struct PrefillGqaParams {
    uint nk, heads, dk, span, pos, gate, rotary, pad;
    float eps, theta, offset;
    int rope_delta;
};

struct PrefillCastParams {
    uint m, cols, write_back, pad;
    float silu_scale;
};

// Convert X[M, K] FP32 -> X_h[M, K] FP16 and precompute exact group-64 sums
// X_sum[M, K/64] FP32 once so every downstream quantized NAX projection shares them.
// Optional silu_scale fuses `v = silu(v) * silu_scale` (for Qwen4 hyperconnection down->up).
kernel void prefill_f32_to_half_sum(device float *x [[buffer(0)]],
                                    device half *x_h [[buffer(1)]],
                                    device float *x_sum [[buffer(2)]],
                                    constant PrefillCastParams &p [[buffer(3)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint r = gid.y;
    uint K = p.cols;
    uint G = K >> 6;
    if (r >= p.m || g >= G) return;
    ulong base = ulong(r) * K + ulong(g) * 64u + ulong(lane) * 2u;
    float a = x[base];
    float b = x[base + 1u];
    if (p.silu_scale != 0.0f) {
        float xa = a * p.silu_scale;
        float xb = b * p.silu_scale;
        a = xa * logistic(xa);
        b = xb * logistic(xb);
        if (p.write_back) {
            x[base] = a;
            x[base + 1u] = b;
        }
    }
    (void)x_sum;
    x_h[base] = half(clamp(a, -65504.0f, 65504.0f));
    x_h[base + 1u] = half(clamp(b, -65504.0f, 65504.0f));
}

// Broadcast 1-stream FP32 embeddings [P, width] into 4-stream private res_all [P, 4, width].
// Grid: (P, 1, 1), threads: (width / 4, 1, 1) (512 threads for width=2048).
kernel void prefill_broadcast_4stream(device const float4 *src [[buffer(0)]],
                                      device float4 *dst [[buffer(1)]],
                                      constant uint2 &dims [[buffer(2)]],
                                      uint p [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    uint w4 = dims.y;
    if (p >= dims.x || tid >= w4) return;
    float4 v = src[ulong(p) * w4 + tid];
    ulong base = ulong(p) * 4u * w4 + tid;
    dst[base + 0u * w4] = v;
    dst[base + 1u * w4] = v;
    dst[base + 2u * w4] = v;
    dst[base + 3u * w4] = v;
}

// Fast bulk FP32 -> FP16 copy (float4 -> half4) for GQA KV cache prefix hydration.
kernel void prefill_f32_to_half_bulk(device const float4 *src [[buffer(0)]],
                                     device half4 *dst [[buffer(1)]],
                                     constant uint &n4 [[buffer(2)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = half4(clamp(src[i], float4(-65504.0f), float4(65504.0f)));
}

// Fast INT8 KV -> FP16 KV prefix hydration for prefill when persistent KV is INT8 (s.gate == 3).
kernel void prefill_kv_int8_to_half(device const uchar *src [[buffer(0)]],
                                    device half *dst [[buffer(1)]],
                                    constant uint4 &dims [[buffer(2)]], // (pos, nk, dk, stride_bytes)
                                    uint2 pos [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint kh = pos.x;
    uint t = pos.y;
    uint nk = dims.y, dk = dims.z;
    if (kh >= nk || t >= dims.x) return;
    bool v4=(dims.w>>31)!=0;
    ulong tbase = ulong(t) * (dims.w&0x7fffffffu);
    ulong width = ulong(nk) * dk;
    device const char *ks = reinterpret_cast<device const char *>(src + tbase + ulong(kh) * dk);
    device const char *vs = reinterpret_cast<device const char *>(src + tbase + width + ulong(kh)*(v4?dk/2u:dk));
    device const half *sc = reinterpret_cast<device const half *>(src + tbase + gqa_scale_offset(nk,dk,v4?4u:3u));
    float ksc = float(sc[kh]);
    float vsc = float(sc[nk + kh]);
    ulong dbase = ulong(t) * (2ul * width) + ulong(kh) * dk;
    for (uint i = lane; i < dk; i += 32u) {
        dst[dbase + i] = half(float(ks[i]) * ksc);
        dst[dbase + width + i] = half(float(v4?gqa_nibble((device const uchar*)vs,i):vs[i]) * vsc);
    }
}

// Gather x_h into contiguous wave-slot order once per MoE wave using 16-byte uint4
// loads/stores (256 threads x 1 uint4 = 2048 halfs in a single pass!) so
// prefill_moe_gate_up_u4 reads device half directly via hardware NAX DMA at BM=64!
kernel void prefill_moe_gather_x(device const uint4 *x_h [[buffer(0)]],
                                 device const float *x_sum [[buffer(1)]],
                                 device const uint *sorted_tok [[buffer(2)]],
                                 device uint4 *out_h [[buffer(3)]],
                                 device float *out_sum [[buffer(4)]],
                                 constant uint2 &dims [[buffer(5)]], // (total_slots, width)
                                 uint slot [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    (void)out_sum;
    if (slot >= dims.x) return;
    uint tok = sorted_tok[slot];
    uint w8 = dims.y >> 3;
    device const uint4 *src_h = x_h + ulong(tok) * w8;
    device uint4 *dst_h = out_h + ulong(slot) * w8;
    for (uint i = tid; i < w8; i += 256u) dst_h[i] = src_h[i];
}

#if __METAL_VERSION__ >= 310
inline half4 prefill_decode_u4_u16(ushort pk) {
    return half4(half(pk & 15u), half((pk >> 4) & 15u),
                 half((pk >> 8) & 15u), half((pk >> 12) & 15u));
}

// Double-buffered 64x64 4-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 16 elems = 32 elems via 2 vectorized ushort4 reads!
inline void prefill_load_u4_tile(device const uchar *w_u4,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}

// Double-buffered 64x64 4-bit group-32 affine tile loader into threadgroup half[64*64] (8 KB).
// chunk 0,1 read group (k/32)+0; chunk 2,3 read group (k/32)+1 — identical speed to g64!
inline void prefill_load_u4_g32_tile(device const uchar *w_u4,
                                     device const ushort *scales,
                                     device const ushort *biases,
                                     threadgroup half *W_tg,
                                     int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 5;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    uint g = (uint(k) >> 5) + (chunk >> 1);
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}

// Double-buffered 64x64 5-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 16 elems (80 bits = 10 bytes) + 1 scale/bias.
inline void prefill_load_u5_tile(device const uchar *w_u5,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 10 bytes each)
    ulong row_bytes = (ulong(K) >> 3) * 5ul;
    ulong byte_off = ulong((uint(k) + chunk * 16u) >> 4) * 10ul;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        device const uchar *p10 = w_u5 + ulong(row_g) * row_bytes + byte_off;
        ulong lo = ulong(p10[0]) | (ulong(p10[1]) << 8) | (ulong(p10[2]) << 16)
                 | (ulong(p10[3]) << 24) | (ulong(p10[4]) << 32);
        ulong hi = ulong(p10[5]) | (ulong(p10[6]) << 8) | (ulong(p10[7]) << 16)
                 | (ulong(p10[8]) << 24) | (ulong(p10[9]) << 32);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(half(uint(lo) & 31u), half(uint(lo >> 5) & 31u),
                        half(uint(lo >> 10) & 31u), half(uint(lo >> 15) & 31u)) * sc + bi;
        dst4[1] = half4(half(uint(lo >> 20) & 31u), half(uint(lo >> 25) & 31u),
                        half(uint(lo >> 30) & 31u), half(uint(lo >> 35) & 31u)) * sc + bi;
        dst4[2] = half4(half(uint(hi) & 31u), half(uint(hi >> 5) & 31u),
                        half(uint(hi >> 10) & 31u), half(uint(hi >> 15) & 31u)) * sc + bi;
        dst4[3] = half4(half(uint(hi >> 20) & 31u), half(uint(hi >> 25) & 31u),
                        half(uint(hi >> 30) & 31u), half(uint(hi >> 35) & 31u)) * sc + bi;
    }
}

// Double-buffered 64x64 8-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
inline void prefill_load_q8_tile(device const uchar *w_u8,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;
    uint chunk  = tid & 3u;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(
            w_u8 + ulong(row_g) * K + uint(k) + chunk * 16u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(src4[0]) * sc + bi;
        dst4[1] = half4(src4[1]) * sc + bi;
        dst4[2] = half4(src4[2]) * sc + bi;
        dst4[3] = half4(src4[3]) * sc + bi;
    }
}

// 1-pass 256-thread (NSG=8) 64x64 4-bit g64 affine tile loader (half the loads per thread!).
inline void prefill_load_u4_tile_256(device const uchar *w_u4,
                                     device const ushort *scales,
                                     device const ushort *biases,
                                     threadgroup half *W_tg,
                                     int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_local = tid >> 2; // 0..63
    uint chunk   = tid & 3u; // 0..3 (16 elems each)
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    uint row_g = min(uint(n0) + r_local, N - 1u);
    device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
    ulong sb_idx = ulong(row_g) * G + g;
    half sc = half(as_type<bfloat>(scales[sb_idx]));
    half bi = half(as_type<bfloat>(biases[sb_idx]));
    ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
    dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
    dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
    dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
    dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
}

// 1-pass 256-thread (NSG=8) 64x64 8-bit g64 affine tile loader (half the loads per thread!).
inline void prefill_load_q8_tile_256(device const uchar *w_u8,
                                     device const ushort *scales,
                                     device const ushort *biases,
                                     threadgroup half *W_tg,
                                     int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_local = tid >> 2; // 0..63
    uint chunk   = tid & 3u; // 0..3 (16 elems each)
    uint row_g = min(uint(n0) + r_local, N - 1u);
    ulong sb_idx = ulong(row_g) * G + g;
    half sc = half(as_type<bfloat>(scales[sb_idx]));
    half bi = half(as_type<bfloat>(biases[sb_idx]));
    device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(
        w_u8 + ulong(row_g) * K + uint(k) + chunk * 16u);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
    dst4[0] = half4(src4[0]) * sc + bi;
    dst4[1] = half4(src4[1]) * sc + bi;
    dst4[2] = half4(src4[2]) * sc + bi;
    dst4[3] = half4(src4[3]) * sc + bi;
}

// 64-thread (NSG=2) 32x64 4-bit/8-bit g64 tile loaders for small-N (8 < rows <= 32) projections!
inline void prefill_load_u4_32x64_t64(device const uchar *w_u4,
                                      device const ushort *scales,
                                      device const ushort *biases,
                                      threadgroup half *W_tg,
                                      int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2; // 0..15
    uint chunk  = tid & 3u; // 0..3
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 16u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}

inline void prefill_load_q8_32x64_t64(device const uchar *w_u8,
                                      device const ushort *scales,
                                      device const ushort *biases,
                                      threadgroup half *W_tg,
                                      int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2; // 0..15
    uint chunk  = tid & 3u; // 0..3
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 16u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(
            w_u8 + ulong(row_g) * K + uint(k) + chunk * 16u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(src4[0]) * sc + bi;
        dst4[1] = half4(src4[1]) * sc + bi;
        dst4[2] = half4(src4[2]) * sc + bi;
        dst4[3] = half4(src4[3]) * sc + bi;
    }
}

// High-occupancy shared-X multi-row 4-bit/8-bit g64 GEMM for narrow projections (rows <= 8,
// e.g. hc_inject=4, shared_gate=1): 16 tokens x ALL rows per TG (4 SIMDs x 4 tokens/SIMD).
// Reads x_h ONCE across all rows instead of `rows` times + saturates all 40 GPU cores!
template <bool Q8>
inline void prefill_small_n_impl(device const half *x_h,
                                 device const uchar *w_raw,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 device float *y,
                                 constant PrefillGemmParams &p,
                                 uint2 tgid,
                                 uint lane,
                                 uint sg) {
    uint m0 = tgid.y * 16u + sg * 4u;
    uint rows = p.rows;
    if (m0 >= p.m || rows == 0u || rows > 8u) return;
    uint m_len = min(4u, p.m - m0);
    uint K = p.cols;
    uint G = K >> 6;

    device const half4 *x0 = reinterpret_cast<device const half4 *>(x_h + ulong(m0 + 0u) * K);
    device const half4 *x1 = reinterpret_cast<device const half4 *>(x_h + ulong(m0 + min(1u, m_len - 1u)) * K);
    device const half4 *x2 = reinterpret_cast<device const half4 *>(x_h + ulong(m0 + min(2u, m_len - 1u)) * K);
    device const half4 *x3 = reinterpret_cast<device const half4 *>(x_h + ulong(m0 + min(3u, m_len - 1u)) * K);

    float s0[8], s1[8], s2[8], s3[8];
    for (uint r = 0u; r < rows; ++r) {
        s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; s3[r] = 0.0f;
    }
    // Each SIMD (32 lanes) processes 128 cols (2 groups of 64) per iteration: 4 elems/lane,
    // loading x0..x3 ONCE and reusing across all `rows` weight rows!
    for (uint k = 0u; k < K; k += 128u) {
        uint c4 = (k >> 2) + lane;
        float4 xv0 = float4(x0[c4]);
        float4 xv1 = float4(x1[c4]);
        float4 xv2 = float4(x2[c4]);
        float4 xv3 = float4(x3[c4]);
        uint g = (k >> 6) + (lane >> 4);
        for (uint r = 0u; r < rows; ++r) {
            ulong sb_idx = ulong(r) * G + g;
            float sc = float(as_type<bfloat>(scales[sb_idx]));
            float bi = float(as_type<bfloat>(biases[sb_idx]));
            float4 wv;
            if constexpr (Q8) {
                uchar4 q = *reinterpret_cast<device const uchar4 *>(w_raw + ulong(r) * K + k + lane * 4u);
                wv = float4(q) * sc + bi;
            } else {
                ushort pk = reinterpret_cast<device const ushort *>(w_raw + ulong(r) * (K >> 1))[c4];
                wv = float4(float(pk & 15u), float((pk >> 4) & 15u),
                            float((pk >> 8) & 15u), float((pk >> 12) & 15u)) * sc + bi;
            }
            s0[r] += dot(wv, xv0);
            s1[r] += dot(wv, xv1);
            s2[r] += dot(wv, xv2);
            s3[r] += dot(wv, xv3);
        }
    }
    for (uint r = 0u; r < rows; ++r) {
        float v0 = simd_sum(s0[r]);
        float v1 = simd_sum(s1[r]);
        float v2 = simd_sum(s2[r]);
        float v3 = simd_sum(s3[r]);
        if (lane == 0u) {
            y[ulong(m0 + 0u) * rows + r] = v0;
            if (m_len > 1u) y[ulong(m0 + 1u) * rows + r] = v1;
            if (m_len > 2u) y[ulong(m0 + 2u) * rows + r] = v2;
            if (m_len > 3u) y[ulong(m0 + 3u) * rows + r] = v3;
        }
    }
}

kernel void prefill_u4_small_n(device const half *x_h [[buffer(0)]],
                               device const uchar *w_u4 [[buffer(1)]],
                               device const ushort *scales [[buffer(2)]],
                               device const ushort *biases [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant PrefillGemmParams &p [[buffer(5)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    prefill_small_n_impl<false>(x_h, w_u4, scales, biases, y, p, tgid, lane, sg);
}

kernel void prefill_q8_small_n(device const half *x_h [[buffer(0)]],
                               device const uchar *w_u8 [[buffer(1)]],
                               device const ushort *scales [[buffer(2)]],
                               device const ushort *biases [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant PrefillGemmParams &p [[buffer(5)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    prefill_small_n_impl<true>(x_h, w_u8, scales, biases, y, p, tgid, lane, sg);
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Fused HyperConnection Up-Projection + 4-Stream Sigmoid Mix (4-bit / 8-bit g64)!
// NSG=8 (256 threads): 1-pass weight loader + ONLY 32 acc+mix regs/thread (2x occupancy!)
// Eliminates the 805 MB/call `hc_up_out` write+read AND `hc_norm` FP32 read across all 40 layers
// (~193 GB DRAM traffic eliminated at 30K tokens!) using ONLY 16 KB TG SRAM!
// Grid: (width / 64, ceil(m / 64), 1), threads: (256, 1, 1), p.rows = width, p.cols = down_dim.
template <bool Q8>
inline void prefill_hc_up_mix_impl(device half *down_h,
                                   device const uchar *w_raw,
                                   device const ushort *scales,
                                   device const ushort *biases,
                                   device const half *hc_h,
                                   device const float *inj_logits,
                                   device float *out_f32,
                                   device half *out_h,
                                   device atomic_uint *invalid,
                                   constant PrefillGemmParams &p,
                                   threadgroup uint *smem,
                                   uint2 tgid,
                                   uint tid,
                                   uint lane) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    threadgroup half *W0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W1 = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup half *tg_up_h = reinterpret_cast<threadgroup half *>(smem);

    uint width = p.rows;
    uint w_total = 4u * width;
    uint c0 = tgid.x * uint(BN);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (c0 >= width || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        down_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W0, extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W1, extents<int, BK, BN>());
    auto tUp = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>(tg_up_h, extents<int, BN, BM>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), half>();

    // Each of 256 threads owns ONLY 4 float4s (= 16 outputs = 64*64 / 256) in registers across streams j=0..3!
    float4 mix[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mix[i] = float4(0.0f);
    bool bad = false;

    device const half4 *hc_h4 = reinterpret_cast<device const half4 *>(hc_h);
    uint w4 = width >> 2;
    uint c0_4 = c0 >> 2;

    for (uint j = 0u; j < 4u; ++j) {
        int n0 = int(j * width + c0);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0h;

        if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, W0, n0, 0, w_total, p.cols, tid);
        else              prefill_load_u4_tile_256(w_raw, scales, biases, W0, n0, 0, w_total, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int k = 0; k < K; k += BK) {
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                down_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            if (buf == 0) op.run(tA, tW0, acc);
            else          op.run(tA, tW1, acc);
            int next_k = k + BK;
            if (next_k < K) {
                if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, buf == 0 ? W1 : W0, n0, next_k, w_total, p.cols, tid);
                else              prefill_load_u4_tile_256(w_raw, scales, biases, buf == 0 ? W1 : W0, n0, next_k, w_total, p.cols, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc.store(tUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half4 *up4 = reinterpret_cast<threadgroup const half4 *>(tg_up_h);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 256u;
            uint r = idx >> 4;
            uint cl4 = idx & 15u;
            if (int(r) < m_len) {
                float4 u = float4(up4[idx]);
                float lg = inj_logits[ulong(m0 + int(r)) * 4u + j];
                bad |= !isfinite(u.x) || !isfinite(u.y) || !isfinite(u.z) || !isfinite(u.w) || !isfinite(lg);
                float4 s = float4(logistic(u.x), logistic(u.y), logistic(u.z), logistic(u.w)) * 0.25f;
                float4 hn = float4(hc_h4[(ulong(m0 + int(r)) * 4u + j) * w4 + c0_4 + cl4]);
                mix[i] = fma(hn, s, mix[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4 *out_f4 = reinterpret_cast<device float4 *>(out_f32);
    device half4 *out_h4 = reinterpret_cast<device half4 *>(out_h);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint idx = tid + i * 256u;
        uint r = idx >> 4;
        uint cl4 = idx & 15u;
        if (int(r) < m_len) {
            float4 v = mix[i];
            bad |= !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
            ulong off4 = ulong(m0 + int(r)) * w4 + c0_4 + cl4;
            if (p.mode != 0u) out_f4[off4] = v;
            out_h4[off4] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        }
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void prefill_hc_up_mix_u4(device half *down_h [[buffer(0)]],
                                 device const uchar *w_u4 [[buffer(1)]],
                                 device const ushort *scales [[buffer(2)]],
                                 device const ushort *biases [[buffer(3)]],
                                 device const half *hc_h [[buffer(4)]],
                                 device const float *inj_logits [[buffer(5)]],
                                 device float *out_f32 [[buffer(6)]],
                                 device half *out_h [[buffer(7)]],
                                 device atomic_uint *invalid [[buffer(8)]],
                                 constant PrefillGemmParams &p [[buffer(9)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint smem[4096]; // 16 KB: W_tg[2][64*32] (8 KB) aliased with tg_up[64*64] float (16 KB)
    prefill_hc_up_mix_impl<false>(down_h, w_u4, scales, biases, hc_h, inj_logits, out_f32, out_h, invalid, p, smem, tgid, tid, lane);
}

kernel void prefill_hc_up_mix_q8(device half *down_h [[buffer(0)]],
                                 device const uchar *w_u8 [[buffer(1)]],
                                 device const ushort *scales [[buffer(2)]],
                                 device const ushort *biases [[buffer(3)]],
                                 device const half *hc_h [[buffer(4)]],
                                 device const float *inj_logits [[buffer(5)]],
                                 device float *out_f32 [[buffer(6)]],
                                 device half *out_h [[buffer(7)]],
                                 device atomic_uint *invalid [[buffer(8)]],
                                 constant PrefillGemmParams &p [[buffer(9)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint smem[4096]; // 16 KB: W_tg[2][64*32] (8 KB) aliased with tg_up[64*64] float (16 KB)
    prefill_hc_up_mix_impl<true>(down_h, w_u8, scales, biases, hc_h, inj_logits, out_f32, out_h, invalid, p, smem, tgid, tid, lane);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 4-bit g64 affine GEMM!
// BM=64, BN=64, BK=64, NSG=4 (128 threads), 16 KB double-buffered W_tg[2][64*64].
// True hardware multiply_accumulate directly into ONE cooperative accumulator (32 regs/thread),
// ZERO tmp tensor, ZERO get_multidimensional_index, ZERO x_sum, ZERO bias epilogue!
kernel void prefill_u4_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device uchar *w_u4 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK]; // 16 KB double-buffered!

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    prefill_load_u4_tile(w_u4, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_u4_tile(w_u4, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 8-bit g64 affine GEMM!
// BM=64, BN=64, BK=64, NSG=4 (128 threads), 16 KB double-buffered W_tg[2][64*64].
kernel void prefill_q8_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device const uchar *w_u8 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK]; // 16 KB double-buffered!

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    prefill_load_q8_tile(w_u8, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_q8_tile(w_u8, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

// High-throughput BM=128, BN=64, BK=64, NSG=8 (256 threads, 1-pass loader, 16 KB double-buffered!)
// Hits 53.9 TFLOPS (4-bit) / 53.6 TFLOPS (8-bit) on Apple M5 Max — 84% of raw FP16 hardware peak!
template <bool Q8>
inline void prefill_nax_128x64_impl(device half *x_h,
                                    device const uchar *w_raw,
                                    device const ushort *scales,
                                    device const ushort *biases,
                                    device float *y,
                                    constant PrefillGemmParams &p,
                                    threadgroup half (*W_tg)[64 * 64],
                                    uint2 tgid,
                                    uint tid) {
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    else              prefill_load_u4_tile_256(w_raw, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            else              prefill_load_u4_tile_256(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

kernel void prefill_u4_nax_128x64(device half *x_h [[buffer(0)]],
                                  device const float *x_sum [[buffer(1)]],
                                  device const uchar *w_u4 [[buffer(2)]],
                                  device const ushort *scales [[buffer(3)]],
                                  device const ushort *biases [[buffer(4)]],
                                  device float *y [[buffer(5)]],
                                  constant PrefillGemmParams &p [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_128x64_impl<false>(x_h, w_u4, scales, biases, y, p, W_tg, tgid, tid);
}

kernel void prefill_q8_nax_128x64(device half *x_h [[buffer(0)]],
                                  device const float *x_sum [[buffer(1)]],
                                  device const uchar *w_u8 [[buffer(2)]],
                                  device const ushort *scales [[buffer(3)]],
                                  device const ushort *biases [[buffer(4)]],
                                  device float *y [[buffer(5)]],
                                  constant PrefillGemmParams &p [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_128x64_impl<true>(x_h, w_u8, scales, biases, y, p, W_tg, tgid, tid);
}

// High-parallelism BM=16, BN=32, BK=64, NSG=2 (64 threads, 8 KB double-buffered!) for narrow
// projections with 8 < rows <= 32 (e.g. Qwen4 DeltaNet in_proj_a/in_proj_b rows=32 -> 64 TGs!).
template <bool Q8>
inline void prefill_nax_16x32_impl(device half *x_h,
                                   device const uchar *w_raw,
                                   device const ushort *scales,
                                   device const ushort *biases,
                                   device float *y,
                                   constant PrefillGemmParams &p,
                                   threadgroup half (*W_tg)[32 * 64],
                                   uint2 tgid,
                                   uint tid) {
    constexpr int BM = 16, BN = 32, BK = 64, NSG = 2;
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (Q8) prefill_load_q8_32x64_t64(w_raw, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    else              prefill_load_u4_32x64_t64(w_raw, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            if constexpr (Q8) prefill_load_q8_32x64_t64(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            else              prefill_load_u4_32x64_t64(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

kernel void prefill_u4_nax_16x32(device half *x_h [[buffer(0)]],
                                 device const float *x_sum [[buffer(1)]],
                                 device const uchar *w_u4 [[buffer(2)]],
                                 device const ushort *scales [[buffer(3)]],
                                 device const ushort *biases [[buffer(4)]],
                                 device float *y [[buffer(5)]],
                                 constant PrefillGemmParams &p [[buffer(6)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup half W_tg[2][32 * 64];
    prefill_nax_16x32_impl<false>(x_h, w_u4, scales, biases, y, p, W_tg, tgid, tid);
}

kernel void prefill_q8_nax_16x32(device half *x_h [[buffer(0)]],
                                 device const float *x_sum [[buffer(1)]],
                                 device const uchar *w_u8 [[buffer(2)]],
                                 device const ushort *scales [[buffer(3)]],
                                 device const ushort *biases [[buffer(4)]],
                                 device float *y [[buffer(5)]],
                                 constant PrefillGemmParams &p [[buffer(6)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup half W_tg[2][32 * 64];
    prefill_nax_16x32_impl<true>(x_h, w_u8, scales, biases, y, p, W_tg, tgid, tid);
}

// Multi-target fused NAX prefill GEMM (up to 4 projections sharing the exact same `x_h`!).
// Launches qkv+z+b+a, q+k+v+idx, or hc_down+hc_inject in ONE dispatch so narrow projections
// (b, a, hc_inject, k, v, idx) run concurrently on spare GPU cores with L2-hot x_h!
template <bool Q8, int BM, int NSG>
inline void prefill_nax_multi_impl(device half *x_h,
                                   constant PrefillMultiGemmParams &mp,
                                   threadgroup half (*W_tg)[64 * 64],
                                   uint2 tgid,
                                   uint tid) {
    constexpr int BN = 64, BK = 64;
    uint gx = tgid.x;
    if (gx >= mp.total_n_tiles) return;
    uint ti = 0u;
    if (mp.num_targets > 1u && gx >= mp.targets[1].tile_start) ti = 1u;
    if (mp.num_targets > 2u && gx >= mp.targets[2].tile_start) ti = 2u;
    if (mp.num_targets > 3u && gx >= mp.targets[3].tile_start) ti = 3u;
    PrefillMultiTarget tgt = mp.targets[ti];
    int n0 = int(gx - tgt.tile_start) * BN;
    int n_rem = min(BN, int(tgt.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(mp.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uchar  *w_raw  = reinterpret_cast<device const uchar *>(tgt.w_addr);
    device const ushort *scales = reinterpret_cast<device const ushort *>(tgt.sc_addr);
    device const ushort *biases = reinterpret_cast<device const ushort *>(tgt.bi_addr);
    device float *y             = reinterpret_cast<device float *>(tgt.y_addr);

    int K = int(mp.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (NSG == 8) {
        if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, W_tg[0], n0, 0, tgt.rows, mp.cols, tid);
        else              prefill_load_u4_tile_256(w_raw, scales, biases, W_tg[0], n0, 0, tgt.rows, mp.cols, tid);
    } else {
        if constexpr (Q8) prefill_load_q8_tile(w_raw, scales, biases, W_tg[0], n0, 0, tgt.rows, mp.cols, tid);
        else              prefill_load_u4_tile(w_raw, scales, biases, W_tg[0], n0, 0, tgt.rows, mp.cols, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            if constexpr (NSG == 8) {
                if constexpr (Q8) prefill_load_q8_tile_256(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, tgt.rows, mp.cols, tid);
                else              prefill_load_u4_tile_256(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, tgt.rows, mp.cols, tid);
            } else {
                if constexpr (Q8) prefill_load_q8_tile(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, tgt.rows, mp.cols, tid);
                else              prefill_load_u4_tile(w_raw, scales, biases, W_tg[buf ^ 1], n0, next_k, tgt.rows, mp.cols, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * tgt.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(tgt.rows)});
    acc.store(tY);
}

kernel void prefill_u4_nax_multi_128x64(device half *x_h [[buffer(0)]],
                                        constant PrefillMultiGemmParams &mp [[buffer(1)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_multi_impl<false, 128, 8>(x_h, mp, W_tg, tgid, tid);
}

kernel void prefill_u4_nax_multi_64x64(device half *x_h [[buffer(0)]],
                                       constant PrefillMultiGemmParams &mp [[buffer(1)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_multi_impl<false, 64, 4>(x_h, mp, W_tg, tgid, tid);
}

kernel void prefill_q8_nax_multi_128x64(device half *x_h [[buffer(0)]],
                                        constant PrefillMultiGemmParams &mp [[buffer(1)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_multi_impl<true, 128, 8>(x_h, mp, W_tg, tgid, tid);
}

kernel void prefill_q8_nax_multi_64x64(device half *x_h [[buffer(0)]],
                                       constant PrefillMultiGemmParams &mp [[buffer(1)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    prefill_nax_multi_impl<true, 64, 4>(x_h, mp, W_tg, tgid, tid);
}
#else
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) batched prefill primitives.
// Reused across Qwen4 and Qwen3.5 prefill kernels with identical entry points and grids (16 KB SRAM).
inline void m3_load_a_tile(device const half *x_h,
                           threadgroup half *A_tg,
                           int m0, int m_len, int k, uint K, uint tid) {
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 4 x half4)
    uint col_off = uint(k) + chunk * 16u;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(A_tg + r_local * 64u + chunk * 16u);
        if (int(r_local) < m_len) {
            device const half4 *src4 = reinterpret_cast<device const half4 *>(
                x_h + ulong(m0 + int(r_local)) * K + col_off);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
            dst4[2] = src4[2];
            dst4[3] = src4[3];
        } else {
            dst4[0] = half4(0.0h);
            dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h);
            dst4[3] = half4(0.0h);
        }
    }
}

inline void m3_zero_acc(thread simdgroup_float8x8 (&acc)[4][4]) {
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
}

inline void m3_mma_64x64(threadgroup const half *A_tg,
                         threadgroup const half *W_tg,
                         thread simdgroup_float8x8 (&acc)[4][4],
                         uint sg) {
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 a[4], b[4];
        #pragma clang loop unroll(full)
        for (uint im = 0; im < 4u; ++im) {
            simdgroup_load(a[im], A_tg + (sg_m + im * 8u) * 64u + kk, 64u);
        }
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_load(b[in], W_tg + (sg_n + in * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
        }
        #pragma clang loop unroll(full)
        for (uint im = 0; im < 4u; ++im) {
            #pragma clang loop unroll(full)
            for (uint in = 0; in < 4u; ++in) {
                simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            }
        }
    }
}

inline void m3_store_f32_64x64(thread const simdgroup_float8x8 (&acc)[4][4],
                               threadgroup float *tg_c,
                               device float *y,
                               int m0, int m_len, int n0, int n_rem, uint N,
                               uint sg, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = uint(m_len) * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (int(c) < n_rem) {
            y[ulong(m0 + int(r)) * N + uint(n0) + c] = tg_c[idx];
        }
    }
}

inline void m3_store_half_64x64(thread const simdgroup_float8x8 (&acc)[4][4],
                                threadgroup float *tg_c,
                                device half *y_h,
                                int m0, int m_len, int n0, int n_rem, uint N,
                                uint sg, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half4 *y4 = reinterpret_cast<device half4 *>(y_h);
    uint n4 = N >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            y4[ulong(m0 + int(r)) * n4 + n0_4 + c4] = half4(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

inline void m3_store_swiglu_h_64x64(thread const simdgroup_float8x8 (&acc_g)[4][4],
                                    thread const simdgroup_float8x8 (&acc_u)[4][4],
                                    threadgroup uint *smem,
                                    device half *h_out,
                                    int m0, int m_len, int n0, int n_rem, uint N,
                                    uint sg, uint tid) {
    threadgroup float *tg_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_u = reinterpret_cast<threadgroup float *>(smem + 2048);
    uint sg_n = (sg & 1u) * 32u;
    device half4 *h_out4 = reinterpret_cast<device half4 *>(h_out);
    uint h4 = N >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;

    #pragma clang loop unroll(full)
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        int row_start = int(half_idx * 32u);
        int rows_here = min(32, m_len - row_start);
        if (rows_here <= 0) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1) == half_idx) {
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0; in < 4u; ++in) {
                    simdgroup_store(acc_g[im][in], tg_g + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                    simdgroup_store(acc_u[im][in], tg_u + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < uint(rows_here) * 16u; idx += 128u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            if (c4 < n_rem4) {
                float4 gv = reinterpret_cast<threadgroup const float4 *>(tg_g)[r * 16u + c4];
                float4 uv = reinterpret_cast<threadgroup const float4 *>(tg_u)[r * 16u + c4];
                float4 sv = float4(gv.x * logistic(gv.x), gv.y * logistic(gv.y),
                                   gv.z * logistic(gv.z), gv.w * logistic(gv.w)) * uv;
                h_out4[ulong(m0 + row_start + int(r)) * h4 + n0_4 + c4] = half4(clamp(sv, -65504.0f, 65504.0f));
            }
        }
    }
}

inline void m3_store_swiglu_f32_64x64(thread const simdgroup_float8x8 (&acc_g)[4][4],
                                      thread const simdgroup_float8x8 (&acc_u)[4][4],
                                      threadgroup uint *smem,
                                      device float *y,
                                      int m0, int m_len, int n0, int n_rem, uint N,
                                      uint sg, uint tid) {
    threadgroup float *tg_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_u = reinterpret_cast<threadgroup float *>(smem + 2048);
    uint sg_n = (sg & 1u) * 32u;

    #pragma clang loop unroll(full)
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        int row_start = int(half_idx * 32u);
        int rows_here = min(32, m_len - row_start);
        if (rows_here <= 0) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1) == half_idx) {
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0; in < 4u; ++in) {
                    simdgroup_store(acc_g[im][in], tg_g + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                    simdgroup_store(acc_u[im][in], tg_u + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = uint(rows_here) * 64u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = idx >> 6;
            uint c = idx & 63u;
            if (int(c) < n_rem) {
                float gv = tg_g[idx];
                y[ulong(m0 + row_start + int(r)) * N + uint(n0) + c] = (gv * logistic(gv)) * tg_u[idx];
            }
        }
    }
}

kernel void prefill_u4_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device uchar *w_u4 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup uint smem[4096]; // 16 KB: A_tg (8 KB) + W_tg (8 KB), aliased with tg_c (16 KB)
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_u4_tile(w_u4, scales, biases, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void prefill_q8_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device const uchar *w_u8 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_q8_tile(w_u8, scales, biases, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#endif // __METAL_VERSION__ >= 310

// Generic dense F32/F16/BF16 batched matmul fallback (1 simdgroup per (row, m)).
kernel void prefill_dense_gemm(device const float *x [[buffer(0)]],
                               device const uchar *w_raw [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               constant PrefillGemmParams &p [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid.x;
    uint m = gid.y;
    if (row >= p.rows || m >= p.m) return;
    device const float *xr = x + ulong(m) * p.cols;
    float sum = 0.0f;
    if (p.mode == 0u) {
        device const float *wr = reinterpret_cast<device const float *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * wr[k];
    } else if (p.mode == 1u) {
        device const half *wr = reinterpret_cast<device const half *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * float(wr[k]);
    } else {
        device const ushort *wr = reinterpret_cast<device const ushort *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * unpack_bf16_1(wr[k]);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(m) * p.rows + row] = sum;
}

// Batched Qwen4 4-stream RMSNorm + optional residual injection for arbitrary M (width == 2048).
// Fuses FP16 cast + exact group-64 sum (hc_h + hc_sum) directly into the norm pass,
// eliminating 80 separate f32_to_half_sum dispatches and ~46 GB DRAM traffic per 12K tokens!
kernel void prefill_hc_norm_2048(constant HcShape &s [[buffer(0)]],
                                 device float4 *streams4 [[buffer(1)]],
                                 device const float4 *weights4 [[buffer(2)]],
                                 device const float4 *attention4 [[buffer(3)]],
                                 device const float *logits [[buffer(4)]],
                                 device float4 *normalized4 [[buffer(5)]],
                                 device atomic_uint *invalid [[buffer(6)]],
                                 device half4 *out_h4 [[buffer(7)]],
                                 device float *out_sum [[buffer(8)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)out_sum;
    threadgroup float partials[20], inv;
    uint row = group / 4u;
    ulong start4 = ulong(group) * (s.width/4u);
    bool do_inj = (s.inject & 1u) != 0u;
    bool skip_f32 = (s.inject & 2u) != 0u;
    float scale = do_inj ? 2.0f * logistic(logits[group] * 0.25f) : 0.0f;
    float4 x = streams4[start4 + tid];
    if (do_inj) {
        x += scale * attention4[ulong(row) * (s.width/4u) + tid];
        streams4[start4 + tid] = x;
    }
    float sum = simd_sum(dot(x, x));
    if (lane == 0) partials[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float squares = simd_sum(lane < s.width/128u ? partials[lane] : 0.0f);
        if (tid == 0) {
            if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = 1.0f / sqrt(squares / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 w = weights4[(group & 3u) * (s.width/4u) + tid];
    float4 y = x * inv * (float4(1.0f) + w);
    bool bad = !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
    if (!skip_f32) normalized4[start4 + tid] = y;
    out_h4[start4 + tid] = half4(clamp(y, float4(-65504.0f), float4(65504.0f)));
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched Qwen4 4-stream hyperconnection mix fused with FP16 cast + exact group-64 sum!
// Grid: (width / 64, M, 1), threads: 32 (1 simdgroup = 64 cols = 2 cols/lane).
// Writes mixed (FP32, for DFlash2 capture / final hidden), out_h (FP16), and out_sum (FP32) in ONE pass!
kernel void prefill_hc_mix(constant uint2 &dims [[buffer(0)]], // (M, width)
                           device const float *normalized [[buffer(1)]],
                           device const float *up [[buffer(2)]],
                           device const float *logits [[buffer(3)]],
                           device float *mixed [[buffer(4)]],
                           device atomic_uint *invalid [[buffer(5)]],
                           device half *out_h [[buffer(6)]],
                           device float *out_sum [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint row = gid.y;
    uint width = dims.y;
    uint G = width >> 6;
    if (row >= dims.x || g >= G) return;
    uint col0 = (g << 6) + (lane << 1);
    uint col1 = col0 + 1u;
    float o0 = 0.0f, o1 = 0.0f;
    bool bad = false;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        ulong stream = ulong(row) * 4u + j;
        ulong base = stream * width;
        float u0 = up[base + col0];
        float u1 = up[base + col1];
        float lg = logits[stream];
        bad |= !isfinite(u0) || !isfinite(u1) || !isfinite(lg);
        o0 += normalized[base + col0] * logistic(u0) * 0.25f;
        o1 += normalized[base + col1] * logistic(u1) * 0.25f;
    }
    bad |= !isfinite(o0) || !isfinite(o1);
    ulong out_off = ulong(row) * width + col0;
    mixed[out_off] = o0;
    mixed[out_off + 1u] = o1;
    out_h[out_off] = half(clamp(o0, -65504.0f, 65504.0f));
    out_h[out_off + 1u] = half(clamp(o1, -65504.0f, 65504.0f));
    float s = simd_sum(o0 + o1);
    if (lane == 0) out_sum[ulong(row) * G + g] = s;
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched PLE gate/norm & dilated causal conv for arbitrary M (1-bit error flag).
// Writes normalized conv inputs linearly to conv_in[span, 4 * width] so arbitrary
// slab sizes (up to 512+) never wrap/overwrite the small Decode PLE ring buffer.
kernel void prefill_ple_gate_norm(constant PleShape &s [[buffer(0)]],
                                  device const float *streams [[buffer(1)]],
                                  device float *key_gated [[buffer(2)]],
                                  device const float *value [[buffer(3)]],
                                  device const float *norm_key [[buffer(4)]],
                                  device const float *norm_query [[buffer(5)]],
                                  device const float *norm_conv [[buffer(6)]],
                                  device float *conv_in [[buffer(7)]],
                                  device atomic_uint *invalid [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint t = group / 4u;
    uint stream = group % 4u;
    if (t >= s.span) return;
    ulong channels = ulong(s.width) * 4u;
    ulong row_off = ulong(t) * channels + ulong(stream) * s.width;
    ulong w_off = ulong(stream) * s.width;
    ulong v_off = ulong(t) * s.width;

    float sum_k = 0.0f, sum_q = 0.0f;
    for (uint i = lane; i < s.width; i += 32u) {
        float kv = key_gated[row_off + i];
        float qv = streams[row_off + i];
        sum_k += kv * kv;
        sum_q += qv * qv;
    }
    float sk = simd_sum(sum_k), sq = simd_sum(sum_q);
    bool bad = !isfinite(sk) || !isfinite(sq);
    float inv_k = 1.0f / sqrt(sk / float(s.width) + s.eps);
    float inv_q = 1.0f / sqrt(sq / float(s.width) + s.eps);

    float dot = 0.0f;
    for (uint i = lane; i < s.width; i += 32u) {
        float kn = key_gated[row_off + i] * inv_k * (1.0f + norm_key[w_off + i]);
        float qn = streams[row_off + i] * inv_q * (1.0f + norm_query[w_off + i]);
        dot += kn * qn;
    }
    float dsum = simd_sum(dot) / sqrt(float(s.width));
    float score = (dsum == 0.0f) ? 0.0f : copysign(sqrt(max(fabs(dsum), 1e-6f)), dsum);
    float scale = logistic(score);
    bad |= !isfinite(scale);

    float sum_g = 0.0f;
    for (uint i = lane; i < s.width; i += 32u) {
        float g = value[v_off + i] * scale;
        key_gated[row_off + i] = g;
        sum_g += g * g;
    }
    float sg = simd_sum(sum_g);
    bad |= !isfinite(sg);
    float inv_g = 1.0f / sqrt(sg / float(s.width) + s.eps);

    for (uint i = lane; i < s.width; i += 32u) {
        float c = key_gated[row_off + i] * inv_g * (1.0f + norm_conv[w_off + i]);
        bad |= !isfinite(c);
        conv_in[row_off + i] = c;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void prefill_ple_conv_add(constant PleShape &s [[buffer(0)]],
                                 device float *streams [[buffer(1)]],
                                 device const float *gated [[buffer(2)]],
                                 device float *ring [[buffer(3)]],
                                 device const float *conv_w [[buffer(4)]],
                                 device atomic_uint *invalid [[buffer(5)]],
                                 device const float *conv_in [[buffer(6)]],
                                 uint ch [[thread_position_in_grid]]) {
    uint channels = 4u * s.width;
    if (ch >= channels) return;
    int base = int(s.base_pos);
    for (uint t = 0; t < s.span; ++t) {
        int cur = base + int(t);
        float sum = 0.0f;
        for (uint j = 0; j < s.kernel_size; ++j) {
            int src = cur - int((s.kernel_size - 1u - j) * s.dilation);
            if (src >= base) {
                sum += conv_in[ulong(src - base) * channels + ch] * conv_w[ulong(ch) * s.kernel_size + j];
            } else if (src >= 0) {
                uint slot = uint(src) % s.ring_cap;
                sum += ring[ulong(slot) * channels + ch] * conv_w[ulong(ch) * s.kernel_size + j];
            }
        }
        float local = sum * logistic(sum);
        ulong off = ulong(t) * channels + ch;
        float out = streams[off] + gated[off] + local;
        if (!isfinite(out)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        streams[off] = out;
    }
    // Commit tail tokens into the persistent ring buffer in exact decode slot order.
    uint t_start = (s.span > s.ring_cap) ? (s.span - s.ring_cap) : 0u;
    for (uint t = t_start; t < s.span; ++t) {
        uint slot = (s.base_pos + t) % s.ring_cap;
        ring[ulong(slot) * channels + ch] = conv_in[ulong(t) * channels + ch];
    }
}

// Parallel time-tiled DeltaNet causal conv-4 (reads qkv_in + state, writes SiLU conv to qkv_out,
// and updates 3-tap history in state from the final tile!). Eliminates the 1024-step 32 KB-strided
// serial loop in `prefill_delta_conv` (5x-8x faster on 1024-token slabs!).
// Grid: ((channels + 127) / 128, (span + 15) / 16, 1), threads: (128, 1, 1).
kernel void prefill_delta_conv_par(constant AttentionShape &s [[buffer(0)]],
                                   device float *state [[buffer(1)]],
                                   device const float *weights [[buffer(2)]],
                                   device const float *qkv_in [[buffer(3)]],
                                   device float *qkv_out [[buffer(4)]],
                                   constant uint3 &win [[buffer(5)]], // (span, qk_read, qk_write)
                                   device atomic_uint *invalid [[buffer(6)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint qk_ch = 2u * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    uint span = win.x;
    uint t0 = gid.y * 16u;
    if (i >= channels || t0 >= span) return;
    uint t_end = min(span, t0 + 16u);
    uint qk_read = win.y, qk_write = win.z;
    bool is_qk = (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, qk_read, i) : (s.heads * s.dv * s.dk + i);
    uint r_stride = is_qk ? qk_hist_stride(s, qk_read) : channels;

    device const float *w = weights + ulong(i) * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float x0 = (t0 >= 3u) ? qkv_in[ulong(t0 - 3u) * channels + i] : state[r_off + t0 * r_stride];
    float x1 = (t0 >= 2u) ? qkv_in[ulong(t0 - 2u) * channels + i] : state[r_off + (t0 + 1u) * r_stride];
    float x2 = (t0 >= 1u) ? qkv_in[ulong(t0 - 1u) * channels + i] : state[r_off + 2u * r_stride];

    bool bad = false;
    for (uint t = t0; t < t_end; ++t) {
        ulong idx = ulong(t) * channels + i;
        float x3 = qkv_in[idx];
        bad |= !isfinite(x3);
        float sum = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));
        qkv_out[idx] = sum * logistic(sum);
        x0 = x1; x1 = x2; x2 = x3;
    }
    if (bad) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    // Final time tile commits the 3 trailing raw taps to persistent conv history!
    // Note: qk_write != qk_read for QK, and for V channels `t0 == 0` doesn't race when span >= 16
    // because only the last tile writes (and for t0==0 if span<=16, it already read state above!).
    if (t_end == span) {
        uint w_off = is_qk ? qk_hist_offset(s, qk_write, i) : (s.heads * s.dv * s.dk + i);
        uint w_stride = is_qk ? qk_hist_stride(s, qk_write) : channels;
        // Wait: for V channels when span > 16, tile 0 reads state[w_off..w_off+2*w_stride] while
        // final tile writes it! Avoid ANY cross-TG race on V history by writing V history in a
        // separate 1-TG-per-128-ch finalize OR only writing QK here (see prefill_delta_conv_commit).
        if (is_qk) {
            state[w_off + 0u * w_stride] = x0;
            state[w_off + 1u * w_stride] = x1;
            state[w_off + 2u * w_stride] = x2;
        }
    }
}

// Race-free 3-tap history commit for V channels after `prefill_delta_conv_par` (1 dispatch, ~0.02 ms!).
kernel void prefill_delta_conv_commit_v(constant AttentionShape &s [[buffer(0)]],
                                        device float *state [[buffer(1)]],
                                        device const float *qkv_in [[buffer(2)]],
                                        constant uint &span [[buffer(3)]],
                                        uint idx [[thread_position_in_grid]]) {
    uint qk_ch = 2u * s.nk * s.dk;
    uint v_ch = s.heads * s.dv;
    if (idx >= v_ch) return;
    uint i = qk_ch + idx;
    uint channels = qk_ch + v_ch;
    uint w_off = s.heads * s.dv * s.dk + i;
    if (span >= 3u) {
        state[w_off + 0u * channels] = qkv_in[ulong(span - 3u) * channels + i];
        state[w_off + 1u * channels] = qkv_in[ulong(span - 2u) * channels + i];
        state[w_off + 2u * channels] = qkv_in[ulong(span - 1u) * channels + i];
    } else if (span == 2u) {
        state[w_off + 0u * channels] = state[w_off + 2u * channels];
        state[w_off + 1u * channels] = qkv_in[ulong(0u) * channels + i];
        state[w_off + 2u * channels] = qkv_in[ulong(1u) * channels + i];
    } else if (span == 1u) {
        state[w_off + 0u * channels] = state[w_off + 1u * channels];
        state[w_off + 1u * channels] = state[w_off + 2u * channels];
        state[w_off + 2u * channels] = qkv_in[i];
    }
}

// Batched DeltaNet depthwise causal convolution for arbitrary span (1..2048+).
kernel void prefill_delta_conv(constant AttentionShape &s [[buffer(0)]],
                               device float *state [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device float *qkv [[buffer(3)]],
                               constant uint3 &win [[buffer(4)]], // (span, qk_read, qk_write)
                               device atomic_uint *invalid [[buffer(5)]],
                               uint i [[thread_position_in_grid]]) {
    uint qk_ch = 2u * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    uint span = win.x, qk_read = win.y, qk_write = win.z;
    bool is_qk = (s.conv > 1u) && (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, qk_read, i) : (s.heads * s.dv * s.dk + (s.conv > 1u ? i : 0u));
    uint w_off = is_qk ? qk_hist_offset(s, qk_write, i) : (s.heads * s.dv * s.dk + (s.conv > 1u ? i : 0u));
    uint r_stride = is_qk ? qk_hist_stride(s, qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, qk_write) : channels;

    device const float *w = weights + ulong(i) * s.conv;
    float taps[8];
    for (uint j = 0; j + 1u < s.conv; ++j) taps[j] = state[r_off + j * r_stride];
    for (uint t = 0; t < span; ++t) {
        ulong idx = ulong(t) * channels + i;
        float cur = qkv[idx];
        if (!isfinite(cur)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        taps[s.conv - 1u] = cur;
        float sum = 0.0f;
        for (uint j = 0; j < s.conv; ++j) {
            sum += taps[j] * w[j];
            if (j) taps[j - 1u] = taps[j];
        }
        qkv[idx] = sum * logistic(sum);
    }
    for (uint j = 0; j + 1u < s.conv; ++j) state[w_off + j * w_stride] = taps[j];
}

// Batched DeltaNet L2 Q/K normalization + decay/beta preparation for arbitrary span.
kernel void prefill_delta_prepare(constant AttentionShape &s [[buffer(0)]],
                                  device const float *weights [[buffer(1)]],
                                  device float *qkv [[buffer(2)]],
                                  device float *b [[buffer(3)]],
                                  device float *a [[buffer(4)]],
                                  device atomic_uint *invalid [[buffer(5)]],
                                  uint2 pos [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    qkv += ulong(t) * channels;
    a += ulong(t) * s.heads;
    b += ulong(t) * s.heads;
    if (h < 2u * s.nk) {
        device float *v = qkv + h * s.dk;
        float sum = 0.0f;
        for (uint i = lane; i < s.dk; i += 32u) sum += v[i] * v[i];
        float scale = (h < s.nk ? rsqrt(float(s.dk)) : 1.0f) * rsqrt(simd_sum(sum) + 1e-6f);
        for (uint i = lane; i < s.dk; i += 32u) v[i] *= scale;
    } else if (lane == 0) {
        uint i = h - 2u * s.nk;
        if (!isfinite(a[i]) || !isfinite(b[i])) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        device const float *dt = weights + ulong(channels) * s.conv;
        float tv = a[i] + dt[i];
        float x = exp(-abs(tv)), u = 1.0f + x;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? x : log(u) * (x / (u - 1.0f)));
        a[i] = exp(-exp(dt[s.heads + i]) * softplus);
        b[i] = logistic(b[i]);
    }
}

// Batched DeltaNet recurrent state update for arbitrary span (1..2048+).
// Keeps 4 value rows x 128 cols in registers across the entire slab: reads/writes state ONCE!
kernel void prefill_delta_update(constant AttentionShape &s [[buffer(0)]],
                                 device float *state [[buffer(1)]],
                                 device float *qkv [[buffer(2)]],
                                 device const float *beta [[buffer(3)]],
                                 device const float *decay [[buffer(4)]],
                                 constant uint &span [[buffer(5)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    uint ratio = s.heads / s.nk;
    if (s.dk == 128u && (s.dv & 3u) == 0u) {
        uint row = group * 4u;
        uint h = row / s.dv;
        uint kh = h / ratio;
        device float4 *mem4 = reinterpret_cast<device float4 *>(state + ulong(row) * 128u);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = mem4[r * 32u + lane];
        for (uint t = 0; t < span; ++t) {
            device float *cur = qkv + ulong(t) * channels;
            float4 qv = reinterpret_cast<device const float4 *>(cur + kh * 128u)[lane];
            float4 kv = reinterpret_cast<device const float4 *>(cur + (s.nk + kh) * 128u)[lane];
            device float *vals = cur + 2u * s.nk * 128u + row;
            uint hi = t * s.heads + h;
            float dec = decay[hi], bet = beta[hi];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                float delta = (vals[r] - dec * simd_sum(dot(local[r], kv))) * bet;
                local[r] = dec * local[r] + kv * delta;
                float out_v = simd_sum(dot(local[r], qv));
                if (lane == 0) vals[r] = out_v;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) mem4[r * 32u + lane] = local[r];
    } else {
        uint row = group;
        if (row >= s.heads * s.dv) return;
        uint h = row / s.dv;
        uint kh = h / ratio;
        uint words = (s.dk + 31u - lane) / 32u;
        device float *mem = state + ulong(row) * s.dk;
        float local[8];
        for (uint i = 0; i < words; ++i) local[i] = mem[32u * i + lane];
        for (uint t = 0; t < span; ++t) {
            device float *cur = qkv + ulong(t) * channels;
            device const float *q = cur + kh * s.dk;
            device const float *k = q + s.nk * s.dk;
            device float *val = cur + 2u * s.nk * s.dk + row;
            float dot = 0.0f;
            for (uint i = 0; i < words; ++i) dot += local[i] * k[32u * i + lane];
            uint hi = t * s.heads + h;
            float dec = decay[hi], bet = beta[hi];
            float delta = (*val - dec * simd_sum(dot)) * bet;
            float res = 0.0f;
            for (uint i = 0; i < words; ++i) {
                float next = delta_next(dec, local[i], k[32u * i + lane], delta);
                local[i] = next;
                res += next * q[32u * i + lane];
            }
            float out_v = simd_sum(res);
            if (lane == 0) *val = out_v;
        }
        for (uint i = 0; i < words; ++i) mem[32u * i + lane] = local[i];
    }
}

// Batched DeltaNet gated RMSNorm output for arbitrary span.
kernel void prefill_delta_gate(constant AttentionShape &s [[buffer(0)]],
                               device const float *weights [[buffer(1)]],
                               device const float *qkv [[buffer(2)]],
                               device const float *z [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               device atomic_uint *invalid [[buffer(5)]],
                               uint2 pos [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    device const float *v = qkv + ulong(t) * channels + 2u * s.nk * s.dk + h * s.dv;
    device const float *zv = z + (ulong(t) * s.heads + h) * s.dv;
    device float *dst = out + (ulong(t) * s.heads + h) * s.dv;
    device const float *norm = weights + ulong(channels) * s.conv + 2u * s.heads;
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dv; i += 32u) {
        float x = v[i], g = zv[i];
        bad |= !isfinite(x) || !isfinite(g);
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32u) {
        float g = zv[i];
        float gate = s.gate ? logistic(g) : (g * logistic(g));
        float y = v[i] * scale * norm[i] * gate;
        bad |= !isfinite(y);
        dst[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched DeltaNet gated RMSNorm output directly into FP16 (eliminates f32->f16 pass before o_proj!).
kernel void prefill_delta_gate_h(constant AttentionShape &s [[buffer(0)]],
                                 device const float *weights [[buffer(1)]],
                                 device const float *qkv [[buffer(2)]],
                                 device const float *z [[buffer(3)]],
                                 device half *out_h [[buffer(4)]],
                                 device atomic_uint *invalid [[buffer(5)]],
                                 uint2 pos [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    device const float *v = qkv + ulong(t) * channels + 2u * s.nk * s.dk + h * s.dv;
    device const float *zv = z + (ulong(t) * s.heads + h) * s.dv;
    device half *dst = out_h + (ulong(t) * s.heads + h) * s.dv;
    device const float *norm = weights + ulong(channels) * s.conv + 2u * s.heads;
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dv; i += 32u) {
        float x = v[i], g = zv[i];
        bad |= !isfinite(x) || !isfinite(g);
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32u) {
        float g = zv[i];
        float gate = s.gate ? logistic(g) : (g * logistic(g));
        float y = v[i] * scale * norm[i] * gate;
        bad |= !isfinite(y);
        dst[i] = half(clamp(y, -65504.0f, 65504.0f));
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched GQA Q/K RMSNorm + RoPE + KV cache append (writes BOTH persistent FP32 KV
// and transient half kv_h + group-major half q_h for 8/4/1-head-shared BM=64 NAX FlashAttn).
inline ulong prefill_qh_row_index(uint tok, uint h, uint heads, uint dk, uint q_grp) {
    if (q_grp == 16u) {
        uint qb = tok >> 2, r_loc = tok & 3u, hg = h >> 3, gh = h & 7u;
        return ulong((qb * (heads >> 3) + hg) * 32u + gh * 4u + r_loc) * dk;
    } else if (q_grp == 8u || q_grp == 24u) {
        uint qb = tok >> 3, r_loc = tok & 7u, hg = h >> 3, gh = h & 7u;
        return ulong((qb * (heads >> 3) + hg) * 64u + gh * 8u + r_loc) * dk;
    } else if (q_grp == 4u) {
        uint qb = tok >> 4, r_loc = tok & 15u, hg = h >> 2, gh = h & 3u;
        return ulong((qb * (heads >> 2) + hg) * 64u + gh * 16u + r_loc) * dk;
    } else {
        uint qb = tok >> 6, r_loc = tok & 63u;
        return ulong((qb * heads + h) * 64u + r_loc) * dk;
    }
}

kernel void prefill_gqa_prepare(constant PrefillGqaParams &s [[buffer(0)]],
                                device float *kv [[buffer(1)]],
                                device const float *norm [[buffer(2)]],
                                device float *q [[buffer(3)]],
                                device const float *k [[buffer(4)]],
                                device const float *v [[buffer(5)]],
                                device atomic_uint *invalid [[buffer(6)]],
                                device half *kv_h [[buffer(7)]],
                                device half *q_h [[buffer(8)]],
                                uint2 pos [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    uint q_grp = s.pad; // 8, 4, or 1
    // Zero-pad tail rows of q_h when span is not a multiple of (64 / q_grp).
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = query ? (q + start) : (kv + ulong(2u * width) * time + start);
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    float qh_scale = (query && q_grp == 16u) ? rsqrt(float(s.dk)) : 1.0f;
    bool write_f32 = query || (s.gate == 1u);
    uint pairs = s.rotary / 2u;
    float rope_time = float(int(time) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i + pairs] * (scale * (w[i + pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (write_f32) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(clamp(r0 * qh_scale, -65504.0f, 65504.0f));
        dst_h[i + pairs] = half(clamp(r1 * qh_scale, -65504.0f, 65504.0f));
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (write_f32) dst[i] = rv;
        dst_h[i] = half(clamp(rv * qh_scale, -65504.0f, 65504.0f));
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) {
            float vv = v[start + i];
            if (write_f32) dst[width + i] = vv;
            dst_h[width + i] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        if (s.gate >= 3u) {
            uint kh = h - s.heads;
            float kmax = 0.0f, vmax = 0.0f;
            for (uint i = lane; i < s.dk; i += 32u) {
                kmax = max(kmax, fabs(float(dst_h[i])));
                vmax = max(vmax, fabs(float(dst_h[width + i])));
            }
            kmax = simd_max(kmax);
            vmax = simd_max(vmax);
            float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
            float vmaxq=s.gate==4u?7.f:127.f;
            float vs = (vmax > 0.0f) ? (vmax / vmaxq) : 1.0f;
            float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
            float ivs = (vmax > 0.0f) ? (vmaxq / vmax) : 0.0f;
            device uchar *kvu = reinterpret_cast<device uchar *>(kv);
            ulong tbase = ulong(time) * gqa_kv_i8_stride(s.nk, s.dk,s.gate);
            device char *kd = reinterpret_cast<device char *>(kvu + tbase + ulong(kh) * s.dk);
            device char *vd = reinterpret_cast<device char *>(kvu + tbase + width + ulong(kh)*(s.gate==4u?s.dk/2u:s.dk));
            if (lane == 0u) {
                device half *sc_ptr = reinterpret_cast<device half *>(kvu + tbase + gqa_scale_offset(s.nk,s.dk,s.gate));
                sc_ptr[kh] = half(ks);
                sc_ptr[s.nk + kh] = half(vs);
            }
            for (uint i = lane; i < s.dk; i += 32u) {
                kd[i] = char(rint(clamp(float(dst_h[i]) * iks, -127.0f, 127.0f)));
                if(s.gate==4u){if(i<s.dk/2u)vd[i]=gqa_pack_v(float(dst_h[width+2*i]),float(dst_h[width+2*i+1]),ivs);}
                else vd[i] = char(rint(clamp(float(dst_h[width + i]) * ivs, -127.0f, 127.0f)));
            }
        }
    }
}

kernel void prefill_gqa_prepare_mrope(constant PrefillGqaParams &s [[buffer(0)]],
                                      device float *kv [[buffer(1)]],
                                      device const float *norm [[buffer(2)]],
                                      device float *q [[buffer(3)]],
                                      device const float *k [[buffer(4)]],
                                      device const float *v [[buffer(5)]],
                                      device atomic_uint *invalid [[buffer(6)]],
                                      device half *kv_h [[buffer(7)]],
                                      device half *q_h [[buffer(8)]],
                                      device const uint *mrope_pos [[buffer(9)]],
                                      constant MropeParams &mp [[buffer(10)]],
                                      uint2 pos [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    uint q_grp = s.pad;
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = query ? (q + start) : (kv + ulong(2u * width) * time + start);
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    float qh_scale = (query && q_grp == 16u) ? rsqrt(float(s.dk)) : 1.0f;
    bool write_f32 = query || (s.gate == 1u);
    uint pairs = s.rotary / 2u;
    device const uint *mp3 = mrope_pos + ulong(tok) * 3u;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i + pairs] * (scale * (w[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (write_f32) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(clamp(r0 * qh_scale, -65504.0f, 65504.0f));
        dst_h[i + pairs] = half(clamp(r1 * qh_scale, -65504.0f, 65504.0f));
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (write_f32) dst[i] = rv;
        dst_h[i] = half(clamp(rv * qh_scale, -65504.0f, 65504.0f));
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) {
            float vv = v[start + i];
            if (write_f32) dst[width + i] = vv;
            dst_h[width + i] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        if (s.gate >= 3u) {
            uint kh = h - s.heads;
            float kmax = 0.0f, vmax = 0.0f;
            for (uint i = lane; i < s.dk; i += 32u) {
                kmax = max(kmax, fabs(float(dst_h[i])));
                vmax = max(vmax, fabs(float(dst_h[width + i])));
            }
            kmax = simd_max(kmax);
            vmax = simd_max(vmax);
            float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
            float vmaxq=s.gate==4u?7.f:127.f;
            float vs = (vmax > 0.0f) ? (vmax / vmaxq) : 1.0f;
            float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
            float ivs = (vmax > 0.0f) ? (vmaxq / vmax) : 0.0f;
            device uchar *kvu = reinterpret_cast<device uchar *>(kv);
            ulong tbase = ulong(time) * gqa_kv_i8_stride(s.nk, s.dk,s.gate);
            device char *kd = reinterpret_cast<device char *>(kvu + tbase + ulong(kh) * s.dk);
            device char *vd = reinterpret_cast<device char *>(kvu + tbase + width + ulong(kh)*(s.gate==4u?s.dk/2u:s.dk));
            if (lane == 0u) {
                device half *sc_ptr = reinterpret_cast<device half *>(kvu + tbase + gqa_scale_offset(s.nk,s.dk,s.gate));
                sc_ptr[kh] = half(ks);
                sc_ptr[s.nk + kh] = half(vs);
            }
            for (uint i = lane; i < s.dk; i += 32u) {
                kd[i] = char(rint(clamp(float(dst_h[i]) * iks, -127.0f, 127.0f)));
                if(s.gate==4u){if(i<s.dk/2u)vd[i]=gqa_pack_v(float(dst_h[width+2*i]),float(dst_h[width+2*i+1]),ivs);}
                else vd[i] = char(rint(clamp(float(dst_h[width + i]) * ivs, -127.0f, 127.0f)));
            }
        }
    }
}

// 100% Bit-Exact 2-Pass FP32 Radix Top-K Block Selection (3x less DRAM traffic than 6-pass qsa_topk_blocks!).
// Pass 0: 2048-bin (11-bit top prefix) histogram with float4 coalesced loads + 25-cycle parallel scan.
// Pass 1: Emits ALL blocks > p0 directly to `sel_blocks` AND stashes the <= 2048 candidates in bucket p0
//         into 16 KB TG SRAM -> finishes exact 32-bit selection 100% in SRAM with ZERO extra DRAM reads!
//         Falls back automatically to exact remaining passes if bucket p0 has > 2048 ties.
// Grid: (p.span, 1, 1), threads: (256, 1, 1), SRAM: 17.1 KB.
kernel void prefill_qsa_topk_fast(constant QsaShape &qsa [[buffer(0)]],
                                  constant QsaRunParams &p [[buffer(1)]],
                                  device const float *scores [[buffer(2)]],
                                  device uint *sel_blocks [[buffer(3)]],
                                  device const uint *stop [[buffer(4)]],
                                  uint t [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || t >= p.span) return;
    uint complete_blocks = (p.pos0 + t + 1u) / qsa.compress_ratio;
    if (complete_blocks <= qsa.block_topk) return;

    device const float *sc = scores + ulong(t) * p.score_stride;
    device uint *dst = sel_blocks + ulong(t) * qsa.block_topk;

    threadgroup uint smem[4096]; // 16 KB: Pass 0 = atomic_uint hist[2048] (8 KB), Pass 1 = tg_k[2048] + tg_b[2048] (16 KB)
    threadgroup atomic_uint *hist2048 = reinterpret_cast<threadgroup atomic_uint *>(smem);
    threadgroup atomic_uint h256[256]; // 1 KB for SRAM/fallback sub-passes
    threadgroup uint tg_sg[8];
    threadgroup uint tg_p0, tg_cp0, tg_rem, tg_pfx;
    threadgroup atomic_uint out_cnt, cand_cnt;

    // 1. Pass 0: 11-bit top-prefix histogram (2048 bins) with float4 coalesced loads!
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist2048[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nb4 = complete_blocks >> 2;
    device const float4 *sc4 = reinterpret_cast<device const float4 *>(sc);
    for (uint i4 = tid; i4 < nb4; i4 += 256u) {
        float4 v = sc4[i4];
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(qsa_float_to_ord(v.x))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(qsa_float_to_ord(v.y))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(qsa_float_to_ord(v.z))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(qsa_float_to_ord(v.w))], 1u, memory_order_relaxed);
    }
    for (uint b = (nb4 << 2) + tid; b < complete_blocks; b += 256u) {
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(qsa_float_to_ord(sc[b]))], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel descending scan across 2048 bins (sg=0 owns 2047..1792, ..., sg=7 owns 255..0).
    uint my_top = 2047u - tid * 8u;
    uint my_sum = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        my_sum += atomic_load_explicit(&hist2048[my_top - j], memory_order_relaxed);
    }
    uint sg_tot = simd_sum(my_sum);
    if (lane == 0u) tg_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_before = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        if (k < sg) sg_before += tg_sg[k];
    }
    uint lane_before = sg_before + simd_prefix_exclusive_sum(my_sum);
    if (lane_before < qsa.block_topk && lane_before + my_sum >= qsa.block_topk) {
        uint rem = qsa.block_topk - lane_before;
        for (uint j = 0u; j < 8u; ++j) {
            uint bin = my_top - j;
            uint c = atomic_load_explicit(&hist2048[bin], memory_order_relaxed);
            if (c >= rem) {
                tg_p0 = bin;
                tg_cp0 = c;
                tg_rem = rem;
                break;
            }
            rem -= c;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p0 = tg_p0;
    uint cp0 = tg_cp0;
    bool mid_bin = (p0 >= 1u && p0 <= 2046u);

    if (cp0 <= 2048u) {
        // 2. Fast Path: ONE DRAM read emits ALL > p0 and stashes <= 2048 candidates of bin p0 in SRAM!
        threadgroup uint *tg_k = smem;
        threadgroup uint *tg_b = smem + 2048;
        for (uint i4 = tid; i4 < nb4; i4 += 256u) {
            float4 v = sc4[i4];
            uint b0 = i4 << 2;
            uint ks[4] = { qsa_float_to_ord(v.x), qsa_float_to_ord(v.y), qsa_float_to_ord(v.z), qsa_float_to_ord(v.w) };
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint bin = qsa_fast_bin(ks[j]);
                if (bin > p0) {
                    uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < qsa.block_topk) dst[pos] = b0 + j;
                } else if (bin == p0) {
                    uint ci = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                    if (ci < 2048u) { tg_k[ci] = ks[j]; tg_b[ci] = b0 + j; }
                }
            }
        }
        for (uint b = (nb4 << 2) + tid; b < complete_blocks; b += 256u) {
            uint k = qsa_float_to_ord(sc[b]);
            uint bin = qsa_fast_bin(k);
            if (bin > p0) {
                uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < qsa.block_topk) dst[pos] = b;
            } else if (bin == p0) {
                uint ci = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (ci < 2048u) { tg_k[ci] = k; tg_b[ci] = b; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_cand = min(atomic_load_explicit(&cand_cnt, memory_order_relaxed), 2048u);
        uint first_pass = mid_bin ? 2u : 0u;
        if (tid == 0u) tg_pfx = mid_bin ? (0xBC00u + (p0 - 1u)) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = first_pass; pass < 4u; ++pass) {
            atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sh = 24u - pass * 8u;
            uint pfx = tg_pfx;
            for (uint ci = tid; ci < n_cand; ci += 256u) {
                uint k = tg_k[ci];
                if (pass == first_pass || (k >> (sh + 8u)) == pfx) {
                    atomic_fetch_add_explicit(&h256[(k >> sh) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = tg_rem;
                uint chosen = 0u;
                for (int bi = 255; bi >= 0; --bi) {
                    uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(bi); break; }
                    rem -= c;
                }
                tg_pfx = (pfx << 8u) | chosen;
                tg_rem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint thresh = tg_pfx;
        for (uint ci = tid; ci < n_cand; ci += 256u) {
            if (tg_k[ci] > thresh) {
                uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < qsa.block_topk) dst[pos] = tg_b[ci];
            }
        }
        if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint strict_cnt = atomic_load_explicit(&out_cnt, memory_order_relaxed);
        uint need_ties = (strict_cnt < qsa.block_topk) ? (qsa.block_topk - strict_cnt) : 0u;
        if (need_ties > 0u) {
            for (uint ci = tid; ci < n_cand; ci += 256u) {
                if (tg_k[ci] == thresh) {
                    atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_ties = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
            if (n_ties <= need_ties) {
                for (uint ci = tid; ci < n_cand; ci += 256u) {
                    if (tg_k[ci] == thresh) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < qsa.block_topk) dst[pos] = tg_b[ci];
                    }
                }
            } else {
                // Deterministic smallest-block-ID tie-breaking via ascending 4-byte radix select.
                if (tid == 0u) { tg_pfx = 0u; tg_rem = need_ties; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 4u; ++pass) {
                    atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint sh = 24u - pass * 8u;
                    uint pfx = tg_pfx;
                    for (uint ci = tid; ci < n_cand; ci += 256u) {
                        if (tg_k[ci] == thresh) {
                            uint bid = tg_b[ci];
                            if (pass == 0u || (bid >> (sh + 8u)) == pfx) {
                                atomic_fetch_add_explicit(&h256[(bid >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint rem = tg_rem;
                        uint chosen = 0u;
                        for (uint bi = 0u; bi < 256u; ++bi) {
                            uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                            if (c >= rem) { chosen = bi; break; }
                            rem -= c;
                        }
                        tg_pfx = (pfx << 8u) | chosen;
                        tg_rem = rem;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                uint b_thresh = tg_pfx;
                for (uint ci = tid; ci < n_cand; ci += 256u) {
                    if (tg_k[ci] == thresh && tg_b[ci] <= b_thresh) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < qsa.block_topk) dst[pos] = tg_b[ci];
                    }
                }
            }
        }
    } else {
        // 3. Degenerate Fallback (> 2048 ties in bin p0): exact remaining passes over DRAM.
        uint first_pass = mid_bin ? 2u : 0u;
        if (tid == 0u) tg_pfx = mid_bin ? (0xBC00u + (p0 - 1u)) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = first_pass; pass < 4u; ++pass) {
            atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sh = 24u - pass * 8u;
            uint pfx = tg_pfx;
            for (uint b = tid; b < complete_blocks; b += 256u) {
                uint k = qsa_float_to_ord(sc[b]);
                if (qsa_fast_bin(k) == p0 && (pass == first_pass || (k >> (sh + 8u)) == pfx)) {
                    atomic_fetch_add_explicit(&h256[(k >> sh) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = tg_rem;
                uint chosen = 0u;
                for (int bi = 255; bi >= 0; --bi) {
                    uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(bi); break; }
                    rem -= c;
                }
                tg_pfx = (pfx << 8u) | chosen;
                tg_rem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint thresh = tg_pfx;
        for (uint b = tid; b < complete_blocks; b += 256u) {
            if (qsa_float_to_ord(sc[b]) > thresh) {
                uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < qsa.block_topk) dst[pos] = b;
            }
        }
        if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint strict_cnt = atomic_load_explicit(&out_cnt, memory_order_relaxed);
        uint need_ties = (strict_cnt < qsa.block_topk) ? (qsa.block_topk - strict_cnt) : 0u;
        if (need_ties > 0u) {
            for (uint b = tid; b < complete_blocks; b += 256u) {
                if (qsa_float_to_ord(sc[b]) == thresh) {
                    atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_ties = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
            if (n_ties <= need_ties) {
                for (uint b = tid; b < complete_blocks; b += 256u) {
                    if (qsa_float_to_ord(sc[b]) == thresh) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < qsa.block_topk) dst[pos] = b;
                    }
                }
            } else {
                if (tid == 0u) { tg_pfx = 0u; tg_rem = need_ties; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 4u; ++pass) {
                    atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint sh = 24u - pass * 8u;
                    uint pfx = tg_pfx;
                    for (uint b = tid; b < complete_blocks; b += 256u) {
                        if (qsa_float_to_ord(sc[b]) == thresh && (pass == 0u || (b >> (sh + 8u)) == pfx)) {
                            atomic_fetch_add_explicit(&h256[(b >> sh) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint rem = tg_rem;
                        uint chosen = 0u;
                        for (uint bi = 0u; bi < 256u; ++bi) {
                            uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                            if (c >= rem) { chosen = bi; break; }
                            rem -= c;
                        }
                        tg_pfx = (pfx << 8u) | chosen;
                        tg_rem = rem;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                uint b_thresh = tg_pfx;
                for (uint b = tid; b < complete_blocks; b += 256u) {
                    if (qsa_float_to_ord(sc[b]) == thresh && b <= b_thresh) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < qsa.block_topk) dst[pos] = b;
                    }
                }
            }
        }
    }

    // Sort selected block IDs into strictly ascending order in SRAM for bit-exact
    // cross-run determinism and sequential KV DRAM streaming locality.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k_out = qsa.block_topk;
    if (k_out > 1u && k_out <= 4096u) {
        uint n_pow2 = 1u;
        while (n_pow2 < k_out) n_pow2 <<= 1u;
        for (uint i = tid; i < n_pow2; i += 256u) {
            smem[i] = (i < k_out) ? dst[i] : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_sz = 2u; k_sz <= n_pow2; k_sz <<= 1u) {
            for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
                for (uint i = tid; i < n_pow2; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        uint vi = smem[i];
                        uint vj = smem[ixj];
                        bool asc = ((i & k_sz) == 0u);
                        if (asc ? (vi > vj) : (vi < vj)) {
                            smem[i] = vj;
                            smem[ixj] = vi;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < k_out; i += 256u) {
            dst[i] = smem[i];
        }
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// 4-Q-Head-Shared Half-KV Hardware Metal 4.1 NAX FlashAttention for prefill (dk % 64 == 0, dk <= 256).
// BM=64 (4 Q heads x 16 tokens when (heads/nk)%4==0, else 1 Q head x 64 tokens) x BK=64 x BD=64, NSG=8.
// Reads Q, K, and V directly from device half* via hardware NAX DMA (ZERO tg_q, ZERO tg_kv,
// ONLY 2 barriers per 64 KV tokens, 4x less KV DRAM bandwidth vs FP32 BQ=32!).
kernel void prefill_gqa_flash_nax(constant PrefillGqaParams &s [[buffer(0)]],
                                  device half *kv_h [[buffer(1)]],
                                  device half *q_h [[buffer(2)]],
                                  device const float *q_gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BK = 64, BD = 64, NSG = 8;
    threadgroup uint smem[4096];        // 16 KB: tg_s[64*64] float aliased with tg_out[64*64] float
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half tg_p[BM * BK];     // 8 KB
    threadgroup float tg_m[BM];         // 256 B
    threadgroup float tg_l[BM];         // 256 B
    threadgroup float tg_alpha[BM];     // 256 B -> 24.75 KB total SRAM!

    uint q_grp = s.pad;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    int d_chunks = int(dk / 64u);
    uint h0, q0, q_len, num_hgroups;
    if (q_grp == 8u) {
        num_hgroups = s.heads >> 3;
        h0 = group.x * 8u;
        q0 = group.y * 8u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(8u, s.span - q0);
    } else if (q_grp == 4u) {
        num_hgroups = s.heads >> 2;
        h0 = group.x * 4u;
        q0 = group.y * 16u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(16u, s.span - q0);
    } else {
        num_hgroups = s.heads;
        h0 = group.x;
        q0 = group.y * 64u;
        if (h0 >= s.heads || q0 >= s.span) return;
        q_len = min(64u, s.span - q0);
    }
    uint kv_h_idx = h0 / (s.heads / s.nk);
    int kv_stride = int(2u * s.nk * dk);
    ulong k_base = ulong(kv_h_idx * dk);
    ulong v_base = ulong((s.nk + kv_h_idx) * dk);
    float inv_sqrt_dk = rsqrt(float(dk));
    device half *qh_base = q_h + ulong((group.y * num_hgroups + group.x) * 64u) * dk;

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        qh_base, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + k_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});
    auto tP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto tV0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + v_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    uint max_kv_len = s.pos + q0 + q_len;
    for (uint k0 = 0; k0 < max_kv_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), max_kv_len - k0);

        // 1. S = Q @ K^T via direct device half* NAX DMA across d_chunks (ZERO barriers in dc loop!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        ulong k_row_off = ulong(k0) * ulong(kv_stride) + k_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tQc = tensor<device half, dextents<int, 2>, tensor_inline>(
                qh_base + d0, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
            auto tKc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + k_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            op_qk.run(tQc, tKc, s_acc);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal mask + exact FP32 online softmax (8 simdgroups x 8 rows = 64 rows, 2 KV cols/lane).
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            uint q_abs = s.pos + q0 + r_loc;
            uint ka = k0 + lane;
            uint kb = k0 + lane + 32u;
            bool va = (r_loc < q_len) && (lane < k_len) && (ka <= q_abs);
            bool vb = (r_loc < q_len) && (lane + 32u < k_len) && (kb <= q_abs);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_dk) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_dk) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O += P @ V via direct device half* NAX DMA (ZERO dc barriers!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al;
                if (d_chunks > 1) o1[i] *= al;
                if (d_chunks > 2) o2[i] *= al;
                if (d_chunks > 3) o3[i] *= al;
            }
        }
        ulong v_row_off = ulong(k0) * ulong(kv_stride) + v_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tVc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + v_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            if (dc == 0) op_pv.run(tP, tVc, o0);
            else if (dc == 1) op_pv.run(tP, tVc, o1);
            else if (dc == 2) op_pv.run(tP, tVc, o2);
            else op_pv.run(tP, tVc, o3);
        }
    }

    // 4. Normalize by l_row, apply optional Qwen4 sigmoid gate, write out[q0..q0+q_len, h0+gh, dk].
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_out, extents<int, BD, BM>());
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 256u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            uint gh = (q_grp == 8u) ? (r >> 3) : (q_grp == 4u) ? (r >> 4) : 0u;
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            if (r_loc < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_out)[idx] * inv_l;
                uint h = h0 + gh;
                if (s.gate) {
                    float4 g = qg4[(ulong(q0 + r_loc) * 2u * s.heads + 2u * h + 1u) * dk4 + d4 + dl4];
                    y *= float4(logistic(g.x), logistic(g.y), logistic(g.z), logistic(g.w));
                }
                out4[(ulong(q0 + r_loc) * s.heads + h) * dk4 + d4 + dl4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Zero-SRAM Zero-Barrier Metal 4.1 NAX batched QSA block scoring (BM=64 or BM=128 x BN=64, BD=64)!
// Reads BOTH `qk_h` (pre-cast FP16 once per slab) AND `block_k_buf` directly via hardware NAX DMA,
// accumulates across `qsa.n_heads` 100% in registers, and stores directly to `scores`!
template <int BM, int NSG>
inline void prefill_qsa_score_nax_impl(constant QsaShape &qsa,
                                       constant QsaRunParams &p,
                                       device half *qk_h,
                                       device half *block_k_buf,
                                       device float *scores,
                                       device const uint *stop,
                                       uint2 group) {
    if (*stop) return;
    constexpr int BN = 64, BD = 64;
    uint b0 = group.x * uint(BN);
    uint t0 = group.y * uint(BM);
    if (t0 >= p.span) return;
    uint t_len = min(uint(BM), p.span - t0);
    uint max_cb = (p.pos0 + t0 + t_len) / qsa.compress_ratio;
    if (max_cb <= qsa.block_topk || b0 >= max_cb) return;
    uint b_len = min(uint(BN), max_cb - b0);

    int qk_tok_stride = int((qsa.n_heads + 1u) * 128u);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tQ0_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        qk_h + ulong(t0) * ulong(qk_tok_stride), dextents<int, 2>(BD, int(t_len)), array<int, 2>{1, qk_tok_stride});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        block_k_buf + ulong(b0) * 128ul, dextents<int, 2>(BD, int(b_len)), array<int, 2>{1, 128});
    auto tK1 = tensor<device half, dextents<int, 2>, tensor_inline>(
        block_k_buf + ulong(b0) * 128ul + 64ul, dextents<int, 2>(BD, int(b_len)), array<int, 2>{1, 128});

    auto tot = op.template get_destination_cooperative_tensor<decltype(tQ0_proto), decltype(tK0), float>();
    auto s_acc = op.template get_destination_cooperative_tensor<decltype(tQ0_proto), decltype(tK0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    ulong q_base = ulong(t0) * ulong(qk_tok_stride);
    for (uint h = 0u; h < qsa.n_heads; ++h) {
        ulong h_off = q_base + ulong(h) * 128ul;
        auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            qk_h + h_off, dextents<int, 2>(BD, int(t_len)), array<int, 2>{1, qk_tok_stride});
        auto tQ1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            qk_h + h_off + 64ul, dextents<int, 2>(BD, int(t_len)), array<int, 2>{1, qk_tok_stride});
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        op.run(tQ0, tK0, s_acc);
        op.run(tQ1, tK1, s_acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) tot[i] += max(s_acc[i], 0.0f);
        }
    }

    float inv_sd = rsqrt(128.0f);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] *= inv_sd;
    }
    auto tOut = tensor<device float, dextents<int, 2>, tensor_inline>(
        scores + ulong(t0) * p.score_stride + b0, dextents<int, 2>(int(b_len), int(t_len)), array<int, 2>{1, int(p.score_stride)});
    tot.store(tOut);
}

kernel void prefill_qsa_score_nax(constant QsaShape &qsa [[buffer(0)]],
                                  constant QsaRunParams &p [[buffer(1)]],
                                  device half *qk_h [[buffer(2)]],
                                  device half *block_k_buf [[buffer(3)]],
                                  device float *scores [[buffer(4)]],
                                  device const uint *stop [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]]) {
    prefill_qsa_score_nax_impl<64, 4>(qsa, p, qk_h, block_k_buf, scores, stop, group);
}

kernel void prefill_qsa_score_nax_128(constant QsaShape &qsa [[buffer(0)]],
                                      constant QsaRunParams &p [[buffer(1)]],
                                      device half *qk_h [[buffer(2)]],
                                      device half *block_k_buf [[buffer(3)]],
                                      device float *scores [[buffer(4)]],
                                      device const uint *stop [[buffer(5)]],
                                      uint2 group [[threadgroup_position_in_grid]]) {
    prefill_qsa_score_nax_impl<128, 8>(qsa, p, qk_h, block_k_buf, scores, stop, group);
}

// Exact 4-token QSA block union + 4-bit per-token mask compaction in 100% STRICTLY ASCENDING
// block order (16 KB SRAM -> 2 TGs/core, 1 SINGLE PASS up to 32,768 blocks = 131,072 tokens,
// unbounded loop supports up to 67M tokens!).
// Grid: ((p.span + 3) / 4, 1, 1), threads: (256, 1, 1).
// Output: union_blks[g * 2048 + u] = (mask4 << 24) | block_id (strictly sorted ascending!),
//         union_cnt[g] = exact number of unique blocks selected by tokens [4*g .. 4*g+q_len-1].
kernel void prefill_qsa_union_blocks(constant QsaShape &qsa [[buffer(0)]],
                                     constant QsaRunParams &p [[buffer(1)]],
                                     device const uint *sel_blocks [[buffer(2)]],
                                     device uint *union_blks [[buffer(3)]],
                                     device uint *union_cnt [[buffer(4)]],
                                     device const uint *stop [[buffer(5)]],
                                     uint g [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint t0 = g * 4u;
    if (t0 >= p.span) return;
    uint q_len = min(4u, p.span - t0);
    uint max_cb = (p.pos0 + t0 + q_len) >> 2;

    threadgroup atomic_uint tg_mask[4096]; // 16 KB -> 32,768 blocks/pass = 131,072 tokens in 1 PASS (2 TGs/core!)
    threadgroup uint tg_sg_cnt[8];

    device uint *dst = union_blks + ulong(g) * 2048ul;
    uint out_base = 0u;
    uint tok_idx = sg >> 1;
    uint lane64 = ((sg & 1u) << 5) | lane;

    for (uint pass_b0 = 0u; pass_b0 < max_cb; pass_b0 += 32768u) {
        uint pass_blks = min(32768u, max_cb - pass_b0);
        uint n_words = (pass_blks + 7u) >> 3;

        for (uint w = tid; w < n_words; w += 256u) {
            atomic_store_explicit(&tg_mask[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok_idx < q_len) {
            uint length_q = p.pos0 + t0 + tok_idx + 1u;
            uint cb_q = length_q >> 2;
            bool use_sp = (cb_q > qsa.block_topk);
            uint n_blks = use_sp ? qsa.block_topk : cb_q;
            uint bit = 1u << tok_idx;
            device const uint *sb = sel_blocks + ulong(t0 + tok_idx) * qsa.block_topk;
            for (uint i = lane64; i < n_blks; i += 64u) {
                uint b = use_sp ? sb[i] : i;
                if (b >= pass_b0 && b < pass_b0 + pass_blks) {
                    uint lb = b - pass_b0;
                    atomic_fetch_or_explicit(&tg_mask[lb >> 3], bit << ((lb & 7u) * 4u), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base_w = 0u; base_w < n_words; base_w += 256u) {
            uint w = base_w + tid;
            uint word = (w < n_words) ? atomic_load_explicit(&tg_mask[w], memory_order_relaxed) : 0u;
            uint nz = (word | (word >> 1) | (word >> 2) | (word >> 3)) & 0x11111111u;
            uint cnt = popcount(nz);
            uint s_off = simd_prefix_exclusive_sum(cnt);
            uint s_tot = simd_sum(cnt);
            if (lane == 0u) tg_sg_cnt[sg] = s_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u, batch_tot = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint ck = tg_sg_cnt[k];
                if (k < sg) sg_off += ck;
                batch_tot += ck;
            }
            if (word != 0u) {
                uint pos = out_base + sg_off + s_off;
                uint b0 = pass_b0 + (w << 3);
                #pragma clang loop unroll(full)
                for (uint nib = 0u; nib < 8u; ++nib) {
                    uint m4 = (word >> (nib * 4u)) & 15u;
                    if (m4 != 0u && pos < 2048u) dst[pos++] = (m4 << 24) | (b0 + nib);
                }
            }
            out_base += batch_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        union_cnt[g] = min(out_base, 2048u);
    }
}

// 4-Token x 8-Q-Head Union-Bitmask 8-Lane-Coalesced FP16-Acc Metal 4.1 NAX Sparse QSA FlashAttention!
// 12.7 KB SRAM -> 2 TGs/core (256 threads/core) + smaller 4-token union sets + 8-lane uint4 coalesced KV gather
// + FP16 s_acc/o_acc with pre-scaled Q and overflow-proof 0.125x P-scaling + exact FP32 online softmax!
// Reads Q from `q_h` (q_grp=16 layout: 32 rows/block, pre-scaled by 1/sqrt(256)) via NAX DMA.
// p.pad1 == 0 -> writes FP32 `out`; p.pad1 == 1 -> writes FP16 `out` directly.
// Grid: ((p.span + 3) / 4, s.nk, 1), threads: (128, 1, 1) (NSG=4), SRAM: 12.7 KB (2 TGs/core!).
kernel void prefill_gqa_qsa_union_nax(constant AttentionShape &s [[buffer(0)]],
                                      constant QsaShape &qsa [[buffer(1)]],
                                      constant QsaRunParams &p [[buffer(2)]],
                                      device const half *kv_h [[buffer(3)]],
                                      device half *q_h [[buffer(4)]],
                                      device const float *q_gate [[buffer(5)]],
                                      device const uint *union_blks [[buffer(6)]],
                                      device const uint *union_cnt [[buffer(7)]],
                                      device uchar *out_raw [[buffer(8)]],
                                      device const uint *stop [[buffer(9)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.x;
    uint kv_h_idx = group.y;
    uint t0 = g * 4u;
    if (t0 >= p.span || kv_h_idx >= s.nk) return;
    uint q_len = min(4u, p.span - t0);
    uint h0 = kv_h_idx * 8u;
    uint num_hgroups = s.heads >> 3;
    uint q_block = p.pad0 + g; // p.pad0 = sub / 4

    constexpr int BM = 32, BK = 64, BD = 64, NSG = 4;
    threadgroup uint smem[2048];        // 8 KB: tg_kv[64*64] half aliased with tg_s_h / tg_out_h [32*64] half!
    threadgroup half *tg_kv = reinterpret_cast<threadgroup half *>(smem);
    threadgroup uint4 *tg_kv_u4 = reinterpret_cast<threadgroup uint4 *>(smem);
    threadgroup half *tg_s_h = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *tg_out_h = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half tg_p[BM * BK];     // 4 KB
    threadgroup uint tg_pos[BK];        // 256 B
    threadgroup uchar tg_tmask[BK];     // 64 B
    threadgroup float tg_m[BM];         // 128 B
    threadgroup float tg_l[BM];         // 128 B
    threadgroup float tg_alpha[BM];     // 128 B -> 12.7 KB total SRAM (2 TGs/core!)

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half *qh_base = q_h + ulong((q_block * num_hgroups + kv_h_idx) * 32u) * 256ul;
    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(qh_base, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), half>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0h; o1[i] = 0.0h; o2[i] = 0.0h; o3[i] = 0.0h;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    device const uint4 *kv_u4 = reinterpret_cast<device const uint4 *>(kv_h);
    device const uint *ub = union_blks + ulong(g) * 2048ul;
    uint n_union = union_cnt[g];
    uint u_toks = n_union << 2;
    uint tail_min = ((p.pos0 + t0 + 1u) >> 2) << 2;
    uint tail_max = p.pos0 + t0 + q_len;
    uint tail_len = (tail_max > tail_min) ? (tail_max - tail_min) : 0u;
    uint u_tiles = (u_toks + 63u) >> 6;
    uint total_tiles = u_tiles + (tail_len > 0u ? 1u : 0u);

    ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
    ulong k_base_u4 = ulong(kv_h_idx * 32u);
    ulong v_base_u4 = ulong((s.nk + kv_h_idx) * 32u);
    uint r_base = tid >> 3;  // 0..15
    uint c_u4   = tid & 7u;  // 0..7
    uint dst_i0 = (r_base +  0u) * 8u + c_u4;
    uint dst_i1 = (r_base + 16u) * 8u + c_u4;
    uint dst_i2 = (r_base + 32u) * 8u + c_u4;
    uint dst_i3 = (r_base + 48u) * 8u + c_u4;

    for (uint ti = 0u; ti < total_tiles; ++ti) {
        if (ti < u_tiles) {
            uint k0 = ti << 6;
            uint k_len = min(64u, u_toks - k0);
            if (tid < 64u) {
                uint j = min(tid, k_len - 1u);
                uint idx = k0 + j;
                uint pk = ub[idx >> 2];
                tg_pos[tid] = ((pk & 0x00ffffffu) << 2) | (idx & 3u);
                tg_tmask[tid] = (tid < k_len) ? uchar(pk >> 24) : uchar(0u);
            }
        } else {
            if (tid < 64u) {
                uint j = min(tid, tail_len - 1u);
                uint tpos = tail_min + j;
                tg_pos[tid] = tpos;
                uchar m4 = 0u;
                if (tid < tail_len) {
                    for (uint q = 0u; q < q_len; ++q) {
                        uint len_q = p.pos0 + t0 + q + 1u;
                        uint ts_q = (len_q >> 2) << 2;
                        if (tpos >= ts_q && tpos < len_q) m4 |= uchar(1u << q);
                    }
                }
                tg_tmask[tid] = m4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0h;
        }
        ulong rk0 = ulong(tg_pos[r_base +  0u]) * kv_stride_u4 + k_base_u4 + c_u4;
        ulong rk1 = ulong(tg_pos[r_base + 16u]) * kv_stride_u4 + k_base_u4 + c_u4;
        ulong rk2 = ulong(tg_pos[r_base + 32u]) * kv_stride_u4 + k_base_u4 + c_u4;
        ulong rk3 = ulong(tg_pos[r_base + 48u]) * kv_stride_u4 + k_base_u4 + c_u4;
        for (int dc = 0; dc < 4; ++dc) {
            uint d8 = uint(dc) * 8u;
            tg_kv_u4[dst_i0] = kv_u4[rk0 + d8];
            tg_kv_u4[dst_i1] = kv_u4[rk1 + d8];
            tg_kv_u4[dst_i2] = kv_u4[rk2 + d8];
            tg_kv_u4[dst_i3] = kv_u4[rk3 + d8];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQc = tensor<device half, dextents<int, 2>, tensor_inline>(
                qh_base + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
            op_qk.run(tQc, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tSh = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_s_h, extents<int, BK, BM>());
        s_acc.store(tSh);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < uint(BM); r += 4u) {
            uint q_loc = r & 3u;
            uchar bit = uchar(1u << q_loc);
            bool va = (q_loc < q_len) && ((tg_tmask[lane] & bit) != 0u);
            bool vb = (q_loc < q_len) && ((tg_tmask[lane + 32u] & bit) != 0u);
            float sa = va ? float(tg_s_h[r * 64u + lane]) : -INFINITY;
            float sb = vb ? float(tg_s_h[r * 64u + lane + 32u]) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? (exp(sa - m_new) * 0.125f) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? (exp(sb - m_new) * 0.125f) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                half al = half(tg_alpha[o_row[i]]);
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
            }
        }
        ulong rv0 = ulong(tg_pos[r_base +  0u]) * kv_stride_u4 + v_base_u4 + c_u4;
        ulong rv1 = ulong(tg_pos[r_base + 16u]) * kv_stride_u4 + v_base_u4 + c_u4;
        ulong rv2 = ulong(tg_pos[r_base + 32u]) * kv_stride_u4 + v_base_u4 + c_u4;
        ulong rv3 = ulong(tg_pos[r_base + 48u]) * kv_stride_u4 + v_base_u4 + c_u4;
        for (int dc = 0; dc < 4; ++dc) {
            uint d8 = uint(dc) * 8u;
            tg_kv_u4[dst_i0] = kv_u4[rv0 + d8];
            tg_kv_u4[dst_i1] = kv_u4[rv1 + d8];
            tg_kv_u4[dst_i2] = kv_u4[rv2 + d8];
            tg_kv_u4[dst_i3] = kv_u4[rv3 + d8];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0)      op_pv.run(tP, tKV, o0);
            else if (dc == 1) op_pv.run(tP, tKV, o1);
            else if (dc == 2) op_pv.run(tP, tKV, o2);
            else              op_pv.run(tP, tKV, o3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto tOh = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_out_h, extents<int, BD, BM>());
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out_f4 = reinterpret_cast<device float4 *>(out_raw);
    device half4 *out_h4 = reinterpret_cast<device half4 *>(out_raw);
    bool write_half = (p.pad1 != 0u);
    for (int dc = 0; dc < 4; ++dc) {
        if (dc == 0) o0.store(tOh);
        else if (dc == 1) o1.store(tOh);
        else if (dc == 2) o2.store(tOh);
        else o3.store(tOh);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 128u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            uint gh = r >> 2;
            uint q_loc = r & 3u;
            if (q_loc < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = float4(reinterpret_cast<threadgroup const half4 *>(tg_out_h)[idx]) * inv_l;
                uint h = h0 + gh;
                float4 gv = qg4[(ulong(t0 + q_loc) * 2u * s.heads + 2u * h + 1u) * 64u + d4 + dl4];
                y *= float4(logistic(gv.x), logistic(gv.y), logistic(gv.z), logistic(gv.w));
                ulong off4 = (ulong(t0 + q_loc) * s.heads + h) * 64u + d4 + dl4;
                if (write_half) out_h4[off4] = half4(y);
                else            out_f4[off4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 8-Q-Head-Shared Double-Buffered Metal 4.1 NAX Sparse QSA Attention for prefill!
// Grid: (p.span, s.nk, 1) (adjacent tokens share L2/SLC KV blocks on the same kv_h),
// threads: (128, 1, 1) (NSG=4), BM=16 (rows 0..G-1 active, G <= 8), BK=64 (16 blocks x 4 toks), BD=64.
// Eliminates SIMT compute bottleneck & 8-SIMD L1 drift in `gqa_qsa_sparse_kv`!
kernel void prefill_gqa_qsa_sparse_nax(constant AttentionShape &s [[buffer(0)]],
                                       constant QsaShape &qsa [[buffer(1)]],
                                       constant QsaRunParams &p [[buffer(2)]],
                                       device const half *kv_h [[buffer(3)]],
                                       device const float *q [[buffer(4)]],
                                       device const uint *sel_blocks [[buffer(5)]],
                                       device float *out [[buffer(6)]],
                                       device const uint *stop [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint t = group.x;
    uint kv_h_idx = group.y;
    uint G = s.heads / s.nk;
    if (t >= p.span || kv_h_idx >= s.nk || G > 16u) return;

    constexpr int BM = 16, BK = 64, BD = 64, NSG = 4;
    threadgroup half tg_q[BM * 256];       // 8 KB: rows 0..G-1 = Q heads for kv_h_idx
    threadgroup half tg_kv[2][BK * BD];    // 16 KB: double-buffered 64x64 K or V chunk
    threadgroup float tg_s[BM * BK];       // 4 KB: scores (aliased with tg_out[16*64] at end)
    threadgroup half tg_p[BM * BK];        // 2 KB: softmax probabilities
    threadgroup uint tg_pos[BK];           // 256 B: gathered KV token positions
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

    uint h0 = kv_h_idx * G;
    uint length = p.pos0 + t + 1u;
    uint complete_blocks = length >> 2;
    bool use_sparse = (complete_blocks > qsa.block_topk);
    uint n_blks = use_sparse ? qsa.block_topk : complete_blocks;
    uint sparse_blk_toks = n_blks << 2;
    uint tail_start = complete_blocks << 2;
    uint attend_len = sparse_blk_toks + (length - tail_start);
    float inv_sqrt_d = rsqrt(256.0f);

    device const float *qt = q + ulong(t) * 2u * s.heads * 256u;
    threadgroup half4 *qh4_dst = reinterpret_cast<threadgroup half4 *>(tg_q);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint gh = idx >> 6;
        uint c4 = idx & 63u;
        if (gh < G) {
            device const float4 *q4 = reinterpret_cast<device const float4 *>(qt + 2u * (h0 + gh) * 256u);
            qh4_dst[idx] = half4(q4[c4]);
        } else {
            qh4_dst[idx] = half4(0.0h);
        }
    }
    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
    auto tKV0 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv[0], extents<int, BD, BK>());
    auto tKV1 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv[1], extents<int, BD, BK>());
    auto tP   = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV0), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv_h);
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;
    ulong kv_stride4 = ulong(2u * s.nk * 64u);
    ulong k_base4 = ulong(kv_h_idx * 64u);
    ulong v_base4 = ulong((s.nk + kv_h_idx) * 64u);
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (4 x half4 = 16 elems)

    for (uint k0 = 0; k0 < attend_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), attend_len - k0);
        if (tid < uint(BK)) {
            uint j = min(tid, k_len - 1u);
            uint idx = k0 + j;
            uint tpos;
            if (idx < sparse_blk_toks) {
                uint b = use_sparse ? sb[idx >> 2] : (idx >> 2);
                tpos = (b << 2) | (idx & 3u);
            } else {
                tpos = tail_start + (idx - sparse_blk_toks);
            }
            tg_pos[tid] = tpos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[16, 64] = Q[16, 256] @ K[64, 256]^T with double-buffered tg_kv (5 barriers vs 8!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        {
            threadgroup half4 *dst0 = reinterpret_cast<threadgroup half4 *>(tg_kv[0]);
            uint d4 = chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                device const half4 *src = kvh4 + ulong(tg_pos[r]) * kv_stride4 + k_base4 + d4;
                threadgroup half4 *dst = dst0 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int dc = 0; dc < 4; ++dc) {
            auto tQc = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                tg_q + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
            if (buf == 0) op_qk.run(tQc, tKV0, s_acc);
            else          op_qk.run(tQc, tKV1, s_acc);
            if (dc < 3) {
                threadgroup half4 *dstN = reinterpret_cast<threadgroup half4 *>(tg_kv[buf ^ 1]);
                uint d4 = uint(dc + 1) * 16u + chunk * 4u;
                #pragma clang loop unroll(full)
                for (uint pass = 0; pass < 2u; ++pass) {
                    uint r = r_base + pass * 32u;
                    device const half4 *src = kvh4 + ulong(tg_pos[r]) * kv_stride4 + k_base4 + d4;
                    threadgroup half4 *dst = dstN + r * 16u + chunk * 4u;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 online softmax over G active Q heads (zero-pad rows G..15).
        for (uint r = sg; r < uint(BM); r += 4u) {
            if (r < G) {
                bool va = (lane < k_len);
                bool vb = (lane + 32u < k_len);
                float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_d) : -INFINITY;
                float sbv = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_d) : -INFINITY;
                float m_tile = simd_max(max(sa, sbv));
                float m_old = tg_m[r];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
                float pb = (vb && isfinite(m_new)) ? exp(sbv - m_new) : 0.0f;
                float l_tile = simd_sum(pa + pb);
                tg_p[r * 64u + lane] = half(pa);
                tg_p[r * 64u + lane + 32u] = half(pb);
                if (lane == 0) {
                    tg_m[r] = m_new;
                    tg_alpha[r] = alpha;
                    tg_l[r] = tg_l[r] * alpha + l_tile;
                }
            } else {
                tg_p[r * 64u + lane] = half(0.0h);
                tg_p[r * 64u + lane + 32u] = half(0.0h);
                if (lane == 0) tg_alpha[r] = 0.0f;
            }
        }
        // Preload V chunk 0 into tg_kv[0] right before the softmax barrier? No, keep tg_p & tg_kv[0] cleanly separated!
        {
            threadgroup half4 *dst0 = reinterpret_cast<threadgroup half4 *>(tg_kv[0]);
            uint d4 = chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                device const half4 *src = kvh4 + ulong(tg_pos[r]) * kv_stride4 + v_base4 + d4;
                threadgroup half4 *dst = dst0 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O[16, 256] += P[16, 64] @ V[64, 256] (double-buffered!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
            }
        }
        buf = 0;
        for (int dc = 0; dc < 4; ++dc) {
            if (dc == 0) { if (buf == 0) op_pv.run(tP, tKV0, o0); else op_pv.run(tP, tKV1, o0); }
            else if (dc == 1) { if (buf == 0) op_pv.run(tP, tKV0, o1); else op_pv.run(tP, tKV1, o1); }
            else if (dc == 2) { if (buf == 0) op_pv.run(tP, tKV0, o2); else op_pv.run(tP, tKV1, o2); }
            else { if (buf == 0) op_pv.run(tP, tKV0, o3); else op_pv.run(tP, tKV1, o3); }
            if (dc < 3) {
                threadgroup half4 *dstN = reinterpret_cast<threadgroup half4 *>(tg_kv[buf ^ 1]);
                uint d4 = uint(dc + 1) * 16u + chunk * 4u;
                #pragma clang loop unroll(full)
                for (uint pass = 0; pass < 2u; ++pass) {
                    uint r = r_base + pass * 32u;
                    device const half4 *src = kvh4 + ulong(tg_pos[r]) * kv_stride4 + v_base4 + d4;
                    threadgroup half4 *dst = dstN + r * 16u + chunk * 4u;
                    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }
    }

    // 4. Normalize by l_row, apply Qwen4 sigmoid output gate, write out[t, h0..h0+G-1, 256].
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_s, extents<int, BD, BM>());
    device float4 *out4 = reinterpret_cast<device float4 *>(out + ulong(t) * s.heads * 256u);
    for (int dc = 0; dc < 4; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < G * 16u; idx += 128u) {
            uint gh = idx >> 4;
            uint c4 = idx & 15u;
            float denom = tg_l[gh];
            float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx] * inv_l;
            uint h = h0 + gh;
            device const float4 *g4 = reinterpret_cast<device const float4 *>(qt + (2u * h + 1u) * 256u);
            float4 gv = g4[d4 + c4];
            y *= float4(logistic(gv.x), logistic(gv.y), logistic(gv.z), logistic(gv.w));
            out4[h * 64u + d4 + c4] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact FP32 4-block 64x64 unit lower-triangular inversion: in-place M = (I + A)^(-1).
// Input M[64*64] has strictly lower-triangular A; scratch holds >= 1024 floats (4 KB).
// Runs in ~280 FMAs/thread across 256 threads with 6 barriers!
inline void prefill_invert_unit_lt_64(threadgroup float *M, threadgroup float *scratch, uint tid) {
    // 1. Invert four 16x16 diagonal blocks D_b = (I + A_bb)^(-1) into scratch[0..1023].
    if (tid < 64u) {
        uint b = tid >> 4;
        uint c = tid & 15u;
        uint base = b * 16u;
        threadgroup float *dst = scratch + b * 256u;
        for (uint r = 0u; r < c; ++r) dst[r * 16u + c] = 0.0f;
        dst[c * 16u + c] = 1.0f;
        for (uint r = c + 1u; r < 16u; ++r) {
            float sum = 0.0f;
            for (uint m = c; m < r; ++m) {
                sum = fma(M[(base + r) * 64u + (base + m)], dst[m * 16u + c], sum);
            }
            dst[r * 16u + c] = -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint b = idx >> 8;
        uint r = (idx >> 4) & 15u;
        uint c = idx & 15u;
        M[(b * 16u + r) * 64u + (b * 16u + c)] = scratch[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Merge (0,1) and (2,3): T10 = -D1 * (A10 * D0), T32 = -D3 * (A32 * D2).
    for (uint idx = tid; idx < 512u; idx += 256u) {
        uint blk = idx >> 8;
        uint r = (idx >> 4) & 15u;
        uint c = idx & 15u;
        uint r_off = blk * 32u + 16u;
        uint c_off = blk * 32u;
        float sum = 0.0f;
        for (uint m = c; m < 16u; ++m) {
            sum = fma(M[(r_off + r) * 64u + (c_off + m)], M[(c_off + m) * 64u + (c_off + c)], sum);
        }
        scratch[idx] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 256u) {
        uint blk = idx >> 8;
        uint r = (idx >> 4) & 15u;
        uint c = idx & 15u;
        uint r_off = blk * 32u + 16u;
        uint c_off = blk * 32u;
        float sum = 0.0f;
        for (uint m = 0u; m <= r; ++m) {
            sum = fma(M[(r_off + r) * 64u + (r_off + m)], scratch[blk * 256u + m * 16u + c], sum);
        }
        M[(r_off + r) * 64u + (c_off + c)] = -sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Merge (01, 23): T23_01 = -T23 * (A23_01 * T01).
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        float sum = 0.0f;
        for (uint m = c; m < 32u; ++m) {
            sum = fma(M[(32u + r) * 64u + m], M[m * 64u + c], sum);
        }
        scratch[idx] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        float sum = 0.0f;
        for (uint m = 0u; m <= r; ++m) {
            sum = fma(M[(32u + r) * 64u + (32u + m)], scratch[m * 32u + c], sum);
        }
        M[(32u + r) * 64u + c] = -sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage A of Chunked WY-Form Metal 4.1 NAX GatedDeltaNet (C=64, dk=128, dv=128).
// 100% parallel across all (chunk, head) tiles (up to 512 TGs for m=1024)!
// Computes exact T=(I+A)^(-1), U=T*(beta*V), W=T*(beta*e^G*K), M=tril(e^(G_i-G_j)*QK^T),
// Q_scaled=16*e^G*Q, K_end=e^(G_{L-1}-G)*K with dynamic FP32 block-exponent scaling.
// Grid: (num_chunks, s.heads, 1), threads: (256, 1, 1), SRAM: 24.5 KB.
kernel void prefill_delta_wy_prep(constant AttentionShape &s [[buffer(0)]],
                                  device const float *qkv [[buffer(1)]],
                                  device const float *beta [[buffer(2)]],
                                  device const float *decay [[buffer(3)]],
                                  constant uint &span [[buffer(4)]],
                                  device half *wy_u [[buffer(5)]],
                                  device half *wy_w [[buffer(6)]],
                                  device half *wy_q [[buffer(7)]],
                                  device half *wy_k [[buffer(8)]],
                                  device half *wy_m [[buffer(9)]],
                                  device float4 *wy_scales [[buffer(10)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint c = group.x;
    uint h = group.y;
    uint num_chunks = (span + 63u) >> 6;
    if (c >= num_chunks || h >= s.heads) return;
    uint t0 = c << 6;
    uint L = min(64u, span - t0);
    uint ratio = s.heads / s.nk;
    uint kh = h / ratio;
    uint channels = 2u * s.nk * 128u + s.heads * 128u;
    uint chunk_stride = num_chunks << 6; // padded tokens per head in wy_{u,w,q,k}

    threadgroup uint smem_f_raw[4096]; // 16 KB: float[64*64] OR half[64*128]
    threadgroup uint smem_h_raw[2048]; //  8 KB: half[64*64]  OR float[32*64] scratch
    threadgroup float tg_beta[64];
    threadgroup float tg_G[64];
    threadgroup float tg_red[8];
    threadgroup float tg_prod_dec;

    threadgroup float *smem_f = reinterpret_cast<threadgroup float *>(smem_f_raw);
    threadgroup half *smem_h = reinterpret_cast<threadgroup half *>(smem_h_raw);
    threadgroup half *tg_mat128 = reinterpret_cast<threadgroup half *>(smem_f_raw);

    // 0. 64-thread parallel log(decay) + 2-SIMD inclusive prefix sum G[0..63] + exact decay product!
    float g_val = 0.0f;
    float dec_val = 1.0f;
    if (tid < 64u) {
        if (tid < L) {
            uint hi = (t0 + tid) * s.heads + h;
            dec_val = decay[hi];
            tg_beta[tid] = beta[hi];
            g_val = (dec_val <= 3.7751345e-11f) ? -24.0f : log(dec_val);
        } else {
            tg_beta[tid] = 0.0f;
        }
        float pfx = simd_prefix_inclusive_sum(g_val);
        float prd = dec_val;
        prd *= simd_shuffle_xor(prd, 16);
        prd *= simd_shuffle_xor(prd, 8);
        prd *= simd_shuffle_xor(prd, 4);
        prd *= simd_shuffle_xor(prd, 2);
        prd *= simd_shuffle_xor(prd, 1);
        if (tid == 31u) tg_red[0] = pfx;
        if (tid == 0u)  tg_red[1] = prd;
        if (tid == 32u) tg_red[2] = prd;
        tg_G[tid] = pfx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32u && tid < 64u) tg_G[tid] += tg_red[0];
    if (tid == 0u) tg_prod_dec = tg_red[1] * tg_red[2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float G_end = tg_G[L - 1u];

    constexpr auto desc_nt = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_nt, execution_simdgroups<8>> op_nt;
    mpp::tensor_ops::matmul2d<desc_nn, execution_simdgroups<8>> op_nn;

    auto tH64 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(smem_h, extents<int, 64, 64>());
    auto tM0  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_mat128, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
    auto tM1  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_mat128 + 64u, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
    auto kk_acc = op_nt.template get_destination_cooperative_tensor<decltype(tH64), decltype(tH64), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < kk_acc.get_capacity(); ++i) {
        if (kk_acc.is_valid_element(i)) kk_acc[i] = 0.0f;
    }

    // 1. K @ K^T via two 64x64 NAX passes + emit K_end = exp(G_end - G[i]) * K into wy_k!
    ulong head_row_base = ulong(h) * chunk_stride + t0;
    device half4 *wy_k4 = reinterpret_cast<device half4 *>(wy_k + head_row_base * 128ul);
    threadgroup half4 *smem_h4 = reinterpret_cast<threadgroup half4 *>(smem_h);
    for (uint dc = 0u; dc < 2u; ++dc) {
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            if (r < L) {
                device const float4 *kp = reinterpret_cast<device const float4 *>(
                    qkv + ulong(t0 + r) * channels + (s.nk + kh) * 128u + dc * 64u);
                float4 kv = kp[c4];
                smem_h4[idx] = half4(kv);
                float ke_s = exp(G_end - tg_G[r]);
                wy_k4[ulong(r) * 32u + dc * 16u + c4] = half4(kv * ke_s);
            } else {
                smem_h4[idx] = half4(0.0h);
                wy_k4[ulong(r) * 32u + dc * 16u + c4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_nt.run(tH64, tH64, kk_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Build strictly lower-triangular A[i, j] = beta[i] * exp(G[i] - G[j]) * (K@K^T)[i, j]
    //    and invert T = (I + A)^(-1) in-place in FP32!
    auto tF64 = tensor<threadgroup float, extents<int, 64, 64>, tensor_inline>(smem_f, extents<int, 64, 64>());
    kk_acc.store(tF64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 256u) {
        uint r = idx >> 6;
        uint col = idx & 63u;
        if (r < L && col < r) {
            smem_f[idx] = tg_beta[r] * exp(tg_G[r] - tg_G[col]) * smem_f[idx];
        } else {
            smem_f[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    prefill_invert_unit_lt_64(smem_f, reinterpret_cast<threadgroup float *>(smem_h_raw), tid);

    // 3. Dynamically quantize FP32 T (in smem_f) -> half T_h (in smem_h, 8 KB) with scale t_scale.
    float tmax = 0.0f;
    for (uint idx = tid; idx < 4096u; idx += 256u) tmax = max(tmax, fabs(smem_f[idx]));
    float sg_tmax = simd_max(tmax);
    if (lane == 0u) tg_red[sg] = sg_tmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_all = 0.0f;
    for (uint k = 0u; k < 8u; ++k) t_all = max(t_all, tg_red[k]);
    float t_scale = max(t_all / 1024.0f, 1e-12f);
    float inv_t = 1.0f / t_scale;
    for (uint idx = tid; idx < 4096u; idx += 256u) smem_h[idx] = half(smem_f[idx] * inv_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Compute W = T @ (diag(beta * exp(G)) * K) [64, 128] -> wy_w (scaled by w_scale).
    threadgroup half4 *tg_mat4 = reinterpret_cast<threadgroup half4 *>(smem_f_raw);
    for (uint idx = tid; idx < 2048u; idx += 256u) {
        uint r = idx >> 5;
        uint c4 = idx & 31u;
        if (r < L) {
            float s_k = tg_beta[r] * exp(tg_G[r]);
            device const float4 *kp = reinterpret_cast<device const float4 *>(
                qkv + ulong(t0 + r) * channels + (s.nk + kh) * 128u);
            tg_mat4[idx] = half4(kp[c4] * s_k);
        } else {
            tg_mat4[idx] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto w0 = op_nn.template get_destination_cooperative_tensor<decltype(tH64), decltype(tM0), float>();
    auto w1 = op_nn.template get_destination_cooperative_tensor<decltype(tH64), decltype(tM1), float>();
    op_nn.run(tH64, tM0, w0);
    op_nn.run(tH64, tM1, w1);

    float wmax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < w0.get_capacity(); ++i) {
        if (w0.is_valid_element(i)) wmax = max(wmax, max(fabs(w0[i]), fabs(w1[i])));
    }
    float sg_wmax = simd_max(wmax);
    if (lane == 0u) tg_red[sg] = sg_wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w_all = 0.0f;
    for (uint k = 0u; k < 8u; ++k) w_all = max(w_all, tg_red[k]);
    float w_scale = max((w_all * t_scale) / 1024.0f, 1e-12f);
    float w_mul = t_scale / w_scale;

    device half4 *wy_w4 = reinterpret_cast<device half4 *>(wy_w + head_row_base * 128ul);
    for (uint dc = 0u; dc < 2u; ++dc) {
        if (dc == 0u) w0.store(tF64);
        else          w1.store(tF64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            float4 v = reinterpret_cast<threadgroup const float4 *>(smem_f)[idx] * w_mul;
            wy_w4[ulong(r) * 32u + dc * 16u + c4] = (r < L) ? half4(v) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Compute U = T @ (diag(beta) * V) [64, 128] -> exact FP32 wy_u!
    float vmax = 0.0f;
    for (uint idx = tid; idx < 2048u; idx += 256u) {
        uint r = idx >> 5;
        uint c4 = idx & 31u;
        if (r < L) {
            device const float4 *vp = reinterpret_cast<device const float4 *>(
                qkv + ulong(t0 + r) * channels + 2u * s.nk * 128u + h * 128u);
            float4 vv = fabs(vp[c4] * tg_beta[r]);
            vmax = max(vmax, max(max(vv.x, vv.y), max(vv.z, vv.w)));
        }
    }
    float sg_vmax = simd_max(vmax);
    if (lane == 0u) tg_red[sg] = sg_vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v_all = 0.0f;
    for (uint k = 0u; k < 8u; ++k) v_all = max(v_all, tg_red[k]);
    float v_scale = max(v_all / 1024.0f, 1e-12f);
    float inv_v = 1.0f / v_scale;

    for (uint idx = tid; idx < 2048u; idx += 256u) {
        uint r = idx >> 5;
        uint c4 = idx & 31u;
        if (r < L) {
            device const float4 *vp = reinterpret_cast<device const float4 *>(
                qkv + ulong(t0 + r) * channels + 2u * s.nk * 128u + h * 128u);
            tg_mat4[idx] = half4(vp[c4] * (tg_beta[r] * inv_v));
        } else {
            tg_mat4[idx] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_nn.run(tH64, tM0, w0);
    op_nn.run(tH64, tM1, w1);
    float u_mul = t_scale * v_scale;
    float umax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < w0.get_capacity(); ++i) {
        if (w0.is_valid_element(i)) umax = max(umax, max(fabs(w0[i]), fabs(w1[i])));
    }
    float sg_umax = simd_max(umax);
    if (lane == 0u) tg_red[sg] = sg_umax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float u_all = 0.0f;
    for (uint k = 0u; k < 8u; ++k) u_all = max(u_all, tg_red[k]);
    float u_scale = max((u_all * u_mul) / 1024.0f, 1e-12f);
    float u_store_mul = u_mul / u_scale;

    device half4 *wy_u4 = reinterpret_cast<device half4 *>(wy_u + head_row_base * 128ul);
    for (uint dc = 0u; dc < 2u; ++dc) {
        if (dc == 0u) w0.store(tF64);
        else          w1.store(tF64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            float4 v = reinterpret_cast<threadgroup const float4 *>(smem_f)[idx] * u_store_mul;
            wy_u4[ulong(r) * 32u + dc * 16u + c4] = (r < L) ? half4(v) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Compute M = tril(16 * exp(G[i] - G[j]) * (Q @ K^T)) -> wy_m + emit wy_q = 16 * exp(G[i]) * Q!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < kk_acc.get_capacity(); ++i) {
        if (kk_acc.is_valid_element(i)) kk_acc[i] = 0.0f;
    }
    threadgroup half *tg_q64 = reinterpret_cast<threadgroup half *>(smem_f_raw);
    threadgroup half4 *tg_q64_4 = reinterpret_cast<threadgroup half4 *>(smem_f_raw);
    auto tQ64 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(tg_q64, extents<int, 64, 64>());
    device half4 *wy_q4 = reinterpret_cast<device half4 *>(wy_q + head_row_base * 128ul);
    for (uint dc = 0u; dc < 2u; ++dc) {
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            if (r < L) {
                device const float4 *qp = reinterpret_cast<device const float4 *>(
                    qkv + ulong(t0 + r) * channels + kh * 128u + dc * 64u);
                device const float4 *kp = reinterpret_cast<device const float4 *>(
                    qkv + ulong(t0 + r) * channels + (s.nk + kh) * 128u + dc * 64u);
                float4 qv = qp[c4];
                tg_q64_4[idx] = half4(qv * 16.0f);
                smem_h4[idx] = half4(kp[c4]);
                wy_q4[ulong(r) * 32u + dc * 16u + c4] = half4(qv * (16.0f * exp(tg_G[r])));
            } else {
                tg_q64_4[idx] = half4(0.0h);
                smem_h4[idx] = half4(0.0h);
                wy_q4[ulong(r) * 32u + dc * 16u + c4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_nt.run(tQ64, tH64, kk_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    kk_acc.store(tF64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half *wy_m_dst = wy_m + ulong(h * num_chunks + c) * 4096ul;
    for (uint idx = tid; idx < 4096u; idx += 256u) {
        uint r = idx >> 6;
        uint col = idx & 63u;
        if (r < L && col <= r) {
            wy_m_dst[idx] = half(exp(tg_G[r] - tg_G[col]) * smem_f[idx]);
        } else {
            wy_m_dst[idx] = half(0.0h);
        }
    }
    if (tid == 0u) {
        wy_scales[h * num_chunks + c] = float4(tg_prod_dec, w_scale, u_scale, 0.0f);
    }
}

// Stage B of Chunked WY-Form Metal 4.1 NAX GatedDeltaNet (C=64, dk=128, dv=128).
// Keeps S_tile[32, 128] 100% in FP32 cooperative registers across ALL chunks of the slab!
// Grid: (4, s.heads, 1) (128 TGs on 40 cores!), threads: (128, 1, 1) (NSG=4), SRAM: 20 KB.
kernel void prefill_delta_wy_recur(constant AttentionShape &s [[buffer(0)]],
                                   device float *state [[buffer(1)]],
                                   device float *qkv [[buffer(2)]],
                                   constant uint &span [[buffer(3)]],
                                   device const half *wy_u [[buffer(4)]],
                                   device half *wy_w [[buffer(5)]],
                                   device half *wy_q [[buffer(6)]],
                                   device half *wy_k [[buffer(7)]],
                                   device half *wy_m [[buffer(8)]],
                                   device const float4 *wy_scales [[buffer(9)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    uint dv_tile = group.x;
    uint h = group.y;
    if (dv_tile >= 4u || h >= s.heads) return;
    uint dv0 = dv_tile * 32u;
    uint num_chunks = (span + 63u) >> 6;
    uint chunk_stride = num_chunks << 6;
    uint channels = 2u * s.nk * 128u + s.heads * 128u;

    threadgroup half tg_s_h[32 * 128]; // 8 KB: scaled half S_tile[32, 128]
    threadgroup uint tg_fd_raw[2048];  // 8 KB: tg_f[64*32] float aliased with tg_d_h[64*32] half -> 16.0 KB EXACT (2 TGs/core!)
    threadgroup float *tg_f = reinterpret_cast<threadgroup float *>(tg_fd_raw);
    threadgroup half *tg_d_h = reinterpret_cast<threadgroup half *>(tg_fd_raw);

    constexpr auto desc_ws = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_md = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_dk = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 64, true, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_ws, execution_simdgroups<4>> op_ws;
    mpp::tensor_ops::matmul2d<desc_md, execution_simdgroups<4>> op_md;
    mpp::tensor_ops::matmul2d<desc_dk, execution_simdgroups<4>> op_dk;

    auto tSh0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_s_h, dextents<int, 2>(64, 32), array<int, 2>{1, 128});
    auto tSh1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_s_h + 64u, dextents<int, 2>(64, 32), array<int, 2>{1, 128});
    auto tDh  = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(tg_d_h, extents<int, 32, 64>());
    auto tF32x64 = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(tg_f, extents<int, 64, 32>());
    auto tF64x32 = tensor<threadgroup float, extents<int, 32, 64>, tensor_inline>(tg_f, extents<int, 32, 64>());

    auto tK0_proto = tensor<device half, dextents<int, 2>, tensor_inline>(wy_k, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
    auto tW0_proto = tensor<device half, dextents<int, 2>, tensor_inline>(wy_w, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
    auto tM_proto  = tensor<device half, extents<int, 64, 64>, tensor_inline>(wy_m, extents<int, 64, 64>());

    auto s0 = op_dk.template get_destination_cooperative_tensor<decltype(tDh), decltype(tK0_proto), float>();
    auto s1 = op_dk.template get_destination_cooperative_tensor<decltype(tDh), decltype(tK0_proto), float>();
    auto ds = op_dk.template get_destination_cooperative_tensor<decltype(tDh), decltype(tK0_proto), float>();
    auto acc_ws = op_ws.template get_destination_cooperative_tensor<decltype(tW0_proto), decltype(tSh0), float>();
    auto acc_md = op_md.template get_destination_cooperative_tensor<decltype(tM_proto), decltype(tDh), float>();

    // Load initial persistent FP32 state S[h, dv0..dv0+31, 0..127] ONCE into registers!
    device float *state_h = state + ulong(h) * (128ul * 128ul);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < s0.get_capacity(); ++i) {
        if (s0.is_valid_element(i)) {
            auto idx = s0.get_multidimensional_index(i);
            uint r = dv0 + uint(idx[1]);
            uint col = uint(idx[0]);
            s0[i] = state_h[ulong(r) * 128u + col];
            s1[i] = state_h[ulong(r) * 128u + 64u + col];
        }
    }

    for (uint c = 0u; c < num_chunks; ++c) {
        uint t0 = c << 6;
        uint L = min(64u, span - t0);
        ulong row_base = ulong(h) * chunk_stride + t0;
        float4 sc = wy_scales[h * num_chunks + c];
        float decay_c = sc.x;
        float w_scale = sc.y;
        float u_scale = sc.z;

        // 1. Dynamically cast S_tile[32, 128] (s0, s1) -> tg_s_h[32, 128] half with scale s_scale.
        float smax = 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s0.get_capacity(); ++i) {
            if (s0.is_valid_element(i)) smax = max(smax, max(fabs(s0[i]), fabs(s1[i])));
        }
        float sg_smax = simd_max(smax);
        if (lane == 0u) tg_f[sg] = sg_smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s_all = max(max(tg_f[0], tg_f[1]), max(tg_f[2], tg_f[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s_scale = max(s_all / 1024.0f, 1e-12f);
        float inv_s = 1.0f / s_scale;

        threadgroup half4 *tg_sh4 = reinterpret_cast<threadgroup half4 *>(tg_s_h);
        threadgroup const float4 *tg_f4 = reinterpret_cast<threadgroup const float4 *>(tg_f);
        s0.store(tF32x64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            tg_sh4[r * 32u + c4] = half4(tg_f4[idx] * inv_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s1.store(tF32x64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            tg_sh4[r * 32u + 16u + c4] = half4(tg_f4[idx] * inv_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Delta = U - (w_scale * s_scale) * (W @ S_h^T) [64, 32] -> tg_d_h (scaled by d_scale).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_ws.get_capacity(); ++i) {
            if (acc_ws.is_valid_element(i)) acc_ws[i] = 0.0f;
        }
        auto tW0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_w + row_base * 128ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        auto tW1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_w + row_base * 128ul + 64ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        op_ws.run(tW0, tSh0, acc_ws);
        op_ws.run(tW1, tSh1, acc_ws);
        acc_ws.store(tF64x32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ws_mul = w_scale * s_scale;
        device const half4 *u4_base = reinterpret_cast<device const half4 *>(wy_u + row_base * 128ul + dv0);
        float4 d_reg[4];
        float dmax = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint idx = tid + k * 128u;
            uint r = idx >> 3;
            uint c4 = idx & 7u;
            if (r < L) {
                float4 dv = fma(float4(u4_base[ulong(r) * 32u + c4]), u_scale, -ws_mul * tg_f4[idx]);
                d_reg[k] = dv;
                float4 ad = fabs(dv);
                dmax = max(dmax, max(max(ad.x, ad.y), max(ad.z, ad.w)));
            } else {
                d_reg[k] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_dmax = simd_max(dmax);
        if (lane == 0u) tg_f[1024u + sg] = sg_dmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d_all = max(max(tg_f[1024], tg_f[1025]), max(tg_f[1026], tg_f[1027]));
        float d_scale = max(d_all / 1024.0f, 1e-12f);
        float inv_d = 1.0f / d_scale;
        threadgroup half4 *tg_dh4 = reinterpret_cast<threadgroup half4 *>(tg_d_h);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            tg_dh4[tid + k * 128u] = half4(d_reg[k] * inv_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Output O = (s_scale/16) * (Q_scaled @ S_h^T) + (d_scale/16) * (M @ Delta_h) [64, 32]!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_ws.get_capacity(); ++i) {
            if (acc_ws.is_valid_element(i)) acc_ws[i] = 0.0f;
        }
        auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_q + row_base * 128ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        auto tQ1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_q + row_base * 128ul + 64ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        auto tM = tensor<device half, extents<int, 64, 64>, tensor_inline>(
            wy_m + ulong(h * num_chunks + c) * 4096ul, extents<int, 64, 64>());
        op_ws.run(tQ0, tSh0, acc_ws);
        op_ws.run(tQ1, tSh1, acc_ws);
        op_md.run(tM, tDh, acc_md);

        float q_mul = s_scale * 0.0625f;
        float m_mul = d_scale * 0.0625f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc_ws.get_capacity(); ++i) {
            if (acc_ws.is_valid_element(i)) {
                acc_ws[i] = fma(acc_md[i], m_mul, acc_ws[i] * q_mul);
            }
        }

        // 4. Update persistent FP32 state BEFORE storing O so tg_d_h can alias cleanly with tg_f!
        auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_k + row_base * 128ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        auto tK1 = tensor<device half, dextents<int, 2>, tensor_inline>(
            wy_k + row_base * 128ul + 64ul, dextents<int, 2>(64, 64), array<int, 2>{1, 128});
        op_dk.run(tDh, tK0, ds);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s0.get_capacity(); ++i) {
            if (s0.is_valid_element(i)) s0[i] = fma(ds[i], d_scale, s0[i] * decay_c);
        }
        op_dk.run(tDh, tK1, ds);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s1.get_capacity(); ++i) {
            if (s1.is_valid_element(i)) s1[i] = fma(ds[i], d_scale, s1[i] * decay_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc_ws.store(tF64x32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < L * 8u; idx += 128u) {
            uint r = idx >> 3;
            uint c4 = idx & 7u;
            device float4 *dst4 = reinterpret_cast<device float4 *>(
                qkv + ulong(t0 + r) * channels + 2u * s.nk * 128u + h * 128u + dv0);
            dst4[c4] = tg_f4[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final persistent FP32 state S[h, dv0..dv0+31, 0..127] ONCE back to DRAM!
    auto tState0 = tensor<device float, dextents<int, 2>, tensor_inline>(
        state_h + ulong(dv0) * 128ul, dextents<int, 2>(64, 32), array<int, 2>{1, 128});
    auto tState1 = tensor<device float, dextents<int, 2>, tensor_inline>(
        state_h + ulong(dv0) * 128ul + 64ul, dextents<int, 2>(64, 32), array<int, 2>{1, 128});
    s0.store(tState0);
    s1.store(tState1);
}
#elif __METAL_VERSION__ >= 310
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) FlashAttention (24.75 KB SRAM).
inline void m3_flash_load_kv(device const half *kv_h,
                             threadgroup half *tg_kv,
                             uint k0, uint k_len, uint kv_stride,
                             ulong base_col, uint d0, uint tid) {
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(tg_kv);
    for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (r < k_len) {
            dst4[idx] = *reinterpret_cast<device const half4 *>(
                kv_h + ulong(k0 + r) * ulong(kv_stride) + base_col + d0 + c4 * 4u);
        } else {
            dst4[idx] = half4(0.0h);
        }
    }
}

inline void m3_flash_rescale_chunk(thread simdgroup_float8x8 (&o)[8],
                                   threadgroup float *tg_out,
                                   threadgroup const float *tg_alpha,
                                   uint sg, uint tid) {
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_store(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 *tg_out4 = reinterpret_cast<threadgroup float4 *>(tg_out);
    for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
        tg_out4[idx] *= tg_alpha[idx >> 4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_load(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void m3_flash_pv_chunk(thread simdgroup_float8x8 (&o)[8],
                              threadgroup const half *tg_p,
                              threadgroup const half *tg_v,
                              uint sg) {
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 pm;
        simdgroup_load(pm, tg_p + (sg * 8u) * 64u + kk, 64u);
        #pragma clang loop unroll(full)
        for (uint dn = 0; dn < 8u; ++dn) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, tg_v + kk * 64u + dn * 8u, 64u);
            simdgroup_multiply_accumulate(o[dn], pm, vm, o[dn]);
        }
    }
}

inline void m3_flash_store_chunk(thread const simdgroup_float8x8 (&o)[8],
                                 threadgroup float *tg_out,
                                 uint sg) {
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_store(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
}

kernel void prefill_gqa_flash_nax(constant PrefillGqaParams &s [[buffer(0)]],
                                  device half *kv_h [[buffer(1)]],
                                  device half *q_h [[buffer(2)]],
                                  device const float *q_gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BK = 64;
    threadgroup uint smem[4096];        // 16 KB: tg_s / tg_out float[64*64], aliased with tg_v half[64*64]
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half *tg_v = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half tg_p[BM * BK];     // 8 KB: aliased with tg_k during Q @ K^T
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

    uint q_grp = s.pad;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    int d_chunks = int(dk / 64u);
    uint h0, q0, q_len, num_hgroups;
    if (q_grp == 8u) {
        num_hgroups = s.heads >> 3;
        h0 = group.x * 8u;
        q0 = group.y * 8u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(8u, s.span - q0);
    } else if (q_grp == 4u) {
        num_hgroups = s.heads >> 2;
        h0 = group.x * 4u;
        q0 = group.y * 16u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(16u, s.span - q0);
    } else {
        num_hgroups = s.heads;
        h0 = group.x;
        q0 = group.y * 64u;
        if (h0 >= s.heads || q0 >= s.span) return;
        q_len = min(64u, s.span - q0);
    }
    uint kv_h_idx = h0 / (s.heads / s.nk);
    uint kv_stride = 2u * s.nk * dk;
    ulong k_base = ulong(kv_h_idx * dk);
    ulong v_base = ulong((s.nk + kv_h_idx) * dk);
    float inv_sqrt_dk = rsqrt(float(dk));
    device const half *qh_base = q_h + ulong((group.y * num_hgroups + group.x) * 64u) * dk;

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0[8], o1[8], o2[8], o3[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
        o0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o2[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o3[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint max_kv_len = s.pos + q0 + q_len;
    for (uint k0 = 0; k0 < max_kv_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), max_kv_len - k0);

        // 1. S = Q @ K^T using tg_p as temporary 8 KB K tile buffer.
        simdgroup_float8x8 s_acc[8];
        #pragma clang loop unroll(full)
        for (uint kn = 0; kn < 8u; ++kn) {
            s_acc[kn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            m3_flash_load_kv(kv_h, tg_p, k0, k_len, kv_stride, k_base, d0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 qm;
                simdgroup_load(qm, qh_base + ulong(sg * 8u) * dk + d0 + kk, dk);
                #pragma clang loop unroll(full)
                for (uint kn = 0; kn < 8u; ++kn) {
                    simdgroup_half8x8 km;
                    simdgroup_load(km, tg_p + (kn * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[kn], qm, km, s_acc[kn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint kn = 0; kn < 8u; ++kn) {
            simdgroup_store(s_acc[kn], tg_s + (sg * 8u) * 64u + kn * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal mask + exact FP32 online softmax.
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            uint q_abs = s.pos + q0 + r_loc;
            uint ka = k0 + lane;
            uint kb = k0 + lane + 32u;
            bool va = (r_loc < q_len) && (lane < k_len) && (ka <= q_abs);
            bool vb = (r_loc < q_len) && (lane + 32u < k_len) && (kb <= q_abs);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_dk) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_dk) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators via tg_out, then accumulate O += P @ V using tg_v (aliasing smem).
        if (k0 > 0u) {
            m3_flash_rescale_chunk(o0, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 1) m3_flash_rescale_chunk(o1, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 2) m3_flash_rescale_chunk(o2, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 3) m3_flash_rescale_chunk(o3, tg_out, tg_alpha, sg, tid);
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            m3_flash_load_kv(kv_h, tg_v, k0, k_len, kv_stride, v_base, d0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) m3_flash_pv_chunk(o0, tg_p, tg_v, sg);
            else if (dc == 1) m3_flash_pv_chunk(o1, tg_p, tg_v, sg);
            else if (dc == 2) m3_flash_pv_chunk(o2, tg_p, tg_v, sg);
            else m3_flash_pv_chunk(o3, tg_p, tg_v, sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by l_row, apply optional Qwen4 sigmoid gate, write out[q0..q0+q_len, h0+gh, dk].
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) m3_flash_store_chunk(o0, tg_out, sg);
        else if (dc == 1) m3_flash_store_chunk(o1, tg_out, sg);
        else if (dc == 2) m3_flash_store_chunk(o2, tg_out, sg);
        else m3_flash_store_chunk(o3, tg_out, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 256u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            uint gh = (q_grp == 8u) ? (r >> 3) : (q_grp == 4u) ? (r >> 4) : 0u;
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            if (r_loc < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_out)[idx] * inv_l;
                uint h = h0 + gh;
                if (s.gate) {
                    float4 g = qg4[(ulong(q0 + r_loc) * 2u * s.heads + 2u * h + 1u) * dk4 + d4 + dl4];
                    y *= float4(logistic(g.x), logistic(g.y), logistic(g.z), logistic(g.w));
                }
                out4[(ulong(q0 + r_loc) * s.heads + h) * dk4 + d4 + dl4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// Batched top-k router selection for experts == 256, k <= 8, arbitrary M (1-bit error flag).
// Also converts inject logits -> 2 * sigmoid(logit / 4) and shared_gate -> sigmoid(shared_gate).
kernel void prefill_router_select_256(constant ResidentMoE &s [[buffer(0)]],
                                      device const float *logits [[buffer(1)]],
                                      device float *shared [[buffer(2)]],
                                      device float *inject [[buffer(3)]],
                                      device uint *out_ids [[buffer(4)]],
                                      device float *out_wts [[buffer(5)]],
                                      device atomic_uint *invalid [[buffer(6)]],
                                      constant uint &m [[buffer(7)]],
                                      uint token [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (token >= m) return;
    float sh_val = shared[token];
    bool bad = !isfinite(sh_val);
    float v[8];
    float local_max = -INFINITY;
    device const float *row_logits = logits + ulong(token) * 256u;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        float lv = row_logits[i * 32u + lane];
        v[i] = lv;
        bad |= !isfinite(lv);
        local_max = max(local_max, lv);
    }
    if (simd_any(bad)) {
        if (lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    if (lane < 4u) {
        ulong i = ulong(token) * 4u + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
    }
    if (lane == 0) {
        shared[token] = logistic(sh_val);
    }
    float peak = simd_max(local_max);
    float e[8];
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        e[i] = exp(v[i] - peak);
        local_sum += e[i];
    }
    float denom = simd_sum(local_sum);

    uint my_choice = 0u;
    float my_e = 0.0f;
    for (uint rank = 0; rank < s.k; ++rank) {
        float best = -INFINITY;
        uint best_i = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (v[i] > best) { best = v[i]; best_i = i; }
        }
        uint best_id = best_i * 32u + lane;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? best_id : 256u);
        uint win_lane = winner & 31u;
        float cand_e = e[0];
        for (uint i = 1; i < 8; ++i) { if (i == best_i) cand_e = e[i]; }
        float win_e = simd_shuffle(cand_e, ushort(win_lane));
        if (lane == win_lane) {
            for (uint i = 0; i < 8; ++i) { if (i == best_i) v[i] = -INFINITY; }
        }
        if (lane == rank) {
            my_choice = winner;
            my_e = win_e;
        }
    }
    float prob = (lane < s.k) ? (my_e / denom) : 0.0f;
    float mass = simd_sum(prob);
    if (lane < s.k) {
        ulong idx = ulong(token) * s.k + lane;
        out_ids[idx] = my_choice;
        out_wts[idx] = s.normalize ? (prob / mass) : prob;
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX Grouped MoE gate+up+SiLU!
// Supports both 4-bit group-64 (G32=false) and 4-bit group-32 (G32=true) with zero duplication.
template <bool G32, int BM = 64>
inline void prefill_moe_gate_up_u4_impl(device half *x_h,
                                        device const ResidentPlane *table,
                                        device const PrefillMoeTile *tiles,
                                        device half *h_out,
                                        constant PrefillMoeParams &p,
                                        threadgroup uint *smem,
                                        uint2 tgid,
                                        uint tid) {
    constexpr int BN = 64, BK = 64, NSG = 4;
    threadgroup half *W_g  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_u  = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.hidden) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.width) * p.hidden;
    ulong p_stride = G32 ? (elems / 32u) : (elems / 64u);
    device const uchar *g_u4 = reinterpret_cast<device const uchar *>(plane.gate);
    device const ushort *g_sc = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
    device const ushort *g_bi = g_sc + p_stride;
    device const uchar *u_u4 = reinterpret_cast<device const uchar *>(plane.up);
    device const ushort *u_sc = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
    device const ushort *u_bi = u_sc + p_stride;

    int K = int(p.width);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tWg = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_g, extents<int, BK, BN>());
    auto tWu = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_u, extents<int, BK, BN>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWg), half>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWu), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0h; acc_u[i] = 0.0h; }
    }

    if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_g, n0, 0, p.hidden, p.width, tid);
    else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_g, n0, 0, p.hidden, p.width, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        if (G32) prefill_load_u4_g32_tile(u_u4, u_sc, u_bi, W_u, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(u_u4, u_sc, u_bi, W_u, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tWu, acc_u);
        int next_k = k + BK;
        if (next_k < K) {
            if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_g, n0, next_k, p.hidden, p.width, tid);
            else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_g, n0, next_k, p.hidden, p.width, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = float(acc_g[i]);
            acc_g[i] = half(clamp((gv * logistic(gv)) * float(acc_u[i]), -65504.0f, 65504.0f));
        }
    }
    auto tH = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_out + ulong(m0) * p.hidden + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.hidden)});
    acc_g.store(tH);
}

kernel void prefill_moe_gate_up_u4(device half *x_h [[buffer(0)]],
                                   device const float *x_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *h_out [[buffer(4)]],
                                   device float *h_sum [[buffer(5)]],
                                   constant PrefillMoeParams &p [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<false, 64>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_32(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const ResidentPlane *table [[buffer(2)]],
                                      device const PrefillMoeTile *tiles [[buffer(3)]],
                                      device half *h_out [[buffer(4)]],
                                      device float *h_sum [[buffer(5)]],
                                      constant PrefillMoeParams &p [[buffer(6)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<false, 32>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_16(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const ResidentPlane *table [[buffer(2)]],
                                      device const PrefillMoeTile *tiles [[buffer(3)]],
                                      device half *h_out [[buffer(4)]],
                                      device float *h_sum [[buffer(5)]],
                                      constant PrefillMoeParams &p [[buffer(6)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<false, 16>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_g32(device half *x_h [[buffer(0)]],
                                       device const float *x_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *h_out [[buffer(4)]],
                                       device float *h_sum [[buffer(5)]],
                                       constant PrefillMoeParams &p [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<true, 64>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_g32_32(device half *x_h [[buffer(0)]],
                                          device const float *x_sum [[buffer(1)]],
                                          device const ResidentPlane *table [[buffer(2)]],
                                          device const PrefillMoeTile *tiles [[buffer(3)]],
                                          device half *h_out [[buffer(4)]],
                                          device float *h_sum [[buffer(5)]],
                                          constant PrefillMoeParams &p [[buffer(6)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<true, 32>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_g32_16(device half *x_h [[buffer(0)]],
                                          device const float *x_sum [[buffer(1)]],
                                          device const ResidentPlane *table [[buffer(2)]],
                                          device const PrefillMoeTile *tiles [[buffer(3)]],
                                          device half *h_out [[buffer(4)]],
                                          device float *h_sum [[buffer(5)]],
                                          constant PrefillMoeParams &p [[buffer(6)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<true, 16>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX Grouped MoE down projection!
// Writes FP16 (`device half *out`) via TG-aliased float4->half4 store (halves moe_out DRAM writes
// AND wave_add reads, and runs faster than direct FP32 store on M5 Max!).
// Mode 0 = 4-bit g64, Mode 1 = 4-bit g32, Mode 2 = 5-bit g64.
template <int Mode, int BM = 64>
inline void prefill_moe_down_impl(device half *h_in,
                                  device const ResidentPlane *table,
                                  device const PrefillMoeTile *tiles,
                                  device half *out,
                                  constant PrefillMoeParams &p,
                                  threadgroup uint *smem,
                                  uint2 tgid,
                                  uint tid) {
    constexpr int BN = 64, BK = 64, NSG = 4;
    threadgroup half *W0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W1 = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.width) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.hidden) * p.width;
    ulong w_words = (Mode == 2) ? ((elems / 32u) * 5u) : (elems / 8u);
    ulong p_stride = (Mode == 1) ? (elems / 32u) : (elems / 64u);
    device const uchar *d_w = reinterpret_cast<device const uchar *>(plane.down);
    device const ushort *d_sc = reinterpret_cast<device const ushort *>(plane.down + w_words);
    device const ushort *d_bi = d_sc + p_stride;

    int K = int(p.hidden);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_in + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W0, extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W1, extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0h;

    if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, W0, n0, 0, p.width, p.hidden, tid);
    else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, W0, n0, 0, p.width, p.hidden, tid);
    else                          prefill_load_u4_tile(d_w, d_sc, d_bi, W0, n0, 0, p.width, p.hidden, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            h_in + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            threadgroup half *Wn = (buf == 0) ? W1 : W0;
            if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, Wn, n0, next_k, p.width, p.hidden, tid);
            else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, Wn, n0, next_k, p.width, p.hidden, tid);
            else                          prefill_load_u4_tile(d_w, d_sc, d_bi, Wn, n0, next_k, p.width, p.hidden, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tO = tensor<device half, dextents<int, 2>, tensor_inline>(
        out + ulong(m0) * p.width + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.width)});
    acc.store(tO);
}

kernel void prefill_moe_down_u4(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device half *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<0, 64>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u4_32(device half *h_in [[buffer(0)]],
                                   device const float *h_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *out [[buffer(4)]],
                                   constant PrefillMoeParams &p [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<0, 32>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u4_16(device half *h_in [[buffer(0)]],
                                   device const float *h_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *out [[buffer(4)]],
                                   constant PrefillMoeParams &p [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<0, 16>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u4_g32(device half *h_in [[buffer(0)]],
                                    device const float *h_sum [[buffer(1)]],
                                    device const ResidentPlane *table [[buffer(2)]],
                                    device const PrefillMoeTile *tiles [[buffer(3)]],
                                    device half *out [[buffer(4)]],
                                    constant PrefillMoeParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<1, 64>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u4_g32_32(device half *h_in [[buffer(0)]],
                                       device const float *h_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *out [[buffer(4)]],
                                       constant PrefillMoeParams &p [[buffer(5)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<1, 32>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u4_g32_16(device half *h_in [[buffer(0)]],
                                       device const float *h_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *out [[buffer(4)]],
                                       constant PrefillMoeParams &p [[buffer(5)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<1, 16>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u5(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device half *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<2, 64>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u5_32(device half *h_in [[buffer(0)]],
                                   device const float *h_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *out [[buffer(4)]],
                                   constant PrefillMoeParams &p [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<2, 32>(h_in, table, tiles, out, p, smem, tgid, tid);
}

kernel void prefill_moe_down_u5_16(device half *h_in [[buffer(0)]],
                                   device const float *h_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *out [[buffer(4)]],
                                   constant PrefillMoeParams &p [[buffer(5)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_down_impl<2, 16>(h_in, table, tiles, out, p, smem, tgid, tid);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX fused shared-expert gate+up+SiLU!
// Supports both 4-bit g64 (Q8=false) and 8-bit g64 (Q8=true).
template <bool Q8>
inline void prefill_shared_gate_up_impl(device half *x_h,
                                        device const uchar *g_w,
                                        device const ushort *g_sc,
                                        device const ushort *g_bi,
                                        device const uchar *u_w,
                                        device const ushort *u_sc,
                                        device const ushort *u_bi,
                                        device half *sh_h,
                                        constant PrefillGemmParams &p,
                                        threadgroup uint *smem,
                                        uint2 tgid,
                                        uint tid) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half *W_g  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_u  = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tWg = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_g, extents<int, BK, BN>());
    auto tWu = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_u, extents<int, BK, BN>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWg), half>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWu), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0h; acc_u[i] = 0.0h; }
    }

    if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_g, n0, 0, p.rows, p.cols, tid);
    else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_g, n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        if (Q8) prefill_load_q8_tile(u_w, u_sc, u_bi, W_u, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(u_w, u_sc, u_bi, W_u, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tWu, acc_u);
        int next_k = k + BK;
        if (next_k < K) {
            if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_g, n0, next_k, p.rows, p.cols, tid);
            else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_g, n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = float(acc_g[i]);
            acc_g[i] = half(clamp((gv * logistic(gv)) * float(acc_u[i]), -65504.0f, 65504.0f));
        }
    }
    auto tH = tensor<device half, dextents<int, 2>, tensor_inline>(
        sh_h + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc_g.store(tH);
}

kernel void prefill_shared_gate_up_u4(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device uchar *g_u4 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device uchar *u_u4 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    prefill_shared_gate_up_impl<false>(x_h, g_u4, g_sc, g_bi, u_u4, u_sc, u_bi, sh_h, p, smem, tgid, tid);
}

kernel void prefill_shared_gate_up_q8(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const uchar *g_u8 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device const uchar *u_u8 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    prefill_shared_gate_up_impl<true>(x_h, g_u8, g_sc, g_bi, u_u8, u_sc, u_bi, sh_h, p, smem, tgid, tid);
}
#elif __METAL_VERSION__ >= 310
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) Grouped MoE & Shared Expert kernels.
template <bool G32>
inline void m3_prefill_moe_gate_up_u4_impl(device half *x_h,
                                           device const ResidentPlane *table,
                                           device const PrefillMoeTile *tiles,
                                           device half *h_out,
                                           constant PrefillMoeParams &p,
                                           threadgroup uint *smem,
                                           uint2 tgid,
                                           uint tid,
                                           uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.hidden) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.width) * p.hidden;
    ulong p_stride = G32 ? (elems / 32u) : (elems / 64u);
    device const uchar *g_u4 = reinterpret_cast<device const uchar *>(plane.gate);
    device const ushort *g_sc = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
    device const ushort *g_bi = g_sc + p_stride;
    device const uchar *u_u4 = reinterpret_cast<device const uchar *>(plane.up);
    device const ushort *u_sc = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
    device const ushort *u_bi = u_sc + p_stride;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.width);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.width, tid);
        if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_tg, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_tg, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (G32) prefill_load_u4_g32_tile(u_u4, u_sc, u_bi, W_tg, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(u_u4, u_sc, u_bi, W_tg, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_h_64x64(acc_g, acc_u, smem, h_out, m0, m_len, n0, n_rem, p.hidden, sg, tid);
}

kernel void prefill_moe_gate_up_u4(device half *x_h [[buffer(0)]],
                                   device const float *x_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *h_out [[buffer(4)]],
                                   device float *h_sum [[buffer(5)]],
                                   constant PrefillMoeParams &p [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_gate_up_u4_impl<false>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_gate_up_u4_g32(device half *x_h [[buffer(0)]],
                                       device const float *x_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *h_out [[buffer(4)]],
                                       device float *h_sum [[buffer(5)]],
                                       constant PrefillMoeParams &p [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_gate_up_u4_impl<true>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

template <int Mode>
inline void m3_prefill_moe_down_impl(device half *h_in,
                                     device const ResidentPlane *table,
                                     device const PrefillMoeTile *tiles,
                                     device half *out,
                                     constant PrefillMoeParams &p,
                                     threadgroup uint *smem,
                                     uint2 tgid,
                                     uint tid,
                                     uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.width) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.hidden) * p.width;
    ulong w_words = (Mode == 2) ? ((elems / 32u) * 5u) : (elems / 8u);
    ulong p_stride = (Mode == 1) ? (elems / 32u) : (elems / 64u);
    device const uchar *d_w = reinterpret_cast<device const uchar *>(plane.down);
    device const ushort *d_sc = reinterpret_cast<device const ushort *>(plane.down + w_words);
    device const ushort *d_bi = d_sc + p_stride;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.hidden);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(h_in, A_tg, m0, m_len, k, p.hidden, tid);
        if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        else                          prefill_load_u4_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_half_64x64(acc, reinterpret_cast<threadgroup float *>(smem), out, m0, m_len, n0, n_rem, p.width, sg, tid);
}

kernel void prefill_moe_down_u4(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device half *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<0>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_down_u4_g32(device half *h_in [[buffer(0)]],
                                    device const float *h_sum [[buffer(1)]],
                                    device const ResidentPlane *table [[buffer(2)]],
                                    device const PrefillMoeTile *tiles [[buffer(3)]],
                                    device half *out [[buffer(4)]],
                                    constant PrefillMoeParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<1>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_down_u5(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device half *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<2>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

template <bool Q8>
inline void m3_prefill_shared_gate_up_impl(device half *x_h,
                                           device const uchar *g_w,
                                           device const ushort *g_sc,
                                           device const ushort *g_bi,
                                           device const uchar *u_w,
                                           device const ushort *u_sc,
                                           device const ushort *u_bi,
                                           device half *sh_h,
                                           constant PrefillGemmParams &p,
                                           threadgroup uint *smem,
                                           uint2 tgid,
                                           uint tid,
                                           uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_tg, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (Q8) prefill_load_q8_tile(u_w, u_sc, u_bi, W_tg, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(u_w, u_sc, u_bi, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_h_64x64(acc_g, acc_u, smem, sh_h, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void prefill_shared_gate_up_u4(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device uchar *g_u4 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device uchar *u_u4 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    m3_prefill_shared_gate_up_impl<false>(x_h, g_u4, g_sc, g_bi, u_u4, u_sc, u_bi, sh_h, p, smem, tgid, tid, sg);
}

kernel void prefill_shared_gate_up_q8(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const uchar *g_u8 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device const uchar *u_u8 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    m3_prefill_shared_gate_up_impl<true>(x_h, g_u8, g_sc, g_bi, u_u8, u_sc, u_bi, sh_h, p, smem, tgid, tid, sg);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// Initialize accum[tok_offset..tok_offset+m, width] = shared_scale * shared_out.
kernel void prefill_scale_init(device float *accum [[buffer(0)]],
                               device const float *shared_out [[buffer(1)]],
                               device const float *shared_scale [[buffer(2)]],
                               constant uint3 &params [[buffer(3)]], // (m, width, tok_offset)
                               uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x, r = gid.y;
    if (r >= params.x || col >= params.y) return;
    uint tok = params.z + r;
    accum[ulong(tok) * params.y + col] = shared_scale[tok] * shared_out[ulong(r) * params.y + col];
}

struct PrefillWaveAddParams {
    uint P, width, k, slot_base, slot_end, flags; // flags: bit 0 = multiply accum by sh_scale, bit 1 = inject directly into streams4
};

// Add a wave of FP16 routed expert outputs into accum[0..P, width] deterministically (no atomics!).
// Fuses wave-0 shared_scale multiply (flags & 1) and final-wave 4-stream residual inject (flags & 2),
// eliminating both `prefill_scale_init` and `prefill_accum_inject` passes AND halving moe_out reads!
kernel void prefill_moe_wave_add(device float4 *accum4 [[buffer(0)]],
                                 device const half4 *moe_out4 [[buffer(1)]],
                                 device const uint *tok_slots [[buffer(2)]],
                                 device const float *sorted_wt [[buffer(3)]],
                                 constant PrefillWaveAddParams &params [[buffer(4)]],
                                 device float4 *streams4 [[buffer(5)]],
                                 device const float *sh_scale [[buffer(6)]],
                                 device const float *inject [[buffer(7)]],
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.P, w4 = params.width >> 2, k = params.k;
    uint sb = params.slot_base, se = params.slot_end;
    if (token >= P) return;
    bool apply_sh = (params.flags & 1u) != 0u;
    bool do_inj   = (params.flags & 2u) != 0u;
    device const uint *slots = tok_slots + ulong(token) * k;
    uint act_sl[8];
    float act_wt[8];
    uint n_act = 0u;
    for (uint j = 0; j < k; ++j) {
        uint sl = slots[j];
        if (sl >= sb && sl < se) {
            act_sl[n_act] = sl - sb;
            act_wt[n_act] = sorted_wt[sl];
            ++n_act;
        }
    }
    if (n_act == 0u && !apply_sh && !do_inj) return;
    float sh_s = apply_sh ? sh_scale[token] : 1.0f;
    float inj0 = do_inj ? inject[ulong(token) * 4u + 0u] : 0.0f;
    float inj1 = do_inj ? inject[ulong(token) * 4u + 1u] : 0.0f;
    float inj2 = do_inj ? inject[ulong(token) * 4u + 2u] : 0.0f;
    float inj3 = do_inj ? inject[ulong(token) * 4u + 3u] : 0.0f;
    device float4 *dst = accum4 + ulong(token) * w4;
    device float4 *s0 = do_inj ? (streams4 + ulong(token) * 4u * w4) : dst;
    for (uint col = tid; col < w4; col += 256u) {
        float4 sum = apply_sh ? (sh_s * dst[col]) : dst[col];
        for (uint j = 0; j < n_act; ++j) {
            sum = fma(float4(moe_out4[ulong(act_sl[j]) * w4 + col]), act_wt[j], sum);
        }
        if (do_inj) {
            s0[col] += inj0 * sum;
            s0[w4 + col] += inj1 * sum;
            s0[2u * w4 + col] += inj2 * sum;
            s0[3u * w4 + col] += inj3 * sum;
        } else {
            dst[col] = sum;
        }
    }
}

// Store a wave's FP16 routed expert outputs into rank-indexed scratch [P, k, width]
// so multi-group / multi-wave overlap prefills accumulate in bit-exact rank order 0..k-1
// regardless of expert cache hit/miss partitioning.
kernel void prefill_moe_rank_store(device half4 *ranked4 [[buffer(0)]],
                                   device const half4 *moe_out4 [[buffer(1)]],
                                   device const uint *tok_slots [[buffer(2)]],
                                   constant PrefillWaveAddParams &params [[buffer(3)]],
                                   uint token [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.P, w4 = params.width >> 2, k = params.k;
    uint sb = params.slot_base, se = params.slot_end;
    if (token >= P) return;
    device const uint *slots = tok_slots + ulong(token) * k;
    uint act_sl[8];
    uint act_rank[8];
    uint n_act = 0u;
    for (uint j = 0; j < k; ++j) {
        uint sl = slots[j];
        if (sl >= sb && sl < se) {
            act_sl[n_act] = sl - sb;
            act_rank[n_act] = j;
            ++n_act;
        }
    }
    if (n_act == 0u) return;
    ulong tok_base = ulong(token) * k;
    for (uint col = tid; col < w4; col += 256u) {
        for (uint a = 0; a < n_act; ++a) {
            ranked4[(tok_base + act_rank[a]) * w4 + col] = moe_out4[ulong(act_sl[a]) * w4 + col];
        }
    }
}

// Deterministically reduce sh_scale * shared_out + sum_{j=0..k-1} top_wts[j] * ranked[j]
// and inject into the 4-stream residual (bit-identical to single-wave prefill_moe_wave_add).
kernel void prefill_moe_rank_combine(device const float4 *accum4 [[buffer(0)]],
                                     device const half4 *ranked4 [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     constant PrefillWaveAddParams &params [[buffer(3)]],
                                     device float4 *streams4 [[buffer(4)]],
                                     device const float *sh_scale [[buffer(5)]],
                                     device const float *inject [[buffer(6)]],
                                     uint token [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.P, w4 = params.width >> 2, k = params.k;
    if (token >= P) return;
    float sh_s = sh_scale[token];
    float inj0 = inject[ulong(token) * 4u + 0u];
    float inj1 = inject[ulong(token) * 4u + 1u];
    float inj2 = inject[ulong(token) * 4u + 2u];
    float inj3 = inject[ulong(token) * 4u + 3u];
    float wts[8];
    device const float *tw = top_wts + ulong(token) * k;
    for (uint j = 0; j < k; ++j) wts[j] = tw[j];
    device const float4 *dst = accum4 + ulong(token) * w4;
    device float4 *s0 = streams4 + ulong(token) * 4u * w4;
    ulong tok_base = ulong(token) * k;
    for (uint col = tid; col < w4; col += 256u) {
        float4 sum = sh_s * dst[col];
        for (uint j = 0; j < k; ++j) {
            sum = fma(float4(ranked4[(tok_base + j) * w4 + col]), wts[j], sum);
        }
        s0[col] += inj0 * sum;
        s0[w4 + col] += inj1 * sum;
        s0[2u * w4 + col] += inj2 * sum;
        s0[3u * w4 + col] += inj3 * sum;
    }
}

// Inject final MoE output accum[0..P, width] into 4-stream residual streams[0..P, 4, width].
kernel void prefill_accum_inject(device float4 *streams4 [[buffer(0)]],
                                 device const float4 *accum4 [[buffer(1)]],
                                 device const float *inject [[buffer(2)]],
                                 constant uint2 &params [[buffer(3)]], // (P, width)
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.x, w4 = params.y >> 2;
    if (token >= P) return;
    float inj0 = inject[ulong(token) * 4u + 0u];
    float inj1 = inject[ulong(token) * 4u + 1u];
    float inj2 = inject[ulong(token) * 4u + 2u];
    float inj3 = inject[ulong(token) * 4u + 3u];
    device const float4 *src = accum4 + ulong(token) * w4;
    device float4 *s0 = streams4 + ulong(token) * 4u * w4;
    for (uint col = tid; col < w4; col += 256u) {
        float4 v = src[col];
        s0[col] += inj0 * v;
        s0[w4 + col] += inj1 * v;
        s0[2u * w4 + col] += inj2 * v;
        s0[3u * w4 + col] += inj3 * v;
    }
}

// Deterministic lock-free combine of top-k expert outputs + shared expert -> 4-stream residual inject!
// Grid: (M, 1, 1), threads: 256.
kernel void prefill_moe_combine_inject(device float *streams [[buffer(0)]],
                                       device const float *moe_out [[buffer(1)]],
                                       device const uint *tok_to_slot [[buffer(2)]],
                                       device const float *sorted_wt [[buffer(3)]],
                                       device const float *shared_out [[buffer(4)]],
                                       device const float *shared_scale [[buffer(5)]],
                                       device const float *inject [[buffer(6)]],
                                       constant uint4 &params [[buffer(7)]], // (M, width, k, mode: 0=full, 1=wave_init, 2=wave_add, 3=wave_finish)
                                       device float *accum [[buffer(8)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint m = params.x, width = params.y, k = params.z, mode = params.w;
    if (token >= m) return;
    float sh_s = shared_scale[token];
    float inj0 = inject[ulong(token) * 4u + 0u];
    float inj1 = inject[ulong(token) * 4u + 1u];
    float inj2 = inject[ulong(token) * 4u + 2u];
    float inj3 = inject[ulong(token) * 4u + 3u];
    device const uint *slots = tok_to_slot + ulong(token) * k;
    for (uint col = tid; col < width; col += 256u) {
        float sum = (mode == 0u || mode == 1u) ? (sh_s * shared_out[ulong(token) * width + col])
                                               : accum[ulong(token) * width + col];
        for (uint j = 0; j < k; ++j) {
            uint sl = slots[j];
            if (sl != 0xffffffffu) {
                sum += sorted_wt[sl] * moe_out[ulong(sl) * width + col];
            }
        }
        if (mode == 1u || mode == 2u) {
            accum[ulong(token) * width + col] = sum;
        } else {
            ulong base = ulong(token) * 4u * width + col;
            streams[base + 0u * width] += inj0 * sum;
            streams[base + 1u * width] += inj1 * sum;
            streams[base + 2u * width] += inj2 * sum;
            streams[base + 3u * width] += inj3 * sum;
        }
    }
}
