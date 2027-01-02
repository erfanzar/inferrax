// Included after linear.metal. The concurrent encoder separates dependent
// attention stages with buffer barriers.
struct AttentionShape {
    uint nk, heads, dk, dv, conv, gate, rotary, pos;
    float eps, theta, offset;
    int rope_delta;
};

struct MropeParams {
    ulong axis_lo;
    ulong axis_hi;
};

struct TreeMeta {
    uint enabled;
    uint count;
    uint n_branches;
    uint pad;
    char parent[16];
    uchar depth[16];
    ushort anc_mask[16];
    uchar branch_len[16];
    uchar branch_fork[16];
    uchar branch_nodes[16][16];
};

struct TreeAcceptPath {
    uint keep;
    uint has_src;
    uint src_qk_slot;
    uint base_pos;
    uint path[16];
};

inline uint mrope_axis(MropeParams mp, uint i) {
    return (i < 32u) ? uint((mp.axis_lo >> (2u * i)) & 3u)
                     : uint((mp.axis_hi >> (2u * (i - 32u))) & 3u);
}

inline float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

// Validate each raw projection at its first consumer, before in-place writes
// or a saturating sigmoid. Failure bits address the whole flattened batch.
// qk_read / qk_write select ping-pong slots (0 or 1) for shared Q/K conv
// history so per-value-head kernels run race-free in-place across all cores.
struct AttentionWindow { uint span, first, separate, record, qk_read, qk_write; };

inline uint qk_hist_offset(constant AttentionShape &s, uint slot, uint i) {
    uint channels = 2 * s.nk * s.dk + s.heads * s.dv;
    uint base = s.heads * s.dv * s.dk;
    return slot ? (base + (s.conv - 1) * channels + i) : (base + i);
}

inline uint qk_hist_stride(constant AttentionShape &s, uint slot) {
    return slot ? (2 * s.nk * s.dk) : (2 * s.nk * s.dk + s.heads * s.dv);
}

// One row per speculative input: raw convolution channels, normalized
// keys, decay per head, and the rank-one update per value channel.
inline uint delta_stride(constant AttentionShape &s) {
    return 3 * s.nk * s.dk + s.heads * (2 * s.dv + 1);
}

inline void attention_error(device atomic_uint *invalid, uint row) {
    atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
}

// State = [value-head memory, raw channel history oldest first, optional Q/K ping-pong].
// One thread owns a channel across all taps. Keep raw inputs, not the SiLU result.
template <uint T>
inline void convolve_channel(device const float *previous, device float *history, device const float *weights, device float *qkv,
                             constant AttentionWindow &window, device atomic_uint *invalid,
                             uint channels, uint r_stride, uint w_stride, uint length) {
    float taps[T];
    for (uint j = 0; j + 1 < length; ++j) taps[j] = previous[j * r_stride];
    for (uint t = 0; t < window.span; ++t) {
        taps[length - 1] = qkv[t * channels];
        if (!isfinite(taps[length - 1])) attention_error(invalid, window.first + t);
        float sum = 0;
        for (uint j = 0; j < length; ++j) {
            sum += taps[j] * weights[j];
            if (j) taps[j - 1] = taps[j];
        }
        qkv[t * channels] = sum * logistic(sum);
    }
    for (uint j = 0; j + 1 < length; ++j) history[j * w_stride] = taps[j];
}

kernel void delta_conv(constant AttentionShape &s [[buffer(0)]],
                       device float *state [[buffer(1)]],
                       device const float *source [[buffer(12)]],
                       device float *factors [[buffer(13)]],
                       device const float *weights [[buffer(2)]],
                       device float *qkv [[buffer(3)]],
                       device const uint *stop [[buffer(9)]],
                       constant AttentionWindow &window [[buffer(10)]],
                       device atomic_uint *invalid [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    if (*stop) return;
    uint qk_ch = 2 * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    if (window.record) for (uint t = 0; t < window.span; ++t)
        factors[t * delta_stride(s) + i] = qkv[t * channels + i];
    bool is_qk = (s.conv > 1) && (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * s.dv * s.dk + (s.conv > 1 ? i : 0));
    uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * s.dv * s.dk + (s.conv > 1 ? i : 0));
    uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
    device float *history = state + w_off;
    device const float *previous = (window.separate ? source : state) + r_off;
    weights += i * s.conv;
    if (s.conv == 4) convolve_channel<4>(previous, history, weights, qkv + i, window, invalid, channels, r_stride, w_stride, 4);
    else convolve_channel<8>(previous, history, weights, qkv + i, window, invalid, channels, r_stride, w_stride, s.conv);
}

// Normalize queries and keys by L2 norm (not RMS); compute each decay once.
kernel void delta_prepare(constant AttentionShape &s [[buffer(0)]],
                          device float *factors [[buffer(13)]],
                          device const float *weights [[buffer(2)]],
                          device float *qkv [[buffer(3)]],
                          device float *b [[buffer(5)]], device float *a [[buffer(6)]],
                          constant AttentionWindow &window [[buffer(10)]],
                          device atomic_uint *invalid [[buffer(11)]],
                          uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint log_keys = pos.y * delta_stride(s) + 2 * s.nk * s.dk + s.heads * s.dv;
    qkv += pos.y * (2 * s.nk * s.dk + s.heads * s.dv);
    a += pos.y * s.heads;
    b += pos.y * s.heads;
    if (h < 2 * s.nk) {
        device float *v = qkv + h * s.dk;
        float sum = 0;
        for (uint i = lane; i < s.dk; i += 32) sum += v[i] * v[i];
        float scale = (h < s.nk ? rsqrt(float(s.dk)) : 1.0f) * rsqrt(simd_sum(sum) + 1e-6f);
        for (uint i = lane; i < s.dk; i += 32) {
            v[i] *= scale;
            if (window.record && h >= s.nk) factors[log_keys + (h - s.nk) * s.dk + i] = v[i];
        }
    } else if (lane == 0) {
        uint i = h - 2 * s.nk;
        if (!isfinite(a[i]) || !isfinite(b[i])) attention_error(invalid, window.first + pos.y);
        device const float *dt = weights + (2 * s.nk * s.dk + s.heads * s.dv) * s.conv;
        float t = a[i] + dt[i];
        // Metal has no log1p. Correct the rounding of 1+x for small x.
        float x = exp(-abs(t)), u = 1.0f + x;
        float softplus = max(t, 0.0f) + (u == 1.0f ? x : log(u) * (x / (u - 1.0f)));
        a[i] = exp(-exp(dt[s.heads + i]) * softplus);
        if (window.record) factors[log_keys + s.nk * s.dk + i] = a[i];
        b[i] = logistic(b[i]);
    }
}

inline float delta_next(float decay, float state, float key, float delta) {
    return decay * state + key * delta;
}

// Reuse Q, K, beta and decay across adjacent value rows of one head.
// Each lane owns its same columns for the entire span. Keep the 128-wide
// path statically sized so its state stays in registers across tokens.
template <uint R, uint Columns>
inline void update_rows(constant AttentionShape &s, device const float *source, device float *state, device float *qkv,
                        device const float *beta, device const float *decay, uint span,
                        uint row, uint lane, uint dk, device float *factors, uint record) {
    uint h = row / s.dv;
    device float *memory = state + row * dk;
    // The aligned specialization has a compile-time trip count, not a
    // runtime loop starting at an arbitrary lane. Tail lanes own fewer words.
    uint words = dk % 32 == 0 ? dk / 32 : (dk + 31 - lane) / 32;
    float local[R][Columns];
    for (uint r = 0; r < R; ++r)
        for (uint i = 0; i < words; ++i) local[r][i] = source[(row + r) * dk + 32 * i + lane];
    for (uint t = 0; t < span; ++t) {
        device const float *q = qkv + (h / (s.heads / s.nk)) * dk;
        device const float *k = q + s.nk * dk;
        device float *values = qkv + 2 * s.nk * dk + row;
        float dot[R] = {}, result[R] = {}, delta[R];
        for (uint i = 0; i < words; ++i)
            for (uint r = 0; r < R; ++r) dot[r] += local[r][i] * k[32 * i + lane];
        uint head = t * s.heads + h;
        for (uint r = 0; r < R; ++r)
            delta[r] = (values[r] - decay[head] * simd_sum(dot[r])) * beta[head];
        if (record && lane == 0) {
            uint first = (t + 1) * delta_stride(s) - s.heads * s.dv + row;
            for (uint r = 0; r < R; ++r) factors[first + r] = delta[r];
        }
        for (uint i = 0; i < words; ++i) for (uint r = 0; r < R; ++r) {
            float next = delta_next(decay[head], local[r][i], k[32 * i + lane], delta[r]);
            local[r][i] = next;
            result[r] += next * q[32 * i + lane];
        }
        for (uint r = 0; r < R; ++r) {
            float y = simd_sum(result[r]);
            if (lane == 0) values[r] = y;
        }
        qkv += 2 * s.nk * dk + s.heads * s.dv;
    }
    for (uint r = 0; r < R; ++r)
        for (uint i = 0; i < words; ++i) memory[r * dk + 32 * i + lane] = local[r][i];
}

// Coalesced float4 update for dk == 128 so fallback delta_update and fused
// delta_update_gate share identical FP32 dot-product order across all dv/conv/span.
template <uint R>
inline void update_rows_128(constant AttentionShape &s, device const float *source, device float *state, device float *qkv,
                            device const float *beta, device const float *decay, uint span,
                            uint row, uint lane, device float *factors, uint record) {
    uint h = row / s.dv;
    device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
    device const float4 *prev4 = reinterpret_cast<device const float4 *>(source + row * 128);
    float4 local[R];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) local[r] = prev4[r * 32 + lane];
    uint kv_h = h / (s.heads / s.nk);
    uint channels = 2 * s.nk * 128 + s.heads * s.dv;
    uint stride = delta_stride(s);
    for (uint t = 0; t < span; ++t) {
        float4 qv = reinterpret_cast<device const float4 *>(qkv + kv_h * 128)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(qkv + (s.nk + kv_h) * 128)[lane];
        device float *values = qkv + 2 * s.nk * 128 + row;
        uint head = t * s.heads + h;
        float dec = decay[head], bet = beta[head];
        float delta[R];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r)
            delta[r] = (values[r] - dec * simd_sum(dot(local[r], kv))) * bet;
        if (record && lane == 0) {
            uint first = (t + 1) * stride - s.heads * s.dv + row;
            for (uint r = 0; r < R; ++r) factors[first + r] = delta[r];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            local[r] = dec * local[r] + kv * delta[r];
            float y = simd_sum(dot(local[r], qv));
            if (lane == 0) values[r] = y;
        }
        qkv += channels;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) memory4[r * 32 + lane] = local[r];
}

kernel void delta_update(constant AttentionShape &s [[buffer(0)]],
                         device float *state [[buffer(1)]],
                         device const float *source [[buffer(12)]],
                         device float *factors [[buffer(13)]],
                         device float *qkv [[buffer(3)]],
                         device const float *beta [[buffer(5)]], device const float *decay [[buffer(6)]],
                         device const uint *stop [[buffer(9)]],
                         constant AttentionWindow &window [[buffer(10)]],
                         uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    device const float *previous = window.separate ? source : state;
    if (s.dk == 128 && s.dv % 4 == 0)
        update_rows_128<4>(s, previous, state, qkv, beta, decay, window.span, i / 32 * 4, lane, factors, window.record);
    else if (s.dk == 128)
        update_rows_128<1>(s, previous, state, qkv, beta, decay, window.span, i / 32, lane, factors, window.record);
    else update_rows<1, 8>(s, previous, state, qkv, beta, decay, window.span, i / 32, lane, s.dk, factors, window.record);
}

// Reconstruct from the unchanged prefix, never by dividing out a decay.
// Supports both linear windows (path[j] = j) and accepted speculative tree paths.
// One thread owns one matrix entry or one raw convolution-history sample.
// Always writes repaired conv history into slot 0 (w.src_qk_slot = source Q/K slot).
kernel void delta_repair(constant AttentionShape &s [[buffer(0)]],
                         device float *state [[buffer(1)]], device const float *source [[buffer(2)]],
                         device const float *factors [[buffer(3)]], constant TreeAcceptPath &w [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint keys = s.nk * s.dk, values = s.heads * s.dv, channels = 2 * keys + values;
    uint size = values * s.dk, keep = w.keep, stride = delta_stride(s);
    if ((s.dk & 3u) == 0u) {
        uint size4 = size >> 2;
        if (i < size4) {
            uint row = (i << 2) / s.dk;
            uint head = row / s.dv;
            uint k_off = (head / (s.heads / s.nk)) * s.dk + ((i << 2) % s.dk);
            device float4 *state4 = reinterpret_cast<device float4 *>(state);
            device const float4 *source4 = reinterpret_cast<device const float4 *>(source);
            float4 v = w.has_src ? source4[i] : float4(0.0f);
            for (uint j = 0; j < keep; ++j) {
                uint t = w.path[j];
                device const float *k = factors + t * stride + channels;
                float dec = k[keys + head];
                float u = k[keys + s.heads + row];
                float4 kv = *reinterpret_cast<device const float4 *>(k + k_off);
                v.x = delta_next(dec, v.x, kv.x, u);
                v.y = delta_next(dec, v.y, kv.y, u);
                v.z = delta_next(dec, v.z, kv.z, u);
                v.w = delta_next(dec, v.w, kv.w, u);
            }
            state4[i] = v;
            return;
        }
        uint hi = i - size4;
        uint history = (s.conv - 1) * channels;
        if (hi >= history) return;
        uint index = hi + keep * channels;
        if (index < history) {
            if (!w.has_src) {
                state[size + hi] = 0.0f;
            } else {
                uint tap = index / channels;
                uint ch = index % channels;
                if (w.src_qk_slot && ch < 2 * keys) {
                    state[size + hi] = source[size + history + tap * (2 * keys) + ch];
                } else {
                    state[size + hi] = source[size + index];
                }
            }
        } else {
            uint step = (index - history) / channels;
            uint t = w.path[step];
            state[size + hi] = factors[t * stride + index % channels];
        }
        return;
    }
    if (i >= size) {
        uint index = i - size + keep * channels;
        uint history = (s.conv - 1) * channels;
        if (index < history) {
            if (!w.has_src) {
                state[i] = 0.0f;
            } else {
                uint tap = index / channels;
                uint ch = index % channels;
                if (w.src_qk_slot && ch < 2 * keys) {
                    state[i] = source[size + history + tap * (2 * keys) + ch];
                } else {
                    state[i] = source[size + index];
                }
            }
        } else {
            uint step = (index - history) / channels;
            uint t = w.path[step];
            state[i] = factors[t * stride + index % channels];
        }
        return;
    }
    uint row = i / s.dk, head = row / s.dv;
    uint key = (head / (s.heads / s.nk)) * s.dk + i % s.dk;
    float v = w.has_src ? source[i] : 0.0f;
    for (uint j = 0; j < keep; ++j) {
        uint t = w.path[j];
        device const float *k = factors + t * stride + channels;
        v = delta_next(k[keys + head], v, k[key], k[keys + s.heads + row]);
    }
    state[i] = v;
}

// Generic tree-causal DeltaNet conv + update fallbacks for non-128 test fixtures.
kernel void delta_conv_tree(constant AttentionShape &s [[buffer(0)]],
                            device float *state [[buffer(1)]],
                            device const float *source [[buffer(12)]],
                            device float *factors [[buffer(13)]],
                            device const float *weights [[buffer(2)]],
                            device float *qkv [[buffer(3)]],
                            device const uint *stop [[buffer(9)]],
                            constant AttentionWindow &window [[buffer(10)]],
                            device atomic_uint *invalid [[buffer(11)]],
                            constant TreeMeta &tree [[buffer(14)]],
                            uint i [[thread_position_in_grid]]) {
    if (*stop) return;
    uint qk_ch = 2 * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    bool is_qk = (s.conv > 1) && (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * s.dv * s.dk + (s.conv > 1 ? i : 0));
    uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
    device const float *previous = (window.separate ? source : state) + r_off;
    device const float *cw = weights + i * s.conv;
    float prev_taps[8];
    for (uint j = 0; j + 1 < s.conv; ++j) prev_taps[j] = previous[j * r_stride];
    float raw_x[16];
    for (uint t = 0; t < window.span; ++t) {
        float x = qkv[t * channels + i];
        raw_x[t] = x;
        if (window.record) factors[t * delta_stride(s) + i] = x;
        if (!isfinite(x)) attention_error(invalid, window.first + t);
    }
    for (uint t = 0; t < window.span; ++t) {
        float sum = 0.0f;
        int cur = int(t);
        int hist_rem = int(s.conv) - 1;
        for (int j = int(s.conv) - 1; j >= 0; --j) {
            float tap;
            if (cur >= 0) {
                tap = raw_x[cur];
                cur = int(tree.parent[cur]);
            } else {
                --hist_rem;
                tap = (hist_rem >= 0) ? prev_taps[hist_rem] : 0.0f;
            }
            sum += tap * cw[j];
        }
        qkv[t * channels + i] = sum * logistic(sum);
    }
}

kernel void delta_update_tree(constant AttentionShape &s [[buffer(0)]],
                              device float *state [[buffer(1)]],
                              device const float *source [[buffer(12)]],
                              device float *factors [[buffer(13)]],
                              device float *qkv [[buffer(3)]],
                              device const float *beta [[buffer(5)]], device const float *decay [[buffer(6)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              constant TreeMeta &tree [[buffer(14)]],
                              uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = i / 32;
    uint h = row / s.dv;
    uint dk = s.dk;
    uint channels = 2 * s.nk * dk + s.heads * s.dv;
    uint stride = delta_stride(s);
    device const float *previous = window.separate ? source : state;
    uint words = dk % 32 == 0 ? dk / 32 : (dk + 31 - lane) / 32;
    float base_st[8];
    for (uint w = 0; w < words; ++w) base_st[w] = previous[row * dk + 32 * w + lane];
    float v_orig[16];
    for (uint t = 0; t < window.span; ++t) v_orig[t] = qkv[t * channels + 2 * s.nk * dk + row];
    for (uint b = 0; b < tree.n_branches; ++b) {
        float local[8];
        for (uint w = 0; w < words; ++w) local[w] = base_st[w];
        uint blen = tree.branch_len[b];
        uint bfork = tree.branch_fork[b];
        for (uint d = 0; d < blen; ++d) {
            uint t = tree.branch_nodes[b][d];
            device const float *qt = qkv + t * channels + (h / (s.heads / s.nk)) * dk;
            device const float *kt = qt + s.nk * dk;
            uint head = t * s.heads + h;
            float dotv = 0.0f;
            for (uint w = 0; w < words; ++w) dotv += local[w] * kt[32 * w + lane];
            float delta = (v_orig[t] - decay[head] * simd_sum(dotv)) * beta[head];
            if (d >= bfork && window.record && lane == 0) {
                factors[(t + 1) * stride - s.heads * s.dv + row] = delta;
            }
            float res = 0.0f;
            for (uint w = 0; w < words; ++w) {
                float nxt = delta_next(decay[head], local[w], kt[32 * w + lane], delta);
                local[w] = nxt;
                if (d >= bfork) res += nxt * qt[32 * w + lane];
            }
            if (d >= bfork) {
                float y = simd_sum(res);
                if (lane == 0) qkv[t * channels + 2 * s.nk * dk + row] = y;
            }
        }
    }
}

kernel void delta_gate(constant AttentionShape &s [[buffer(0)]],
                       device const float *weights [[buffer(2)]],
                       device const float *qkv [[buffer(3)]], device const float *z [[buffer(4)]],
                       device float *out [[buffer(7)]],
                       constant AttentionWindow &window [[buffer(10)]],
                       device atomic_uint *invalid [[buffer(11)]],
                       uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    qkv += pos.y * (2 * s.nk * s.dk + s.heads * s.dv);
    z += pos.y * s.heads * s.dv;
    out += pos.y * s.heads * s.dv;
    device const float *v = qkv + 2 * s.nk * s.dk + h * s.dv;
    device const float *norm = weights + (2 * s.nk * s.dk + s.heads * s.dv) * s.conv + 2 * s.heads;
    float sum = 0;
    for (uint i = lane; i < s.dv; i += 32) sum += v[i] * v[i];
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32) {
        uint j = h * s.dv + i;
        if (!isfinite(z[j])) attention_error(invalid, window.first + pos.y);
        float g = logistic(z[j]);
        out[j] = v[i] * (scale * norm[i]) * (s.gate ? g : z[j] * g);
    }
}

// Fused DeltaConv + DeltaPrepare for conv == 4, dk == 128, dv == 128.
// Grid = (2 * nk + heads) threadgroups of 128 threads (1 channel per thread).
// Q/K groups convolve in registers, then L2-normalize in SRAM using exact 32-lane order.
// V groups convolve directly; the first V group also computes per-head decay/beta.
// Eliminates 30 full-GPU barriers and Q/K DRAM round-trips per pass.
kernel void delta_conv_prepare(constant AttentionShape &s [[buffer(0)]],
                               device float *state [[buffer(1)]],
                               device const float *source [[buffer(12)]],
                               device float *factors [[buffer(13)]],
                               device const float *weights [[buffer(2)]],
                               device float *qkv [[buffer(3)]],
                               device float *b [[buffer(5)]],
                               device float *a [[buffer(6)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               device atomic_uint *invalid [[buffer(11)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_v[128];
    threadgroup float tg_scale;
    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint i = g * 128 + tid;
    uint stride = delta_stride(s);
    if (window.record) {
        for (uint t = 0; t < window.span; ++t) {
            factors[t * stride + i] = qkv[t * channels + i];
        }
    }
    bool is_qk = g < 2 * s.nk;
    uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
    uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
    uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
    device float *history = state + w_off;
    device const float *previous = (window.separate ? source : state) + r_off;
    device const float *cw = weights + i * 4;
    float taps[4];
    taps[0] = previous[0];
    taps[1] = previous[r_stride];
    taps[2] = previous[2 * r_stride];

    for (uint t = 0; t < window.span; ++t) {
        float x = qkv[t * channels + i];
        taps[3] = x;
        if (!isfinite(x)) attention_error(invalid, window.first + t);
        float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
        taps[0] = taps[1];
        taps[1] = taps[2];
        taps[2] = taps[3];
        float act = sum * logistic(sum);
        if (is_qk) {
            tg_v[tid] = act;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float ss = 0.0f;
                for (uint j = 0; j < 4; ++j) {
                    float v = tg_v[j * 32 + lane];
                    ss += v * v;
                }
                float sc = (g < s.nk ? rsqrt(128.0f) : 1.0f) * rsqrt(simd_sum(ss) + 1e-6f);
                if (lane == 0) tg_scale = sc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float norm_v = act * tg_scale;
            qkv[t * channels + i] = norm_v;
            if (window.record && g >= s.nk) {
                factors[t * stride + channels + (g - s.nk) * 128 + tid] = norm_v;
            }
        } else {
            qkv[t * channels + i] = act;
        }
    }
    history[0] = taps[0];
    history[w_stride] = taps[1];
    history[2 * w_stride] = taps[2];

    // Compute per-head decay a and beta b in the first V group (1 thread per head).
    if (g == 2 * s.nk && tid < s.heads) {
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[tid];
        float a_log = exp(dt[s.heads + tid]);
        for (uint t = 0; t < window.span; ++t) {
            uint hi = t * s.heads + tid;
            float av = a[hi], bv = b[hi];
            if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
            float tv = av + dt_bias;
            float ex = exp(-abs(tv)), u = 1.0f + ex;
            float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
            float dec = exp(-a_log * softplus);
            a[hi] = dec;
            if (window.record) factors[t * stride + channels + s.nk * 128 + tid] = dec;
            b[hi] = logistic(bv);
        }
    }
}

// Fused DeltaUpdate + DeltaGate for dk == 128, dv == 128, heads % 2 == 0, span <= 16.
// Coalesced float4 state/Q/K/V loads & stores (4x fewer memory transactions;
// Q/K hoisted once per token instead of reloaded per row) -> 8 KB SRAM ->
// parallel float4 RMSNorm + z-gate without a full-GPU barrier or qkv round-trip.
kernel void delta_update_gate(constant AttentionShape &s [[buffer(0)]],
                              device float *state [[buffer(1)]],
                              device const float *source [[buffer(12)]],
                              device float *factors [[buffer(13)]],
                              device const float *weights [[buffer(2)]],
                              device float *qkv [[buffer(3)]],
                              device const float *z [[buffer(4)]],
                              device const float *beta [[buffer(5)]],
                              device const float *decay [[buffer(6)]],
                              device float *out [[buffer(7)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              device atomic_uint *invalid [[buffer(11)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_v[16 * 128];
    device const float *previous = window.separate ? source : state;
    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint kv_h = h / (s.heads / s.nk);
    uint stride = delta_stride(s);

    uint passes = 32 / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        device const float *qkv_t = qkv;
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = reinterpret_cast<device const float4 *>(qkv_t + kv_h * 128)[lane];
            float4 kv = reinterpret_cast<device const float4 *>(qkv_t + (s.nk + kv_h) * 128)[lane];
            float4 vals = *reinterpret_cast<device const float4 *>(qkv_t + 2 * s.nk * 128 + row);
            uint head = t * s.heads + h;
            float dec = decay[head];
            float bet = beta[head];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
            qkv_t += channels;
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel across tokens: SIMD group sg handles token t = sg (for sg < window.span).
    if (sg < window.span) {
        uint t = sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * s.conv + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + h * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Fully fused single-kernel DeltaNet (Conv + Prepare + State Update + RMSNorm + Z-Gate)
// for conv == 4, dk == 128, dv == 128, heads == 2 * nk, span <= 8.
// 1 threadgroup (1024 threads = 32 SIMDs) per KV head processes Q[kv_h], K[kv_h],
// V[2*kv_h], V[2*kv_h+1], and both value heads' recurrent states completely in SRAM:
// race-free for in-place and separate states, exact factor logging, eliminates 30
// full-GPU barriers and staging round-trips per pass.
kernel void delta_all_pair(constant AttentionShape &s [[buffer(0)]],
                           device float *state [[buffer(1)]],
                           device const float *source [[buffer(12)]],
                           device float *factors [[buffer(13)]],
                           device const float *weights [[buffer(2)]],
                           device const float *qkv [[buffer(3)]],
                           device const float *z [[buffer(4)]],
                           device const float *b [[buffer(5)]],
                           device const float *a [[buffer(6)]],
                           device float *out [[buffer(7)]],
                           device const uint *stop [[buffer(9)]],
                           constant AttentionWindow &window [[buffer(10)]],
                           device atomic_uint *invalid [[buffer(11)]],
                           uint kv_h [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[8 * 128];
    threadgroup float tg_k[8 * 128];
    threadgroup float tg_v0[8 * 128];
    threadgroup float tg_v1[8 * 128];
    threadgroup float tg_dec[16];
    threadgroup float tg_bet[16];

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint h0 = kv_h * 2;
    uint h1 = h0 + 1;
    device const float *previous = window.separate ? source : state;

    // Phase 1: 512 threads convolve Q[kv_h], K[kv_h], V[h0], V[h1] across all span tokens
    // and update their conv history rings; 2*span threads compute decay/beta for h0, h1.
    if (tid < 512) {
        uint kind = tid >> 7; // 0=Q, 1=K, 2=V0, 3=V1
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
               : (kind == 2) ? (2 * s.nk * 128 + h0 * 128 + ch)
                             : (2 * s.nk * 128 + h1 * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float taps[4];
        taps[0] = prev_h[0];
        taps[1] = prev_h[r_stride];
        taps[2] = prev_h[2 * r_stride];
        threadgroup float *dst = (kind == 0) ? tg_q
                               : (kind == 1) ? tg_k
                               : (kind == 2) ? tg_v0 : tg_v1;
        for (uint t = 0; t < window.span; ++t) {
            float x = qkv[t * channels + i];
            if (window.record) factors[t * stride + i] = x;
            taps[3] = x;
            if (!isfinite(x)) attention_error(invalid, window.first + t);
            float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
            taps[0] = taps[1];
            taps[1] = taps[2];
            taps[2] = taps[3];
            dst[t * 128 + ch] = sum * logistic(sum);
        }
        history[0] = taps[0];
        history[w_stride] = taps[1];
        history[2 * w_stride] = taps[2];
    } else if (tid < 512 + 2 * window.span) {
        uint idx = tid - 512;
        uint which = idx / window.span;
        uint t = idx % window.span;
        uint hh = h0 + which;
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[hh];
        float a_log = exp(dt[s.heads + hh]);
        uint hi = t * s.heads + hh;
        float av = a[hi], bv = b[hi];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[t * stride + channels + s.nk * 128 + hh] = dec;
        tg_dec[which * 8 + t] = dec;
        tg_bet[which * 8 + t] = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: L2-normalize Q (SIMDs 0..span-1) and K (SIMDs 8..8+span-1) in parallel
    // using the exact 32-lane order of delta_conv_prepare.
    if (sg < window.span) {
        uint t = sg;
        threadgroup float *qt = tg_q + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = qt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) qt[j * 32 + lane] *= sc;
    } else if (sg >= 8 && sg < 8 + window.span) {
        uint t = sg - 8;
        threadgroup float *kt = tg_k + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = kt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = t * stride + channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = kt[j * 32 + lane] * sc;
            kt[j * 32 + lane] = kv;
            if (window.record) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Recurrent state update — SIMDs 0..15 update h0, SIMDs 16..31 update h1
    // (2 passes x 4 rows = 8 rows per SIMD = 128 rows per head).
    uint which = sg >> 4;
    uint local_sg = sg & 15u;
    uint hh = h0 + which;
    threadgroup float *tg_v = which ? tg_v1 : tg_v0;
    threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
    for (uint pass = 0; pass < 2; ++pass) {
        uint local_row = (local_sg * 2 + pass) * 4;
        uint row = hh * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = q4[t * 32 + lane];
            float4 kv = k4[t * 32 + lane];
            float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128 + local_row);
            float dec = tg_dec[which * 8 + t];
            float bet = tg_bet[which * 8 + t];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: RMSNorm + z-gate — SIMDs 0..span-1 finish h0, SIMDs 16..16+span-1 finish h1.
    if (local_sg < window.span) {
        uint t = local_sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + hh * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + hh * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Generalized single-kernel DeltaNet across all value heads (1 TG = 512 threads = 16 SIMDs
// per value head, supporting any heads % nk == 0). Used when source != state (verification)
// so read-only Q/K history is race-free while doubling active GPU cores (e.g. 16 -> 32 on M5 Max).
kernel void delta_all_head(constant AttentionShape &s [[buffer(0)]],
                           device float *state [[buffer(1)]],
                           device const float *source [[buffer(12)]],
                           device float *factors [[buffer(13)]],
                           device const float *weights [[buffer(2)]],
                           device const float *qkv [[buffer(3)]],
                           device const float *z [[buffer(4)]],
                           device const float *b [[buffer(5)]],
                           device const float *a [[buffer(6)]],
                           device float *out [[buffer(7)]],
                           device const uint *stop [[buffer(9)]],
                           constant AttentionWindow &window [[buffer(10)]],
                           device atomic_uint *invalid [[buffer(11)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[8 * 128];
    threadgroup float tg_k[8 * 128];
    threadgroup float tg_v[8 * 128];
    threadgroup float tg_dec[8];
    threadgroup float tg_bet[8];

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;
    device const float *previous = window.separate ? source : state;

    if (tid < 384) {
        uint kind = tid >> 7; // 0=Q, 1=K, 2=V[h]
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float taps[4];
        taps[0] = prev_h[0];
        taps[1] = prev_h[r_stride];
        taps[2] = prev_h[2 * r_stride];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        bool write_hist = (kind == 2) || is_leader;
        for (uint t = 0; t < window.span; ++t) {
            float x = qkv[t * channels + i];
            if (window.record && write_hist) factors[t * stride + i] = x;
            taps[3] = x;
            if (!isfinite(x)) attention_error(invalid, window.first + t);
            float sum = taps[0] * cw[0] + taps[1] * cw[1] + taps[2] * cw[2] + taps[3] * cw[3];
            taps[0] = taps[1];
            taps[1] = taps[2];
            taps[2] = taps[3];
            dst[t * 128 + ch] = sum * logistic(sum);
        }
        if (write_hist) {
            history[0] = taps[0];
            history[w_stride] = taps[1];
            history[2 * w_stride] = taps[2];
        }
    } else if (tid < 384 + window.span) {
        uint t = tid - 384;
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        uint hi = t * s.heads + h;
        float av = a[hi], bv = b[hi];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[t * stride + channels + s.nk * 128 + h] = dec;
        tg_dec[t] = dec;
        tg_bet[t] = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        threadgroup float *qt = tg_q + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = qt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) qt[j * 32 + lane] *= sc;
    } else if (sg >= 8 && sg < 8 + window.span) {
        uint t = sg - 8;
        threadgroup float *kt = tg_k + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v = kt[j * 32 + lane];
            ss += v * v;
        }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = t * stride + channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = kt[j * 32 + lane] * sc;
            kt[j * 32 + lane] = kv;
            if (window.record && is_leader) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = prev4[r * 32 + lane];
        for (uint t = 0; t < window.span; ++t) {
            float4 qv = q4[t * 32 + lane];
            float4 kv = k4[t * 32 + lane];
            float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128 + local_row);
            float dec = tg_dec[t];
            float bet = tg_bet[t];
            float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
            float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
            float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
            float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
            if (window.record && lane == 0) {
                uint first = (t + 1) * stride - s.heads * 128 + row;
                factors[first + 0] = delta0;
                factors[first + 1] = delta1;
                factors[first + 2] = delta2;
                factors[first + 3] = delta3;
            }
            local[0] = dec * local[0] + kv * delta0;
            local[1] = dec * local[1] + kv * delta1;
            local[2] = dec * local[2] + kv * delta2;
            local[3] = dec * local[3] + kv * delta3;
            float y0 = simd_sum(dot(local[0], qv));
            float y1 = simd_sum(dot(local[1], qv));
            float y2 = simd_sum(dot(local[2], qv));
            float y3 = simd_sum(dot(local[3], qv));
            if (lane == 0) {
                tg_v[t * 128 + local_row + 0] = y0;
                tg_v[t * 128 + local_row + 1] = y1;
                tg_v[t * 128 + local_row + 2] = y2;
                tg_v[t * 128 + local_row + 3] = y3;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) memory4[r * 32 + lane] = local[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + h * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Low-SRAM (1.5 KB vs 12 KB) single-token specialization of delta_all_head for
// conv == 4, dk == 128, dv == 128, span == 1 across all value heads (1 TG = 512
// threads per value head, race-free in-place via 2-slot Q/K conv ping-pong).
kernel void delta_all_head_1(constant AttentionShape &s [[buffer(0)]],
                             device float *state [[buffer(1)]],
                             device const float *source [[buffer(12)]],
                             device float *factors [[buffer(13)]],
                             device const float *weights [[buffer(2)]],
                             device const float *qkv [[buffer(3)]],
                             device const float *z [[buffer(4)]],
                             device const float *b [[buffer(5)]],
                             device const float *a [[buffer(6)]],
                             device float *out [[buffer(7)]],
                             device const uint *stop [[buffer(9)]],
                             constant AttentionWindow &window [[buffer(10)]],
                             device atomic_uint *invalid [[buffer(11)]],
                             uint h [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_v[128];
    threadgroup float tg_dec;
    threadgroup float tg_bet;

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;
    device const float *previous = window.separate ? source : state;

    if (tid < 384) {
        uint kind = tid >> 7;
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint w_off = is_qk ? qk_hist_offset(s, window.qk_write, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        uint w_stride = is_qk ? qk_hist_stride(s, window.qk_write) : channels;
        device float *history = state + w_off;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float t0 = prev_h[0], t1 = prev_h[r_stride], t2 = prev_h[2 * r_stride];
        float x = qkv[i];
        bool write_hist = (kind == 2) || is_leader;
        if (window.record && write_hist) factors[i] = x;
        if (!isfinite(x)) attention_error(invalid, window.first);
        float sum = t0 * cw[0] + t1 * cw[1] + t2 * cw[2] + x * cw[3];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        dst[ch] = sum * logistic(sum);
        if (write_hist) {
            history[0] = t1;
            history[w_stride] = t2;
            history[2 * w_stride] = x;
        }
    } else if (tid == 384) {
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        float av = a[h], bv = b[h];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[channels + s.nk * 128 + h] = dec;
        tg_dec = dec;
        tg_bet = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_q[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) tg_q[j * 32 + lane] *= sc;
    } else if (sg == 1) {
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = tg_k[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(simd_sum(ss) + 1e-6f);
        uint fbase = channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = tg_k[j * 32 + lane] * sc;
            tg_k[j * 32 + lane] = kv;
            if (window.record && is_leader) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = reinterpret_cast<threadgroup const float4 *>(tg_q)[lane];
    float4 kv = reinterpret_cast<threadgroup const float4 *>(tg_k)[lane];
    float dec = tg_dec, bet = tg_bet;
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device float4 *memory4 = reinterpret_cast<device float4 *>(state + row * 128);
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 local0 = prev4[lane];
        float4 local1 = prev4[32 + lane];
        float4 local2 = prev4[64 + lane];
        float4 local3 = prev4[96 + lane];
        float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + local_row);
        float delta0 = (vals.x - dec * simd_sum(dot(local0, kv))) * bet;
        float delta1 = (vals.y - dec * simd_sum(dot(local1, kv))) * bet;
        float delta2 = (vals.z - dec * simd_sum(dot(local2, kv))) * bet;
        float delta3 = (vals.w - dec * simd_sum(dot(local3, kv))) * bet;
        if (window.record && lane == 0) {
            uint first = stride - s.heads * 128 + row;
            factors[first + 0] = delta0;
            factors[first + 1] = delta1;
            factors[first + 2] = delta2;
            factors[first + 3] = delta3;
        }
        local0 = dec * local0 + kv * delta0;
        local1 = dec * local1 + kv * delta1;
        local2 = dec * local2 + kv * delta2;
        local3 = dec * local3 + kv * delta3;
        memory4[lane] = local0;
        memory4[32 + lane] = local1;
        memory4[64 + lane] = local2;
        memory4[96 + lane] = local3;
        float y0 = simd_sum(dot(local0, qv));
        float y1 = simd_sum(dot(local1, qv));
        float y2 = simd_sum(dot(local2, qv));
        float y3 = simd_sum(dot(local3, qv));
        if (lane == 0) {
            tg_v[local_row + 0] = y0;
            tg_v[local_row + 1] = y1;
            tg_v[local_row + 2] = y2;
            tg_v[local_row + 3] = y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + h * 128);
        float4 vv = reinterpret_cast<threadgroup const float4 *>(tg_v)[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        ot4[lane] = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
    }
}

// Fast single-kernel speculative-tree DeltaNet (conv == 4, dk == 128, dv == 128, span <= 16).
// Zero extra Delta state memory: holds base_state in registers across branches, replays short
// shared prefixes in registers, records exact per-node factors for async delta_repair, and
// stages pre-norm outputs in `out` before in-place RMSNorm + z-gate.
kernel void delta_all_head_tree(constant AttentionShape &s [[buffer(0)]],
                                device float *state [[buffer(1)]],
                                device const float *source [[buffer(12)]],
                                device float *factors [[buffer(13)]],
                                device const float *weights [[buffer(2)]],
                                device const float *qkv [[buffer(3)]],
                                device const float *z [[buffer(4)]],
                                device const float *b [[buffer(5)]],
                                device const float *a [[buffer(6)]],
                                device float *out [[buffer(7)]],
                                device const uint *stop [[buffer(9)]],
                                constant AttentionWindow &window [[buffer(10)]],
                                device atomic_uint *invalid [[buffer(11)]],
                                constant TreeMeta &tree [[buffer(14)]],
                                device half *out_h [[buffer(15)]],
                                device float *out_xsum [[buffer(16)]],
                                constant uint &write_h [[buffer(17)]],
                                uint h [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint n_sg [[simdgroups_per_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[16 * 128];
    threadgroup float tg_k[16 * 128];
    threadgroup float tg_v[16 * 128];
    threadgroup float tg_dec[16];
    threadgroup float tg_bet[16];

    uint channels = 2 * s.nk * 128 + s.heads * 128;
    uint stride = delta_stride(s);
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    bool is_leader = (h % ratio) == 0;
    device const float *previous = window.separate ? source : state;

    if (tid < 384) {
        uint kind = tid >> 7;
        uint ch = tid & 127u;
        uint i = (kind == 0) ? (kv_h * 128 + ch)
               : (kind == 1) ? ((s.nk + kv_h) * 128 + ch)
                             : (2 * s.nk * 128 + h * 128 + ch);
        bool is_qk = (kind < 2);
        uint r_off = is_qk ? qk_hist_offset(s, window.qk_read, i) : (s.heads * 128 * 128 + i);
        uint r_stride = is_qk ? qk_hist_stride(s, window.qk_read) : channels;
        device const float *prev_h = previous + r_off;
        device const float *cw = weights + i * 4;
        float prev0 = prev_h[0], prev1 = prev_h[r_stride], prev2 = prev_h[2 * r_stride];
        threadgroup float *dst = (kind == 0) ? tg_q : (kind == 1) ? tg_k : tg_v;
        bool write_hist = (kind == 2) || is_leader;
        float raw_x[16];
        for (uint t = 0; t < window.span; ++t) {
            float x = qkv[t * channels + i];
            raw_x[t] = x;
            if (window.record && write_hist) factors[t * stride + i] = x;
            if (!isfinite(x)) attention_error(invalid, window.first + t);
            int p1 = int(tree.parent[t]);
            int p2 = (p1 >= 0) ? int(tree.parent[p1]) : -1;
            int p3 = (p2 >= 0) ? int(tree.parent[p2]) : -1;
            float t2 = (p1 >= 0) ? raw_x[p1] : prev2;
            float t1 = (p2 >= 0) ? raw_x[p2] : ((p1 >= 0) ? prev2 : prev1);
            float t0 = (p3 >= 0) ? raw_x[p3] : ((p2 >= 0) ? prev2 : ((p1 >= 0) ? prev1 : prev0));
            float sum = t0 * cw[0] + t1 * cw[1] + t2 * cw[2] + x * cw[3];
            dst[t * 128 + ch] = sum * logistic(sum);
        }
    } else if (tid < 384 + window.span) {
        uint t = tid - 384;
        device const float *dt = weights + channels * 4;
        float dt_bias = dt[h];
        float a_log = exp(dt[s.heads + h]);
        uint hi = t * s.heads + h;
        float av = a[hi], bv = b[hi];
        if (!isfinite(av) || !isfinite(bv)) attention_error(invalid, window.first + t);
        float tv = av + dt_bias;
        float ex = exp(-abs(tv)), u = 1.0f + ex;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? ex : log(u) * (ex / (u - 1.0f)));
        float dec = exp(-a_log * softplus);
        if (window.record) factors[t * stride + channels + s.nk * 128 + h] = dec;
        tg_dec[t] = dec;
        tg_bet[t] = logistic(bv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        threadgroup float *qt = tg_q + t * 128;
        float ss = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = qt[j * 32 + lane]; ss += v * v; }
        float sc = rsqrt(128.0f) * rsqrt(simd_sum(ss) + 1e-6f);
        for (uint j = 0; j < 4; ++j) qt[j * 32 + lane] *= sc;

        threadgroup float *kt = tg_k + t * 128;
        float sk = 0.0f;
        for (uint j = 0; j < 4; ++j) { float v = kt[j * 32 + lane]; sk += v * v; }
        float sck = rsqrt(simd_sum(sk) + 1e-6f);
        uint fbase = t * stride + channels + kv_h * 128;
        for (uint j = 0; j < 4; ++j) {
            float kv = kt[j * 32 + lane] * sck;
            kt[j * 32 + lane] = kv;
            if (window.record && is_leader) factors[fbase + j * 32 + lane] = kv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
    uint passes = 32u / n_sg;
    for (uint pass = 0; pass < passes; ++pass) {
        uint local_row = (sg * passes + pass) * 4;
        uint row = h * 128 + local_row;
        device const float4 *prev4 = reinterpret_cast<device const float4 *>(previous + row * 128);
        float4 base_st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) base_st[r] = prev4[r * 32 + lane];
        float my_y0 = 0.0f, my_y1 = 0.0f, my_y2 = 0.0f, my_y3 = 0.0f;
        // Hoist root node 0 once outside all branches so root state update executes 1x instead of n_branches times.
        {
            float4 kv0 = k4[lane];
            float4 vals0 = *reinterpret_cast<threadgroup const float4 *>(tg_v + local_row);
            float dec0 = tg_dec[0], bet0 = tg_bet[0];
            float d0 = (vals0.x - dec0 * simd_sum(dot(base_st[0], kv0))) * bet0;
            float d1 = (vals0.y - dec0 * simd_sum(dot(base_st[1], kv0))) * bet0;
            float d2 = (vals0.z - dec0 * simd_sum(dot(base_st[2], kv0))) * bet0;
            float d3 = (vals0.w - dec0 * simd_sum(dot(base_st[3], kv0))) * bet0;
            base_st[0] = dec0 * base_st[0] + kv0 * d0;
            base_st[1] = dec0 * base_st[1] + kv0 * d1;
            base_st[2] = dec0 * base_st[2] + kv0 * d2;
            base_st[3] = dec0 * base_st[3] + kv0 * d3;
            if (window.record && lane == 0) {
                uint first = stride - s.heads * 128 + row;
                factors[first + 0] = d0; factors[first + 1] = d1;
                factors[first + 2] = d2; factors[first + 3] = d3;
            }
            float4 qv0 = q4[lane];
            float y0 = simd_sum(dot(base_st[0], qv0));
            float y1 = simd_sum(dot(base_st[1], qv0));
            float y2 = simd_sum(dot(base_st[2], qv0));
            float y3 = simd_sum(dot(base_st[3], qv0));
            if (lane == 0u) { my_y0 = y0; my_y1 = y1; my_y2 = y2; my_y3 = y3; }
        }
        for (uint br = 0; br < tree.n_branches; ++br) {
            float4 local[4] = { base_st[0], base_st[1], base_st[2], base_st[3] };
            uint blen = tree.branch_len[br];
            uint bfork = tree.branch_fork[br];
            for (uint d = 1; d < blen; ++d) {
                uint t = tree.branch_nodes[br][d];
                float4 kv = k4[t * 32 + lane];
                float4 vals = *reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128 + local_row);
                float dec = tg_dec[t];
                float bet = tg_bet[t];
                float delta0 = (vals.x - dec * simd_sum(dot(local[0], kv))) * bet;
                float delta1 = (vals.y - dec * simd_sum(dot(local[1], kv))) * bet;
                float delta2 = (vals.z - dec * simd_sum(dot(local[2], kv))) * bet;
                float delta3 = (vals.w - dec * simd_sum(dot(local[3], kv))) * bet;
                local[0] = dec * local[0] + kv * delta0;
                local[1] = dec * local[1] + kv * delta1;
                local[2] = dec * local[2] + kv * delta2;
                local[3] = dec * local[3] + kv * delta3;
                if (d >= bfork) {
                    if (window.record && lane == 0) {
                        uint first = (t + 1) * stride - s.heads * 128 + row;
                        factors[first + 0] = delta0;
                        factors[first + 1] = delta1;
                        factors[first + 2] = delta2;
                        factors[first + 3] = delta3;
                    }
                    float4 qv = q4[t * 32 + lane];
                    float y0 = simd_sum(dot(local[0], qv));
                    float y1 = simd_sum(dot(local[1], qv));
                    float y2 = simd_sum(dot(local[2], qv));
                    float y3 = simd_sum(dot(local[3], qv));
                    if (lane == t) { my_y0 = y0; my_y1 = y1; my_y2 = y2; my_y3 = y3; }
                }
            }
        }
        if (lane < window.span) {
            threadgroup float *vt = tg_v + lane * 128 + local_row;
            vt[0] = my_y0; vt[1] = my_y1; vt[2] = my_y2; vt[3] = my_y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < window.span) {
        uint t = sg;
        device const float4 *norm4 = reinterpret_cast<device const float4 *>(weights + channels * 4 + 2 * s.heads);
        device const float4 *zt4 = reinterpret_cast<device const float4 *>(z + t * s.heads * 128 + h * 128);
        device float4 *ot4 = reinterpret_cast<device float4 *>(out + t * s.heads * 128 + h * 128);
        threadgroup const float4 *vt4 = reinterpret_cast<threadgroup const float4 *>(tg_v + t * 128);
        float4 vv = vt4[lane];
        float ss = (vv.x * vv.x + vv.y * vv.y) + (vv.z * vv.z + vv.w * vv.w);
        float scale = rsqrt(simd_sum(ss) / 128.0f + s.eps);
        float4 zv = zt4[lane];
        if (!isfinite(zv.x) || !isfinite(zv.y) || !isfinite(zv.z) || !isfinite(zv.w)) {
            attention_error(invalid, window.first + t);
        }
        float4 g = float4(logistic(zv.x), logistic(zv.y), logistic(zv.z), logistic(zv.w));
        float4 yv = vv * (scale * norm4[lane]) * (s.gate ? g : zv * g);
        ot4[lane] = yv;
        if (write_h) {
            reinterpret_cast<device half4 *>(out_h + ulong(t) * s.heads * 128u + h * 128u)[lane] = half4(yv);
            float ps = (yv.x + yv.y) + (yv.z + yv.w);
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            if ((lane & 15u) == 0u) out_xsum[ulong(t) * (s.heads * 2u) + h * 2u + (lane >> 4)] = ps;
        }
    }
}

// Packed per-token INT8 KV layout (s.gate == 3):
// [ K_int8 (nk * dk B) | V_int8 (nk * dk B) | K_scale_f16 (nk * 2 B) | V_scale_f16 (nk * 2 B) | pad to 16B ]
inline ulong gqa_kv_i8_stride(uint nk, uint dk) {
    return ((ulong(2u * nk * dk) + ulong(4u * nk)) + 15ul) & ~15ul;
}

inline void gqa_kv_i8_store_head(device float *kv, uint nk, uint dk, uint time, uint kh,
                                 threadgroup const float *tg_k, device const float *v_src, uint lane) {
    float kmax = 0.0f, vmax = 0.0f;
    for (uint i = lane; i < dk; i += 32u) {
        kmax = max(kmax, fabs(tg_k[i]));
        vmax = max(vmax, fabs(v_src[i]));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
    float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
    float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
    device uchar *kvu = reinterpret_cast<device uchar *>(kv);
    ulong tbase = ulong(time) * gqa_kv_i8_stride(nk, dk);
    device char *kd = reinterpret_cast<device char *>(kvu + tbase + ulong(kh) * dk);
    device char *vd = reinterpret_cast<device char *>(kvu + tbase + ulong(nk + kh) * dk);
    if (lane == 0u) {
        device half *sc = reinterpret_cast<device half *>(kvu + tbase + ulong(2u * nk * dk));
        sc[kh] = half(ks);
        sc[nk + kh] = half(vs);
    }
    for (uint i = lane; i < dk; i += 32u) {
        kd[i] = char(rint(clamp(tg_k[i] * iks, -127.0f, 127.0f)));
        vd[i] = char(rint(clamp(v_src[i] * ivs, -127.0f, 127.0f)));
    }
}

// Q is packed [head, query | gate]. KV is stored as [position, K | V] (FP32 if s.gate == 1, FP16 if s.gate == 2, INT8 if s.gate == 3).
kernel void gqa_prepare(constant AttentionShape &s [[buffer(0)]], device float *kv [[buffer(1)]],
                        device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                        device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                        device const uint *stop [[buffer(9)]],
                        constant AttentionWindow &window [[buffer(10)]],
                        device atomic_uint *invalid [[buffer(11)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    threadgroup float tg_k[256];
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = query ? q + start : kv + kv_off;
    device half *dst_h = reinterpret_cast<device half *>(kv) + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first + pos.y);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    float rope_time = float(int(time) + s.rope_delta);
    // Each lane reads both members of a rotary pair before overwriting either.
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i+pairs] * (scale * (w[i+pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (!query && kv_int8) {
            tg_k[i] = r0;
            tg_k[i+pairs] = r1;
        } else if (!query && kv_fp16) {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        } else {
            dst[i] = r0;
            dst[i+pairs] = r1;
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (!query && kv_int8) tg_k[i] = rv;
        else if (!query && kv_fp16) dst_h[i] = half(rv);
        else dst[i] = rv;
    }
    if (!query) {
        if (kv_int8) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            gqa_kv_i8_store_head(kv, s.nk, s.dk, time, h - s.heads, tg_k, v + start, lane);
        } else if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) dst[width+i] = v[start+i];
        }
    }
}

kernel void gqa_prepare_tree(constant AttentionShape &s [[buffer(0)]], device float *kv [[buffer(1)]],
                             device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                             device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                             device const uint *stop [[buffer(9)]],
                             constant AttentionWindow &window [[buffer(10)]],
                             device atomic_uint *invalid [[buffer(11)]],
                             constant TreeMeta &tree [[buffer(12)]],
                             uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    threadgroup float tg_k[256];
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = query ? q + start : kv + kv_off;
    device half *dst_h = reinterpret_cast<device half *>(kv) + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first + pos.y);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    float rope_time = float(int(s.pos + uint(tree.depth[pos.y])) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i+pairs] * (scale * (w[i+pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (!query && kv_int8) {
            tg_k[i] = r0;
            tg_k[i+pairs] = r1;
        } else if (!query && kv_fp16) {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        } else {
            dst[i] = r0;
            dst[i+pairs] = r1;
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (!query && kv_int8) tg_k[i] = rv;
        else if (!query && kv_fp16) dst_h[i] = half(rv);
        else dst[i] = rv;
    }
    if (!query) {
        if (kv_int8) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            gqa_kv_i8_store_head(kv, s.nk, s.dk, time, h - s.heads, tg_k, v + start, lane);
        } else if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) dst[width+i] = v[start+i];
        }
    }
}

kernel void gqa_prepare_mrope(constant AttentionShape &s [[buffer(0)]], device float *kv [[buffer(1)]],
                              device const float *norm [[buffer(2)]], device float *q [[buffer(3)]],
                              device const float *k [[buffer(4)]], device const float *v [[buffer(5)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              device atomic_uint *invalid [[buffer(11)]],
                              device const uint *mrope_pos [[buffer(12)]],
                              constant MropeParams &mp [[buffer(13)]],
                              uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    threadgroup float tg_k[256];
    uint h = pos.x, time = s.pos + pos.y;
    bool query = h < s.heads;
    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    uint start = query ? h * 2 * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += pos.y * 2 * s.heads * s.dk;
    k += pos.y * width;
    v += pos.y * width;
    device const float *src = query ? q + start : k + start;
    ulong kv_off = (ulong)2 * width * time + start;
    device float *dst = query ? q + start : kv + kv_off;
    device half *dst_h = reinterpret_cast<device half *>(kv) + kv_off;
    device const float *w = norm + (query ? 0 : s.dk);
    float sum = 0;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first + pos.y);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    uint pairs = s.rotary / 2;
    device const uint *mp3 = mrope_pos + ulong(pos.y) * 3u;
    for (uint i = lane; i < pairs; i += 32) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i+pairs] * (scale * (w[i+pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (!query && kv_int8) {
            tg_k[i] = r0;
            tg_k[i+pairs] = r1;
        } else if (!query && kv_fp16) {
            dst_h[i] = half(r0);
            dst_h[i+pairs] = half(r1);
        } else {
            dst[i] = r0;
            dst[i+pairs] = r1;
        }
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (!query && kv_int8) tg_k[i] = rv;
        else if (!query && kv_fp16) dst_h[i] = half(rv);
        else dst[i] = rv;
    }
    if (!query) {
        if (kv_int8) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            gqa_kv_i8_store_head(kv, s.nk, s.dk, time, h - s.heads, tg_k, v + start, lane);
        } else if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) dst_h[width+i] = half(v[start+i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) dst[width+i] = v[start+i];
        }
    }
}

kernel void gqa_scores(constant AttentionShape &s [[buffer(0)]], device const float *kv [[buffer(1)]],
                       device const float *q [[buffer(3)]], device float *scores [[buffer(8)]],
                       device const uint *stop [[buffer(9)]],
                       uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint length = s.pos + pos.y + 1, row = pos.x;
    if (row >= s.heads * length) return;
    q += ulong(pos.y) * 2 * s.heads * s.dk;
    scores += ulong(pos.y) * s.heads * length;
    uint h = row / length, time = row % length;
    ulong base = (2ul * time * s.nk + h / (s.heads / s.nk)) * s.dk;
    float sum = 0;
    if (s.gate == 2u) {
        device const half *kvh = reinterpret_cast<device const half *>(kv);
        for (uint i = lane; i < s.dk; i += 32) sum += q[ulong(2 * h) * s.dk + i] * float(kvh[base + i]);
    } else {
        for (uint i = lane; i < s.dk; i += 32) sum += q[ulong(2 * h) * s.dk + i] * kv[base + i];
    }
    float score = simd_sum(sum) * rsqrt(float(s.dk));
    if (lane == 0) scores[row] = score;
}

kernel void gqa_softmax(constant AttentionShape &s [[buffer(0)]], device float *scores [[buffer(8)]],
                        device const uint *stop [[buffer(9)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint length = s.pos + pos.y + 1;
    device float *p = scores + (ulong(pos.y) * s.heads + pos.x) * length;
    float m = -INFINITY;
    for (uint t = lane; t < length; t += 32) m = max(m, p[t]);
    m = simd_max(m);
    float sum = 0;
    for (uint t = lane; t < length; t += 32) {
        float a = exp(p[t] - m);
        p[t] = a;
        sum += a;
    }
    sum = simd_sum(sum);
    for (uint t = lane; t < length; t += 32) p[t] /= sum;
}

kernel void gqa_mix(constant AttentionShape &s [[buffer(0)]], device const float *kv [[buffer(1)]],
                    device const float *q [[buffer(3)]], device float *out [[buffer(7)]],
                    device const float *scores [[buffer(8)]], device const uint *stop [[buffer(9)]],
                    uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint row = pos.x, length = s.pos + pos.y + 1;
    if (row >= s.heads * s.dk) return;
    scores += ulong(pos.y) * s.heads * length;
    q += ulong(pos.y) * 2 * s.heads * s.dk;
    out += ulong(pos.y) * s.heads * s.dk;
    uint h = row / s.dk;
    ulong base = ulong(s.nk + h / (s.heads / s.nk)) * s.dk + row % s.dk;
    ulong kv_stride = 2ul * s.nk * s.dk;
    float y = 0;
    if (s.gate == 2u) {
        device const half *kvh = reinterpret_cast<device const half *>(kv);
        for (uint t = 0; t < length; ++t) y += scores[ulong(h) * length + t] * float(kvh[ulong(t) * kv_stride + base]);
    } else {
        for (uint t = 0; t < length; ++t) y += scores[ulong(h) * length + t] * kv[ulong(t) * kv_stride + base];
    }
    out[row] = y * logistic(q[ulong(2 * h + 1) * s.dk + row % s.dk]);
}

// Fused exact 2-pass GQA (scores + softmax + mix + sigmoid gate) in threadgroup
// SRAM for dk <= 256. Template MaxLen lets lengths <= 512 use 3 KB SRAM (3x occupancy)
// while unrolling the V-mix loop 4x for DRAM MLP with bit-identical reduction order.
template <uint MaxLen>
inline void gqa_fused_impl(constant AttentionShape &s, device const float *kv,
                           device const float *q, device float *out,
                           threadgroup float *tg_scores, threadgroup float *tg_q,
                           uint2 group, uint tid, uint lane, uint sg) {
    uint h = group.x;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    q += ulong(tok) * 2 * s.heads * s.dk;
    out += ulong(tok) * s.heads * s.dk;
    if (tid < s.dk) tg_q[tid] = q[ulong(2 * h) * s.dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h / (s.heads / s.nk);
    float inv_sqrt_dk = rsqrt(float(s.dk));
    for (uint time = sg; time < length; time += 8) {
        ulong base = (2ul * time * s.nk + kv_h) * s.dk;
        float sum = 0.0f;
        if (kv_fp16) {
            for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
        } else {
            for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * kv[base + i];
        }
        float score = simd_sum(sum) * inv_sqrt_dk;
        if (lane == 0) tg_scores[time] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, tg_scores[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(tg_scores[t] - m);
            tg_scores[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) tg_scores[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < s.dk) {
        ulong v_base = ulong(s.nk + kv_h) * s.dk + tid;
        ulong kv_stride = 2ul * s.nk * s.dk;
        float y = 0.0f;
        uint t = 0;
        if (kv_fp16) {
            for (; t + 3 < length; t += 4) {
                float v0 = float(kvh[ulong(t + 0) * kv_stride + v_base]);
                float v1 = float(kvh[ulong(t + 1) * kv_stride + v_base]);
                float v2 = float(kvh[ulong(t + 2) * kv_stride + v_base]);
                float v3 = float(kvh[ulong(t + 3) * kv_stride + v_base]);
                y += tg_scores[t + 0] * v0;
                y += tg_scores[t + 1] * v1;
                y += tg_scores[t + 2] * v2;
                y += tg_scores[t + 3] * v3;
            }
            for (; t < length; ++t) y += tg_scores[t] * float(kvh[ulong(t) * kv_stride + v_base]);
        } else {
            for (; t + 3 < length; t += 4) {
                float v0 = kv[ulong(t + 0) * kv_stride + v_base];
                float v1 = kv[ulong(t + 1) * kv_stride + v_base];
                float v2 = kv[ulong(t + 2) * kv_stride + v_base];
                float v3 = kv[ulong(t + 3) * kv_stride + v_base];
                y += tg_scores[t + 0] * v0;
                y += tg_scores[t + 1] * v1;
                y += tg_scores[t + 2] * v2;
                y += tg_scores[t + 3] * v3;
            }
            for (; t < length; ++t) y += tg_scores[t] * kv[ulong(t) * kv_stride + v_base];
        }
        out[ulong(h) * s.dk + tid] = y * logistic(q[ulong(2 * h + 1) * s.dk + tid]);
    }
}

kernel void gqa_fused(constant AttentionShape &s [[buffer(0)]],
                      device const float *kv [[buffer(1)]],
                      device const float *q [[buffer(3)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_scores[2048];
    threadgroup float tg_q[256];
    gqa_fused_impl<2048>(s, kv, q, out, tg_scores, tg_q, group, tid, lane, sg);
}

// Tiled online-softmax FlashAttention GQA for arbitrary sequence lengths (> 2048)
// with O(1) SRAM (2 KB) and zero scores staging memory.
kernel void gqa_flash(constant AttentionShape &s [[buffer(0)]],
                      device const float *kv [[buffer(1)]],
                      device const float *q [[buffer(3)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint h = group.x;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
    ulong i8_stride = gqa_kv_i8_stride(s.nk, s.dk);
    ulong i8_sc_off = ulong(2u * s.nk * s.dk);
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;
    if (tid < s.dk) tg_q[tid] = q[2 * h * s.dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = (ulong)2 * s.nk * s.dk;
    ulong k_base = (ulong)kv_h * s.dk;
    ulong v_base = (ulong)(s.nk + kv_h) * s.dk + tid;
    float inv_sqrt_dk = rsqrt(float(s.dk));

    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint tile_start = 0; tile_start < length; tile_start += 256) {
        uint tile_len = min(256u, length - tile_start);
        for (uint j = sg; j < tile_len; j += 8) {
            uint tpos = tile_start + j;
            float sum = 0.0f;
            if (kv_int8) {
                ulong tb = ulong(tpos) * i8_stride;
                device const char *kp = reinterpret_cast<device const char *>(kvu + tb + k_base);
                float ksc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[kv_h]);
                for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kp[i]);
                sum *= ksc;
            } else if (kv_fp16) {
                ulong base = ulong(tpos) * kv_stride + k_base;
                for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
            } else {
                ulong base = ulong(tpos) * kv_stride + k_base;
                for (uint i = lane; i < s.dk; i += 32) sum += tg_q[i] * kv[base + i];
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32) {
                float p = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = p;
                tsum += p;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tile_sum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < s.dk) {
            float y = acc * alpha;
            uint j = 0;
            if (kv_int8) {
                for (; j < tile_len; ++j) {
                    ulong tb = ulong(tile_start + j) * i8_stride;
                    float vsc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[s.nk + kv_h]);
                    char vc = reinterpret_cast<device const char *>(kvu + tb + v_base)[0];
                    y += tg_scores[j] * (float(vc) * vsc);
                }
            } else if (kv_fp16) {
                for (; j + 3 < tile_len; j += 4) {
                    float v0 = float(kvh[(ulong)(tile_start + j + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[(ulong)(tile_start + j + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[(ulong)(tile_start + j + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[(ulong)(tile_start + j + 3) * kv_stride + v_base]);
                    y += tg_scores[j + 0] * v0;
                    y += tg_scores[j + 1] * v1;
                    y += tg_scores[j + 2] * v2;
                    y += tg_scores[j + 3] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * float(kvh[(ulong)(tile_start + j) * kv_stride + v_base]);
                }
            } else {
                for (; j + 3 < tile_len; j += 4) {
                    float v0 = kv[(ulong)(tile_start + j + 0) * kv_stride + v_base];
                    float v1 = kv[(ulong)(tile_start + j + 1) * kv_stride + v_base];
                    float v2 = kv[(ulong)(tile_start + j + 2) * kv_stride + v_base];
                    float v3 = kv[(ulong)(tile_start + j + 3) * kv_stride + v_base];
                    y += tg_scores[j + 0] * v0;
                    y += tg_scores[j + 1] * v1;
                    y += tg_scores[j + 2] * v2;
                    y += tg_scores[j + 3] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * kv[(ulong)(tile_start + j) * kv_stride + v_base];
                }
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < s.dk) {
        out[h * s.dk + tid] = (acc / l_sum) * logistic(q[(2 * h + 1) * s.dk + tid]);
    }
}

// Compile-time-unrolled Zero-Barrier Multi-Token KV-Shared Split-K FlashDecoding (> 2048).
// Dedicated FP16 KV (`gqa_flash_split_h*`, half4 Q + half4 KV -> zero stack spills even at N=4!)
// and FP32 KV (`gqa_flash_split*`, exact FP32 Q + FP32 KV) templates keep register pressure
// strictly minimal with ZERO threadgroup memory and ZERO threadgroup barriers.
template <uint N>
inline void gqa_flash_split_h_impl(constant AttentionShape &s,
                                   device const float *kv,
                                   device const float *q,
                                   device float *partials,
                                   device const uint *stop,
                                   constant AttentionWindow &window,
                                   uint3 group,
                                   uint lane,
                                   uint sg) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint tok_base = group.z * N;
    uint ntok = min(N, window.span - tok_base);
    uint splits = window.qk_write;
    uint G = s.heads / s.nk;
    if (sg >= G) return;
    uint h = kv_h * G + sg;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    ulong p_stride = ulong(dk + 4u);

    uint max_len = s.pos + tok_base + ntok;
    uint t0 = uint((ulong(max_len) * sp) / splits);
    uint t1 = uint((ulong(max_len) * (sp + 1u)) / splits);

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok) {
                    device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                    dst[dk] = -INFINITY;
                    dst[dk + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    ulong v_base4 = ulong((s.nk + kv_h) * dk4);
    float inv_sqrt_dk = rsqrt(float(dk));
    uint t_full = min(t1, s.pos + tok_base);

    if (dk == 256u) {
        device const uint4 *kvu4 = reinterpret_cast<device const uint4 *>(kv);
        ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
        ulong k_base_u4 = ulong(kv_h * 32u);
        ulong v_base_u4 = ulong((s.nk + kv_h) * 32u);
        half4 qha[N], qhb[N];
        float4 acc_a[N], acc_b[N];
        float m[N], l[N];
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            uint tok_clamped = min(tok_base + bi, window.span - 1u);
            device const float4 *qp = reinterpret_cast<device const float4 *>(
                q + (ulong(tok_clamped) * 2u * s.heads + 2u * h) * 256u);
            qha[bi] = half4(qp[lane * 2u] * inv_sqrt_dk);
            qhb[bi] = half4(qp[lane * 2u + 1u] * inv_sqrt_dk);
            acc_a[bi] = float4(0.0f);
            acc_b[bi] = float4(0.0f);
            m[bi] = -INFINITY;
            l[bi] = 0.0f;
        }
        uint t = t0;
        if (N == 1u) {
            half4 qa0 = qha[0], qb0 = qhb[0];
            for (; t + 3u < t1; t += 4u) {
                uint4 uk0 = kvu4[ulong(t + 0u) * kv_stride_u4 + k_base_u4 + lane];
                uint4 uk1 = kvu4[ulong(t + 1u) * kv_stride_u4 + k_base_u4 + lane];
                uint4 uk2 = kvu4[ulong(t + 2u) * kv_stride_u4 + k_base_u4 + lane];
                uint4 uk3 = kvu4[ulong(t + 3u) * kv_stride_u4 + k_base_u4 + lane];
                float sc0 = simd_sum(float(dot(qa0, as_type<half4>(uk0.xy)) + dot(qb0, as_type<half4>(uk0.zw))));
                float sc1 = simd_sum(float(dot(qa0, as_type<half4>(uk1.xy)) + dot(qb0, as_type<half4>(uk1.zw))));
                float sc2 = simd_sum(float(dot(qa0, as_type<half4>(uk2.xy)) + dot(qb0, as_type<half4>(uk2.zw))));
                float sc3 = simd_sum(float(dot(qa0, as_type<half4>(uk3.xy)) + dot(qb0, as_type<half4>(uk3.zw))));
                float mt = max(max(sc0, sc1), max(sc2, sc3));
                float mn = max(m[0], mt);
                float alpha = (m[0] == -INFINITY) ? 0.0f : exp(m[0] - mn);
                float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
                float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
                float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
                float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
                m[0] = mn;
                l[0] = l[0] * alpha + (p0 + p1 + p2 + p3);
                uint4 uv0 = kvu4[ulong(t + 0u) * kv_stride_u4 + v_base_u4 + lane];
                uint4 uv1 = kvu4[ulong(t + 1u) * kv_stride_u4 + v_base_u4 + lane];
                uint4 uv2 = kvu4[ulong(t + 2u) * kv_stride_u4 + v_base_u4 + lane];
                uint4 uv3 = kvu4[ulong(t + 3u) * kv_stride_u4 + v_base_u4 + lane];
                acc_a[0] = fma(p3, float4(as_type<half4>(uv3.xy)), fma(p2, float4(as_type<half4>(uv2.xy)), fma(p1, float4(as_type<half4>(uv1.xy)), fma(p0, float4(as_type<half4>(uv0.xy)), acc_a[0] * alpha))));
                acc_b[0] = fma(p3, float4(as_type<half4>(uv3.zw)), fma(p2, float4(as_type<half4>(uv2.zw)), fma(p1, float4(as_type<half4>(uv1.zw)), fma(p0, float4(as_type<half4>(uv0.zw)), acc_b[0] * alpha))));
            }
        } else {
            for (; t + 1u < t_full; t += 2u) {
                uint4 uk0 = kvu4[ulong(t + 0u) * kv_stride_u4 + k_base_u4 + lane];
                half4 ka0 = as_type<half4>(uk0.xy), kb0 = as_type<half4>(uk0.zw);
                float s0[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    s0[bi] = simd_sum(float(dot(qha[bi], ka0) + dot(qhb[bi], kb0)));
                }
                uint4 uk1 = kvu4[ulong(t + 1u) * kv_stride_u4 + k_base_u4 + lane];
                half4 ka1 = as_type<half4>(uk1.xy), kb1 = as_type<half4>(uk1.zw);
                float p0[N], p1[N], al[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    float s1 = simd_sum(float(dot(qha[bi], ka1) + dot(qhb[bi], kb1)));
                    float mn = max(m[bi], max(s0[bi], s1));
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float w0 = isfinite(mn) ? exp(s0[bi] - mn) : 0.0f;
                    float w1 = isfinite(mn) ? exp(s1 - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + (w0 + w1);
                    al[bi] = alpha;
                    p0[bi] = w0;
                    p1[bi] = w1;
                }
                uint4 uv0 = kvu4[ulong(t + 0u) * kv_stride_u4 + v_base_u4 + lane];
                float4 va0 = float4(as_type<half4>(uv0.xy)), vb0 = float4(as_type<half4>(uv0.zw));
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p0[bi], va0, acc_a[bi] * al[bi]);
                    acc_b[bi] = fma(p0[bi], vb0, acc_b[bi] * al[bi]);
                }
                uint4 uv1 = kvu4[ulong(t + 1u) * kv_stride_u4 + v_base_u4 + lane];
                float4 va1 = float4(as_type<half4>(uv1.xy)), vb1 = float4(as_type<half4>(uv1.zw));
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p1[bi], va1, acc_a[bi]);
                    acc_b[bi] = fma(p1[bi], vb1, acc_b[bi]);
                }
            }
        }
        for (; t < t1; ++t) {
            uint4 uk = kvu4[ulong(t) * kv_stride_u4 + k_base_u4 + lane];
            half4 ka = as_type<half4>(uk.xy), kb = as_type<half4>(uk.zw);
            uint4 uv = kvu4[ulong(t) * kv_stride_u4 + v_base_u4 + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok && t <= s.pos + tok_base + bi) {
                    float sc = simd_sum(float(dot(qha[bi], ka) + dot(qhb[bi], kb)));
                    float mn = max(m[bi], sc);
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float p = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + p;
                    acc_a[bi] = fma(p, va, acc_a[bi] * alpha);
                    acc_b[bi] = fma(p, vb, acc_b[bi] * alpha);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok) {
                device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
                dst4[lane * 2u] = acc_a[bi];
                dst4[lane * 2u + 1u] = acc_b[bi];
                if (lane == 0) {
                    dst[256u] = m[bi];
                    dst[257u] = l[bi];
                }
            }
        }
        return;
    }

    // Generic FP16 KV path for any dk <= 256 with dk % 4 == 0 (e.g., dk = 128, 64, 4).
    ulong q_tok_stride4 = ulong(2u * s.heads * dk4);
    float4 acc_a[N], acc_b[N];
    float m[N], l[N];
    device const float4 *q_base4 = reinterpret_cast<device const float4 *>(
        q + (ulong(tok_base) * 2u * s.heads + 2u * h) * dk);
    bool has_a = lane < dk4;
    bool has_b = (lane + 32u) < dk4;
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        acc_a[bi] = float4(0.0f);
        acc_b[bi] = float4(0.0f);
        m[bi] = -INFINITY;
        l[bi] = 0.0f;
    }
    for (uint t = t0; t < t1; ++t) {
        ulong bk = ulong(t) * kv_stride4 + k_base4;
        float4 ka = has_a ? float4(kvh4[bk + lane]) : float4(0.0f);
        float4 kb = has_b ? float4(kvh4[bk + 32u + lane]) : float4(0.0f);
        ulong bv = ulong(t) * kv_stride4 + v_base4;
        float4 va = has_a ? float4(kvh4[bv + lane]) : float4(0.0f);
        float4 vb = has_b ? float4(kvh4[bv + 32u + lane]) : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok && t <= s.pos + tok_base + bi) {
                device const float4 *qb4 = q_base4 + ulong(bi) * q_tok_stride4;
                float4 q0 = has_a ? qb4[lane] : float4(0.0f);
                float4 q1 = has_b ? qb4[lane + 32u] : float4(0.0f);
                float sc = simd_sum(dot(q0, ka) + dot(q1, kb)) * inv_sqrt_dk;
                float mn = max(m[bi], sc);
                float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[bi] = mn;
                l[bi] = l[bi] * alpha + pv;
                acc_a[bi] = fma(pv, va, acc_a[bi] * alpha);
                acc_b[bi] = fma(pv, vb, acc_b[bi] * alpha);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        if (bi < ntok) {
            device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
            device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
            if (has_a) dst4[lane] = acc_a[bi];
            if (has_b) dst4[lane + 32u] = acc_b[bi];
            if (lane == 0) {
                dst[dk] = m[bi];
                dst[dk + 1u] = l[bi];
            }
        }
    }
}

template <uint N>
inline void gqa_flash_split_impl(constant AttentionShape &s,
                                 device const float *kv,
                                 device const float *q,
                                 device float *partials,
                                 device const uint *stop,
                                 constant AttentionWindow &window,
                                 uint3 group,
                                 uint lane,
                                 uint sg) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint tok_base = group.z * N;
    uint ntok = min(N, window.span - tok_base);
    uint splits = window.qk_write;
    uint G = s.heads / s.nk;
    if (sg >= G) return;
    uint h = kv_h * G + sg;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    ulong p_stride = ulong(dk + 4u);

    uint max_len = s.pos + tok_base + ntok;
    uint t0 = uint((ulong(max_len) * sp) / splits);
    uint t1 = uint((ulong(max_len) * (sp + 1u)) / splits);

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok) {
                    device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                    dst[dk] = -INFINITY;
                    dst[dk + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    ulong v_base4 = ulong((s.nk + kv_h) * dk4);
    float inv_sqrt_dk = rsqrt(float(dk));
    uint t_full = min(t1, s.pos + tok_base);
    ulong q_tok_stride4 = ulong(2u * s.heads * dk4);

    if (s.gate == 3u) {
        // Vectorized INT8 KV Split-K path (2x less KV DRAM bandwidth than FP16 for any dk <= 256, dk % 4 == 0).
        device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
        ulong i8_stride = gqa_kv_i8_stride(s.nk, dk);
        ulong i8_k_off = ulong(kv_h) * dk;
        ulong i8_v_off = ulong(s.nk + kv_h) * dk;
        ulong i8_sc_off = ulong(2u * s.nk * dk);
        float4 acc_a[N], acc_b[N];
        float m[N], l[N];
        device const float4 *q_base4 = reinterpret_cast<device const float4 *>(
            q + (ulong(tok_base) * 2u * s.heads + 2u * h) * dk);
        bool has_a = lane < dk4;
        bool has_b = (lane + 32u) < dk4;
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            acc_a[bi] = float4(0.0f);
            acc_b[bi] = float4(0.0f);
            m[bi] = -INFINITY;
            l[bi] = 0.0f;
        }
        for (uint t = t0; t < t1; ++t) {
            ulong tb = ulong(t) * i8_stride;
            device const char4 *k4 = reinterpret_cast<device const char4 *>(kvu + tb + i8_k_off);
            device const char4 *v4 = reinterpret_cast<device const char4 *>(kvu + tb + i8_v_off);
            device const half *sc_ptr = reinterpret_cast<device const half *>(kvu + tb + i8_sc_off);
            float ksc = float(sc_ptr[kv_h]) * inv_sqrt_dk;
            float vsc = float(sc_ptr[s.nk + kv_h]);
            float4 ka = has_a ? float4(k4[lane]) : float4(0.0f);
            float4 kb = has_b ? float4(k4[lane + 32u]) : float4(0.0f);
            float4 va = has_a ? (float4(v4[lane]) * vsc) : float4(0.0f);
            float4 vb = has_b ? (float4(v4[lane + 32u]) * vsc) : float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok && t <= s.pos + tok_base + bi) {
                    device const float4 *qb4 = q_base4 + ulong(bi) * q_tok_stride4;
                    float4 q0 = has_a ? qb4[lane] : float4(0.0f);
                    float4 q1 = has_b ? qb4[lane + 32u] : float4(0.0f);
                    float sc = simd_sum(dot(q0, ka) + dot(q1, kb)) * ksc;
                    float mn = max(m[bi], sc);
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + pv;
                    acc_a[bi] = fma(pv, va, acc_a[bi] * alpha);
                    acc_b[bi] = fma(pv, vb, acc_b[bi] * alpha);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok) {
                device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
                if (has_a) dst4[lane] = acc_a[bi];
                if (has_b) dst4[lane + 32u] = acc_b[bi];
                if (lane == 0) {
                    dst[dk] = m[bi];
                    dst[dk + 1u] = l[bi];
                }
            }
        }
        return;
    }

    if (dk == 256u) {
        float4 qa[N], qb[N];
        float4 acc_a[N], acc_b[N];
        float m[N], l[N];
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            uint tok_clamped = min(tok_base + bi, window.span - 1u);
            device const float4 *qp = reinterpret_cast<device const float4 *>(
                q + (ulong(tok_clamped) * 2u * s.heads + 2u * h) * 256u);
            qa[bi] = qp[lane];
            qb[bi] = qp[lane + 32u];
            acc_a[bi] = float4(0.0f);
            acc_b[bi] = float4(0.0f);
            m[bi] = -INFINITY;
            l[bi] = 0.0f;
        }

        uint t = t0;
        if (N == 1u) {
            for (; t + 3u < t1; t += 4u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                ulong b2 = ulong(t + 2u) * kv_stride4 + k_base4;
                ulong b3 = ulong(t + 3u) * kv_stride4 + k_base4;
                float sc0 = simd_sum(dot(qa[0], kv4[b0 + lane]) + dot(qb[0], kv4[b0 + 32u + lane])) * inv_sqrt_dk;
                float sc1 = simd_sum(dot(qa[0], kv4[b1 + lane]) + dot(qb[0], kv4[b1 + 32u + lane])) * inv_sqrt_dk;
                float sc2 = simd_sum(dot(qa[0], kv4[b2 + lane]) + dot(qb[0], kv4[b2 + 32u + lane])) * inv_sqrt_dk;
                float sc3 = simd_sum(dot(qa[0], kv4[b3 + lane]) + dot(qb[0], kv4[b3 + 32u + lane])) * inv_sqrt_dk;
                float mt = max(max(sc0, sc1), max(sc2, sc3));
                float mn = max(m[0], mt);
                float alpha = (m[0] == -INFINITY) ? 0.0f : exp(m[0] - mn);
                float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
                float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
                float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
                float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
                m[0] = mn;
                l[0] = l[0] * alpha + (p0 + p1 + p2 + p3);
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                ulong v2 = ulong(t + 2u) * kv_stride4 + v_base4;
                ulong v3 = ulong(t + 3u) * kv_stride4 + v_base4;
                acc_a[0] = fma(p3, kv4[v3 + lane],       fma(p2, kv4[v2 + lane],       fma(p1, kv4[v1 + lane],       fma(p0, kv4[v0 + lane],       acc_a[0] * alpha))));
                acc_b[0] = fma(p3, kv4[v3 + 32u + lane], fma(p2, kv4[v2 + 32u + lane], fma(p1, kv4[v1 + 32u + lane], fma(p0, kv4[v0 + 32u + lane], acc_b[0] * alpha))));
            }
        } else {
            for (; t + 1u < t_full; t += 2u) {
                ulong b0 = ulong(t + 0u) * kv_stride4 + k_base4;
                float4 ka0 = kv4[b0 + lane], kb0 = kv4[b0 + 32u + lane];
                float s0[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    s0[bi] = simd_sum(dot(qa[bi], ka0) + dot(qb[bi], kb0)) * inv_sqrt_dk;
                }
                ulong b1 = ulong(t + 1u) * kv_stride4 + k_base4;
                float4 ka1 = kv4[b1 + lane], kb1 = kv4[b1 + 32u + lane];
                float p0[N], p1[N], al[N];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    float s1 = simd_sum(dot(qa[bi], ka1) + dot(qb[bi], kb1)) * inv_sqrt_dk;
                    float mn = max(m[bi], max(s0[bi], s1));
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float w0 = isfinite(mn) ? exp(s0[bi] - mn) : 0.0f;
                    float w1 = isfinite(mn) ? exp(s1 - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + (w0 + w1);
                    al[bi] = alpha;
                    p0[bi] = w0;
                    p1[bi] = w1;
                }
                ulong v0 = ulong(t + 0u) * kv_stride4 + v_base4;
                float4 va0 = kv4[v0 + lane], vb0 = kv4[v0 + 32u + lane];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p0[bi], va0, acc_a[bi] * al[bi]);
                    acc_b[bi] = fma(p0[bi], vb0, acc_b[bi] * al[bi]);
                }
                ulong v1 = ulong(t + 1u) * kv_stride4 + v_base4;
                float4 va1 = kv4[v1 + lane], vb1 = kv4[v1 + 32u + lane];
                #pragma clang loop unroll(full)
                for (uint bi = 0; bi < N; ++bi) {
                    acc_a[bi] = fma(p1[bi], va1, acc_a[bi]);
                    acc_b[bi] = fma(p1[bi], vb1, acc_b[bi]);
                }
            }
        }
        for (; t < t1; ++t) {
            ulong bk = ulong(t) * kv_stride4 + k_base4;
            float4 ka = kv4[bk + lane];
            float4 kb = kv4[bk + 32u + lane];
            ulong bv = ulong(t) * kv_stride4 + v_base4;
            float4 va = kv4[bv + lane];
            float4 vb = kv4[bv + 32u + lane];
            #pragma clang loop unroll(full)
            for (uint bi = 0; bi < N; ++bi) {
                if (bi < ntok && t <= s.pos + tok_base + bi) {
                    float sc = simd_sum(dot(qa[bi], ka) + dot(qb[bi], kb)) * inv_sqrt_dk;
                    float mn = max(m[bi], sc);
                    float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                    float p = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[bi] = mn;
                    l[bi] = l[bi] * alpha + p;
                    acc_a[bi] = fma(p, va, acc_a[bi] * alpha);
                    acc_b[bi] = fma(p, vb, acc_b[bi] * alpha);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok) {
                device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
                device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
                dst4[lane] = acc_a[bi];
                dst4[lane + 32u] = acc_b[bi];
                if (lane == 0) {
                    dst[256u] = m[bi];
                    dst[257u] = l[bi];
                }
            }
        }
        return;
    }

    // Generic FP32 KV path for any dk <= 256 with dk % 4 == 0 (e.g., dk = 128, 64, 4).
    float4 acc_a[N], acc_b[N];
    float m[N], l[N];
    device const float4 *q_base4 = reinterpret_cast<device const float4 *>(
        q + (ulong(tok_base) * 2u * s.heads + 2u * h) * dk);
    bool has_a = lane < dk4;
    bool has_b = (lane + 32u) < dk4;
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        acc_a[bi] = float4(0.0f);
        acc_b[bi] = float4(0.0f);
        m[bi] = -INFINITY;
        l[bi] = 0.0f;
    }
    for (uint t = t0; t < t1; ++t) {
        ulong bk = ulong(t) * kv_stride4 + k_base4;
        float4 ka = has_a ? kv4[bk + lane] : float4(0.0f);
        float4 kb = has_b ? kv4[bk + 32u + lane] : float4(0.0f);
        ulong bv = ulong(t) * kv_stride4 + v_base4;
        float4 va = has_a ? kv4[bv + lane] : float4(0.0f);
        float4 vb = has_b ? kv4[bv + 32u + lane] : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint bi = 0; bi < N; ++bi) {
            if (bi < ntok && t <= s.pos + tok_base + bi) {
                device const float4 *qb4 = q_base4 + ulong(bi) * q_tok_stride4;
                float4 q0 = has_a ? qb4[lane] : float4(0.0f);
                float4 q1 = has_b ? qb4[lane + 32u] : float4(0.0f);
                float sc = simd_sum(dot(q0, ka) + dot(q1, kb)) * inv_sqrt_dk;
                float mn = max(m[bi], sc);
                float alpha = (m[bi] == -INFINITY) ? 0.0f : exp(m[bi] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[bi] = mn;
                l[bi] = l[bi] * alpha + pv;
                acc_a[bi] = fma(pv, va, acc_a[bi] * alpha);
                acc_b[bi] = fma(pv, vb, acc_b[bi] * alpha);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint bi = 0; bi < N; ++bi) {
        if (bi < ntok) {
            device float *dst = partials + ((ulong(tok_base + bi) * s.heads + h) * splits + sp) * p_stride;
            device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
            if (has_a) dst4[lane] = acc_a[bi];
            if (has_b) dst4[lane + 32u] = acc_b[bi];
            if (lane == 0) {
                dst[dk] = m[bi];
                dst[dk + 1u] = l[bi];
            }
        }
    }
}

kernel void gqa_flash_split(constant AttentionShape &s [[buffer(0)]],
                            device const float *kv [[buffer(1)]],
                            device const float *q [[buffer(3)]],
                            device float *partials [[buffer(8)]],
                            device const uint *stop [[buffer(9)]],
                            constant AttentionWindow &window [[buffer(10)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<1u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_2(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<2u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_3(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<3u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_4(constant AttentionShape &s [[buffer(0)]],
                              device const float *kv [[buffer(1)]],
                              device const float *q [[buffer(3)]],
                              device float *partials [[buffer(8)]],
                              device const uint *stop [[buffer(9)]],
                              constant AttentionWindow &window [[buffer(10)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_impl<4u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h1(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<1u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h2(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<2u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h3(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<3u>(s, kv, q, partials, stop, window, group, lane, sg);
}

kernel void gqa_flash_split_h4(constant AttentionShape &s [[buffer(0)]],
                               device const float *kv [[buffer(1)]],
                               device const float *q [[buffer(3)]],
                               device float *partials [[buffer(8)]],
                               device const uint *stop [[buffer(9)]],
                               constant AttentionWindow &window [[buffer(10)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_flash_split_h_impl<4u>(s, kv, q, partials, stop, window, group, lane, sg);
}

// Shared-SRAM 4-token Split-K FP16-KV dense GQA (G == 8, dk == 256, span = 2..=16):
// Cooperatively streams each 4-token KV block into 4 KB SRAM ONCE across all 8 Q-heads
// and 4 tokens with low register pressure (256 threads/TG, streaming V from SRAM).
// Grid: (s.nk, splits, (span + 3) / 4), threads: (256, 1, 1).
kernel void gqa_flash_split_sram(constant AttentionShape &s [[buffer(0)]],
                                 device const float *kv [[buffer(1)]],
                                 device const float *q [[buffer(3)]],
                                 device float *partials [[buffer(8)]],
                                 device const uint *stop [[buffer(9)]],
                                 constant AttentionWindow &window [[buffer(10)]],
                                 constant TreeMeta &tree [[buffer(11)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint4 tg_k[128];
    threadgroup uint4 tg_v[128];
    uint kv_h = group.x;
    uint sp = group.y;
    uint t0 = group.z * 4u;
    uint h = kv_h * 8u + sg;
    uint splits = window.qk_write;
    if (kv_h >= s.nk || sp >= splits || t0 >= window.span) return;
    uint n_tok = min(4u, window.span - t0);

    uint prefix_blks = s.pos >> 2;
    uint b0 = (prefix_blks * sp) / splits;
    uint b1 = (prefix_blks * (sp + 1u)) / splits;
    bool last_sp = (sp + 1u == splits);

    float inv_sd = rsqrt(256.0f);
    half4 qa[4], qb[4];
    float4 aa[4], ab[4];
    float m[4], l[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j < n_tok) {
            device const float4 *qj = reinterpret_cast<device const float4 *>(q + (ulong(t0 + j) * 2u * s.heads + 2u * h) * 256u);
            qa[j] = half4(qj[lane * 2u] * inv_sd);
            qb[j] = half4(qj[lane * 2u + 1u] * inv_sd);
        } else {
            qa[j] = half4(0.0h);
            qb[j] = half4(0.0h);
        }
        aa[j] = float4(0.0f); ab[j] = float4(0.0f);
        m[j] = -INFINITY; l[j] = 0.0f;
    }

    device const uint4 *kvu4 = reinterpret_cast<device const uint4 *>(kv);
    ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
    ulong k_base_u4 = ulong(kv_h * 32u);
    ulong v_base_u4 = ulong((s.nk + kv_h) * 32u);
    uint tk = (tid & 127u) >> 5;
    uint lane_kv = tid & 31u;
    bool load_v = (tid >= 128u);

    for (uint b = b0; b < b1; ++b) {
        uint bpos = b << 2;
        if (!load_v) tg_k[tk * 32u + lane_kv] = kvu4[ulong(bpos + tk) * kv_stride_u4 + k_base_u4 + lane_kv];
        else         tg_v[tk * 32u + lane_kv] = kvu4[ulong(bpos + tk) * kv_stride_u4 + v_base_u4 + lane_kv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 uk0 = tg_k[0u * 32u + lane], uk1 = tg_k[1u * 32u + lane];
        uint4 uk2 = tg_k[2u * 32u + lane], uk3 = tg_k[3u * 32u + lane];
        half4 ka0 = as_type<half4>(uk0.xy), kb0 = as_type<half4>(uk0.zw);
        half4 ka1 = as_type<half4>(uk1.xy), kb1 = as_type<half4>(uk1.zw);
        half4 ka2 = as_type<half4>(uk2.xy), kb2 = as_type<half4>(uk2.zw);
        half4 ka3 = as_type<half4>(uk3.xy), kb3 = as_type<half4>(uk3.zw);
        float p0[4], p1[4], p2[4], p3[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j >= n_tok) break;
            float s0 = simd_sum(float(dot(qa[j], ka0) + dot(qb[j], kb0)));
            float s1 = simd_sum(float(dot(qa[j], ka1) + dot(qb[j], kb1)));
            float s2 = simd_sum(float(dot(qa[j], ka2) + dot(qb[j], kb2)));
            float s3 = simd_sum(float(dot(qa[j], ka3) + dot(qb[j], kb3)));
            float mn = max(m[j], max(max(s0, s1), max(s2, s3)));
            float al = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
            p0[j] = isfinite(mn) ? exp(s0 - mn) : 0.0f;
            p1[j] = isfinite(mn) ? exp(s1 - mn) : 0.0f;
            p2[j] = isfinite(mn) ? exp(s2 - mn) : 0.0f;
            p3[j] = isfinite(mn) ? exp(s3 - mn) : 0.0f;
            m[j] = mn; l[j] = l[j] * al + ((p0[j] + p1[j]) + (p2[j] + p3[j]));
            aa[j] *= al; ab[j] *= al;
        }
        {
            uint4 uv = tg_v[0u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (j < n_tok) { aa[j] = fma(p0[j], va, aa[j]); ab[j] = fma(p0[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[1u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (j < n_tok) { aa[j] = fma(p1[j], va, aa[j]); ab[j] = fma(p1[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[2u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (j < n_tok) { aa[j] = fma(p2[j], va, aa[j]); ab[j] = fma(p2[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[3u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if (j < n_tok) { aa[j] = fma(p3[j], va, aa[j]); ab[j] = fma(p3[j], vb, ab[j]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (last_sp && n_tok > 0u) {
        uint tail_start = prefix_blks << 2;
        uint end_pos = s.pos + window.span;
        for (uint tpos = tail_start; tpos < end_pos; ++tpos) {
            uint4 uk = kvu4[ulong(tpos) * kv_stride_u4 + k_base_u4 + lane];
            uint4 uv = kvu4[ulong(tpos) * kv_stride_u4 + v_base_u4 + lane];
            half4 ka = as_type<half4>(uk.xy), kb = as_type<half4>(uk.zw);
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (j >= n_tok) break;
                uint tok = t0 + j;
                uint anc_mask = tree.enabled ? uint(tree.anc_mask[tok]) : ((1u << (tok + 1u)) - 1u);
                if (tpos >= s.pos && ((anc_mask & (1u << (tpos - s.pos))) == 0u)) continue;
                float sc = simd_sum(float(dot(qa[j], ka) + dot(qb[j], kb)));
                float mn = max(m[j], sc);
                float al = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[j] = mn; l[j] = l[j] * al + pv;
                aa[j] = fma(pv, va, aa[j] * al); ab[j] = fma(pv, vb, ab[j] * al);
            }
        }
    }

    if (n_tok > 0u) {
        ulong ps = 260ul;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j >= n_tok) break;
            device float *dj = partials + ((ulong(t0 + j) * s.heads + h) * splits + sp) * ps;
            reinterpret_cast<device float4 *>(dj)[lane * 2u] = aa[j];
            reinterpret_cast<device float4 *>(dj)[lane * 2u + 1u] = ab[j];
            if (lane == 0) { dj[256u] = m[j]; dj[257u] = l[j]; }
        }
    }
}

kernel void gqa_flash_reduce(constant AttentionShape &s [[buffer(0)]],
                             device const float *q [[buffer(3)]],
                             device float *out [[buffer(7)]],
                             device const float *partials [[buffer(8)]],
                             device const uint *stop [[buffer(9)]],
                             constant AttentionWindow &window [[buffer(10)]],
                             device half *out_h [[buffer(11)]],
                             device float *out_xsum [[buffer(12)]],
                             constant uint &write_h [[buffer(13)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_m[64];
    threadgroup float tg_l[64];
    threadgroup float tg_w[64];
    threadgroup float tg_ltot;

    uint h = group.x;
    uint tok = group.y;
    uint dk = s.dk;
    uint splits = window.qk_write;
    ulong p_stride = ulong(dk + 4u);
    device const float *p_h = partials + (ulong(tok) * s.heads + h) * splits * p_stride;

    if (tid < splits) {
        tg_m[tid] = p_h[tid * p_stride + dk];
        tg_l[tid] = p_h[tid * p_stride + dk + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_max = -INFINITY;
        for (uint sp = lane; sp < splits; sp += 32u) m_max = max(m_max, tg_m[sp]);
        m_max = simd_max(m_max);
        float l_tot = 0.0f;
        for (uint sp = lane; sp < splits; sp += 32u) {
            float w = (tg_l[sp] > 0.0f && isfinite(m_max)) ? exp(tg_m[sp] - m_max) : 0.0f;
            tg_w[sp] = w;
            l_tot += tg_l[sp] * w;
        }
        l_tot = simd_sum(l_tot);
        if (lane == 0) tg_ltot = l_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid >= dk) return;
    float y = 0.0f;
    for (uint sp = 0; sp < splits; ++sp) {
        float w = tg_w[sp];
        if (w > 0.0f) y = fma(p_h[sp * p_stride + tid], w, y);
    }
    float l_tot = tg_ltot;
    float val = (l_tot > 0.0f) ? (y / l_tot) : 0.0f;
    device const float *qt = q + ulong(tok) * 2u * s.heads * dk;
    float out_v = val * logistic(qt[(2u * h + 1u) * dk + tid]);
    ulong oidx = (ulong(tok) * s.heads + h) * dk + tid;
    out[oidx] = out_v;
    if (write_h && dk == 256u) {
        out_h[oidx] = half(out_v);
        float sg_s = simd_sum(out_v);
        if (lane == 0u) tg_m[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            out_xsum[ulong(tok) * (s.heads * 4u) + h * 4u + tid] = tg_m[tid * 2u] + tg_m[tid * 2u + 1u];
        }
    }
}

// 2-Q-head-per-TG fused GQA for lengths <= 512 when heads/nk is even:
// shares each KV head read across 2 adjacent Q heads (halving KV bandwidth)
// while vectorizing dk == 256 with float4 loads and 8-SIMD parallel-T V-mix
// (reusing an 8 KB threadgroup buffer for scores + reduction).
kernel void gqa_fused512(constant AttentionShape &s [[buffer(0)]],
                         device const float *kv [[buffer(1)]],
                         device const float *q [[buffer(3)]],
                         device float *out [[buffer(7)]],
                         device const uint *stop [[buffer(9)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_mem[2048];
    uint h0 = group.x * 2;
    uint h1 = h0 + 1;
    uint tok = group.y;
    uint length = s.pos + tok + 1;
    bool kv_fp16 = (s.gate == 2u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    q += tok * 2 * s.heads * s.dk;
    out += tok * s.heads * s.dk;

    threadgroup float *tg_q0 = tg_mem;
    threadgroup float *tg_q1 = tg_mem + 256;
    threadgroup float *tg_s0 = tg_mem + 512;
    threadgroup float *tg_s1 = tg_mem + 1024;

    if (tid < s.dk) {
        tg_q0[tid] = q[2 * h0 * s.dk + tid];
        tg_q1[tid] = q[2 * h1 * s.dk + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_h = h0 / (s.heads / s.nk);
    float inv_sqrt_dk = rsqrt(float(s.dk));
    if (s.dk == 256) {
        threadgroup const float4 *q0_4 = reinterpret_cast<threadgroup const float4 *>(tg_q0);
        threadgroup const float4 *q1_4 = reinterpret_cast<threadgroup const float4 *>(tg_q1);
        float4 qa0 = q0_4[lane], qb0 = q0_4[32 + lane];
        float4 qa1 = q1_4[lane], qb1 = q1_4[32 + lane];
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        uint kv_stride4 = 2 * s.nk * 64;
        uint k_off4 = kv_h * 64;
        for (uint time = sg; time < length; time += 8) {
            uint base4 = time * kv_stride4 + k_off4;
            float4 ka = kv_fp16 ? float4(kvh4[base4 + lane]) : kv4[base4 + lane];
            float4 kb = kv_fp16 ? float4(kvh4[base4 + 32 + lane]) : kv4[base4 + 32 + lane];
            float sum0 = dot(qa0, ka) + dot(qb0, kb);
            float sum1 = dot(qa1, ka) + dot(qb1, kb);
            float score0 = simd_sum(sum0) * inv_sqrt_dk;
            float score1 = simd_sum(sum1) * inv_sqrt_dk;
            if (lane == 0) {
                tg_s0[time] = score0;
                tg_s1[time] = score1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2) {
            threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
            float m = -INFINITY;
            for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
            m = simd_max(m);
            float sum = 0.0f;
            for (uint t = lane; t < length; t += 32) {
                float a = exp(sc[t] - m);
                sc[t] = a;
                sum += a;
            }
            sum = simd_sum(sum);
            for (uint t = lane; t < length; t += 32) sc[t] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Direct V-mix for short contexts (<= 64): zero tg_mem round-trips & 4 fewer barriers.
        if (length <= 64) {
            ulong v_base = ulong(s.nk + kv_h) * 256ul + tid;
            ulong kv_stride = 2ul * s.nk * 256ul;
            float y0 = 0.0f, y1 = 0.0f;
            uint t = 0;
            if (kv_fp16) {
                for (; t + 3 < length; t += 4) {
                    float v0 = float(kvh[ulong(t + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[ulong(t + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[ulong(t + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[ulong(t + 3) * kv_stride + v_base]);
                    y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                    y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                    y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                    y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
                }
                for (; t < length; ++t) {
                    float v = float(kvh[ulong(t) * kv_stride + v_base]);
                    y0 += tg_s0[t] * v;
                    y1 += tg_s1[t] * v;
                }
            } else {
                for (; t + 3 < length; t += 4) {
                    float v0 = kv[ulong(t + 0) * kv_stride + v_base];
                    float v1 = kv[ulong(t + 1) * kv_stride + v_base];
                    float v2 = kv[ulong(t + 2) * kv_stride + v_base];
                    float v3 = kv[ulong(t + 3) * kv_stride + v_base];
                    y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                    y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                    y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                    y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
                }
                for (; t < length; ++t) {
                    float v = kv[ulong(t) * kv_stride + v_base];
                    y0 += tg_s0[t] * v;
                    y1 += tg_s1[t] * v;
                }
            }
            out[h0 * 256 + tid] = y0 * logistic(q[(2 * h0 + 1) * 256 + tid]);
            out[h1 * 256 + tid] = y1 * logistic(q[(2 * h1 + 1) * 256 + tid]);
            return;
        }
        // 8-SIMD parallel-T V-mix with coalesced float4 loads (2 float4s/lane = 256 floats/SIMD).
        ulong v_off4 = ulong(s.nk + kv_h) * 64ul;
        float4 y0a = float4(0.0f), y0b = float4(0.0f);
        float4 y1a = float4(0.0f), y1b = float4(0.0f);
        uint t = sg;
        for (; t + 8 < length; t += 16) {
            ulong b0 = ulong(t) * kv_stride4 + v_off4;
            ulong b1 = ulong(t + 8) * kv_stride4 + v_off4;
            float4 va0 = kv_fp16 ? float4(kvh4[b0 + lane]) : kv4[b0 + lane];
            float4 vb0 = kv_fp16 ? float4(kvh4[b0 + 32 + lane]) : kv4[b0 + 32 + lane];
            float4 va1 = kv_fp16 ? float4(kvh4[b1 + lane]) : kv4[b1 + lane];
            float4 vb1 = kv_fp16 ? float4(kvh4[b1 + 32 + lane]) : kv4[b1 + 32 + lane];
            float w0_0 = tg_s0[t], w1_0 = tg_s1[t];
            float w0_1 = tg_s0[t + 8], w1_1 = tg_s1[t + 8];
            y0a += w0_0 * va0; y0b += w0_0 * vb0;
            y1a += w1_0 * va0; y1b += w1_0 * vb0;
            y0a += w0_1 * va1; y0b += w0_1 * vb1;
            y1a += w1_1 * va1; y1b += w1_1 * vb1;
        }
        if (t < length) {
            ulong b0 = ulong(t) * kv_stride4 + v_off4;
            float4 va0 = kv_fp16 ? float4(kvh4[b0 + lane]) : kv4[b0 + lane];
            float4 vb0 = kv_fp16 ? float4(kvh4[b0 + 32 + lane]) : kv4[b0 + 32 + lane];
            float w0_0 = tg_s0[t], w1_0 = tg_s1[t];
            y0a += w0_0 * va0; y0b += w0_0 * vb0;
            y1a += w1_0 * va0; y1b += w1_0 * vb0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4 *red4 = reinterpret_cast<threadgroup float4 *>(tg_mem);
        red4[sg * 64 + lane] = y0a;
        red4[sg * 64 + 32 + lane] = y0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot0 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot0 += tg_mem[g * 256 + tid];
        out[h0 * 256 + tid] = tot0 * logistic(q[(2 * h0 + 1) * 256 + tid]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        red4[sg * 64 + lane] = y1a;
        red4[sg * 64 + 32 + lane] = y1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot1 += tg_mem[g * 256 + tid];
        out[h1 * 256 + tid] = tot1 * logistic(q[(2 * h1 + 1) * 256 + tid]);
        return;
    }
    if (s.dk == 128) {
        threadgroup const float4 *q0_4 = reinterpret_cast<threadgroup const float4 *>(tg_q0);
        threadgroup const float4 *q1_4 = reinterpret_cast<threadgroup const float4 *>(tg_q1);
        float4 qa0 = q0_4[lane], qa1 = q1_4[lane];
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        uint kv_stride4 = 2 * s.nk * 32;
        uint k_off4 = kv_h * 32;
        for (uint time = sg; time < length; time += 8) {
            uint base4 = time * kv_stride4 + k_off4;
            float4 ka = kv_fp16 ? float4(kvh4[base4 + lane]) : kv4[base4 + lane];
            float score0 = simd_sum(dot(qa0, ka)) * inv_sqrt_dk;
            float score1 = simd_sum(dot(qa1, ka)) * inv_sqrt_dk;
            if (lane == 0) {
                tg_s0[time] = score0;
                tg_s1[time] = score1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2) {
            threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
            float m = -INFINITY;
            for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
            m = simd_max(m);
            float sum = 0.0f;
            for (uint t = lane; t < length; t += 32) {
                float a = exp(sc[t] - m);
                sc[t] = a;
                sum += a;
            }
            sum = simd_sum(sum);
            for (uint t = lane; t < length; t += 32) sc[t] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            uint v_base = (s.nk + kv_h) * 128 + tid;
            uint kv_stride = 2 * s.nk * 128;
            float y0 = 0.0f, y1 = 0.0f;
            uint t = 0;
            for (; t + 3 < length; t += 4) {
                float v0 = kv_fp16 ? float(kvh[(t + 0) * kv_stride + v_base]) : kv[(t + 0) * kv_stride + v_base];
                float v1 = kv_fp16 ? float(kvh[(t + 1) * kv_stride + v_base]) : kv[(t + 1) * kv_stride + v_base];
                float v2 = kv_fp16 ? float(kvh[(t + 2) * kv_stride + v_base]) : kv[(t + 2) * kv_stride + v_base];
                float v3 = kv_fp16 ? float(kvh[(t + 3) * kv_stride + v_base]) : kv[(t + 3) * kv_stride + v_base];
                y0 += tg_s0[t + 0] * v0; y0 += tg_s0[t + 1] * v1;
                y0 += tg_s0[t + 2] * v2; y0 += tg_s0[t + 3] * v3;
                y1 += tg_s1[t + 0] * v0; y1 += tg_s1[t + 1] * v1;
                y1 += tg_s1[t + 2] * v2; y1 += tg_s1[t + 3] * v3;
            }
            for (; t < length; ++t) {
                float vt = kv_fp16 ? float(kvh[t * kv_stride + v_base]) : kv[t * kv_stride + v_base];
                y0 += tg_s0[t] * vt;
                y1 += tg_s1[t] * vt;
            }
            out[h0 * 128 + tid] = y0 * logistic(q[(2 * h0 + 1) * 128 + tid]);
            out[h1 * 128 + tid] = y1 * logistic(q[(2 * h1 + 1) * 128 + tid]);
        }
        return;
    }

    for (uint time = sg; time < length; time += 8) {
        uint base = (2 * time * s.nk + kv_h) * s.dk;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (uint i = lane; i < s.dk; i += 32) {
            float kv_val = kv_fp16 ? float(kvh[base + i]) : kv[base + i];
            sum0 += tg_q0[i] * kv_val;
            sum1 += tg_q1[i] * kv_val;
        }
        float score0 = simd_sum(sum0) * inv_sqrt_dk;
        float score1 = simd_sum(sum1) * inv_sqrt_dk;
        if (lane == 0) {
            tg_s0[time] = score0;
            tg_s1[time] = score1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2) {
        threadgroup float *sc = (sg == 0) ? tg_s0 : tg_s1;
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, sc[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(sc[t] - m);
            sc[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) sc[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < s.dk) {
        uint v_base = (s.nk + kv_h) * s.dk + tid;
        uint kv_stride = 2 * s.nk * s.dk;
        float y0 = 0.0f, y1 = 0.0f;
        uint t = 0;
        for (; t + 3 < length; t += 4) {
            float v0 = kv_fp16 ? float(kvh[(t + 0) * kv_stride + v_base]) : kv[(t + 0) * kv_stride + v_base];
            float v1 = kv_fp16 ? float(kvh[(t + 1) * kv_stride + v_base]) : kv[(t + 1) * kv_stride + v_base];
            float v2 = kv_fp16 ? float(kvh[(t + 2) * kv_stride + v_base]) : kv[(t + 2) * kv_stride + v_base];
            float v3 = kv_fp16 ? float(kvh[(t + 3) * kv_stride + v_base]) : kv[(t + 3) * kv_stride + v_base];
            y0 += tg_s0[t + 0] * v0;
            y0 += tg_s0[t + 1] * v1;
            y0 += tg_s0[t + 2] * v2;
            y0 += tg_s0[t + 3] * v3;
            y1 += tg_s1[t + 0] * v0;
            y1 += tg_s1[t + 1] * v1;
            y1 += tg_s1[t + 2] * v2;
            y1 += tg_s1[t + 3] * v3;
        }
        for (; t < length; ++t) {
            float vt = kv_fp16 ? float(kvh[t * kv_stride + v_base]) : kv[t * kv_stride + v_base];
            y0 += tg_s0[t] * vt;
            y1 += tg_s1[t] * vt;
        }
        out[h0 * s.dk + tid] = y0 * logistic(q[(2 * h0 + 1) * s.dk + tid]);
        out[h1 * s.dk + tid] = y1 * logistic(q[(2 * h1 + 1) * s.dk + tid]);
    }
}

// Generalized single-token fused GQA primitive (Q/K RMSNorm + RoPE + KV write +
// QK^T + Softmax + PV + output gate) for span == 1, dk <= 256, dk % 4 == 0,
// pos < 512, heads % nk == 0. Eliminates the full-GPU barrier and Q staging
// round-trip between gqa_prepare and gqa_fused across any GQA model shape.
kernel void gqa_all_1(constant AttentionShape &s [[buffer(0)]],
                      device float *kv [[buffer(1)]],
                      device const float *norm [[buffer(2)]],
                      device const float *q [[buffer(3)]],
                      device const float *k [[buffer(4)]],
                      device const float *v [[buffer(5)]],
                      device float *out [[buffer(7)]],
                      device const uint *stop [[buffer(9)]],
                      constant AttentionWindow &window [[buffer(10)]],
                      device atomic_uint *invalid [[buffer(11)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_q[256];
    threadgroup float tg_k[256];
    threadgroup float tg_scores[512];
    threadgroup float tg_red[2048];
    threadgroup float tg_qscale, tg_kscale;

    uint h = group;
    uint dk = s.dk;
    uint ratio = s.heads / s.nk;
    uint kv_h = h / ratio;
    uint length = s.pos + 1;
    uint pairs = s.rotary / 2;

    float q_raw = 0.0f, g_raw = 0.0f, k_raw = 0.0f, v_raw = 0.0f;
    bool bad = false;
    if (tid < dk) {
        q_raw = q[2 * h * dk + tid];
        g_raw = q[(2 * h + 1) * dk + tid];
        k_raw = k[kv_h * dk + tid];
        v_raw = v[kv_h * dk + tid];
        bad = !isfinite(q_raw) || !isfinite(g_raw) || !isfinite(k_raw) || !isfinite(v_raw);
        tg_q[tid] = q_raw;
        tg_k[tid] = k_raw;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, window.first);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 32-lane RMSNorm order matching gqa_prepare bit-for-bit.
    if (sg == 0) {
        float sum = 0.0f;
        for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * tg_q[i];
        float sc = rsqrt(simd_sum(sum) / float(dk) + s.eps);
        if (lane == 0) tg_qscale = sc;
    } else if (sg == 1) {
        float sum = 0.0f;
        for (uint i = lane; i < dk; i += 32) sum += tg_k[i] * tg_k[i];
        float sc = rsqrt(simd_sum(sum) / float(dk) + s.eps);
        if (lane == 0) tg_kscale = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qsc = tg_qscale, ksc = tg_kscale;
    float rope_time = float(int(s.pos) + s.rope_delta);
    if (tid < pairs) {
        float angle = rope_time * pow(s.theta, -float(tid) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float qa = tg_q[tid] * (qsc * (norm[tid] + s.offset));
        float qb = tg_q[tid + pairs] * (qsc * (norm[tid + pairs] + s.offset));
        tg_q[tid] = qa * cs - qb * sn;
        tg_q[tid + pairs] = qb * cs + qa * sn;
    } else if (tid >= pairs && tid < s.rotary) {
        uint idx = tid - pairs;
        float angle = rope_time * pow(s.theta, -float(idx) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float ka = tg_k[idx] * (ksc * (norm[dk + idx] + s.offset));
        float kb = tg_k[idx + pairs] * (ksc * (norm[dk + idx + pairs] + s.offset));
        tg_k[idx] = ka * cs - kb * sn;
        tg_k[idx + pairs] = kb * cs + ka * sn;
    } else if (tid < dk) {
        tg_q[tid] = q_raw * (qsc * (norm[tid] + s.offset));
        tg_k[tid] = k_raw * (ksc * (norm[dk + tid] + s.offset));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One leader Q head per KV head commits the new KV slot; historical KV is read-only.
    bool kv_fp16 = (s.gate == 2u);
    device half *kvh = reinterpret_cast<device half *>(kv);
    if (tid < dk && (h % ratio) == 0) {
        uint kv_off = (2 * s.pos * s.nk + kv_h) * dk + tid;
        if (kv_fp16) {
            kvh[kv_off] = half(tg_k[tid]);
            kvh[kv_off + s.nk * dk] = half(v_raw);
        } else {
            kv[kv_off] = tg_k[tid];
            kv[kv_off + s.nk * dk] = v_raw;
        }
    }

    float inv_sqrt_dk = rsqrt(float(dk));
    if (dk == 256 || dk == 128) {
        uint dk4 = dk / 4;
        ulong kv_stride4 = 2ul * s.nk * dk4;
        ulong k_off4 = ulong(kv_h) * dk4;
        device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
        device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
        threadgroup const float4 *q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
        threadgroup const float4 *k4 = reinterpret_cast<threadgroup const float4 *>(tg_k);
        for (uint time = sg; time < length; time += 8) {
            float sum = 0.0f;
            if (time < s.pos) {
                ulong base4 = ulong(time) * kv_stride4 + k_off4;
                if (kv_fp16) {
                    for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], float4(kvh4[base4 + i]));
                } else {
                    for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], kv4[base4 + i]);
                }
            } else {
                for (uint i = lane; i < dk4; i += 32) sum += dot(q4[i], k4[i]);
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[time] = score;
        }
    } else {
        for (uint time = sg; time < length; time += 8) {
            float sum = 0.0f;
            if (time < s.pos) {
                ulong base = (2ul * time * s.nk + kv_h) * dk;
                if (kv_fp16) {
                    for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * float(kvh[base + i]);
                } else {
                    for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * kv[base + i];
                }
            } else {
                for (uint i = lane; i < dk; i += 32) sum += tg_q[i] * tg_k[i];
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[time] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m = -INFINITY;
        for (uint t = lane; t < length; t += 32) m = max(m, tg_scores[t]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint t = lane; t < length; t += 32) {
            float a = exp(tg_scores[t] - m);
            tg_scores[t] = a;
            sum += a;
        }
        sum = simd_sum(sum);
        for (uint t = lane; t < length; t += 32) tg_scores[t] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (length <= 64) {
        if (tid < dk) {
            ulong v_base = ulong(s.nk + kv_h) * dk + tid;
            ulong kv_stride = 2ul * s.nk * dk;
            float y = 0.0f;
            uint t = 0;
            if (kv_fp16) {
                for (; t + 3 < s.pos; t += 4) {
                    float v0 = float(kvh[ulong(t + 0) * kv_stride + v_base]);
                    float v1 = float(kvh[ulong(t + 1) * kv_stride + v_base]);
                    float v2 = float(kvh[ulong(t + 2) * kv_stride + v_base]);
                    float v3 = float(kvh[ulong(t + 3) * kv_stride + v_base]);
                    y += tg_scores[t + 0] * v0;
                    y += tg_scores[t + 1] * v1;
                    y += tg_scores[t + 2] * v2;
                    y += tg_scores[t + 3] * v3;
                }
                for (; t < s.pos; ++t) y += tg_scores[t] * float(kvh[ulong(t) * kv_stride + v_base]);
            } else {
                for (; t + 3 < s.pos; t += 4) {
                    float v0 = kv[ulong(t + 0) * kv_stride + v_base];
                    float v1 = kv[ulong(t + 1) * kv_stride + v_base];
                    float v2 = kv[ulong(t + 2) * kv_stride + v_base];
                    float v3 = kv[ulong(t + 3) * kv_stride + v_base];
                    y += tg_scores[t + 0] * v0;
                    y += tg_scores[t + 1] * v1;
                    y += tg_scores[t + 2] * v2;
                    y += tg_scores[t + 3] * v3;
                }
                for (; t < s.pos; ++t) y += tg_scores[t] * kv[ulong(t) * kv_stride + v_base];
            }
            y += tg_scores[s.pos] * v_raw;
            out[h * dk + tid] = y * logistic(g_raw);
        }
        return;
    }

    // 8-SIMD parallel-T float4 V-mix for longer contexts (65..=512).
    uint dk4 = dk / 4;
    ulong kv_stride4 = 2ul * s.nk * dk4;
    ulong v_off4 = ulong(s.nk + kv_h) * dk4;
    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    device const float4 *vnew4 = reinterpret_cast<device const float4 *>(v + kv_h * dk);
    threadgroup float4 *red4 = reinterpret_cast<threadgroup float4 *>(tg_red);
    for (uint i = lane; i < dk4; i += 32) {
        float4 acc = float4(0.0f);
        for (uint t = sg; t < length; t += 8) {
            float4 vv = (t < s.pos) ? (kv_fp16 ? float4(kvh4[ulong(t) * kv_stride4 + v_off4 + i]) : kv4[ulong(t) * kv_stride4 + v_off4 + i]) : vnew4[i];
            acc += tg_scores[t] * vv;
        }
        red4[sg * dk4 + i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < dk) {
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; ++g) tot += tg_red[g * dk + tid];
        out[h * dk + tid] = tot * logistic(g_raw);
    }
}

// ---------------------------------------------------------------------------
// Qwen4 Sparse Attention (QSA) Indexer & Block-Sparse GQA Kernels
// ---------------------------------------------------------------------------

struct QsaShape {
    uint n_heads, head_dim, compress_ratio, block_topk;
};

struct QsaRunParams {
    uint pos0, span, score_stride, max_blocks;
    uint tok_first, pad0, pad1, paired;
};

// Normalize + partial-RoPE indexer queries in-place inside `qk`, and append
// raw indexer keys (FP16) into persistent `raw_k_buf[pos0 + t]`.
// `weights` packs [q_norm (s.dk), k_norm (s.dk), q_layernorm (D), k_layernorm (D)].
kernel void qsa_prepare_qk(constant AttentionShape &s [[buffer(0)]],
                           constant QsaShape &qsa [[buffer(1)]],
                           constant QsaRunParams &p [[buffer(2)]],
                           device const float *weights [[buffer(3)]],
                           device float *qk [[buffer(4)]],
                           device half *raw_k_buf [[buffer(5)]],
                           device const uint *stop [[buffer(6)]],
                           device atomic_uint *invalid [[buffer(7)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h > qsa.n_heads || t >= p.span) return;
    uint D = qsa.head_dim;
    uint time = p.pos0 + t;
    device float *row = qk + (ulong(t) * (qsa.n_heads + 1u) + h) * D;

    if (h == qsa.n_heads) {
        device half *dst = raw_k_buf + ulong(time) * D;
        bool bad = false;
        for (uint i = lane; i < D; i += 32u) {
            float v = row[i];
            bad |= !isfinite(v);
            dst[i] = half(v);
        }
        if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
        return;
    }

    float ss = 0.0f;
    bool bad = false;
    for (uint i = lane; i < D; i += 32u) {
        float v = row[i];
        bad |= !isfinite(v);
        ss += v * v;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    device const float *qnw = weights + 2u * s.dk;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    float rope_time = float(int(time) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = row[i] * (scale * (qnw[i] + s.offset));
        float b = row[i + pairs] * (scale * (qnw[i + pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        row[i] = a * cs - b * sn;
        row[i + pairs] = b * cs + a * sn;
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        row[i] = row[i] * (scale * (qnw[i] + s.offset));
    }
}

kernel void qsa_prepare_qk_tree(constant AttentionShape &s [[buffer(0)]],
                                constant QsaShape &qsa [[buffer(1)]],
                                constant QsaRunParams &p [[buffer(2)]],
                                device const float *weights [[buffer(3)]],
                                device float *qk [[buffer(4)]],
                                device half *raw_k_buf [[buffer(5)]],
                                device const uint *stop [[buffer(6)]],
                                device atomic_uint *invalid [[buffer(7)]],
                                constant TreeMeta &tree [[buffer(8)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h > qsa.n_heads || t >= p.span) return;
    uint D = qsa.head_dim;
    uint time = p.pos0 + t;
    device float *row = qk + (ulong(t) * (qsa.n_heads + 1u) + h) * D;

    if (h == qsa.n_heads) {
        device half *dst = raw_k_buf + ulong(time) * D;
        bool bad = false;
        for (uint i = lane; i < D; i += 32u) {
            float v = row[i];
            bad |= !isfinite(v);
            dst[i] = half(v);
        }
        if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
        return;
    }

    float ss = 0.0f;
    bool bad = false;
    for (uint i = lane; i < D; i += 32u) {
        float v = row[i];
        bad |= !isfinite(v);
        ss += v * v;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    device const float *qnw = weights + 2u * s.dk;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    float rope_time = float(int(p.pos0 + uint(tree.depth[t])) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = row[i] * (scale * (qnw[i] + s.offset));
        float b = row[i + pairs] * (scale * (qnw[i + pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        row[i] = a * cs - b * sn;
        row[i + pairs] = b * cs + a * sn;
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        row[i] = row[i] * (scale * (qnw[i] + s.offset));
    }
}

kernel void qsa_prepare_qk_mrope(constant AttentionShape &s [[buffer(0)]],
                                 constant QsaShape &qsa [[buffer(1)]],
                                 constant QsaRunParams &p [[buffer(2)]],
                                 device const float *weights [[buffer(3)]],
                                 device float *qk [[buffer(4)]],
                                 device half *raw_k_buf [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 device atomic_uint *invalid [[buffer(7)]],
                                 device const uint *mrope_pos [[buffer(8)]],
                                 constant MropeParams &mp [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h > qsa.n_heads || t >= p.span) return;
    uint D = qsa.head_dim;
    uint time = p.pos0 + t;
    device float *row = qk + (ulong(t) * (qsa.n_heads + 1u) + h) * D;

    if (h == qsa.n_heads) {
        device half *dst = raw_k_buf + ulong(time) * D;
        bool bad = false;
        for (uint i = lane; i < D; i += 32u) {
            float v = row[i];
            bad |= !isfinite(v);
            dst[i] = half(v);
        }
        if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
        return;
    }

    float ss = 0.0f;
    bool bad = false;
    for (uint i = lane; i < D; i += 32u) {
        float v = row[i];
        bad |= !isfinite(v);
        ss += v * v;
    }
    if (simd_any(bad) && lane == 0) attention_error(invalid, p.tok_first + t);
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    device const float *qnw = weights + 2u * s.dk;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    device const uint *mp3 = mrope_pos + ulong(t) * 3u;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = row[i] * (scale * (qnw[i] + s.offset));
        float b = row[i + pairs] * (scale * (qnw[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        row[i] = a * cs - b * sn;
        row[i + pairs] = b * cs + a * sn;
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        row[i] = row[i] * (scale * (qnw[i] + s.offset));
    }
}

// Mean-pool each newly completed block b in [pos0/R .. (pos0+span)/R) from
// `raw_k_buf`, apply k_layernorm (1+w) + partial RoPE at pos = b * R, and
// append to `block_k_buf[b]`.
kernel void qsa_pool_blocks(constant AttentionShape &s [[buffer(0)]],
                            constant QsaShape &qsa [[buffer(1)]],
                            constant QsaRunParams &p [[buffer(2)]],
                            device const float *weights [[buffer(3)]],
                            device const half *raw_k_buf [[buffer(4)]],
                            device half *block_k_buf [[buffer(5)]],
                            device const uint *stop [[buffer(6)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint R = qsa.compress_ratio;
    uint b_start = p.pos0 / R;
    uint b_end = (p.pos0 + p.span) / R;
    uint b = b_start + group;
    if (b >= b_end) return;

    uint D = qsa.head_dim;
    threadgroup float tg_k[256];
    float inv_r = 1.0f / float(R);
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float acc = 0.0f;
        for (uint r = 0; r < R; ++r) {
            acc += float(raw_k_buf[ulong(b * R + r) * D + i]);
        }
        float v = acc * inv_r;
        tg_k[i] = v;
        ss += v * v;
    }
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float *knw = weights + 2u * s.dk + D;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    float time = float(int(b * R) + s.rope_delta);
    device half *dst = block_k_buf + ulong(b) * D;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = tg_k[i] * (scale * (knw[i] + s.offset));
        float c = tg_k[i + pairs] * (scale * (knw[i + pairs] + s.offset));
        float angle = time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        dst[i] = half(a * cs - c * sn);
        dst[i + pairs] = half(c * cs + a * sn);
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        dst[i] = half(tg_k[i] * (scale * (knw[i] + s.offset)));
    }
}

kernel void qsa_pool_blocks_mrope(constant AttentionShape &s [[buffer(0)]],
                                  constant QsaShape &qsa [[buffer(1)]],
                                  constant QsaRunParams &p [[buffer(2)]],
                                  device const float *weights [[buffer(3)]],
                                  device const half *raw_k_buf [[buffer(4)]],
                                  device half *block_k_buf [[buffer(5)]],
                                  device const uint *stop [[buffer(6)]],
                                  device const uint *blk_mrope_pos [[buffer(7)]],
                                  constant MropeParams &mp [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint R = qsa.compress_ratio;
    uint b_start = p.pos0 / R;
    uint b_end = (p.pos0 + p.span) / R;
    uint b = b_start + group;
    if (b >= b_end) return;

    uint D = qsa.head_dim;
    threadgroup float tg_k[256];
    float inv_r = 1.0f / float(R);
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float acc = 0.0f;
        for (uint r = 0; r < R; ++r) {
            acc += float(raw_k_buf[ulong(b * R + r) * D + i]);
        }
        float v = acc * inv_r;
        tg_k[i] = v;
        ss += v * v;
    }
    float scale = rsqrt(simd_sum(ss) / float(D) + s.eps);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float *knw = weights + 2u * s.dk + D;
    uint idx_rotary = min(s.rotary, D);
    uint pairs = idx_rotary / 2u;
    device const uint *mp3 = blk_mrope_pos + ulong(group) * 3u;
    device half *dst = block_k_buf + ulong(b) * D;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = tg_k[i] * (scale * (knw[i] + s.offset));
        float c = tg_k[i + pairs] * (scale * (knw[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        dst[i] = half(a * cs - c * sn);
        dst[i + pairs] = half(c * cs + a * sn);
    }
    for (uint i = idx_rotary + lane; i < D; i += 32u) {
        dst[i] = half(tg_k[i] * (scale * (knw[i] + s.offset)));
    }
}

// SIMT prefill, span 16, four 128-wide index heads, compression ratio 4.
// Reuse each query over four keys while keeping the head reduction order
// of qsa_score_blocks. Four groups along y cover disjoint sets of rows.
kernel void qsa_score_q8_tile(constant QsaShape &qsa [[buffer(0)]],
                              constant QsaRunParams &p [[buffer(1)]],
                              device const float *qk [[buffer(2)]],
                              device const half *block_k_buf [[buffer(3)]],
                              device float *scores [[buffer(4)]],
                              device const uint *stop [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    uint first = group.x * 16u + sg * 4u;
    if (*stop || first >= p.max_blocks) return;
    auto k4 = reinterpret_cast<device const half4 *>(block_k_buf);
    half4 keys[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        keys[j] = first + j < p.max_blocks ? k4[(first + j) * 32u + lane] : half4(0.0h);
    }
    float inv_sd = rsqrt(float(qsa.head_dim));
    uint start = group.y * 4u;
    for (uint t = start; t < start + 4u; ++t) {
        uint complete = (p.pos0 + t + 1u) / 4u;
        if (complete <= qsa.block_topk || first >= complete) continue;
        auto q4 = reinterpret_cast<device const float4 *>(qk + ulong(t) * 5u * 128u);
        float total[4] = {};
        for (uint h = 0; h < 4u; ++h) {
            half4 q = half4(q4[h * 32u + lane]);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                float d = simd_sum(float(dot(q, keys[j])));
                total[j] += max(d, 0.0f);
            }
        }
        if (lane == 0u) {
            for (uint j = 0; j < 4u && first + j < complete; ++j)
                scores[ulong(t) * p.score_stride + first + j] = total[j] * inv_sd;
        }
    }
}

// Compute FP32 QSA block scores: sum_h max(dot(q_idx[h], block_k[b]), 0) / sqrt(D).
// Shares each block_k[b] load across ALL p.span tokens in ONE pass (span-x less DRAM traffic!).
// Grid: ((max_blocks + 3) / 4, 1, 1), threads: (128, 1, 1) (4 blocks per TG).
kernel void qsa_score_blocks(constant QsaShape &qsa [[buffer(0)]],
                             constant QsaRunParams &p [[buffer(1)]],
                             device const float *qk [[buffer(2)]],
                             device const half *block_k_buf [[buffer(3)]],
                             device float *scores [[buffer(4)]],
                             device const uint *stop [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint b = group.x * 4u + sg;
    uint max_cb = p.pad1 ? (p.pos0 / qsa.compress_ratio) : ((p.pos0 + p.span) / qsa.compress_ratio);
    if (max_cb <= qsa.block_topk || b >= max_cb) return;

    uint D = qsa.head_dim;
    float inv_sd = rsqrt(float(D));
    if (D == 128u) {
        half4 bk = reinterpret_cast<device const half4 *>(block_k_buf)[ulong(b) * 32u + lane];
        for (uint t = 0; t < p.span; ++t) {
            uint complete_blocks = p.pad1 ? max_cb : ((p.pos0 + t + 1u) / qsa.compress_ratio);
            if (complete_blocks <= qsa.block_topk || b >= complete_blocks) continue;
            device const float4 *q4 = reinterpret_cast<device const float4 *>(qk + ulong(t) * (qsa.n_heads + 1u) * 128u);
            float total = 0.0f;
            for (uint h = 0; h < qsa.n_heads; ++h) {
                float d = simd_sum(float(dot(half4(q4[h * 32u + lane]), bk)));
                total += max(d, 0.0f);
            }
            if (lane == 0) scores[ulong(t) * p.score_stride + b] = total * inv_sd;
        }
    } else {
        device const half *bk = block_k_buf + ulong(b) * D;
        for (uint t = 0; t < p.span; ++t) {
            uint complete_blocks = p.pad1 ? max_cb : ((p.pos0 + t + 1u) / qsa.compress_ratio);
            if (complete_blocks <= qsa.block_topk || b >= complete_blocks) continue;
            device const float *qt = qk + ulong(t) * (qsa.n_heads + 1u) * D;
            float total = 0.0f;
            for (uint h = 0; h < qsa.n_heads; ++h) {
                float d = 0.0f;
                for (uint i = lane; i < D; i += 32u) d += qt[h * D + i] * float(bk[i]);
                total += max(simd_sum(d), 0.0f);
            }
            if (lane == 0) scores[ulong(t) * p.score_stride + b] = total * inv_sd;
        }
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Metal 4.1 Hardware NAX QSA block scorer for decode & verify (span = 1..16, n_heads = 4 or 16, D = 128).
// BM=32 NSG=4 (128 threads): for n_heads == 4 (Qwen4), packs 8 tokens x 4 heads = BM=32 per NAX pass
// (2x fewer block_k DRAM reads at 32K-120K!); for n_heads == 16, packs 2 tokens x 16 heads = BM=32.
// Grid: ((max_cb + 63) / 64, 1, 1), threads: (128, 1, 1).
kernel void qsa_score_blocks_nax(constant QsaShape &qsa [[buffer(0)]],
                                 constant QsaRunParams &p [[buffer(1)]],
                                 device const float *qk [[buffer(2)]],
                                 device half *block_k_buf [[buffer(3)]],
                                 device float *scores [[buffer(4)]],
                                 device const uint *stop [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 32, BN = 64, BD = 64, NSG = 4;
    uint b0 = group.x * uint(BN);
    uint max_cb = p.pad1 ? (p.pos0 / qsa.compress_ratio) : ((p.pos0 + p.span) / qsa.compress_ratio);
    if (max_cb <= qsa.block_topk || b0 >= max_cb) return;
    uint b_len = min(uint(BN), max_cb - b0);

    threadgroup half tg_q[32 * 128];  // 8 KB
    threadgroup float tg_s[32 * 64];  // 8 KB

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, 128});
    auto tQ1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        tg_q + 64, dextents<int, 2>(BD, BM), array<int, 2>{1, 128});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        block_k_buf + ulong(b0) * 128ul, dextents<int, 2>(BD, int(b_len)), array<int, 2>{1, 128});
    auto tK1 = tensor<device half, dextents<int, 2>, tensor_inline>(
        block_k_buf + ulong(b0) * 128ul + 64ul, dextents<int, 2>(BD, int(b_len)), array<int, 2>{1, 128});
    auto s_acc = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    auto tS = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_s, extents<int, BN, BM>());

    float inv_sd = rsqrt(128.0f);
    threadgroup half4 *tq4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    if (qsa.n_heads == 4u) {
        for (uint t0 = 0u; t0 < p.span; t0 += 8u) {
            uint n_tok = min(8u, p.span - t0);
            uint batch_max_cb = p.pad1 ? max_cb : ((p.pos0 + t0 + n_tok) / qsa.compress_ratio);
            if (batch_max_cb <= qsa.block_topk || b0 >= batch_max_cb) continue;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                uint idx = i * 128u + tid;
                uint row = idx >> 5;
                uint c4 = idx & 31u;
                uint ti = row >> 2;
                uint h = row & 3u;
                if (ti < n_tok) {
                    device const float4 *q4 = reinterpret_cast<device const float4 *>(
                        qk + ulong(t0 + ti) * 5ul * 128ul + ulong(h) * 128ul);
                    tq4[idx] = half4(q4[c4]);
                } else {
                    tq4[idx] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
            }
            op.run(tQ0, tK0, s_acc);
            op.run(tQ1, tK1, s_acc);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                if (s_acc.is_valid_element(i)) s_acc[i] = max(s_acc[i], 0.0f);
            }
            s_acc.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint bi = tid & 63u;
            uint ti_half = tid >> 6; // 0 or 1 -> 2x parallel token reduction across 128 threads!
            for (uint ti = ti_half; ti < n_tok; ti += 2u) {
                uint t = t0 + ti;
                uint cb = p.pad1 ? max_cb : ((p.pos0 + t + 1u) / qsa.compress_ratio);
                if (cb > qsa.block_topk && b0 + bi < cb) {
                    uint r0 = ti * 4u;
                    float tot = (tg_s[(r0 + 0u) * 64u + bi] + tg_s[(r0 + 1u) * 64u + bi])
                              + (tg_s[(r0 + 2u) * 64u + bi] + tg_s[(r0 + 3u) * 64u + bi]);
                    scores[ulong(t) * p.score_stride + b0 + bi] = tot * inv_sd;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    for (uint t0 = 0u; t0 < p.span; t0 += 2u) {
        uint n_tok = min(2u, p.span - t0);
        uint batch_max_cb = p.pad1 ? max_cb : ((p.pos0 + t0 + n_tok) / qsa.compress_ratio);
        if (batch_max_cb <= qsa.block_topk || b0 >= batch_max_cb) continue;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = i * 128u + tid;
            uint row = idx >> 5;
            uint c4 = idx & 31u;
            uint ti = row >> 4;
            uint h = row & 15u;
            if (ti < n_tok) {
                device const float4 *q4 = reinterpret_cast<device const float4 *>(
                    qk + ulong(t0 + ti) * (qsa.n_heads + 1u) * 128ul + ulong(h) * 128ul);
                tq4[idx] = half4(q4[c4]);
            } else {
                tq4[idx] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        op.run(tQ0, tK0, s_acc);
        op.run(tQ1, tK1, s_acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = max(s_acc[i], 0.0f);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bi = tid & 63u;
        uint ti = tid >> 6;
        if (ti < n_tok) {
            uint t = t0 + ti;
            uint cb = p.pad1 ? max_cb : ((p.pos0 + t + 1u) / qsa.compress_ratio);
            if (cb > qsa.block_topk && b0 + bi < cb) {
                float tot = 0.0f;
                uint r0 = ti * 16u;
                #pragma clang loop unroll(full)
                for (uint h = 0u; h < 16u; ++h) tot += tg_s[(r0 + h) * 64u + bi];
                scores[ulong(t) * p.score_stride + b0 + bi] = tot * inv_sd;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

inline uint qsa_float_to_ord(float f) {
    uint bits = as_type<uint>(f);
    uint absbits = bits & 0x7fffffffu;
    if (absbits >= 0x7f800000u) return (bits & 0x80000000u) ? 0u : 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Monotonic 2048-bin bucketizer with 7 mantissa bits (128 sub-bins/octave) across
// [2^-7 .. 512) (the active range of positive QSA scores): 33x lower atomic contention
// and keeps cutoff bucket cp0 ~ 50-100 << 2048 even at 128K-1M context!
inline uint qsa_fast_bin(uint ord) {
    if (ord < 0xBC000000u) return 0u;
    if (ord >= 0xC3FE0000u) return 2047u;
    return 1u + ((ord - 0xBC000000u) >> 16);
}

// Exact 2-pass 2048-bin FP32 radix top-k block selection per token.
// Grid: (span, 1, 1), threads: (256, 1, 1).
kernel void qsa_topk_blocks(constant QsaShape &qsa [[buffer(0)]],
                            constant QsaRunParams &p [[buffer(1)]],
                            device const float *scores [[buffer(2)]],
                            device uint *sel_blocks [[buffer(3)]],
                            device const uint *stop [[buffer(4)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || t >= p.span) return;
    uint complete_blocks = p.pad1 ? (p.pos0 / qsa.compress_ratio) : ((p.pos0 + t + 1u) / qsa.compress_ratio);
    if (complete_blocks <= qsa.block_topk) return;

    device const float *sc = scores + ulong(t) * p.score_stride;
    device uint *dst = sel_blocks + ulong(t) * qsa.block_topk;

    threadgroup uint smem[4096];
    threadgroup atomic_uint *hist2048 = reinterpret_cast<threadgroup atomic_uint *>(smem);
    threadgroup atomic_uint h256[256];
    threadgroup uint tg_sg[8];
    threadgroup uint tg_p0, tg_cp0, tg_rem, tg_pfx;
    threadgroup atomic_uint out_cnt, cand_cnt;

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
        // Rare degenerate fallback (> 2048 items in bin p0): exact remaining byte passes over DRAM.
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
    // cross-run determinism (independent of atomic_fetch_add thread ordering) and
    // sequential KV DRAM streaming locality in gqa_qsa_sparse_split.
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

// A verification span uses one 16-bit mask per block. Paired Q8 prefill
// uses two independent groups of eight rows and a byte per block in each
// bitmap. Both variants scan 15,872 blocks per chunk and emit sorted
// uint2(block_id, global_row_mask) entries. One 256-thread group per list.
template <uint Bits>
kernel void qsa_union_blocks(constant QsaShape &qsa [[buffer(0)]],
                             constant QsaRunParams &p [[buffer(1)]],
                             device const uint *sel_blocks [[buffer(2)]],
                             device uint2 *union_entries [[buffer(3)]],
                             device uint *union_count [[buffer(4)]],
                             device const uint *stop [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) {
        if (tid == 0u) union_count[group] = 0u;
        return;
    }
    constexpr uint per_word = 32u / Bits, mask = (1u << Bits) - 1u;
    constexpr uint CHUNK_BLKS = 15872u;
    threadgroup atomic_uint ht[CHUNK_BLKS / per_word];
    threadgroup uint sg_cnt[8];

    // Each group fits Bits * topk entries in the existing allocation.
    uint first = group * Bits;
    uint end = min(first + Bits, p.span);
    uint base = first * qsa.block_topk;
    uint max_cb = p.pad1 ? (p.pos0 / qsa.compress_ratio) : ((p.pos0 + end) / qsa.compress_ratio);
    // Each SIMD can finish emitting a chunk at a different time. Keep
    // the running offset private so the last lane never races readers.
    uint emitted = 0u;

    for (uint c_start = 0u; c_start < max_cb; c_start += CHUNK_BLKS) {
        uint c_len = min(CHUNK_BLKS, max_cb - c_start);
        uint n_words = (c_len + per_word - 1u) / per_word;
        for (uint i = tid; i < n_words; i += 256u) {
            atomic_store_explicit(&ht[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = first; t < end; ++t) {
            uint complete_blocks = p.pad1 ? max_cb : ((p.pos0 + t + 1u) / qsa.compress_ratio);
            bool use_sparse = (complete_blocks > qsa.block_topk);
            uint n_blks = use_sparse ? qsa.block_topk : complete_blocks;
            device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;
            uint bit = 1u << (t - first);
            for (uint bk = tid; bk < n_blks; bk += 256u) {
                uint b = use_sparse ? sb[bk] : bk;
                if (b >= c_start && b < c_start + c_len) {
                    uint rel = b - c_start;
                    atomic_fetch_or_explicit(&ht[rel / per_word], bit << ((rel % per_word) * Bits), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint w0 = (n_words * tid) >> 8;
        uint w1 = (n_words * (tid + 1u)) >> 8;
        uint my_cnt = 0u;
        for (uint w = w0; w < w1; ++w) {
            uint v = atomic_load_explicit(&ht[w], memory_order_relaxed);
            if (v) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < per_word; ++j)
                    my_cnt += uint(((v >> (j * Bits)) & mask) != 0u);
            }
        }
        uint sg_tot = simd_sum(my_cnt);
        if (lane == 0u) sg_cnt[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pos = emitted + simd_prefix_exclusive_sum(my_cnt);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            uint count = sg_cnt[k];
            if (k < sg) pos += count;
            emitted += count;
        }
        for (uint w = w0; w < w1; ++w) {
            uint v = atomic_load_explicit(&ht[w], memory_order_relaxed);
            if (!v) continue;
            uint b0 = c_start + w * per_word;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < per_word; ++j) {
                uint rows = (v >> (j * Bits)) & mask;
                if (rows) union_entries[base + pos++] = uint2(b0 + j, rows << first);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) union_count[group] = emitted;
}

template [[host_name("qsa_union_verify_blocks")]]
kernel void qsa_union_blocks<16>(constant QsaShape &, constant QsaRunParams &, device const uint *,
                                 device uint2 *, device uint *, device const uint *, uint, uint, uint, uint);
template [[host_name("qsa_union_q8_pairs")]]
kernel void qsa_union_blocks<8>(constant QsaShape &, constant QsaRunParams &, device const uint *,
                                device uint2 *, device uint *, device const uint *, uint, uint, uint, uint);

// Block-sparse online-softmax GQA with sigmoid output gate (works on Metal 3.2/4.0/4.1,
// supports both FP16 KV (s.gate == 2) and FP32 KV, handles both dense prefix tokens and
// top-k block + incomplete-tail sparse tokens).
// Grid: (s.heads, p.span, 1), threads: (256, 1, 1).
kernel void gqa_qsa_sparse_attn(constant AttentionShape &s [[buffer(0)]],
                                constant QsaShape &qsa [[buffer(1)]],
                                constant QsaRunParams &p [[buffer(2)]],
                                device const float *kv [[buffer(3)]],
                                device const float *q [[buffer(4)]],
                                device const uint *sel_blocks [[buffer(5)]],
                                device float *out [[buffer(6)]],
                                device const uint *stop [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h >= s.heads || t >= p.span) return;

    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup uint tg_pos[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint dk = s.dk;
    uint length = p.pos0 + t + 1u;
    uint R = qsa.compress_ratio;
    uint complete_blocks = length / R;
    bool use_sparse = (complete_blocks > qsa.block_topk);
    uint sparse_blk_toks = qsa.block_topk * R;
    uint tail_start = complete_blocks * R;
    uint attend_len = use_sparse ? (sparse_blk_toks + (length - tail_start)) : length;

    device const float *qt = q + ulong(t) * 2u * s.heads * dk;
    device float *ot = out + ulong(t) * s.heads * dk;
    if (tid < dk) tg_q[tid] = qt[2u * h * dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
    ulong i8_stride = gqa_kv_i8_stride(s.nk, dk);
    ulong i8_sc_off = ulong(2u * s.nk * dk);
    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = ulong(2u * s.nk * dk);
    ulong k_base = ulong(kv_h * dk);
    ulong v_base = ulong((s.nk + kv_h) * dk + tid);
    bool aligned4 = ((dk & 3u) == 0u);
    uint dk4 = dk >> 2;
    ulong kv_stride4 = ulong(2u * s.nk * dk4);
    ulong k_base4 = ulong(kv_h * dk4);
    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    device const float4 *kv4 = reinterpret_cast<device const float4 *>(kv);
    threadgroup const float4 *tg_q4 = reinterpret_cast<threadgroup const float4 *>(tg_q);
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;
    float inv_sqrt_dk = rsqrt(float(dk));

    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint tile_start = 0; tile_start < attend_len; tile_start += 256u) {
        uint tile_len = min(256u, attend_len - tile_start);
        if (tid < tile_len) {
            uint idx = tile_start + tid;
            uint tpos;
            if (!use_sparse) {
                tpos = idx;
            } else if (idx < sparse_blk_toks) {
                tpos = sb[idx / R] * R + (idx % R);
            } else {
                tpos = tail_start + (idx - sparse_blk_toks);
            }
            tg_pos[tid] = tpos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = sg; j < tile_len; j += 8u) {
            uint tpos = tg_pos[j];
            float sum = 0.0f;
            if (kv_int8) {
                ulong tb = ulong(tpos) * i8_stride;
                device const char *kp = reinterpret_cast<device const char *>(kvu + tb + k_base);
                float ksc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[kv_h]);
                for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * float(kp[i]);
                sum *= ksc;
            } else if (aligned4) {
                ulong base4 = ulong(tpos) * kv_stride4 + k_base4;
                if (kv_fp16) {
                    for (uint i = lane; i < dk4; i += 32u) sum += dot(tg_q4[i], float4(kvh4[base4 + i]));
                } else {
                    for (uint i = lane; i < dk4; i += 32u) sum += dot(tg_q4[i], kv4[base4 + i]);
                }
            } else {
                ulong base = ulong(tpos) * kv_stride + k_base;
                if (kv_fp16) {
                    for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * float(kvh[base + i]);
                } else {
                    for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * kv[base + i];
                }
            }
            float score = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32u) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32u) {
                float pv = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = pv;
                tsum += pv;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tile_sum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < dk) {
            float y = acc * alpha;
            uint j = 0;
            if (kv_int8) {
                for (; j < tile_len; ++j) {
                    ulong tb = ulong(tg_pos[j]) * i8_stride;
                    float vsc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[s.nk + kv_h]);
                    char vc = reinterpret_cast<device const char *>(kvu + tb + v_base)[0];
                    y += tg_scores[j] * (float(vc) * vsc);
                }
            } else if (kv_fp16) {
                for (; j + 3u < tile_len; j += 4u) {
                    float v0 = float(kvh[ulong(tg_pos[j + 0u]) * kv_stride + v_base]);
                    float v1 = float(kvh[ulong(tg_pos[j + 1u]) * kv_stride + v_base]);
                    float v2 = float(kvh[ulong(tg_pos[j + 2u]) * kv_stride + v_base]);
                    float v3 = float(kvh[ulong(tg_pos[j + 3u]) * kv_stride + v_base]);
                    y += tg_scores[j + 0u] * v0;
                    y += tg_scores[j + 1u] * v1;
                    y += tg_scores[j + 2u] * v2;
                    y += tg_scores[j + 3u] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * float(kvh[ulong(tg_pos[j]) * kv_stride + v_base]);
                }
            } else {
                for (; j + 3u < tile_len; j += 4u) {
                    float v0 = kv[ulong(tg_pos[j + 0u]) * kv_stride + v_base];
                    float v1 = kv[ulong(tg_pos[j + 1u]) * kv_stride + v_base];
                    float v2 = kv[ulong(tg_pos[j + 2u]) * kv_stride + v_base];
                    float v3 = kv[ulong(tg_pos[j + 3u]) * kv_stride + v_base];
                    y += tg_scores[j + 0u] * v0;
                    y += tg_scores[j + 1u] * v1;
                    y += tg_scores[j + 2u] * v2;
                    y += tg_scores[j + 3u] * v3;
                }
                for (; j < tile_len; ++j) {
                    y += tg_scores[j] * kv[ulong(tg_pos[j]) * kv_stride + v_base];
                }
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < dk) {
        ot[h * dk + tid] = (acc / l_sum) * logistic(qt[(2u * h + 1u) * dk + tid]);
    }
}

// Zero-barrier KV-shared 4-token-block vectorized FP16-KV QSA sparse attention for prefill.
// Grid: (p.span, s.nk, 1) (adjacent tokens share L2/SLC KV blocks on the same kv_h!),
// threads: (G * 32, 1, 1) where G = s.heads / s.nk <= 8, dk == 256, compress_ratio == 4.
kernel void gqa_qsa_sparse_kv(constant AttentionShape &s [[buffer(0)]],
                              constant QsaShape &qsa [[buffer(1)]],
                              constant QsaRunParams &p [[buffer(2)]],
                              device const float *kv [[buffer(3)]],
                              device const float *q [[buffer(4)]],
                              device const uint *sel_blocks [[buffer(5)]],
                              device float *out [[buffer(6)]],
                              device const uint *stop [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint t = group.x;
    uint kv_h = group.y;
    uint G = s.heads / s.nk;
    if (t >= p.span || kv_h >= s.nk || sg >= G) return;
    uint h = kv_h * G + sg;

    uint length = p.pos0 + t + 1u;
    uint complete_blocks = length >> 2;
    bool use_sparse = (complete_blocks > qsa.block_topk);
    uint n_blks = use_sparse ? qsa.block_topk : complete_blocks;
    uint tail_start = complete_blocks << 2;

    device const float *qt = q + ulong(t) * 2u * s.heads * 256u;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(qt + 2u * h * 256u);
    float4 qa = q4[lane];
    float4 qb = q4[lane + 32u];

    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    ulong kv_stride4 = ulong(2u * s.nk * 64u);
    ulong k_base4 = ulong(kv_h * 64u);
    ulong v_base4 = ulong((s.nk + kv_h) * 64u);
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;
    float inv_sqrt_dk = rsqrt(256.0f);

    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    for (uint bk = 0u; bk < n_blks; ++bk) {
        uint bpos = (use_sparse ? sb[bk] : bk) << 2;
        ulong k0 = ulong(bpos + 0u) * kv_stride4 + k_base4;
        ulong k1 = ulong(bpos + 1u) * kv_stride4 + k_base4;
        ulong k2 = ulong(bpos + 2u) * kv_stride4 + k_base4;
        ulong k3 = ulong(bpos + 3u) * kv_stride4 + k_base4;
        float sc0 = simd_sum(dot(qa, float4(kvh4[k0 + lane])) + dot(qb, float4(kvh4[k0 + 32u + lane]))) * inv_sqrt_dk;
        float sc1 = simd_sum(dot(qa, float4(kvh4[k1 + lane])) + dot(qb, float4(kvh4[k1 + 32u + lane]))) * inv_sqrt_dk;
        float sc2 = simd_sum(dot(qa, float4(kvh4[k2 + lane])) + dot(qb, float4(kvh4[k2 + 32u + lane]))) * inv_sqrt_dk;
        float sc3 = simd_sum(dot(qa, float4(kvh4[k3 + lane])) + dot(qb, float4(kvh4[k3 + 32u + lane]))) * inv_sqrt_dk;
        float mt = max(max(sc0, sc1), max(sc2, sc3));
        float mn = max(m, mt);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
        float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
        float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
        float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
        m = mn;
        l = l * alpha + (p0 + p1 + p2 + p3);
        ulong v0 = ulong(bpos + 0u) * kv_stride4 + v_base4;
        ulong v1 = ulong(bpos + 1u) * kv_stride4 + v_base4;
        ulong v2 = ulong(bpos + 2u) * kv_stride4 + v_base4;
        ulong v3 = ulong(bpos + 3u) * kv_stride4 + v_base4;
        acc_a = fma(p3, float4(kvh4[v3 + lane]),       fma(p2, float4(kvh4[v2 + lane]),       fma(p1, float4(kvh4[v1 + lane]),       fma(p0, float4(kvh4[v0 + lane]),       acc_a * alpha))));
        acc_b = fma(p3, float4(kvh4[v3 + 32u + lane]), fma(p2, float4(kvh4[v2 + 32u + lane]), fma(p1, float4(kvh4[v1 + 32u + lane]), fma(p0, float4(kvh4[v0 + 32u + lane]), acc_b * alpha))));
    }

    for (uint tpos = tail_start; tpos < length; ++tpos) {
        ulong kb = ulong(tpos) * kv_stride4 + k_base4;
        float sc = simd_sum(dot(qa, float4(kvh4[kb + lane])) + dot(qb, float4(kvh4[kb + 32u + lane]))) * inv_sqrt_dk;
        float mn = max(m, sc);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
        m = mn;
        l = l * alpha + pv;
        ulong vb = ulong(tpos) * kv_stride4 + v_base4;
        acc_a = fma(pv, float4(kvh4[vb + lane]),       acc_a * alpha);
        acc_b = fma(pv, float4(kvh4[vb + 32u + lane]), acc_b * alpha);
    }

    float inv_l = 1.0f / l;
    device const float4 *g4 = reinterpret_cast<device const float4 *>(qt + (2u * h + 1u) * 256u);
    float4 ga = g4[lane];
    float4 gb = g4[lane + 32u];
    float4 siga = float4(logistic(ga.x), logistic(ga.y), logistic(ga.z), logistic(ga.w));
    float4 sigb = float4(logistic(gb.x), logistic(gb.y), logistic(gb.z), logistic(gb.w));
    device float4 *out4 = reinterpret_cast<device float4 *>(out + (ulong(t) * s.heads + h) * 256u);
    out4[lane] = (acc_a * inv_l) * siga;
    out4[lane + 32u] = (acc_b * inv_l) * sigb;
}

// Zero-barrier Split-K KV-shared 4-token-block FP16-KV QSA sparse attention for decode.
// Grid: (s.nk, splits, p.span), threads: (G * 32, 1, 1). Feeds directly into `gqa_flash_reduce`.
kernel void gqa_qsa_sparse_split(constant AttentionShape &s [[buffer(0)]],
                                 constant QsaShape &qsa [[buffer(1)]],
                                 constant QsaRunParams &p [[buffer(2)]],
                                 device const float *kv [[buffer(3)]],
                                 device const float *q [[buffer(4)]],
                                 device const uint *sel_blocks [[buffer(5)]],
                                 device float *partials [[buffer(6)]],
                                 device const uint *stop [[buffer(7)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint t = group.z;
    uint splits = p.pad0;
    uint G = s.heads / s.nk;
    if (kv_h >= s.nk || sp >= splits || t >= p.span || sg >= G) return;
    uint h = kv_h * G + sg;

    uint length = p.pos0 + t + 1u;
    uint complete_blocks = length >> 2;
    bool use_sparse = (complete_blocks > qsa.block_topk);
    uint n_blks = use_sparse ? qsa.block_topk : complete_blocks;
    uint tail_start = complete_blocks << 2;
    uint bk0 = (n_blks * sp) / splits;
    uint bk1 = (n_blks * (sp + 1u)) / splits;
    bool do_tail = (sp + 1u == splits) && (tail_start < length);

    ulong p_stride = 260ul; // dk(256) + 4
    device float *dst = partials + ((ulong(t) * s.heads + h) * splits + sp) * p_stride;
    if (bk0 >= bk1 && !do_tail) {
        if (lane == 0) {
            dst[256u] = -INFINITY;
            dst[257u] = 0.0f;
        }
        return;
    }

    device const float *qt = q + ulong(t) * 2u * s.heads * 256u;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(qt + 2u * h * 256u);
    float inv_sqrt_dk = rsqrt(256.0f);
    half4 qa = half4(q4[lane * 2u] * inv_sqrt_dk);
    half4 qb = half4(q4[lane * 2u + 1u] * inv_sqrt_dk);

    device const uint4 *kvu4 = reinterpret_cast<device const uint4 *>(kv);
    ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
    ulong k_base_u4 = ulong(kv_h * 32u);
    ulong v_base_u4 = ulong((s.nk + kv_h) * 32u);
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;

    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (s.gate == 3u) {
        device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
        ulong i8_stride = gqa_kv_i8_stride(s.nk, 256u);
        ulong i8_k_off = ulong(kv_h) * 256u;
        ulong i8_v_off = ulong(s.nk + kv_h) * 256u;
        ulong i8_sc_off = ulong(2u * s.nk * 256u);
        for (uint bk = bk0; bk < bk1; ++bk) {
            uint bpos = (use_sparse ? sb[bk] : bk) << 2;
            float scs[4];
            float vscs[4];
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 4u; ++sub) {
                ulong tb = ulong(bpos + sub) * i8_stride;
                device const char4 *kp = reinterpret_cast<device const char4 *>(kvu + tb + i8_k_off);
                device const half *sp_ptr = reinterpret_cast<device const half *>(kvu + tb + i8_sc_off);
                half4 ka = half4(kp[lane * 2u]);
                half4 kb = half4(kp[lane * 2u + 1u]);
                scs[sub] = simd_sum(float(dot(qa, ka) + dot(qb, kb))) * float(sp_ptr[kv_h]);
                vscs[sub] = float(sp_ptr[s.nk + kv_h]);
            }
            float mt = max(max(scs[0], scs[1]), max(scs[2], scs[3]));
            float mn = max(m, mt);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float p0 = isfinite(mn) ? exp(scs[0] - mn) : 0.0f;
            float p1 = isfinite(mn) ? exp(scs[1] - mn) : 0.0f;
            float p2 = isfinite(mn) ? exp(scs[2] - mn) : 0.0f;
            float p3 = isfinite(mn) ? exp(scs[3] - mn) : 0.0f;
            m = mn;
            l = l * alpha + (p0 + p1 + p2 + p3);
            acc_a *= alpha;
            acc_b *= alpha;
            float ps[4] = {p0 * vscs[0], p1 * vscs[1], p2 * vscs[2], p3 * vscs[3]};
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 4u; ++sub) {
                ulong tb = ulong(bpos + sub) * i8_stride;
                device const char4 *vp = reinterpret_cast<device const char4 *>(kvu + tb + i8_v_off);
                acc_a = fma(ps[sub], float4(vp[lane * 2u]), acc_a);
                acc_b = fma(ps[sub], float4(vp[lane * 2u + 1u]), acc_b);
            }
        }
        if (do_tail) {
            for (uint tpos = tail_start; tpos < length; ++tpos) {
                ulong tb = ulong(tpos) * i8_stride;
                device const char4 *kp = reinterpret_cast<device const char4 *>(kvu + tb + i8_k_off);
                device const char4 *vp = reinterpret_cast<device const char4 *>(kvu + tb + i8_v_off);
                device const half *sp_ptr = reinterpret_cast<device const half *>(kvu + tb + i8_sc_off);
                float sc = simd_sum(float(dot(qa, half4(kp[lane * 2u])) + dot(qb, half4(kp[lane * 2u + 1u])))) * float(sp_ptr[kv_h]);
                float mn = max(m, sc);
                float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m = mn;
                l = l * alpha + pv;
                float wv = pv * float(sp_ptr[s.nk + kv_h]);
                acc_a = fma(wv, float4(vp[lane * 2u]), acc_a * alpha);
                acc_b = fma(wv, float4(vp[lane * 2u + 1u]), acc_b * alpha);
            }
        }
        device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
        dst4[lane * 2u] = acc_a;
        dst4[lane * 2u + 1u] = acc_b;
        if (lane == 0) {
            dst[256u] = m;
            dst[257u] = l;
        }
        return;
    }

    for (uint bk = bk0; bk < bk1; ++bk) {
        uint bpos = (use_sparse ? sb[bk] : bk) << 2;
        uint4 uk0 = kvu4[ulong(bpos + 0u) * kv_stride_u4 + k_base_u4 + lane];
        uint4 uk1 = kvu4[ulong(bpos + 1u) * kv_stride_u4 + k_base_u4 + lane];
        uint4 uk2 = kvu4[ulong(bpos + 2u) * kv_stride_u4 + k_base_u4 + lane];
        uint4 uk3 = kvu4[ulong(bpos + 3u) * kv_stride_u4 + k_base_u4 + lane];
        float sc0 = simd_sum(float(dot(qa, as_type<half4>(uk0.xy)) + dot(qb, as_type<half4>(uk0.zw))));
        float sc1 = simd_sum(float(dot(qa, as_type<half4>(uk1.xy)) + dot(qb, as_type<half4>(uk1.zw))));
        float sc2 = simd_sum(float(dot(qa, as_type<half4>(uk2.xy)) + dot(qb, as_type<half4>(uk2.zw))));
        float sc3 = simd_sum(float(dot(qa, as_type<half4>(uk3.xy)) + dot(qb, as_type<half4>(uk3.zw))));
        float mt = max(max(sc0, sc1), max(sc2, sc3));
        float mn = max(m, mt);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float p0 = isfinite(mn) ? exp(sc0 - mn) : 0.0f;
        float p1 = isfinite(mn) ? exp(sc1 - mn) : 0.0f;
        float p2 = isfinite(mn) ? exp(sc2 - mn) : 0.0f;
        float p3 = isfinite(mn) ? exp(sc3 - mn) : 0.0f;
        m = mn;
        l = l * alpha + (p0 + p1 + p2 + p3);
        uint4 uv0 = kvu4[ulong(bpos + 0u) * kv_stride_u4 + v_base_u4 + lane];
        uint4 uv1 = kvu4[ulong(bpos + 1u) * kv_stride_u4 + v_base_u4 + lane];
        uint4 uv2 = kvu4[ulong(bpos + 2u) * kv_stride_u4 + v_base_u4 + lane];
        uint4 uv3 = kvu4[ulong(bpos + 3u) * kv_stride_u4 + v_base_u4 + lane];
        acc_a = fma(p3, float4(as_type<half4>(uv3.xy)), fma(p2, float4(as_type<half4>(uv2.xy)), fma(p1, float4(as_type<half4>(uv1.xy)), fma(p0, float4(as_type<half4>(uv0.xy)), acc_a * alpha))));
        acc_b = fma(p3, float4(as_type<half4>(uv3.zw)), fma(p2, float4(as_type<half4>(uv2.zw)), fma(p1, float4(as_type<half4>(uv1.zw)), fma(p0, float4(as_type<half4>(uv0.zw)), acc_b * alpha))));
    }

    if (do_tail) {
        for (uint tpos = tail_start; tpos < length; ++tpos) {
            uint4 uk = kvu4[ulong(tpos) * kv_stride_u4 + k_base_u4 + lane];
            float sc = simd_sum(float(dot(qa, as_type<half4>(uk.xy)) + dot(qb, as_type<half4>(uk.zw))));
            float mn = max(m, sc);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
            m = mn;
            l = l * alpha + pv;
            uint4 uv = kvu4[ulong(tpos) * kv_stride_u4 + v_base_u4 + lane];
            acc_a = fma(pv, float4(as_type<half4>(uv.xy)), acc_a * alpha);
            acc_b = fma(pv, float4(as_type<half4>(uv.zw)), acc_b * alpha);
        }
    }

    device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
    dst4[lane * 2u] = acc_a;
    dst4[lane * 2u + 1u] = acc_b;
    if (lane == 0) {
        dst[256u] = m;
        dst[257u] = l;
    }
}

// Multi-token union-block Split-K FP16-KV QSA sparse attention for speculative verification
// (span = 2..=16). Processes 2 tokens per TG over deduplicated uint2 union_entries.
template <uint N>
inline void gqa_qsa_sparse_split_multi_impl(constant AttentionShape &s,
                                            constant QsaShape &qsa,
                                            constant QsaRunParams &p,
                                            device const float *kv,
                                            device const float *q,
                                            device const uint2 *union_entries,
                                            device float *partials,
                                            device const uint *stop,
                                            device const uint *union_count,
                                            constant TreeMeta &tree,
                                            uint3 group,
                                            uint lane,
                                            uint sg) {
    if (*stop) return;
    uint kv_h = group.x;
    uint sp = group.y;
    uint t0 = group.z * N;
    uint splits = p.pad0;
    uint G = s.heads / s.nk;
    if (kv_h >= s.nk || sp >= splits || t0 >= p.span || sg >= G) return;
    uint h = kv_h * G + sg;
    uint n_tok = min(N, p.span - t0);
    uint tile_bits = (1u << n_tok) - 1u;

    uint U = union_count[0];
    uint u0 = (U * sp) / splits;
    uint u1 = (U * (sp + 1u)) / splits;
    bool last_sp = (sp + 1u == splits);

    float inv_sqrt_dk = rsqrt(256.0f);
    half4 qa[N], qb[N];
    float4 acc_a[N], acc_b[N];
    float m[N], l[N];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < N; ++j) {
        if (j < n_tok) {
            device const float *qt = q + ulong(t0 + j) * 2u * s.heads * 256u;
            device const float4 *q4 = reinterpret_cast<device const float4 *>(qt + 2u * h * 256u);
            qa[j] = half4(q4[lane * 2u] * inv_sqrt_dk);
            qb[j] = half4(q4[lane * 2u + 1u] * inv_sqrt_dk);
        } else {
            qa[j] = half4(0.0h);
            qb[j] = half4(0.0h);
        }
        acc_a[j] = float4(0.0f);
        acc_b[j] = float4(0.0f);
        m[j] = -INFINITY;
        l[j] = 0.0f;
    }

    device const uint4 *kvu4 = reinterpret_cast<device const uint4 *>(kv);
    ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
    ulong k_base_u4 = ulong(kv_h * 32u);
    ulong v_base_u4 = ulong((s.nk + kv_h) * 32u);
    bool kv_int8 = (s.gate == 3u);
    device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
    ulong i8_stride = gqa_kv_i8_stride(s.nk, 256u);
    ulong i8_k_off = ulong(kv_h) * 256u;
    ulong i8_v_off = ulong(s.nk + kv_h) * 256u;
    ulong i8_sc_off = ulong(2u * s.nk * 256u);

    for (uint u = u0; u < u1; ++u) {
        uint2 ent = union_entries[u];
        uint mask = ent.y >> t0;
        if ((mask & tile_bits) == 0u) continue;
        uint bpos = ent.x << 2;
        #pragma clang loop unroll(full)
        for (uint half_blk = 0u; half_blk < 4u; half_blk += 2u) {
            half4 ka0, kb0, ka1, kb1;
            float ksc0 = 1.0f, ksc1 = 1.0f, vsc0 = 1.0f, vsc1 = 1.0f;
            if (kv_int8) {
                ulong tb0 = ulong(bpos + half_blk + 0u) * i8_stride;
                device const char4 *kp0 = reinterpret_cast<device const char4 *>(kvu + tb0 + i8_k_off);
                device const half *sp0 = reinterpret_cast<device const half *>(kvu + tb0 + i8_sc_off);
                ka0 = half4(kp0[lane * 2u]); kb0 = half4(kp0[lane * 2u + 1u]);
                ksc0 = float(sp0[kv_h]); vsc0 = float(sp0[s.nk + kv_h]);
            } else {
                uint4 uk0 = kvu4[ulong(bpos + half_blk + 0u) * kv_stride_u4 + k_base_u4 + lane];
                ka0 = as_type<half4>(uk0.xy); kb0 = as_type<half4>(uk0.zw);
            }
            float s0[N];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < N; ++j) {
                s0[j] = ((mask & (1u << j)) != 0u) ? (simd_sum(float(dot(qa[j], ka0) + dot(qb[j], kb0))) * ksc0) : -INFINITY;
            }
            if (kv_int8) {
                ulong tb1 = ulong(bpos + half_blk + 1u) * i8_stride;
                device const char4 *kp1 = reinterpret_cast<device const char4 *>(kvu + tb1 + i8_k_off);
                device const half *sp1 = reinterpret_cast<device const half *>(kvu + tb1 + i8_sc_off);
                ka1 = half4(kp1[lane * 2u]); kb1 = half4(kp1[lane * 2u + 1u]);
                ksc1 = float(sp1[kv_h]); vsc1 = float(sp1[s.nk + kv_h]);
            } else {
                uint4 uk1 = kvu4[ulong(bpos + half_blk + 1u) * kv_stride_u4 + k_base_u4 + lane];
                ka1 = as_type<half4>(uk1.xy); kb1 = as_type<half4>(uk1.zw);
            }
            float p0[N], p1[N], al[N];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < N; ++j) {
                if ((mask & (1u << j)) == 0u) {
                    al[j] = 1.0f; p0[j] = 0.0f; p1[j] = 0.0f;
                    continue;
                }
                float s1 = simd_sum(float(dot(qa[j], ka1) + dot(qb[j], kb1))) * ksc1;
                float mn = max(m[j], max(s0[j], s1));
                float alpha = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
                float w0 = isfinite(mn) ? exp(s0[j] - mn) : 0.0f;
                float w1 = isfinite(mn) ? exp(s1 - mn) : 0.0f;
                m[j] = mn;
                l[j] = l[j] * alpha + (w0 + w1);
                al[j] = alpha; p0[j] = w0 * vsc0; p1[j] = w1 * vsc1;
            }
            float4 va0, vb0, va1, vb1;
            if (kv_int8) {
                ulong tb0 = ulong(bpos + half_blk + 0u) * i8_stride;
                device const char4 *vp0 = reinterpret_cast<device const char4 *>(kvu + tb0 + i8_v_off);
                va0 = float4(vp0[lane * 2u]); vb0 = float4(vp0[lane * 2u + 1u]);
            } else {
                uint4 uv0 = kvu4[ulong(bpos + half_blk + 0u) * kv_stride_u4 + v_base_u4 + lane];
                va0 = float4(as_type<half4>(uv0.xy)); vb0 = float4(as_type<half4>(uv0.zw));
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < N; ++j) {
                if ((mask & (1u << j)) == 0u) continue;
                acc_a[j] = fma(p0[j], va0, acc_a[j] * al[j]);
                acc_b[j] = fma(p0[j], vb0, acc_b[j] * al[j]);
            }
            if (kv_int8) {
                ulong tb1 = ulong(bpos + half_blk + 1u) * i8_stride;
                device const char4 *vp1 = reinterpret_cast<device const char4 *>(kvu + tb1 + i8_v_off);
                va1 = float4(vp1[lane * 2u]); vb1 = float4(vp1[lane * 2u + 1u]);
            } else {
                uint4 uv1 = kvu4[ulong(bpos + half_blk + 1u) * kv_stride_u4 + v_base_u4 + lane];
                va1 = float4(as_type<half4>(uv1.xy)); vb1 = float4(as_type<half4>(uv1.zw));
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < N; ++j) {
                if ((mask & (1u << j)) == 0u) continue;
                acc_a[j] = fma(p1[j], va1, acc_a[j]);
                acc_b[j] = fma(p1[j], vb1, acc_b[j]);
            }
        }
    }

    if (last_sp) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < N; ++j) {
            if (j >= n_tok) break;
            uint tok = t0 + j;
            uint t_start = tree.enabled ? ((p.pos0 >> 2) << 2) : (((p.pos0 + tok + 1u) >> 2) << 2);
            uint t_end = tree.enabled ? (p.pos0 + p.span) : (p.pos0 + tok + 1u);
            uint anc = tree.enabled ? uint(tree.anc_mask[tok]) : 0u;
            for (uint tpos = t_start; tpos < t_end; ++tpos) {
                if (tree.enabled && tpos >= p.pos0 && ((anc & (1u << (tpos - p.pos0))) == 0u)) continue;
                float sc, vsc = 1.0f;
                float4 va, vb;
                if (kv_int8) {
                    ulong tb = ulong(tpos) * i8_stride;
                    device const char4 *kp = reinterpret_cast<device const char4 *>(kvu + tb + i8_k_off);
                    device const char4 *vp = reinterpret_cast<device const char4 *>(kvu + tb + i8_v_off);
                    device const half *sp_ptr = reinterpret_cast<device const half *>(kvu + tb + i8_sc_off);
                    sc = simd_sum(float(dot(qa[j], half4(kp[lane * 2u])) + dot(qb[j], half4(kp[lane * 2u + 1u])))) * float(sp_ptr[kv_h]);
                    vsc = float(sp_ptr[s.nk + kv_h]);
                    va = float4(vp[lane * 2u]); vb = float4(vp[lane * 2u + 1u]);
                } else {
                    uint4 uk = kvu4[ulong(tpos) * kv_stride_u4 + k_base_u4 + lane];
                    sc = simd_sum(float(dot(qa[j], as_type<half4>(uk.xy)) + dot(qb[j], as_type<half4>(uk.zw))));
                    uint4 uv = kvu4[ulong(tpos) * kv_stride_u4 + v_base_u4 + lane];
                    va = float4(as_type<half4>(uv.xy)); vb = float4(as_type<half4>(uv.zw));
                }
                float mn = max(m[j], sc);
                float alpha = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
                float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                m[j] = mn;
                l[j] = l[j] * alpha + pv;
                acc_a[j] = fma(pv * vsc, va, acc_a[j] * alpha);
                acc_b[j] = fma(pv * vsc, vb, acc_b[j] * alpha);
            }
        }
    }

    ulong p_stride = 260ul;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < N; ++j) {
        if (j >= n_tok) break;
        device float *dst = partials + ((ulong(t0 + j) * s.heads + h) * splits + sp) * p_stride;
        device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
        dst4[lane * 2u] = acc_a[j];
        dst4[lane * 2u + 1u] = acc_b[j];
        if (lane == 0) {
            dst[256u] = m[j];
            dst[257u] = l[j];
        }
    }
}

kernel void gqa_qsa_sparse_split_multi(constant AttentionShape &s [[buffer(0)]],
                                       constant QsaShape &qsa [[buffer(1)]],
                                       constant QsaRunParams &p [[buffer(2)]],
                                       device const float *kv [[buffer(3)]],
                                       device const float *q [[buffer(4)]],
                                       device const uint2 *union_entries [[buffer(5)]],
                                       device float *partials [[buffer(6)]],
                                       device const uint *stop [[buffer(7)]],
                                       device const uint *union_count [[buffer(8)]],
                                       constant TreeMeta &tree [[buffer(9)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    gqa_qsa_sparse_split_multi_impl<2>(s, qsa, p, kv, q, union_entries, partials, stop, union_count, tree, group, lane, sg);
}

// Shared-SRAM 8-Q-head x 4-token union-block Split-K FP16-KV QSA sparse attention (G == 8, dk == 256):
// Streams each union block into 4 KB SRAM ONCE across all 8 Q-heads and 4 tokens with low
// register pressure (256 threads/TG, streaming V one token at a time from SRAM).
// Grid: (s.nk, splits, (span + 3) / 4), threads: (256, 1, 1).
kernel void gqa_qsa_sparse_split_sram(constant AttentionShape &s [[buffer(0)]],
                                      constant QsaShape &qsa [[buffer(1)]],
                                      constant QsaRunParams &p [[buffer(2)]],
                                      device const float *kv [[buffer(3)]],
                                      device const float *q [[buffer(4)]],
                                      device const uint2 *union_entries [[buffer(5)]],
                                      device float *partials [[buffer(6)]],
                                      device const uint *stop [[buffer(7)]],
                                      device const uint *union_count [[buffer(8)]],
                                      constant TreeMeta &tree [[buffer(9)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint4 tg_k[128];
    threadgroup uint4 tg_v[128];
    uint kv_h = group.x;
    uint sp = group.y;
    uint t0 = group.z * 4u;
    uint h = kv_h * 8u + sg;
    uint splits = p.pad0;
    if (kv_h >= s.nk || sp >= splits || t0 >= p.span) return;
    uint n_tok = min(4u, p.span - t0);
    uint tile_bits = (1u << n_tok) - 1u;

    uint list = p.paired ? t0 / 8u : 0u;
    uint base = list * 8u * qsa.block_topk;
    uint U = union_count[list];
    uint u0 = base + (U * sp) / splits;
    uint u1 = base + (U * (sp + 1u)) / splits;
    bool last_sp = (sp + 1u == splits);

    float inv_sd = rsqrt(256.0f);
    half4 qa[4], qb[4];
    float4 aa[4], ab[4];
    float m[4], l[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j < n_tok) {
            device const float4 *qj = reinterpret_cast<device const float4 *>(q + (ulong(t0 + j) * 2u * s.heads + 2u * h) * 256u);
            qa[j] = half4(qj[lane * 2u] * inv_sd);
            qb[j] = half4(qj[lane * 2u + 1u] * inv_sd);
        } else {
            qa[j] = half4(0.0h);
            qb[j] = half4(0.0h);
        }
        aa[j] = float4(0.0f); ab[j] = float4(0.0f);
        m[j] = -INFINITY; l[j] = 0.0f;
    }

    device const uint4 *kvu4 = reinterpret_cast<device const uint4 *>(kv);
    ulong kv_stride_u4 = ulong(2u * s.nk * 32u);
    ulong k_base_u4 = ulong(kv_h * 32u);
    ulong v_base_u4 = ulong((s.nk + kv_h) * 32u);
    uint tk = (tid & 127u) >> 5;
    uint lane_kv = tid & 31u;
    bool load_v = (tid >= 128u);

    for (uint u = u0; u < u1; ++u) {
        uint2 ent = union_entries[u];
        uint my_mask = (ent.y >> t0) & tile_bits;
        if (my_mask == 0u) continue;
        uint bpos = ent.x << 2;
        if (!load_v) tg_k[tk * 32u + lane_kv] = kvu4[ulong(bpos + tk) * kv_stride_u4 + k_base_u4 + lane_kv];
        else         tg_v[tk * 32u + lane_kv] = kvu4[ulong(bpos + tk) * kv_stride_u4 + v_base_u4 + lane_kv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 uk0 = tg_k[0u * 32u + lane], uk1 = tg_k[1u * 32u + lane];
        uint4 uk2 = tg_k[2u * 32u + lane], uk3 = tg_k[3u * 32u + lane];
        half4 ka0 = as_type<half4>(uk0.xy), kb0 = as_type<half4>(uk0.zw);
        half4 ka1 = as_type<half4>(uk1.xy), kb1 = as_type<half4>(uk1.zw);
        half4 ka2 = as_type<half4>(uk2.xy), kb2 = as_type<half4>(uk2.zw);
        half4 ka3 = as_type<half4>(uk3.xy), kb3 = as_type<half4>(uk3.zw);
        float p0[4], p1[4], p2[4], p3[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if ((my_mask & (1u << j)) == 0u) continue;
            float s0 = simd_sum(float(dot(qa[j], ka0) + dot(qb[j], kb0)));
            float s1 = simd_sum(float(dot(qa[j], ka1) + dot(qb[j], kb1)));
            float s2 = simd_sum(float(dot(qa[j], ka2) + dot(qb[j], kb2)));
            float s3 = simd_sum(float(dot(qa[j], ka3) + dot(qb[j], kb3)));
            float mn = max(m[j], max(max(s0, s1), max(s2, s3)));
            float al = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
            p0[j] = isfinite(mn) ? exp(s0 - mn) : 0.0f;
            p1[j] = isfinite(mn) ? exp(s1 - mn) : 0.0f;
            p2[j] = isfinite(mn) ? exp(s2 - mn) : 0.0f;
            p3[j] = isfinite(mn) ? exp(s3 - mn) : 0.0f;
            m[j] = mn; l[j] = l[j] * al + ((p0[j] + p1[j]) + (p2[j] + p3[j]));
            aa[j] *= al; ab[j] *= al;
        }
        {
            uint4 uv = tg_v[0u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if ((my_mask & (1u << j)) != 0u) { aa[j] = fma(p0[j], va, aa[j]); ab[j] = fma(p0[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[1u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if ((my_mask & (1u << j)) != 0u) { aa[j] = fma(p1[j], va, aa[j]); ab[j] = fma(p1[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[2u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if ((my_mask & (1u << j)) != 0u) { aa[j] = fma(p2[j], va, aa[j]); ab[j] = fma(p2[j], vb, ab[j]); }
        }
        {
            uint4 uv = tg_v[3u * 32u + lane];
            float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) if ((my_mask & (1u << j)) != 0u) { aa[j] = fma(p3[j], va, aa[j]); ab[j] = fma(p3[j], vb, ab[j]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (last_sp && n_tok > 0u) {
        if (tree.enabled) {
            uint tail_start = (p.pos0 >> 2) << 2;
            uint end_pos = p.pos0 + p.span;
            for (uint tpos = tail_start; tpos < end_pos; ++tpos) {
                uint4 uk = kvu4[ulong(tpos) * kv_stride_u4 + k_base_u4 + lane];
                uint4 uv = kvu4[ulong(tpos) * kv_stride_u4 + v_base_u4 + lane];
                half4 ka = as_type<half4>(uk.xy), kb = as_type<half4>(uk.zw);
                float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    if (j >= n_tok) break;
                    uint anc = uint(tree.anc_mask[t0 + j]);
                    if (tpos >= p.pos0 && ((anc & (1u << (tpos - p.pos0))) == 0u)) continue;
                    float sc = simd_sum(float(dot(qa[j], ka) + dot(qb[j], kb)));
                    float mn = max(m[j], sc);
                    float al = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
                    float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[j] = mn; l[j] = l[j] * al + pv;
                    aa[j] = fma(pv, va, aa[j] * al); ab[j] = fma(pv, vb, ab[j] * al);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (j >= n_tok) break;
                uint length = p.pos0 + t0 + j + 1u;
                uint tail_start = (length >> 2) << 2;
                for (uint tpos = tail_start; tpos < length; ++tpos) {
                    uint4 uk = kvu4[ulong(tpos) * kv_stride_u4 + k_base_u4 + lane];
                    uint4 uv = kvu4[ulong(tpos) * kv_stride_u4 + v_base_u4 + lane];
                    half4 ka = as_type<half4>(uk.xy), kb = as_type<half4>(uk.zw);
                    float4 va = float4(as_type<half4>(uv.xy)), vb = float4(as_type<half4>(uv.zw));
                    float sc = simd_sum(float(dot(qa[j], ka) + dot(qb[j], kb)));
                    float mn = max(m[j], sc);
                    float al = (m[j] == -INFINITY) ? 0.0f : exp(m[j] - mn);
                    float pv = isfinite(mn) ? exp(sc - mn) : 0.0f;
                    m[j] = mn; l[j] = l[j] * al + pv;
                    aa[j] = fma(pv, va, aa[j] * al); ab[j] = fma(pv, vb, ab[j] * al);
                }
            }
        }
    }

    if (n_tok > 0u) {
        ulong ps = 260ul;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j >= n_tok) break;
            device float *dj = partials + ((ulong(t0 + j) * s.heads + h) * splits + sp) * ps;
            reinterpret_cast<device float4 *>(dj)[lane * 2u] = aa[j];
            reinterpret_cast<device float4 *>(dj)[lane * 2u + 1u] = ab[j];
            if (lane == 0) { dj[256u] = m[j]; dj[257u] = l[j]; }
        }
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Metal 4.1 Hardware NAX Split-K QSA Block-Sparse FlashAttention for speculative verify / tree (span = 2..16, G == 8, dk == 256, FP16 KV).
// Packs ALL 8 Q-heads x 8 tokens = BM=64 rows per TG (NSG=8, 256 threads, 25.25 KB SRAM):
// reads every union KV block ONCE from DRAM across all 8 Q-heads x 8 tokens (4x less DRAM traffic at M=8 & M=16!),
// double-buffers V tiles, runs full 64x64x64 hardware NAX for QK^T and PV, and feeds directly into GqaFlashReduce!
// Grid: (s.nk, splits, (span + 7) / 8), threads: (256, 1, 1).
kernel void gqa_qsa_sparse_split_nax(constant AttentionShape &s [[buffer(0)]],
                                     constant QsaShape &qsa [[buffer(1)]],
                                     constant QsaRunParams &p [[buffer(2)]],
                                     device const float *kv [[buffer(3)]],
                                     device const float *q [[buffer(4)]],
                                     device const uint2 *union_entries [[buffer(5)]],
                                     device float *partials [[buffer(6)]],
                                     device const uint *stop [[buffer(7)]],
                                     device const uint *union_count [[buffer(8)]],
                                     constant TreeMeta &tree [[buffer(9)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 64, BK = 64, BD = 64, NSG = 8;
    uint span = p.span;
    uint splits = p.pad0;
    uint kv_h = group.x;
    uint sp = group.y;
    uint tok0 = group.z * 8u;
    if (kv_h >= s.nk || sp >= splits || tok0 >= span || span < 2u || span > 16u) return;
    uint n_tok = min(8u, span - tok0);
    uint q_base = kv_h * 8u;

    // 25.25 KB total SRAM (< 32 KB): smem_main aliases (tg_q + tg_k), tg_s, double-buffered tg_v[2], and tg_o!
    threadgroup uint  smem_main[4096];
    threadgroup half *tg_q   = reinterpret_cast<threadgroup half *>(smem_main);         // 8 KB [64 * 64]
    threadgroup half *tg_k   = reinterpret_cast<threadgroup half *>(smem_main + 2048);  // 8 KB [64 * 64]
    threadgroup half *tg_v0  = reinterpret_cast<threadgroup half *>(smem_main);         // 8 KB [64 * 64]
    threadgroup half *tg_v1  = reinterpret_cast<threadgroup half *>(smem_main + 2048);  // 8 KB [64 * 64]
    threadgroup float *tg_s  = reinterpret_cast<threadgroup float *>(smem_main);        // 16 KB [64 * 64]
    threadgroup half  tg_p[BM * BK];                                                    // 8 KB [64 * 64]
    threadgroup uint  tg_pos[BK];
    threadgroup uint  tg_bmask[BK];
    threadgroup half  tg_ksc[BK];
    threadgroup half  tg_vsc[BK];
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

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

    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tK  = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_k, extents<int, BD, BK>());
    auto tV0 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_v0, extents<int, BD, BK>());
    auto tV1 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_v1, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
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

    uint U = union_count[0];
    uint u0 = (U * sp) / splits;
    uint u1 = (U * (sp + 1u)) / splits;
    bool last_sp = (sp + 1u == splits);
    uint tail_lo = (p.pos0 >> 2) << 2;
    uint end_pos = p.pos0 + span;
    uint tail_len = (last_sp && end_pos > tail_lo) ? min(uint(BK), end_pos - tail_lo) : 0u;
    uint n_union_tiles = (u1 > u0) ? ((u1 - u0 + 15u) >> 4) : 0u;
    uint total_tiles = n_union_tiles + ((tail_len > 0u) ? 1u : 0u);

    device const half4 *kvh4 = reinterpret_cast<device const half4 *>(kv);
    bool kv_int8 = (s.gate == 3u);
    device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
    ulong i8_stride = gqa_kv_i8_stride(s.nk, 256u);
    ulong i8_k_off = ulong(kv_h) * 256u;
    ulong i8_v_off = ulong(s.nk + kv_h) * 256u;
    ulong i8_sc_off = ulong(2u * s.nk * 256u);
    ulong kv_stride4 = ulong(2u * s.nk * 64u);
    ulong k_base4 = ulong(kv_h * 64u);
    ulong v_base4 = ulong((s.nk + kv_h) * 64u);
    uint r_base = tid >> 4; // 0..15 (4 passes -> 64 rows)
    uint c4     = tid & 15u; // 0..15 (16 half4s = 64 halfs = 128B coalesced!)
    float inv_sqrt_d = rsqrt(256.0f);
    threadgroup half4 *tg_q4  = reinterpret_cast<threadgroup half4 *>(tg_q);
    threadgroup half4 *tg_k4  = reinterpret_cast<threadgroup half4 *>(tg_k);
    threadgroup half4 *tg_v04 = reinterpret_cast<threadgroup half4 *>(tg_v0);
    threadgroup half4 *tg_v14 = reinterpret_cast<threadgroup half4 *>(tg_v1);

    // Preload & pre-scale Q once into registers (16 half4 = 32 regs/thread) -> ZERO FP32 Q reads inside KV loop!
    half4 q_reg[4][4];
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint r = r_base + pass * 16u;
        uint q_off = r >> 3;
        uint tl = r & 7u;
        if (tl < n_tok) {
            device const float4 *q4 = reinterpret_cast<device const float4 *>(
                q + (ulong(tok0 + tl) * 2u * s.heads + 2u * (q_base + q_off)) * 256u);
            #pragma clang loop unroll(full)
            for (int dc = 0; dc < 4; ++dc) {
                q_reg[dc][pass] = half4(q4[uint(dc) * 16u + c4] * inv_sqrt_d);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int dc = 0; dc < 4; ++dc) q_reg[dc][pass] = half4(0.0h);
        }
    }

    for (uint tile = 0u; tile < total_tiles; ++tile) {
        if (tile < n_union_tiles) {
            uint ub = u0 + tile * 16u;
            uint nb = min(16u, u1 - ub);
            uint k_len = nb << 2;
            if (tid < uint(BK)) {
                uint j = min(tid, k_len - 1u);
                uint2 ent = union_entries[ub + (j >> 2)];
                tg_pos[tid] = (ent.x << 2) | (j & 3u);
                tg_bmask[tid] = (tid < k_len) ? ent.y : 0u;
            }
        } else {
            uint k_len = tail_len;
            if (tid < uint(BK)) {
                uint j = min(tid, k_len - 1u);
                uint tpos = tail_lo + j;
                tg_pos[tid] = tpos;
                uint bm = 0u;
                if (tid < k_len) {
                    if (tree.enabled) {
                        if (tpos < p.pos0) {
                            bm = (1u << span) - 1u;
                        } else {
                            uint rel_bit = 1u << (tpos - p.pos0);
                            for (uint tk = 0u; tk < span; ++tk) {
                                if ((uint(tree.anc_mask[tk]) & rel_bit) != 0u) bm |= (1u << tk);
                            }
                        }
                    } else {
                        for (uint tk = 0u; tk < span; ++tk) {
                            uint t_tail = ((p.pos0 + tk + 1u) >> 2) << 2;
                            if (tpos >= t_tail && tpos <= p.pos0 + tk) bm |= (1u << tk);
                        }
                    }
                }
                tg_bmask[tid] = bm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kv_int8 && tid < uint(BK)) {
            ulong tb = ulong(tg_pos[tid]) * i8_stride;
            device const half *sp_ptr = reinterpret_cast<device const half *>(kvu + tb + i8_sc_off);
            tg_ksc[tid] = sp_ptr[kv_h];
            tg_vsc[tid] = sp_ptr[s.nk + kv_h];
        }
        if (kv_int8) threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[64, 64] = Q[64, 256] @ K[64, 256]^T (1x K DRAM read across ALL 8 Q-heads x 8 tokens!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int dc = 0; dc < 4; ++dc) {
            uint d4 = uint(dc) * 16u + c4;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = r_base + pass * 16u;
                if (kv_int8) {
                    device const char4 *kp = reinterpret_cast<device const char4 *>(kvu + ulong(tg_pos[r]) * i8_stride + i8_k_off);
                    tg_k4[r * 16u + c4] = half4(kp[d4]) * tg_ksc[r];
                } else {
                    tg_k4[r * 16u + c4] = kvh4[ulong(tg_pos[r]) * kv_stride4 + k_base4 + d4];
                }
                tg_q4[r * 16u + c4] = q_reg[dc][pass];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 masked online softmax across all 64 packed (q_off, tok_local) rows.
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint tl = r & 7u;
            if (tl < n_tok) {
                uint tok_bit = 1u << (tok0 + tl);
                bool va = ((tg_bmask[lane] & tok_bit) != 0u);
                bool vb = ((tg_bmask[lane + 32u] & tok_bit) != 0u);
                float sa = va ? tg_s[r * 64u + lane] : -INFINITY;
                float sbv = vb ? tg_s[r * 64u + lane + 32u] : -INFINITY;
                float m_tile = simd_max(max(sa, sbv));
                float m_old = tg_m[r];
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
                float pb = (vb && isfinite(m_new)) ? exp(sbv - m_new) : 0.0f;
                float l_tile = simd_sum(pa + pb);
                tg_p[r * 64u + lane] = half(pa);
                tg_p[r * 64u + lane + 32u] = half(pb);
                if (lane == 0u) {
                    tg_m[r] = m_new;
                    tg_alpha[r] = alpha;
                    tg_l[r] = tg_l[r] * alpha + l_tile;
                }
            } else {
                tg_p[r * 64u + lane] = half(0.0h);
                tg_p[r * 64u + lane + 32u] = half(0.0h);
                if (lane == 0u) tg_alpha[r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run double-buffered O[64, 256] += P[64, 64] @ V[64, 256].
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
            }
        }
        {
            uint d4 = c4;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = r_base + pass * 16u;
                if (kv_int8) {
                    device const char4 *vp = reinterpret_cast<device const char4 *>(kvu + ulong(tg_pos[r]) * i8_stride + i8_v_off);
                    tg_v04[r * 16u + c4] = half4(vp[d4]) * tg_vsc[r];
                } else {
                    tg_v04[r * 16u + c4] = kvh4[ulong(tg_pos[r]) * kv_stride4 + v_base4 + d4];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int dc = 0; dc < 4; ++dc) {
            if (dc == 0) { if (buf == 0) op_pv.run(tP, tV0, o0); else op_pv.run(tP, tV1, o0); }
            else if (dc == 1) { if (buf == 0) op_pv.run(tP, tV0, o1); else op_pv.run(tP, tV1, o1); }
            else if (dc == 2) { if (buf == 0) op_pv.run(tP, tV0, o2); else op_pv.run(tP, tV1, o2); }
            else { if (buf == 0) op_pv.run(tP, tV0, o3); else op_pv.run(tP, tV1, o3); }
            if (dc < 3) {
                threadgroup half4 *dstN = (buf == 0) ? tg_v14 : tg_v04;
                uint d4 = uint(dc + 1) * 16u + c4;
                #pragma clang loop unroll(full)
                for (uint pass = 0u; pass < 4u; ++pass) {
                    uint r = r_base + pass * 16u;
                    if (kv_int8) {
                        device const char4 *vp = reinterpret_cast<device const char4 *>(kvu + ulong(tg_pos[r]) * i8_stride + i8_v_off);
                        dstN[r * 16u + c4] = half4(vp[d4]) * tg_vsc[r];
                    } else {
                        dstN[r * 16u + c4] = kvh4[ulong(tg_pos[r]) * kv_stride4 + v_base4 + d4];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write unnormalized O partials + (m, l) for GqaFlashReduce.
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_s, extents<int, BD, BM>());
    ulong ps = 260ul;
    for (int dc = 0; dc < 4; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u + c4;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint r = r_base + pass * 16u;
            uint q_off = r >> 3;
            uint tl = r & 7u;
            if (tl < n_tok) {
                uint h = q_base + q_off;
                device float *dj = partials + ((ulong(tok0 + tl) * s.heads + h) * splits + sp) * ps;
                reinterpret_cast<device float4 *>(dj)[d4] = reinterpret_cast<threadgroup const float4 *>(tg_s)[r * 16u + c4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < uint(BM)) {
        uint q_off = tid >> 3;
        uint tl = tid & 7u;
        if (tl < n_tok) {
            uint h = q_base + q_off;
            device float *dj = partials + ((ulong(tok0 + tl) * s.heads + h) * splits + sp) * ps;
            dj[256u] = tg_m[tid];
            dj[257u] = tg_l[tid];
        }
    }
}
#endif

// General tree-masked online-softmax GQA fallback (supports any dk <= 256, FP16 or FP32 KV,
// dense or QSA sparse block selection). Grid: (s.heads, span, 1), threads: (256, 1, 1).
kernel void gqa_tree_attn(constant AttentionShape &s [[buffer(0)]],
                          constant QsaShape &qsa [[buffer(1)]],
                          constant QsaRunParams &p [[buffer(2)]],
                          device const float *kv [[buffer(3)]],
                          device const float *q [[buffer(4)]],
                          device const uint *sel_blocks [[buffer(5)]],
                          device float *out [[buffer(6)]],
                          device const uint *stop [[buffer(7)]],
                          constant TreeMeta &tree [[buffer(8)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint t = group.y;
    if (h >= s.heads || t >= p.span) return;
    threadgroup float tg_q[256];
    threadgroup float tg_scores[256];
    threadgroup uint tg_pos[256];
    threadgroup float tg_m_new, tg_alpha, tg_tile_sum;

    uint dk = s.dk;
    bool kv_fp16 = (s.gate == 2u);
    bool kv_int8 = (s.gate == 3u);
    device const half *kvh = reinterpret_cast<device const half *>(kv);
    device const uchar *kvu = reinterpret_cast<device const uchar *>(kv);
    ulong i8_stride = gqa_kv_i8_stride(s.nk, dk);
    ulong i8_sc_off = ulong(2u * s.nk * dk);
    uint kv_h = h / (s.heads / s.nk);
    ulong kv_stride = ulong(2u * s.nk * dk);
    ulong k_base = ulong(kv_h * dk);
    ulong v_base = ulong((s.nk + kv_h) * dk + tid);
    float inv_sqrt_dk = rsqrt(float(dk));

    device const float *qt = q + ulong(t) * 2u * s.heads * dk;
    device float *ot = out + ulong(t) * s.heads * dk;
    if (tid < dk) tg_q[tid] = qt[2u * h * dk + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint R = (qsa.compress_ratio > 0u) ? qsa.compress_ratio : 1u;
    uint committed_cb = (qsa.block_topk > 0u) ? (p.pos0 / R) : 0u;
    bool use_sparse = (qsa.block_topk > 0u) && (committed_cb > qsa.block_topk);
    uint prefix_len = use_sparse ? (qsa.block_topk * R + (p.pos0 - committed_cb * R)) : p.pos0;
    uint prefix_tail_start = committed_cb * R;
    uint sparse_blk_toks = qsa.block_topk * R;
    uint anc = uint(tree.anc_mask[t]);
    uint anc_list[16];
    uint n_anc = 0u;
    for (uint j = 0u; j < p.span; ++j) {
        if ((anc & (1u << j)) != 0u) anc_list[n_anc++] = p.pos0 + j;
    }
    uint attend_len = prefix_len + n_anc;
    device const uint *sb = sel_blocks + ulong(t) * qsa.block_topk;

    float acc = 0.0f, m_prev = -INFINITY, l_sum = 0.0f;
    for (uint tile_start = 0u; tile_start < attend_len; tile_start += 256u) {
        uint tile_len = min(256u, attend_len - tile_start);
        if (tid < tile_len) {
            uint idx = tile_start + tid;
            uint tpos;
            if (idx >= prefix_len) {
                tpos = anc_list[idx - prefix_len];
            } else if (!use_sparse) {
                tpos = idx;
            } else if (idx < sparse_blk_toks) {
                tpos = sb[idx / R] * R + (idx % R);
            } else {
                tpos = prefix_tail_start + (idx - sparse_blk_toks);
            }
            tg_pos[tid] = tpos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sg; j < tile_len; j += 8u) {
            float sum = 0.0f;
            if (kv_int8) {
                ulong tb = ulong(tg_pos[j]) * i8_stride;
                device const char *kp = reinterpret_cast<device const char *>(kvu + tb + k_base);
                float ksc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[kv_h]);
                for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * float(kp[i]);
                sum *= ksc;
            } else if (kv_fp16) {
                ulong base = ulong(tg_pos[j]) * kv_stride + k_base;
                for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * float(kvh[base + i]);
            } else {
                ulong base = ulong(tg_pos[j]) * kv_stride + k_base;
                for (uint i = lane; i < dk; i += 32u) sum += tg_q[i] * kv[base + i];
            }
            float sc = simd_sum(sum) * inv_sqrt_dk;
            if (lane == 0) tg_scores[j] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < tile_len; j += 32u) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < tile_len; j += 32u) {
                float pv = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = pv;
                tsum += pv;
            }
            tsum = simd_sum(tsum);
            if (lane == 0) { tg_m_new = m_new; tg_alpha = alpha; tg_tile_sum = tsum; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tile_sum;
        if (tid < dk) {
            float y = acc * alpha;
            if (kv_int8) {
                for (uint j = 0u; j < tile_len; ++j) {
                    ulong tb = ulong(tg_pos[j]) * i8_stride;
                    float vsc = float(reinterpret_cast<device const half *>(kvu + tb + i8_sc_off)[s.nk + kv_h]);
                    char vc = reinterpret_cast<device const char *>(kvu + tb + v_base)[0];
                    y += tg_scores[j] * (float(vc) * vsc);
                }
            } else if (kv_fp16) {
                for (uint j = 0u; j < tile_len; ++j) y += tg_scores[j] * float(kvh[ulong(tg_pos[j]) * kv_stride + v_base]);
            } else {
                for (uint j = 0u; j < tile_len; ++j) y += tg_scores[j] * kv[ulong(tg_pos[j]) * kv_stride + v_base];
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < dk) {
        ot[h * dk + tid] = (acc / l_sum) * logistic(qt[(2u * h + 1u) * dk + tid]);
    }
}

// In-place sequential compaction of accepted tree path KV (FP16 or FP32) and optional QSA raw_k.
// Because path[0] = 0 < path[1] < ... and path[j] >= j, per-element sequential j=0..keep-1 is race-free.
kernel void gqa_tree_compact(constant AttentionShape &s [[buffer(0)]],
                             constant QsaShape &qsa [[buffer(1)]],
                             constant TreeAcceptPath &w [[buffer(2)]],
                             device float *kv [[buffer(3)]],
                             device half *raw_k [[buffer(4)]],
                             uint e [[thread_position_in_grid]]) {
    uint kv_elems = 2u * s.nk * s.dk;
    uint qsa_elems = (qsa.block_topk > 0u) ? qsa.head_dim : 0u;
    if (e < kv_elems) {
        if (s.gate == 3u) {
            ulong i8_stride = gqa_kv_i8_stride(s.nk, s.dk);
            uint n_words = uint(i8_stride >> 2);
            if (e < n_words) {
                device uint *kvu = reinterpret_cast<device uint *>(kv);
                for (uint j = 0u; j < w.keep; ++j) {
                    uint src = w.path[j];
                    if (src != j) kvu[ulong(w.base_pos + j) * n_words + e] = kvu[ulong(w.base_pos + src) * n_words + e];
                }
            }
        } else if (s.gate == 2u) {
            device half *kvh = reinterpret_cast<device half *>(kv);
            for (uint j = 0u; j < w.keep; ++j) {
                uint src = w.path[j];
                if (src != j) kvh[ulong(w.base_pos + j) * kv_elems + e] = kvh[ulong(w.base_pos + src) * kv_elems + e];
            }
        } else {
            for (uint j = 0u; j < w.keep; ++j) {
                uint src = w.path[j];
                if (src != j) kv[ulong(w.base_pos + j) * kv_elems + e] = kv[ulong(w.base_pos + src) * kv_elems + e];
            }
        }
    } else if (e < kv_elems + qsa_elems) {
        uint c = e - kv_elems;
        for (uint j = 0u; j < w.keep; ++j) {
            uint src = w.path[j];
            if (src != j) raw_k[ulong(w.base_pos + j) * qsa_elems + c] = raw_k[ulong(w.base_pos + src) * qsa_elems + c];
        }
    }
}
