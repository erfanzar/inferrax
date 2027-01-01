struct ResidentMoE { uint width, hidden, experts, k, normalize, flags; };
struct ResidentPlane { device const uint *gate, *up, *down; };
struct SharedGate4 {
    device const uint *words;
    device const ushort *scales;
    device const ushort *biases;
    uint enabled;
    uint cfg;
};

// Bit zero stops the grid on a miss. Higher bits identify bad router
// rows so a healthy request can finish the same layer on the host.
inline void resident_error(device atomic_uint *status, uint code) {
    atomic_fetch_or_explicit(status, code, memory_order_relaxed);
}

// Core 1-SIMD (32-thread) top-k router selection for experts == 256, k <= 8.
// Optionally computes the 1-row 4-bit shared expert gate inline (eliminating
// 40 tiny 1-SIMD router dispatches per pass) while writing the exact raw logit
// to shared[token] so cold-miss fallback remains bit-identical.
inline void resident_select_256_simd(constant ResidentMoE &s,
                                     device const float *logits,
                                     device float *shared,
                                     device const ResidentPlane *table,
                                     device uint *ids,
                                     device float *scores,
                                     device atomic_uint *status,
                                     device const uint *stop,
                                     device float *inject,
                                     device ResidentPlane *selected,
                                     constant SharedGate4 &sg_gate,
                                     device const float *x,
                                     uint token,
                                     uint lane,
                                     threadgroup uint *tg_ids) {
    if (*stop) {
        if (lane == 0) resident_error(status, 1u);
        return;
    }
    float sh_val;
    if (sg_gate.enabled) {
        if (s.width >= 1024u && s.width % 1024u == 0u) {
            uint lg = lane >> 3;
            device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(token) * s.width);
            float acc = 0.0f;
            for (uint col = 0; col < s.width; col += 1024u) {
                uint wi = (col >> 3) + lane, gi = (col >> 6) + lg, xo = (col >> 2) + lane * 2u;
                uint pw[4] = { sg_gate.words[wi], sg_gate.words[wi + 32u], sg_gate.words[wi + 64u], sg_gate.words[wi + 96u] };
                #pragma clang loop unroll(full)
                for (uint st = 0; st < 4u; ++st) {
                    half sc = half(unpack_bf16_1(sg_gate.scales[gi + st * 4u]));
                    half bi = half(unpack_bf16_1(sg_gate.biases[gi + st * 4u]));
                    uint p = pw[st];
                    half4 wa = fma(half4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc, bi);
                    half4 wb = fma(half4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc, bi);
                    acc += float(dot(wa, half4(x4[xo + st * 64u])) + dot(wb, half4(x4[xo + st * 64u + 1u])));
                }
            }
            sh_val = simd_sum(acc);
        } else {
            Seq4Row sr = seq4_row(sg_gate.words, sg_gate.scales, sg_gate.biases, s.width, 0);
            Seq4Row st[1] = { sr };
            float ssum[1][1] = {};
            seq4_dot<1, 1>(x + ulong(token) * s.width, st, s.width, lane, ssum);
            sh_val = ssum[0][0];
        }
        if (lane == 0) shared[token] = sh_val;
    } else {
        sh_val = shared[token];
    }
    float v[8];
    bool bad = !isfinite(sh_val);
    float local_max = -INFINITY;
    device const float *row_logits = logits + ulong(token) * 256;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        float lv = row_logits[i * 32 + lane];
        v[i] = lv;
        bad |= !isfinite(lv);
        local_max = max(local_max, lv);
    }
    if (simd_any(bad)) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }
    if (lane < 4) {
        uint i = token * 4 + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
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

    uint my_choice = (lane == 0) ? 256u : 0u;
    float my_e = 0.0f;
    for (uint rank = 1; rank <= s.k; ++rank) {
        float best = -INFINITY;
        uint best_i = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (v[i] > best) {
                best = v[i];
                best_i = i;
            }
        }
        uint best_id = best_i * 32 + lane;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? best_id : 256u);
        uint win_lane = winner & 31u;
        float cand_e = e[0];
        #pragma clang loop unroll(full)
        for (uint i = 1; i < 8; ++i) {
            if (i == best_i) cand_e = e[i];
        }
        float win_e = simd_shuffle(cand_e, ushort(win_lane));
        if (lane == win_lane) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                if (i == best_i) v[i] = -INFINITY;
            }
        }
        if (lane == rank) {
            my_choice = winner;
            my_e = win_e;
        }
    }
    float p = (lane >= 1 && lane <= s.k) ? (my_e / denom) : 0.0f;
    float mass = simd_sum(p);
    if (!isfinite(mass) || mass <= 0.0f) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }
    ulong base = ulong(token) * (s.k + 1);
    if (lane <= s.k) {
        ids[base + lane] = my_choice;
        if (tg_ids != nullptr) tg_ids[base + lane] = my_choice;
        scores[base + lane] = (lane == 0) ? logistic(sh_val)
                            : (s.normalize ? (p / mass) : p);
        ResidentPlane pl = table[my_choice];
        if (pl.gate == nullptr || pl.up == nullptr || pl.down == nullptr) resident_error(status, 1u);
        else selected[base + lane] = pl;
    }
}

// Zero-barrier, zero-SRAM 1-SIMD (32-thread) top-k router selection specialized
// for experts == 256, k <= 8.
kernel void resident_select_256(constant ResidentMoE &s [[buffer(0)]],
                                device const float *logits [[buffer(1)]],
                                device float *shared [[buffer(2)]],
                                device const ResidentPlane *table [[buffer(3)]],
                                device uint *ids [[buffer(4)]],
                                device float *scores [[buffer(5)]],
                                device atomic_uint *status [[buffer(6)]],
                                device const uint *stop [[buffer(7)]],
                                device float *inject [[buffer(8)]],
                                device ResidentPlane *selected [[buffer(9)]],
                                constant SharedGate4 &sg_gate [[buffer(10)]],
                                device const float *x [[buffer(11)]],
                                uint token [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    resident_select_256_simd(s, logits, shared, table, ids, scores, status, stop,
                             inject, selected, sg_gate, x, token, lane, nullptr);
}

// Single-threadgroup fused router selection + expert matching for 2..=16 tokens
// (experts == 256, k <= 8). Eliminates the separate resident_match launch and
// its full-GPU barrier on every layer during verification and tree batches.
kernel void resident_select_match_256(constant ResidentMoE &s [[buffer(0)]],
                                      device const float *logits [[buffer(1)]],
                                      device float *shared [[buffer(2)]],
                                      device const ResidentPlane *table [[buffer(3)]],
                                      device uint *ids [[buffer(4)]],
                                      device float *scores [[buffer(5)]],
                                      device atomic_uint *status [[buffer(6)]],
                                      device const uint *stop [[buffer(7)]],
                                      device float *inject [[buffer(8)]],
                                      device ResidentPlane *selected [[buffer(9)]],
                                      constant SharedGate4 &sg_gate [[buffer(10)]],
                                      device const float *x [[buffer(11)]],
                                      device uint *matches [[buffer(12)]],
                                      device half4 *packed_input [[buffer(13)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup uint tg_ids[144];
    threadgroup atomic_uint tg_tmask[256];
    threadgroup uchar tg_slot_map[256 * 16];
    threadgroup atomic_uint tg_u0, tg_u1, tg_u2;
    uint n_threads = n_sg * 32u;
    for (uint i = tid; i < 144u; i += n_threads) tg_ids[i] = 0xFFFFFFFFu;
    for (uint i = tid; i < 256u; i += n_threads) atomic_store_explicit(&tg_tmask[i], 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&tg_u0, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_u1, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_u2, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    resident_select_256_simd(s, logits, shared, table, ids, scores, status, stop,
                             inject, selected, sg_gate, x, sg, lane, tg_ids);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slots = n_sg * (s.k + 1);
    bool compact_ind = (s.flags == 0u) && ((sg_gate.cfg & 4u) != 0u);
    bool packed_q8 = (sg_gate.cfg & 64u) != 0u;
    if (!compact_ind && !packed_q8) {
        if (tid < slots && !*stop) {
            uint my_id = tg_ids[tid];
            uint before = 0, after = slots, total = 0;
            for (uint i = 0; i < slots; ++i) {
                if (tg_ids[i] == my_id) {
                    ++total;
                    before += uint(i < tid);
                    if (i > tid) after = min(after, i);
                }
            }
            uint left = total - before;
            uint owned = (before % 4 == 0) ? min(left, 4u) : 0u;
            matches[tid] = (owned << 8) | after;
        }
        return;
    }
    // O(1) 256-bucket SRAM expert deduplication + 3-bucket indirect worklist:
    //   Bucket 0 (cnt 1..2)      @ matches[32  + u*3] -> low-register SIMT (100% occupancy!)
    //   Bucket 1 (cnt 3..4)      @ matches[448 + u*3] -> R=2 SIMT gate+up / R=4 down
    //   Bucket 2 (cnt >= hi_min) @ matches[608 + u*5] -> Metal 4.1 4KB-SRAM fused NAX (or SIMT)
    bool use_nax_hi = (sg_gate.cfg & 8u) != 0u;
    uint hi_min = (use_nax_hi && ((sg_gate.cfg & 16u) != 0u)) ? 3u : 5u;
    if (tid < slots && !*stop) {
        uint my_id = tg_ids[tid];
        if (my_id < 256u) {
            uint tok = tid / (s.k + 1u);
            tg_slot_map[my_id * 16u + tok] = uchar(tid);
            atomic_fetch_or_explicit(&tg_tmask[my_id], 1u << tok, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (packed_q8) {
        // K4 consumes half operands. Convert the 16 x 2048 activations once
        // here, after routing in FP32. Down reuses the same memory only after
        // the gate/up barrier. No extra scratch allocation or kernel launch.
        if (!*stop) {
            auto x4 = reinterpret_cast<device const float4 *>(x);
            for (uint i = tid; i < 16u * 512u; i += n_threads) packed_input[i] = half4(x4[i]);
        }
        // One 512-thread group handles all 16 rows. Threads 0..255 own the
        // routed experts. Thread 256 adds all 16 slots of the shared expert.
        // Sort each expert's slots by token as in the original match chain.
        // Each job packs at most four uint8 slots. Even with no repeated
        // routes this fits in 8 + 2*(16*8+4) of the 1024 reserved words.
        if (tid <= 256u && !*stop) {
            uint mask = tid == 256u ? 0xffffu : atomic_load_explicit(&tg_tmask[tid], memory_order_relaxed);
            if (mask) {
                uint n_jobs = (popcount(mask) + 3u) / 4u;
                uint job = atomic_fetch_add_explicit(&tg_u0, n_jobs, memory_order_relaxed);
                while (mask) {
                    uint ids4 = 0u, n = min(4u, popcount(mask));
                    for (uint i = 0u; i < n; ++i) {
                        uint tok = ctz(mask);
                        mask &= mask - 1u;
                        uint slot = tid == 256u ? tok * 9u : uint(tg_slot_map[tid * 16u + tok]);
                        ids4 |= slot << (8u * i);
                    }
                    matches[8u + 2u * job] = n;
                    matches[9u + 2u * job] = ids4;
                    ++job;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint jobs = atomic_load_explicit(&tg_u0, memory_order_relaxed);
            // One threadgroup per gate/up row. Down uses four SIMDs per
            // threadgroup, each computing one pair of adjacent output rows.
            matches[0] = jobs ? s.hidden : 0u;     matches[1] = jobs; matches[2] = jobs ? 1u : 0u;
            matches[4] = jobs ? s.width / 8u : 0u; matches[5] = jobs; matches[6] = jobs ? 1u : 0u;
        }
        return;
    }
    if (!*stop) {
        for (uint e = tid; e < 256u; e += n_threads) {
            uint m = atomic_load_explicit(&tg_tmask[e], memory_order_relaxed);
            if (!m) continue;
            uint cnt = popcount(m);
            uint lead = 0u;
            uint w[4] = {0u, 0u, 0u, 0u};
            uint idx = 0u;
            while (m) {
                uint tok = ctz(m);
                m &= m - 1u;
                uint sl = uint(tg_slot_map[e * 16u + tok]);
                if (idx == 0u) lead = sl;
                w[idx >> 2] |= (sl << ((idx & 3u) * 8u));
                ++idx;
            }
            if (cnt <= 2u) {
                uint u = atomic_fetch_add_explicit(&tg_u0, 1u, memory_order_relaxed);
                uint base = 32u + u * 3u;
                matches[base + 0u] = (lead << 8) | cnt;
                matches[base + 1u] = w[0];
                matches[base + 2u] = w[1];
            } else if (cnt < hi_min) {
                uint u = atomic_fetch_add_explicit(&tg_u1, 1u, memory_order_relaxed);
                uint base = 448u + u * 3u;
                matches[base + 0u] = (lead << 8) | cnt;
                matches[base + 1u] = w[0];
                matches[base + 2u] = w[1];
            } else {
                uint u = atomic_fetch_add_explicit(&tg_u2, 1u, memory_order_relaxed);
                uint base = 608u + u * 5u;
                matches[base + 0u] = (lead << 8) | cnt;
                matches[base + 1u] = w[0];
                matches[base + 2u] = w[1];
                matches[base + 3u] = w[2];
                matches[base + 4u] = w[3];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        if (*stop) {
            for (uint i = 0u; i < 32u; ++i) matches[i] = 0u;
        } else {
            uint u0_r = atomic_load_explicit(&tg_u0, memory_order_relaxed);
            uint u1_r = atomic_load_explicit(&tg_u1, memory_order_relaxed);
            uint u2_r = atomic_load_explicit(&tg_u2, memory_order_relaxed);
            uint stride = s.k + 1u;
            uint sw[4] = {0u, 0u, 0u, 0u};
            for (uint t = 0u; t < n_sg; ++t) {
                uint sl = t * stride;
                sw[t >> 2] |= (sl << ((t & 3u) * 8u));
            }
            uint u0_all = u0_r, u1_all = u1_r, u2_all = u2_r;
            if (n_sg <= 2u) {
                uint sh_base = 32u + u0_r * 3u;
                u0_all = u0_r + 1u;
                matches[sh_base + 0u] = (0u << 8) | n_sg;
                matches[sh_base + 1u] = sw[0];
                matches[sh_base + 2u] = sw[1];
            } else if (n_sg < hi_min) {
                uint sh_base = 448u + u1_r * 3u;
                u1_all = u1_r + 1u;
                matches[sh_base + 0u] = (0u << 8) | n_sg;
                matches[sh_base + 1u] = sw[0];
                matches[sh_base + 2u] = sw[1];
            } else {
                uint sh_base = 608u + u2_r * 5u;
                u2_all = u2_r + 1u;
                matches[sh_base + 0u] = (0u << 8) | n_sg;
                matches[sh_base + 1u] = sw[0];
                matches[sh_base + 2u] = sw[1];
                matches[sh_base + 3u] = sw[2];
                matches[sh_base + 4u] = sw[3];
            }

            bool overlap_sh = (sg_gate.cfg & 1u) != 0u;
            uint u0_gu = overlap_sh ? u0_r : u0_all;
            uint u1_gu = overlap_sh ? u1_r : u1_all;
            uint u2_gu = overlap_sh ? u2_r : u2_all;

            bool use_nax_gu = (sg_gate.cfg & 8u) != 0u;
            bool use_nax_dn = (sg_gate.cfg & 32u) != 0u;
            uint gu_lo_x  = s.hidden / 4u;
            uint gu_mid_x = s.hidden / 8u;
            uint gu_hi_x  = use_nax_gu ? (s.hidden / 64u) : (s.hidden / 4u);
            uint dn_x     = s.width / 16u;
            uint dn_mid_x = use_nax_dn ? (s.width / 64u) : dn_x;
            uint dn_hi_x  = use_nax_dn ? (s.width / 64u) : dn_x;

            matches[0]  = u0_gu ? gu_lo_x  : 0u; matches[1]  = u0_gu;  matches[2]  = u0_gu ? 1u : 0u;
            matches[4]  = u1_gu ? gu_mid_x : 0u; matches[5]  = u1_gu;  matches[6]  = u1_gu ? 1u : 0u;
            matches[8]  = u2_gu ? gu_hi_x  : 0u; matches[9]  = u2_gu;  matches[10] = u2_gu ? 1u : 0u;
            matches[12] = u0_all ? dn_x : 0u;    matches[13] = u0_all; matches[14] = u0_all ? 1u : 0u;
            matches[16] = u1_all ? dn_mid_x : 0u; matches[17] = u1_all; matches[18] = u1_all ? 1u : 0u;
            matches[20] = u2_all ? dn_hi_x : 0u; matches[21] = u2_all; matches[22] = u2_all ? 1u : 0u;
            matches[24] = 0u;                    matches[25] = 0u;     matches[26] = 0u;
            matches[28] = 0u;                    matches[29] = 0u;     matches[30] = 0u;
        }
    }
}

// One threadgroup per token. Uses 256 threads (8 SIMDs) when experts == 256
// for 8x parallel exp() and top-k, or 32 threads for smaller test widths.
kernel void resident_select(constant ResidentMoE &s [[buffer(0)]],
                            device const float *logits [[buffer(1)]],
                            device const float *shared [[buffer(2)]],
                            device const ResidentPlane *table [[buffer(3)]],
                            device uint *ids [[buffer(4)]],
                            device float *scores [[buffer(5)]],
                            device atomic_uint *status [[buffer(6)]],
                            device const uint *stop [[buffer(7)]],
                            device float *inject [[buffer(8)]],
                            device ResidentPlane *selected [[buffer(9)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint size [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[256];
    threadgroup uint choices[9];
    threadgroup float sg_max[8];
    threadgroup uint sg_id[8];
    threadgroup float sg_sum[8];
    threadgroup float cand_val[64];
    threadgroup uint cand_id[64];
    if (*stop) {
        if (tid == 0) resident_error(status, 1u);
        return;
    }
    if (s.experts > 256 || s.k == 0 || s.k > 8 || s.k > s.experts) {
        if (tid == 0) resident_error(status, 2u << token);
        return;
    }

    ulong base = ulong(token) * (s.k + 1);
    if (size == 256 && s.experts == 256) {
        float val = logits[ulong(token) * 256 + tid];
        bool bad = !isfinite(val) || (tid == 0 && !isfinite(shared[token]));
        if (lane == 0) sg_id[sg] = simd_any(bad) ? 1u : 0u;
        if (tid < 4) {
            uint i = token * 4 + tid;
            inject[i] = 2.0f * logistic(inject[i] * 0.25f);
        }
        if (tid == 0) {
            choices[0] = 256u;
            scores[base] = logistic(shared[token]);
        }
        // Phase 1 (ZERO barriers): each SIMD finds its local top-k out of its 32 experts.
        float cur = val;
        for (uint r = 0; r < s.k; ++r) {
            float m = simd_max(cur);
            uint w = simd_min(cur == m ? tid : 256u);
            if (lane == 0) {
                if (r == 0) sg_max[sg] = m;
                cand_val[sg * 8 + r] = m;
                cand_id[sg * 8 + r] = w;
            }
            if (tid == w) cur = -INFINITY;
        }
        // Barrier 1: all 8 SIMDs have published bad flags, local maxima, and 64 candidates.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_bad = (sg_id[0] | sg_id[1] | sg_id[2] | sg_id[3] |
                        sg_id[4] | sg_id[5] | sg_id[6] | sg_id[7]);
        if (any_bad) {
            if (tid == 0) resident_error(status, 2u << token);
            return;
        }
        float peak = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
                         max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
        float e = exp(val - peak);
        weights[tid] = e;
        float ss = simd_sum(e);
        if (lane == 0) sg_sum[sg] = ss;
        // Simultaneously, SIMD 0 merges the 64 candidates (2 per lane) in ZERO barriers!
        if (sg == 0) {
            float v0 = cand_val[lane], v1 = cand_val[32 + lane];
            uint i0 = cand_id[lane], i1 = cand_id[32 + lane];
            for (uint rank = 1; rank <= s.k; ++rank) {
                float bm = (v0 >= v1) ? v0 : v1;
                uint bi = (v0 >= v1) ? i0 : i1;
                float gm = simd_max(bm);
                uint winner = simd_min(bm == gm ? bi : 256u);
                if (i0 == winner) v0 = -INFINITY;
                if (i1 == winner) v1 = -INFINITY;
                if (lane == 0) choices[rank] = winner;
            }
        }
        // Barrier 2: weights[256], sg_sum[8], and choices[1..k] are ready.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid <= s.k) {
            uint id = choices[tid];
            ids[base + tid] = id;
            ResidentPlane p = table[id];
            if (p.gate == nullptr || p.up == nullptr || p.down == nullptr) resident_error(status, 1u);
            else selected[base + tid] = p;
        }
        if (sg == 0) {
            float denom = simd_sum(lane < 8 ? sg_sum[lane] : 0.0f);
            if (lane == 0) {
                float selected_weights[8];
                float mass = 0.0f;
                for (uint rank = 1; rank <= s.k; ++rank) {
                    float p = weights[choices[rank]] / denom;
                    selected_weights[rank - 1] = p;
                    mass += p;
                }
                if (!isfinite(mass) || mass <= 0.0f) {
                    resident_error(status, 2u << token);
                    return;
                }
                for (uint rank = 1; rank <= s.k; ++rank) {
                    float p = selected_weights[rank - 1];
                    scores[base + rank] = s.normalize ? p / mass : p;
                }
            }
        }
        return;
    }

    float candidates[8];
    bool invalid = !isfinite(shared[token]);
    for (uint i = 0; i < 8; ++i) {
        uint id = i * 32 + lane;
        candidates[i] = id < s.experts ? logits[ulong(token) * s.experts + id] : -INFINITY;
        invalid |= id < s.experts && !isfinite(candidates[i]);
    }
    if (simd_any(invalid)) {
        if (lane == 0) resident_error(status, 2u << token);
        return;
    }

    if (lane < 4) {
        uint i = token * 4 + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
    }
    if (lane == 0) {
        choices[0] = s.experts;
        scores[base] = logistic(shared[token]);
    }
    for (uint rank = 1; rank <= s.k; ++rank) {
        float best = -INFINITY;
        uint id = s.experts;
        for (uint i = 0; i < 8; ++i) {
            if (candidates[i] > best) {
                best = candidates[i];
                id = i * 32 + lane;
            }
        }
        float peak = simd_max(best);
        uint winner = simd_min(best == peak ? id : s.experts);
        // Compute full-softmax numerators before removing the first winner.
        if (rank == 1) {
            for (uint i = 0; i < 8; ++i) {
                uint j = i * 32 + lane;
                if (j < s.experts) weights[j] = exp(candidates[i] - peak);
            }
        }
        if (id == winner) candidates[id / 32] = -INFINITY;
        if (lane == 0) choices[rank] = winner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Resolve each slot once, rather than doing two dependent lookups in
    // every output row of each projection. Don't bind a partial triple.
    if (lane <= s.k) {
        uint id = choices[lane];
        ids[base + lane] = id;
        ResidentPlane p = table[id];
        if (p.gate == nullptr || p.up == nullptr || p.down == nullptr) resident_error(status, 1u);
        else selected[base + lane] = p;
    }
    if (lane == 0) {
        // Match the reference's expert-order sum, then rank-order normalization.
        float denom = 0;
        #pragma clang loop unroll_count(16)
        for (uint id = 0; id < s.experts; ++id) denom += weights[id];
        float selected_weights[8];
        float mass = 0;
        for (uint rank = 1; rank <= s.k; ++rank) {
            float p = weights[choices[rank]] / denom;
            selected_weights[rank - 1] = p;
            mass += p;
        }
        if (!isfinite(mass) || mass <= 0) {
            resident_error(status, 2u << token);
            return;
        }
        for (uint rank = 1; rank <= s.k; ++rank) {
            float p = selected_weights[rank - 1];
            scores[base + rank] = s.normalize ? p / mass : p;
        }
    }
}

// Match consecutive occurrences of each expert, not consecutive tokens or
// ranks. At most 16 * 9 slots, so the low byte can link to the next slot.
// High bits count outputs owned by this slot (1..=4, or 0 for a follower).
// Match consecutive occurrences of each expert, not consecutive tokens or
// ranks. At most 16 * 9 slots, so the low byte can link to the next slot.
// High bits count outputs owned by this slot (1..=4, or 0 for a follower).
kernel void resident_match(device uint *matches [[buffer(2)]], device const uint *ids [[buffer(4)]],
                           constant uint &stop [[buffer(5)]],
                           uint slot [[threadgroup_position_in_grid]],
                           uint slots [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint before = 0, after = slots, count = 0;
    for (uint i = lane; i < slots; i += 32) {
        if (ids[i] == ids[slot]) {
            ++count;
            before += uint(i < slot);
            if (i > slot) after = min(after, i);
        }
    }
    uint next = simd_min(after), rank = simd_sum(before), left = simd_sum(count) - rank;
    uint owned = (rank % 4 == 0) ? min(left, 4u) : 0u;
    if (lane == 0) matches[slot] = (owned << 8) | next;
}

template <uint N>
inline void resident_tile(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                          device float *y, uint projection, device atomic_uint *invalid,
                          thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    if (projection == 2) {
        // All resident widths are multiples of 256. Reuse each short hidden
        // vector across four adjacent output rows with sequential uint4.
        row *= 4;
        Seq4Row tile[4];
        for (uint r = 0; r < 4; ++r) tile[r] = expert_row(plane.down, row + r, s.hidden, s.width);
        float sum[N][4] = {};
        seq4_dot_at<4, N>(x, slots, tile, s.hidden, lane, sum);
        if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 4; ++r) {
            float v = sum[i][r];
            if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
            y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
        }
        return;
    }
    // The two rows live in independent expert planes but use the same x.
    Seq4Row tile[2] = {expert_row(plane.up, row, s.width, s.hidden),
                       expert_row(plane.gate, row, s.width, s.hidden)};
    float sum[N][2] = {};
    if (N == 1 && s.width % 512 == 0) seq4_dot_at<2, N, 2>(x, tokens, tile, s.width, lane, sum);
    else seq4_dot_at<2, N>(x, tokens, tile, s.width, lane, sum);
    if (lane == 0) for (uint i = 0; i < N; ++i) {
        float up = sum[i][0], gate = sum[i][1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
    }
}

inline float resident_no_fma_madd(float acc, float a, float b) {
    #pragma clang fp contract(off)
    return acc + a * b;
}

// Fused down projection + weighted combine + 4-stream residual inject for count == 1.
// Model-agnostic 4-cols x (s.k + 1)-SIMDs threadgroup layout (when s.width % 4 == 0
// and s.hidden == 512): halves hidden reads, TG barriers, and TG launches vs 2-col
// while keeping exact rank-order accumulation (resident_no_fma_madd).
kernel void resident_down_combine(constant ResidentMoE &s [[buffer(0)]],
                                  constant ResidentPlane *selected [[buffer(1)]],
                                  device const float *scores [[buffer(2)]],
                                  device const float *hidden [[buffer(3)]],
                                  device const float *inject [[buffer(4)]],
                                  device float *residual [[buffer(5)]],
                                  constant uint &stop [[buffer(6)]],
                                  device atomic_uint *invalid [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint rank [[simdgroup_index_in_threadgroup]]) {
    threadgroup float vals[9][4];
    threadgroup uint bad_flags[9];
    if (stop) return;
    if (s.hidden == 512 && s.width >= 1024u && (s.width & 3u) == 0u) {
        uint col = group * 4u;
        uint lg = lane >> 3;
        ResidentPlane plane = selected[rank];
        ulong elements = ulong(512u) * s.width;
        ulong ws = 64u, ps = 8u;
        device const uint *words = plane.down + ulong(col) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(col) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(col) * ps;
        device const float4 *xr4 = reinterpret_cast<device const float4 *>(hidden + ulong(rank) * 512u);
        half4 x0a = half4(xr4[lane * 2u]), x0b = half4(xr4[lane * 2u + 1u]);
        half4 x1a = half4(xr4[64u + lane * 2u]), x1b = half4(xr4[64u + lane * 2u + 1u]);
        bool all_ok = true;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            uint pa = words[r * ws + lane], pb = words[r * ws + 32u + lane];
            half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
            half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
            half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            float v = simd_sum(float(dot(wa0, x0a) + dot(wb0, x0b)) + float(dot(wa1, x1a) + dot(wb1, x1b)));
            if (lane == 0) {
                bool ok = isfinite(v);
                vals[rank][r] = ok ? v : 0.0f;
                all_ok &= ok;
            }
        }
        if (lane == 0) bad_flags[rank] = all_ok ? 0u : 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rank == 0 && lane < 4u) {
            uint c = col + lane;
            uint any_bad = 0u;
            float acc = 0.0f;
            for (uint r = 0; r <= s.k; ++r) {
                any_bad |= bad_flags[r];
                acc = resident_no_fma_madd(acc, scores[r], vals[r][lane]);
            }
            if (any_bad && lane == 0) resident_error(invalid, 1u);
            if (!isfinite(acc)) {
                resident_error(invalid, 1u);
                return;
            }
            for (uint j = 0; j < 4; ++j) {
                ulong idx = ulong(j) * s.width + c;
                float out0 = resident_no_fma_madd(residual[idx], inject[j], acc);
                if (!isfinite(out0)) {
                    resident_error(invalid, 1u);
                    return;
                }
                residual[idx] = out0;
            }
        }
        return;
    }
    if (s.hidden == 512 && (s.width & 1u) == 0u) {
        uint col = group * 2u;
        uint lg = lane >> 3;
        ResidentPlane plane = selected[rank];
        ulong elements = ulong(512u) * s.width;
        ulong ws = 64u, ps = 8u;
        device const uint *words = plane.down + ulong(col) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(col) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(col) * ps;
        uint pA[2] = { words[lane], words[ws + lane] };
        uint pB[2] = { words[32u + lane], words[ws + 32u + lane] };
        device const float4 *xr4 = reinterpret_cast<device const float4 *>(hidden + ulong(rank) * 512u);
        bool all_ok = true;
        if (s.width >= 1024u) {
            half4 x0a = half4(xr4[lane * 2u]), x0b = half4(xr4[lane * 2u + 1u]);
            half4 x1a = half4(xr4[64u + lane * 2u]), x1b = half4(xr4[64u + lane * 2u + 1u]);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
                half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
                uint pa = pA[r], pb = pB[r];
                half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
                half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
                half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
                half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
                float v = simd_sum(float(dot(wa0, x0a) + dot(wb0, x0b)) + float(dot(wa1, x1a) + dot(wb1, x1b)));
                if (lane == 0) {
                    bool ok = isfinite(v);
                    vals[rank][r] = ok ? v : 0.0f;
                    all_ok &= ok;
                }
            }
        } else {
            float4 x0a = xr4[lane * 2u], x0b = xr4[lane * 2u + 1u];
            float4 x1a = xr4[64u + lane * 2u], x1b = xr4[64u + lane * 2u + 1u];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2; ++r) {
                float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
                float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
                uint pa = pA[r], pb = pB[r];
                float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
                float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
                float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
                float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
                float v = simd_sum((dot(wa0, x0a) + dot(wb0, x0b)) + (dot(wa1, x1a) + dot(wb1, x1b)));
                if (lane == 0) {
                    bool ok = isfinite(v);
                    vals[rank][r] = ok ? v : 0.0f;
                    all_ok &= ok;
                }
            }
        }
        if (lane == 0) bad_flags[rank] = all_ok ? 0u : 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rank == 0 && lane < 2u) {
            uint c = col + lane;
            uint any_bad = 0u;
            float acc = 0.0f;
            for (uint r = 0; r <= s.k; ++r) {
                any_bad |= bad_flags[r];
                acc = resident_no_fma_madd(acc, scores[r], vals[r][lane]);
            }
            if (any_bad && lane == 0) resident_error(invalid, 1u);
            if (!isfinite(acc)) {
                resident_error(invalid, 1u);
                return;
            }
            for (uint j = 0; j < 4; ++j) {
                ulong idx = ulong(j) * s.width + c;
                float out0 = resident_no_fma_madd(residual[idx], inject[j], acc);
                if (!isfinite(out0)) {
                    resident_error(invalid, 1u);
                    return;
                }
                residual[idx] = out0;
            }
        }
        return;
    }
    uint col = group;
    ResidentPlane plane = selected[rank];
    Seq4Row tile[1] = { expert_row(plane.down, col, s.hidden, s.width) };
    uint slots[1] = {rank};
    float sum[1][1] = {};
    seq4_dot_at<1, 1>(hidden, slots, tile, s.hidden, lane, sum);
    float v0 = sum[0][0];
    if (lane == 0) {
        bool ok = isfinite(v0);
        vals[rank][0] = ok ? v0 : 0.0f;
        bad_flags[rank] = ok ? 0u : 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rank == 0 && lane == 0) {
        uint any_bad = 0u;
        float acc = 0.0f;
        for (uint r = 0; r <= s.k; ++r) {
            any_bad |= bad_flags[r];
            acc = resident_no_fma_madd(acc, scores[r], vals[r][0]);
        }
        if (any_bad) resident_error(invalid, 1u);
        if (!isfinite(acc)) {
            resident_error(invalid, 1u);
            return;
        }
        for (uint j = 0; j < 4; ++j) {
            ulong idx = ulong(j) * s.width + col;
            float out0 = resident_no_fma_madd(residual[idx], inject[j], acc);
            if (!isfinite(out0)) {
                resident_error(invalid, 1u);
                return;
            }
            residual[idx] = out0;
        }
    }
}

template <uint N, bool XHalf = false, bool WriteH = false>
inline void resident_gate_up_n(constant ResidentMoE &s, ResidentPlane plane, device const uchar *x_raw,
                               device float *y, device half *y_h, device atomic_uint *invalid,
                               thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    if (s.width >= 1024u && s.width % 512 == 0) {
        ulong elements = ulong(s.width) * s.hidden;
        ulong ws = s.width >> 3, ps = s.width >> 6;
        ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
        device const uint *u_words = plane.up + woff;
        device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
        device const ushort *u_scales = u_sc_base + poff;
        device const ushort *u_biases = u_sc_base + elements / 64 + poff;
        device const uint *g_words = plane.gate + woff;
        device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
        device const ushort *g_scales = g_sc_base + poff;
        device const ushort *g_biases = g_sc_base + elements / 64 + poff;
        uint lg = lane >> 3, cols4 = s.width >> 2;
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(x_raw);
        device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);
        float sum[N][2] = {};
        for (uint col = 0; col < s.width; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pu0 = u_words[wi0], pg0 = g_words[wi0];
            uint pu1 = u_words[wi1], pg1 = g_words[wi1];
            uint xoff0 = (col >> 2) + lane * 2u;
            half usc0 = half(unpack_bf16_1(u_scales[gi0])), ubi0 = half(unpack_bf16_1(u_biases[gi0]));
            half gsc0 = half(unpack_bf16_1(g_scales[gi0])), gbi0 = half(unpack_bf16_1(g_biases[gi0]));
            half4 wua0 = fma(half4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), usc0, ubi0);
            half4 wub0 = fma(half4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), usc0, ubi0);
            half4 wga0 = fma(half4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), gsc0, gbi0);
            half4 wgb0 = fma(half4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), gsc0, gbi0);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                ulong xb_off = ulong(tokens[i]) * cols4 + xoff0;
                half4 xa = XHalf ? xh4[xb_off] : half4(xf4[xb_off]);
                half4 xb = XHalf ? xh4[xb_off + 1u] : half4(xf4[xb_off + 1u]);
                sum[i][0] += float(dot(wua0, xa) + dot(wub0, xb));
                sum[i][1] += float(dot(wga0, xa) + dot(wgb0, xb));
            }
            half usc1 = half(unpack_bf16_1(u_scales[gi1])), ubi1 = half(unpack_bf16_1(u_biases[gi1]));
            half gsc1 = half(unpack_bf16_1(g_scales[gi1])), gbi1 = half(unpack_bf16_1(g_biases[gi1]));
            half4 wua1 = fma(half4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), usc1, ubi1);
            half4 wub1 = fma(half4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), usc1, ubi1);
            half4 wga1 = fma(half4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), gsc1, gbi1);
            half4 wgb1 = fma(half4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), gsc1, gbi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                ulong xb_off = ulong(tokens[i]) * cols4 + xoff0 + 64u;
                half4 xa = XHalf ? xh4[xb_off] : half4(xf4[xb_off]);
                half4 xb = XHalf ? xh4[xb_off + 1u] : half4(xf4[xb_off + 1u]);
                sum[i][0] += float(dot(wua1, xa) + dot(wub1, xb));
                sum[i][1] += float(dot(wga1, xa) + dot(wgb1, xb));
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            float up = simd_sum(sum[i][0]);
            float gate = simd_sum(sum[i][1]);
            if (lane == 0) {
                float v = finish_row(gate, 1.0f) * up;
                bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
                if (bad) resident_error(invalid, 1u << tokens[i]);
                float ov = bad ? 0.0f : v;
                ulong oidx = ulong(slots[i]) * s.hidden + row;
                y[oidx] = ov;
                if constexpr (WriteH) y_h[oidx] = half(ov);
            }
        }
        return;
    }
    Seq4Row tile[2] = {expert_row(plane.up, row, s.width, s.hidden),
                       expert_row(plane.gate, row, s.width, s.hidden)};
    float sum[N][2] = {};
    seq4_dot_at<2, N>(reinterpret_cast<device const float *>(x_raw), tokens, tile, s.width, lane, sum);
    if (lane == 0) for (uint i = 0; i < N; ++i) {
        float up = sum[i][0], gate = sum[i][1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        float ov = bad ? 0.0f : v;
        ulong oidx = ulong(slots[i]) * s.hidden + row;
        y[oidx] = ov;
        if constexpr (WriteH) y_h[oidx] = half(ov);
    }
}

template <uint N>
inline void resident_gate_up_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                               device float *y, device atomic_uint *invalid,
                               thread const uint (&slots)[N], uint row, uint lane) {
    resident_gate_up_n<N, false, false>(s, plane, reinterpret_cast<device const uchar *>(x), y, nullptr, invalid, slots, row, lane);
}

// High-occupancy R=1 S=4 software-prefetched gate+up+SiLU for single-token decode (M=1) and Lo cnt==1.
template <bool XHalf = false>
inline void resident_gate_up_1_s4_ex(constant ResidentMoE &s, ResidentPlane plane, device const uchar *x_raw,
                                     device float *y, device atomic_uint *invalid,
                                     uint slot, uint row, uint lane) {
    uint token = slot / (s.k + 1);
    ulong elements = ulong(s.width) * s.hidden;
    ulong ws = s.width >> 3, ps = s.width >> 6;
    ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
    device const uint *u_words = plane.up + woff;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
    device const ushort *u_scales = u_sc_base + poff;
    device const ushort *u_biases = u_sc_base + elements / 64 + poff;
    device const uint *g_words = plane.gate + woff;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
    device const ushort *g_scales = g_sc_base + poff;
    device const ushort *g_biases = g_sc_base + elements / 64 + poff;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    device const float4 *xf0 = reinterpret_cast<device const float4 *>(x_raw) + ulong(token) * cols4;
    device const half4 *xh0 = reinterpret_cast<device const half4 *>(x_raw) + ulong(token) * cols4;
    float sum_u = 0.0f, sum_g = 0.0f;
    for (uint col = 0; col < s.width; col += 1024) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + lg, xo = (col >> 2) + lane * 2u;
        uint pu[4] = { u_words[wi], u_words[wi + 32u], u_words[wi + 64u], u_words[wi + 96u] };
        uint pg[4] = { g_words[wi], g_words[wi + 32u], g_words[wi + 64u], g_words[wi + 96u] };
        #pragma clang loop unroll(full)
        for (uint st = 0; st < 4; ++st) {
            half us = half(unpack_bf16_1(u_scales[gi + st * 4u])), ub = half(unpack_bf16_1(u_biases[gi + st * 4u]));
            half gs = half(unpack_bf16_1(g_scales[gi + st * 4u])), gb = half(unpack_bf16_1(g_biases[gi + st * 4u]));
            half4 xa = XHalf ? xh0[xo + st * 64u] : half4(xf0[xo + st * 64u]);
            half4 xb = XHalf ? xh0[xo + st * 64u + 1u] : half4(xf0[xo + st * 64u + 1u]);
            uint p = pu[st];
            sum_u += float(dot(fma(half4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), us, ub), xa)
                         + dot(fma(half4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), us, ub), xb));
            p = pg[st];
            sum_g += float(dot(fma(half4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), gs, gb), xa)
                         + dot(fma(half4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), gs, gb), xb));
        }
    }
    float up = simd_sum(sum_u);
    float gate = simd_sum(sum_g);
    if (lane == 0) {
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << token);
        y[ulong(slot) * s.hidden + row] = bad ? 0.0f : v;
    }
}

inline void resident_gate_up_1_s4(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                  device float *y, device atomic_uint *invalid,
                                  uint slot, uint row, uint lane) {
    resident_gate_up_1_s4_ex<false>(s, plane, reinterpret_cast<device const uchar *>(x), y, invalid, slot, row, lane);
}

template <uint N>
inline void resident_gate_up_4_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                 device float *y, device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 2;
    ulong elements = ulong(s.width) * s.hidden;
    ulong ws = s.width >> 3, ps = s.width >> 6;
    ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
    device const uint *u_words = plane.up + woff;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
    device const ushort *u_scales = u_sc_base + poff;
    device const ushort *u_biases = u_sc_base + elements / 64 + poff;
    device const uint *g_words = plane.gate + woff;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
    device const ushort *g_scales = g_sc_base + poff;
    device const ushort *g_biases = g_sc_base + elements / 64 + poff;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    if constexpr (N == 1) {
        if (s.width >= 1024u && s.width % 512 == 0) {
            device const float4 *x0 = x4 + ulong(tokens[0]) * cols4;
            for (uint col = 0; col < s.width; col += 512) {
                uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
                uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
                uint pu0a = u_words[wi0], pu1a = u_words[ws + wi0];
                uint pg0a = g_words[wi0], pg1a = g_words[ws + wi0];
                uint pu0b = u_words[wi1], pu1b = u_words[ws + wi1];
                uint pg0b = g_words[wi1], pg1b = g_words[ws + wi1];
                float su0a = unpack_bf16_1(u_scales[gi0]), bu0a = unpack_bf16_1(u_biases[gi0]);
                float sg0a = unpack_bf16_1(g_scales[gi0]), bg0a = unpack_bf16_1(g_biases[gi0]);
                float su1a = unpack_bf16_1(u_scales[ps + gi0]), bu1a = unpack_bf16_1(u_biases[ps + gi0]);
                float sg1a = unpack_bf16_1(g_scales[ps + gi0]), bg1a = unpack_bf16_1(g_biases[ps + gi0]);
                uint xoff0 = (col >> 2) + lane * 2u;
                float4 xa = x0[xoff0], xb = x0[xoff0 + 1u];
                { float4 wa = fma(float4(pu0a & 15u, (pu0a >> 4) & 15u, (pu0a >> 8) & 15u, (pu0a >> 12) & 15u), su0a, bu0a);
                  float4 wb = fma(float4((pu0a >> 16) & 15u, (pu0a >> 20) & 15u, (pu0a >> 24) & 15u, pu0a >> 28), su0a, bu0a);
                  sum[0][0] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg0a & 15u, (pg0a >> 4) & 15u, (pg0a >> 8) & 15u, (pg0a >> 12) & 15u), sg0a, bg0a);
                  float4 wb = fma(float4((pg0a >> 16) & 15u, (pg0a >> 20) & 15u, (pg0a >> 24) & 15u, pg0a >> 28), sg0a, bg0a);
                  sum[0][1] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pu1a & 15u, (pu1a >> 4) & 15u, (pu1a >> 8) & 15u, (pu1a >> 12) & 15u), su1a, bu1a);
                  float4 wb = fma(float4((pu1a >> 16) & 15u, (pu1a >> 20) & 15u, (pu1a >> 24) & 15u, pu1a >> 28), su1a, bu1a);
                  sum[0][2] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg1a & 15u, (pg1a >> 4) & 15u, (pg1a >> 8) & 15u, (pg1a >> 12) & 15u), sg1a, bg1a);
                  float4 wb = fma(float4((pg1a >> 16) & 15u, (pg1a >> 20) & 15u, (pg1a >> 24) & 15u, pg1a >> 28), sg1a, bg1a);
                  sum[0][3] += dot(wa, xa) + dot(wb, xb); }
                su0a = unpack_bf16_1(u_scales[gi1]); bu0a = unpack_bf16_1(u_biases[gi1]);
                sg0a = unpack_bf16_1(g_scales[gi1]); bg0a = unpack_bf16_1(g_biases[gi1]);
                su1a = unpack_bf16_1(u_scales[ps + gi1]); bu1a = unpack_bf16_1(u_biases[ps + gi1]);
                sg1a = unpack_bf16_1(g_scales[ps + gi1]); bg1a = unpack_bf16_1(g_biases[ps + gi1]);
                xa = x0[xoff0 + 64u]; xb = x0[xoff0 + 65u];
                { float4 wa = fma(float4(pu0b & 15u, (pu0b >> 4) & 15u, (pu0b >> 8) & 15u, (pu0b >> 12) & 15u), su0a, bu0a);
                  float4 wb = fma(float4((pu0b >> 16) & 15u, (pu0b >> 20) & 15u, (pu0b >> 24) & 15u, pu0b >> 28), su0a, bu0a);
                  sum[0][0] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg0b & 15u, (pg0b >> 4) & 15u, (pg0b >> 8) & 15u, (pg0b >> 12) & 15u), sg0a, bg0a);
                  float4 wb = fma(float4((pg0b >> 16) & 15u, (pg0b >> 20) & 15u, (pg0b >> 24) & 15u, pg0b >> 28), sg0a, bg0a);
                  sum[0][1] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pu1b & 15u, (pu1b >> 4) & 15u, (pu1b >> 8) & 15u, (pu1b >> 12) & 15u), su1a, bu1a);
                  float4 wb = fma(float4((pu1b >> 16) & 15u, (pu1b >> 20) & 15u, (pu1b >> 24) & 15u, pu1b >> 28), su1a, bu1a);
                  sum[0][2] += dot(wa, xa) + dot(wb, xb); }
                { float4 wa = fma(float4(pg1b & 15u, (pg1b >> 4) & 15u, (pg1b >> 8) & 15u, (pg1b >> 12) & 15u), sg1a, bg1a);
                  float4 wb = fma(float4((pg1b >> 16) & 15u, (pg1b >> 20) & 15u, (pg1b >> 24) & 15u, pg1b >> 28), sg1a, bg1a);
                  sum[0][3] += dot(wa, xa) + dot(wb, xb); }
            }
            for (uint r = 0; r < 4; ++r) sum[0][r] = simd_sum(sum[0][r]);
            if (lane == 0) for (uint r = 0; r < 2; ++r) {
                float up = sum[0][2 * r], gate = sum[0][2 * r + 1];
                float v = finish_row(gate, 1.0f) * up;
                bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
                if (bad) resident_error(invalid, 1u << tokens[0]);
                y[ulong(slots[0]) * s.hidden + row + r] = bad ? 0.0f : v;
            }
            return;
        }
    }
    if (s.width >= 1024u && s.width % 512 == 0) {
        for (uint col = 0; col < s.width; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pA[4] = { u_words[wi0], g_words[wi0], u_words[ws + wi0], g_words[ws + wi0] };
            uint pB[4] = { u_words[wi1], g_words[wi1], u_words[ws + wi1], g_words[ws + wi1] };
            float scA[4] = { unpack_bf16_1(u_scales[gi0]), unpack_bf16_1(g_scales[gi0]),
                             unpack_bf16_1(u_scales[ps + gi0]), unpack_bf16_1(g_scales[ps + gi0]) };
            float biA[4] = { unpack_bf16_1(u_biases[gi0]), unpack_bf16_1(g_biases[gi0]),
                             unpack_bf16_1(u_biases[ps + gi0]), unpack_bf16_1(g_biases[ps + gi0]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = pA[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), scA[r], biA[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), scA[r], biA[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
            float scB[4] = { unpack_bf16_1(u_scales[gi1]), unpack_bf16_1(g_scales[gi1]),
                             unpack_bf16_1(u_scales[ps + gi1]), unpack_bf16_1(g_scales[ps + gi1]) };
            float biB[4] = { unpack_bf16_1(u_biases[gi1]), unpack_bf16_1(g_biases[gi1]),
                             unpack_bf16_1(u_biases[ps + gi1]), unpack_bf16_1(g_biases[ps + gi1]) };
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = pB[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), scB[r], biB[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), scB[r], biB[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4 + 64u];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 65u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    } else {
        for (uint col = 0; col < s.width; col += 256) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 6) + lg;
            uint p[4] = { u_words[wi], g_words[wi], u_words[ws + wi], g_words[ws + wi] };
            float sc[4] = { unpack_bf16_1(u_scales[gi]), unpack_bf16_1(g_scales[gi]),
                            unpack_bf16_1(u_scales[ps + gi]), unpack_bf16_1(g_scales[ps + gi]) };
            float bi[4] = { unpack_bf16_1(u_biases[gi]), unpack_bf16_1(g_biases[gi]),
                            unpack_bf16_1(u_biases[ps + gi]), unpack_bf16_1(g_biases[ps + gi]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = p[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sc[r], bi[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sc[r], bi[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 2; ++r) {
        float up = sum[i][2 * r], gate = sum[i][2 * r + 1];
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        if (bad) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.hidden + row + r] = bad ? 0.0f : v;
    }
}

template <uint N>
inline void resident_down_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                            device float *y, device atomic_uint *invalid,
                            thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 4;
    uint lg = lane >> 3, cols4 = s.hidden >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    if (N == 1 && s.hidden == 512) {
        ulong elements = ulong(512u) * s.width;
        ulong ws = 64u, ps = 8u;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(row) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
        uint p00 = words[lane], p01 = words[32u + lane];
        uint p10 = words[ws + lane], p11 = words[ws + 32u + lane];
        uint p20 = words[2u * ws + lane], p21 = words[2u * ws + 32u + lane];
        uint p30 = words[3u * ws + lane], p31 = words[3u * ws + 32u + lane];
        device const float4 *xr = x4 + ulong(slots[0]) * 128u;
        float4 x0a = xr[lane * 2u], x0b = xr[lane * 2u + 1u];
        float4 x1a = xr[64u + lane * 2u], x1b = xr[64u + lane * 2u + 1u];
        uint pA[4] = {p00, p10, p20, p30};
        uint pB[4] = {p01, p11, p21, p31};
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
            float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
            uint pa = pA[r], pb = pB[r];
            float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            float v = (dot(wa0, x0a) + dot(wb0, x0b)) + (dot(wa1, x1a) + dot(wb1, x1b));
            sum[0][r] = simd_sum(v);
        }
    } else if (N == 1 && s.hidden % 512 == 0) {
        Seq4Row tile[4];
        for (uint r = 0; r < 4; ++r) tile[r] = expert_row(plane.down, row + r, s.hidden, s.width);
        seq4_dot_at<4, N, 2>(x, slots, tile, s.hidden, lane, sum);
    } else {
        ulong elements = ulong(s.hidden) * s.width;
        ulong ws = s.hidden >> 3, ps = s.hidden >> 6;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
        device const ushort *scales = sc_base + ulong(row) * ps;
        device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 6) + lg;
            uint p[4] = { words[wi], words[ws + wi], words[2 * ws + wi], words[3 * ws + wi] };
            float sv[4] = { unpack_bf16_1(scales[gi]), unpack_bf16_1(scales[ps + gi]),
                            unpack_bf16_1(scales[2 * ps + gi]), unpack_bf16_1(scales[3 * ps + gi]) };
            float bv[4] = { unpack_bf16_1(biases[gi]), unpack_bf16_1(biases[ps + gi]),
                            unpack_bf16_1(biases[2 * ps + gi]), unpack_bf16_1(biases[3 * ps + gi]) };
            uint xoff4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = p[r];
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sv[r], bv[r]);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sv[r], bv[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(slots[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(slots[i]) * cols4 + xoff4 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
    }
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 4; ++r) {
        float v = sum[i][r];
        if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
    }
}

template <uint N>
inline void resident_down_2_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                              device float *y, device atomic_uint *invalid,
                              thread const uint (&slots)[N], uint row, uint lane);

kernel void resident_expert(constant ResidentMoE &s [[buffer(0)]],
                            constant ResidentPlane *selected [[buffer(1)]],
                            device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                            constant uint &stop [[buffer(5)]], constant uint &projection [[buffer(6)]],
                            device atomic_uint *invalid [[buffer(7)]], uint3 pos [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint slots[1] = {pos.y};
    if (projection == 0) {
        if (s.width % 1024 == 0) {
            resident_gate_up_1_s4(s, selected[pos.y], x, y, invalid, pos.y, pos.x / 32, lane);
            return;
        }
        if (s.hidden % 2 == 0) {
            resident_gate_up_4_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
    }
    if (projection == 2) {
        if (s.hidden == 512 && (s.width & 1u) == 0u) {
            resident_down_2_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
        if (s.width % 4 == 0) {
            resident_down_n<1>(s, selected[pos.y], x, y, invalid, slots, pos.x / 32, lane);
            return;
        }
    }
    resident_tile<1>(s, selected[pos.y], x, y, projection, invalid, slots, pos.x / 32, lane);
}

kernel void resident_paired_gate_up_4(constant ResidentMoE &s [[buffer(0)]],
                                      constant ResidentPlane *selected [[buffer(1)]],
                                      constant uint *matches [[buffer(2)]],
                                      device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                      constant uint &stop [[buffer(5)]],
                                      constant uint &skip_shared [[buffer(6)]],
                                      device atomic_uint *invalid [[buffer(7)]],
                                      uint3 pos [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    if (skip_shared && (pos.y % (s.k + 1u) == 0u)) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    uint row = pos.x / 32;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_gate_up_4_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_4_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_4_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_4_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

kernel void resident_paired_gate_up(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    constant uint &mode [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    bool skip_shared = (mode & 1u) != 0u;
    uint row = pos.x / 32;
    if (skip_shared && (pos.y % (s.k + 1u) == 0u)) return;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        if (s.width % 1024 == 0) {
            resident_gate_up_1_s4(s, plane, x, y, invalid, pos.y, row, lane);
        } else {
            uint slots[1] = {pos.y};
            resident_gate_up_n<1>(s, plane, x, y, invalid, slots, row, lane);
        }
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

// 2-row-per-SIMD gate+up (R=2): loads x ONCE across 2 output rows for N=3..4.
// Supports XHalf (L2-hot mixed_h) and WriteH (direct hidden_h output for 4KB NAX down_proj!).
template <uint N, bool XHalf = false, bool WriteH = false>
inline void resident_gate_up_r2_n(constant ResidentMoE &s, ResidentPlane plane, device const uchar *x_raw,
                                  device float *y, device half *y_h, device atomic_uint *invalid,
                                  thread const uint (&slots)[N], uint row2, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint r0 = row2 * 2u, r1 = r0 + 1u;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    Seq4Row ru0 = expert_row(plane.up, r0, s.width, s.hidden);
    Seq4Row rg0 = expert_row(plane.gate, r0, s.width, s.hidden);
    Seq4Row ru1 = expert_row(plane.up, r1, s.width, s.hidden);
    Seq4Row rg1 = expert_row(plane.gate, r1, s.width, s.hidden);
    device const float4 *xf4 = reinterpret_cast<device const float4 *>(x_raw);
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);
    float su0[N] = {}, sg0[N] = {}, su1[N] = {}, sg1[N] = {};
    for (uint col = 0; col < s.width; col += 256u) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + lg, xoff = (col >> 2) + lane * 2u;
        uint pu0 = ru0.words[wi], pg0 = rg0.words[wi];
        uint pu1 = ru1.words[wi], pg1 = rg1.words[wi];
        half u0s = half(unpack_bf16_1(ru0.scales[gi])), u0b = half(unpack_bf16_1(ru0.biases[gi]));
        half g0s = half(unpack_bf16_1(rg0.scales[gi])), g0b = half(unpack_bf16_1(rg0.biases[gi]));
        half u1s = half(unpack_bf16_1(ru1.scales[gi])), u1b = half(unpack_bf16_1(ru1.biases[gi]));
        half g1s = half(unpack_bf16_1(rg1.scales[gi])), g1b = half(unpack_bf16_1(rg1.biases[gi]));
        half4 wu0a = fma(half4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), u0s, u0b);
        half4 wu0b = fma(half4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), u0s, u0b);
        half4 wg0a = fma(half4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), g0s, g0b);
        half4 wg0b = fma(half4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), g0s, g0b);
        half4 wu1a = fma(half4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), u1s, u1b);
        half4 wu1b = fma(half4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), u1s, u1b);
        half4 wg1a = fma(half4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), g1s, g1b);
        half4 wg1b = fma(half4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), g1s, g1b);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            ulong xb_off = ulong(tokens[i]) * cols4 + xoff;
            half4 xa = XHalf ? xh4[xb_off] : half4(xf4[xb_off]);
            half4 xb = XHalf ? xh4[xb_off + 1u] : half4(xf4[xb_off + 1u]);
            su0[i] += float(dot(wu0a, xa) + dot(wu0b, xb));
            sg0[i] += float(dot(wg0a, xa) + dot(wg0b, xb));
            su1[i] += float(dot(wu1a, xa) + dot(wu1b, xb));
            sg1[i] += float(dot(wg1a, xa) + dot(wg1b, xb));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float vu0 = simd_sum(su0[i]), vg0 = simd_sum(sg0[i]);
        float vu1 = simd_sum(su1[i]), vg1 = simd_sum(sg1[i]);
        if (lane == 0) {
            float v0 = finish_row(vg0, 1.0f) * vu0;
            float v1 = finish_row(vg1, 1.0f) * vu1;
            bool ok0 = isfinite(vu0) && isfinite(vg0) && isfinite(v0);
            bool ok1 = isfinite(vu1) && isfinite(vg1) && isfinite(v1);
            if (!ok0 || !ok1) resident_error(invalid, 1u << tokens[i]);
            float o0 = ok0 ? v0 : 0.0f, o1 = ok1 ? v1 : 0.0f;
            ulong b_idx = ulong(slots[i]) * s.hidden;
            y[b_idx + r0] = o0;
            y[b_idx + r1] = o1;
            if constexpr (WriteH) {
                y_h[b_idx + r0] = half(o0);
                y_h[b_idx + r1] = half(o1);
            }
        }
    }
}

// Bucket 0 (cnt 1..2): ultra-low-register SIMT gate+up via indirect dispatch (matches[32+u*3]).
kernel void resident_paired_gate_up_lo(constant ResidentMoE &s [[buffer(0)]],
                                       constant ResidentPlane *selected [[buffer(1)]],
                                       constant uint *matches [[buffer(2)]],
                                       device const uchar *x_raw [[buffer(3)]], device float *y [[buffer(4)]],
                                       constant uint &stop [[buffer(5)]],
                                       constant uint &mode [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row = group.x * 4u + sg;
    if (row >= s.hidden) return;
    uint base = 32u + group.y * 3u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u];
    ResidentPlane plane = selected[lead];
    bool xh = (mode & 1u) != 0u;
    if (count == 1u) {
        if (xh) resident_gate_up_1_s4_ex<true>(s, plane, x_raw, y, invalid, lead, row, lane);
        else    resident_gate_up_1_s4_ex<false>(s, plane, x_raw, y, invalid, lead, row, lane);
    } else {
        uint slots[2] = {w0 & 255u, (w0 >> 8) & 255u};
        if (xh) resident_gate_up_n<2, true, false>(s, plane, x_raw, y, nullptr, invalid, slots, row, lane);
        else    resident_gate_up_n<2, false, false>(s, plane, x_raw, y, nullptr, invalid, slots, row, lane);
    }
}

// Bucket 1 (cnt 3..4): R=2 SIMT gate+up via indirect dispatch (matches[448+u*3]).
kernel void resident_paired_gate_up_mid(constant ResidentMoE &s [[buffer(0)]],
                                        constant ResidentPlane *selected [[buffer(1)]],
                                        constant uint *matches [[buffer(2)]],
                                        device const uchar *x_raw [[buffer(3)]], device float *y [[buffer(4)]],
                                        constant uint &stop [[buffer(5)]],
                                        constant uint &mode [[buffer(6)]],
                                        device atomic_uint *invalid [[buffer(7)]],
                                        device half *y_h [[buffer(8)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row2 = group.x * 4u + sg;
    if (row2 * 2u >= s.hidden) return;
    uint base = 448u + group.y * 3u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u];
    ResidentPlane plane = selected[lead];
    if (mode == 3u) {
        if (count == 3u) {
            uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u};
            resident_gate_up_r2_n<3, true, true>(s, plane, x_raw, y, y_h, invalid, slots, row2, lane);
        } else {
            uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24};
            resident_gate_up_r2_n<4, true, true>(s, plane, x_raw, y, y_h, invalid, slots, row2, lane);
        }
    } else if (mode == 1u) {
        if (count == 3u) {
            uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u};
            resident_gate_up_r2_n<3, true, false>(s, plane, x_raw, y, nullptr, invalid, slots, row2, lane);
        } else {
            uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24};
            resident_gate_up_r2_n<4, true, false>(s, plane, x_raw, y, nullptr, invalid, slots, row2, lane);
        }
    } else {
        if (count == 3u) {
            uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u};
            resident_gate_up_r2_n<3, false, false>(s, plane, x_raw, y, nullptr, invalid, slots, row2, lane);
        } else {
            uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24};
            resident_gate_up_r2_n<4, false, false>(s, plane, x_raw, y, nullptr, invalid, slots, row2, lane);
        }
    }
}

// Single-pass zero-spill SIMT gate+up for hot experts with cnt = 9..16:
// loads Gate+Up weights ONCE from DRAM (2x less DRAM than split lo8+hi!), streaming L1/L2 half4 X
// with compile-time-unrolled register accumulators (32 floats -> 0 stack spills!).
template <bool XHalf, bool WriteH>
inline void resident_gate_up_hi_split(constant ResidentMoE &s, ResidentPlane plane, device const uchar *x_raw,
                                      device float *y, device half *y_h, device atomic_uint *invalid,
                                      uint w0, uint w1, uint w2, uint w3, uint count, uint row, uint lane) {
    uint slots[16] = {
        w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24,
        w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24,
        w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24,
        w3 & 255u, (w3 >> 8) & 255u, (w3 >> 16) & 255u, w3 >> 24
    };
    uint tokens[16];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) tokens[i] = (i < count) ? (slots[i] / (s.k + 1u)) : 0u;
    if (s.width >= 1024u && s.width % 512u == 0u) {
        ulong elements = ulong(s.width) * s.hidden;
        ulong ws = s.width >> 3, ps = s.width >> 6;
        ulong woff = ulong(row) * ws, poff = ulong(row) * ps;
        device const uint *u_words = plane.up + woff;
        device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(plane.up + elements / 8);
        device const ushort *u_scales = u_sc_base + poff;
        device const ushort *u_biases = u_sc_base + elements / 64 + poff;
        device const uint *g_words = plane.gate + woff;
        device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(plane.gate + elements / 8);
        device const ushort *g_scales = g_sc_base + poff;
        device const ushort *g_biases = g_sc_base + elements / 64 + poff;
        uint lg = lane >> 3, cols4 = s.width >> 2;
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(x_raw);
        device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);
        float sum_u[16] = {}, sum_g[16] = {};
        for (uint col = 0; col < s.width; col += 512u) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pu0 = u_words[wi0], pg0 = g_words[wi0];
            uint pu1 = u_words[wi1], pg1 = g_words[wi1];
            uint xoff0 = (col >> 2) + lane * 2u;
            half usc0 = half(unpack_bf16_1(u_scales[gi0])), ubi0 = half(unpack_bf16_1(u_biases[gi0]));
            half gsc0 = half(unpack_bf16_1(g_scales[gi0])), gbi0 = half(unpack_bf16_1(g_biases[gi0]));
            half4 wua0 = fma(half4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), usc0, ubi0);
            half4 wub0 = fma(half4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), usc0, ubi0);
            half4 wga0 = fma(half4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), gsc0, gbi0);
            half4 wgb0 = fma(half4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), gsc0, gbi0);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                if (i < count) {
                    ulong xb_off = ulong(tokens[i]) * cols4 + xoff0;
                    half4 xa = XHalf ? xh4[xb_off] : half4(xf4[xb_off]);
                    half4 xb = XHalf ? xh4[xb_off + 1u] : half4(xf4[xb_off + 1u]);
                    sum_u[i] += float(dot(wua0, xa) + dot(wub0, xb));
                    sum_g[i] += float(dot(wga0, xa) + dot(wgb0, xb));
                }
            }
            half usc1 = half(unpack_bf16_1(u_scales[gi1])), ubi1 = half(unpack_bf16_1(u_biases[gi1]));
            half gsc1 = half(unpack_bf16_1(g_scales[gi1])), gbi1 = half(unpack_bf16_1(g_biases[gi1]));
            half4 wua1 = fma(half4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), usc1, ubi1);
            half4 wub1 = fma(half4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), usc1, ubi1);
            half4 wga1 = fma(half4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), gsc1, gbi1);
            half4 wgb1 = fma(half4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), gsc1, gbi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; ++i) {
                if (i < count) {
                    ulong xb_off = ulong(tokens[i]) * cols4 + xoff0 + 64u;
                    half4 xa = XHalf ? xh4[xb_off] : half4(xf4[xb_off]);
                    half4 xb = XHalf ? xh4[xb_off + 1u] : half4(xf4[xb_off + 1u]);
                    sum_u[i] += float(dot(wua1, xa) + dot(wub1, xb));
                    sum_g[i] += float(dot(wga1, xa) + dot(wgb1, xb));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) {
            if (i < count) {
                float up = simd_sum(sum_u[i]);
                float gate = simd_sum(sum_g[i]);
                if (lane == 0u) {
                    float v = finish_row(gate, 1.0f) * up;
                    bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
                    if (bad) resident_error(invalid, 1u << tokens[i]);
                    float ov = bad ? 0.0f : v;
                    ulong oidx = ulong(slots[i]) * s.hidden + row;
                    y[oidx] = ov;
                    if constexpr (WriteH) y_h[oidx] = half(ov);
                }
            }
        }
        return;
    }
    uint lo8[8] = {
        w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24,
        w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24
    };
    resident_gate_up_n<8, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, lo8, row, lane);
    uint rem = count - 8u;
    if (rem == 1u) {
        uint hi[1] = { w2 & 255u };
        resident_gate_up_n<1, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 2u) {
        uint hi[2] = { w2 & 255u, (w2 >> 8) & 255u };
        resident_gate_up_n<2, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 3u) {
        uint hi[3] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u };
        resident_gate_up_n<3, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 4u) {
        uint hi[4] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24 };
        resident_gate_up_n<4, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 5u) {
        uint hi[5] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24, w3 & 255u };
        resident_gate_up_n<5, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 6u) {
        uint hi[6] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24, w3 & 255u, (w3 >> 8) & 255u };
        resident_gate_up_n<6, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else if (rem == 7u) {
        uint hi[7] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24, w3 & 255u, (w3 >> 8) & 255u, (w3 >> 16) & 255u };
        resident_gate_up_n<7, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    } else {
        uint hi[8] = { w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24, w3 & 255u, (w3 >> 8) & 255u, (w3 >> 16) & 255u, w3 >> 24 };
        resident_gate_up_n<8, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, hi, row, lane);
    }
}

template <bool XHalf, bool WriteH>
inline void resident_gate_up_hi_run(constant ResidentMoE &s, ResidentPlane plane, device const uchar *x_raw,
                                    device float *y, device half *y_h, device atomic_uint *invalid,
                                    uint w0, uint w1, uint w2, uint w3, uint count, uint row, uint lane) {
    if (count == 5u) {
        uint slots[5] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u};
        resident_gate_up_n<5, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, slots, row, lane);
    } else if (count == 6u) {
        uint slots[6] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u};
        resident_gate_up_n<6, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, slots, row, lane);
    } else if (count == 7u) {
        uint slots[7] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u};
        resident_gate_up_n<7, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, slots, row, lane);
    } else if (count == 8u) {
        uint slots[8] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24};
        resident_gate_up_n<8, XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, slots, row, lane);
    } else {
        resident_gate_up_hi_split<XHalf, WriteH>(s, plane, x_raw, y, y_h, invalid, w0, w1, w2, w3, min(count, 16u), row, lane);
    }
}

// Bucket 2 (cnt 5..16): R=1 stream-X SIMT gate+up via indirect dispatch (matches[608+u*5]).
kernel void resident_paired_gate_up_hi(constant ResidentMoE &s [[buffer(0)]],
                                       constant ResidentPlane *selected [[buffer(1)]],
                                       constant uint *matches [[buffer(2)]],
                                       device const uchar *x_raw [[buffer(3)]], device float *y [[buffer(4)]],
                                       constant uint &stop [[buffer(5)]],
                                       constant uint &mode [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       device half *y_h [[buffer(8)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row = group.x * 4u + sg;
    if (row >= s.hidden) return;
    uint base = 608u + group.y * 5u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u], w1 = matches[base + 2u];
    uint w2 = matches[base + 3u], w3 = matches[base + 4u];
    ResidentPlane plane = selected[lead];
    if (mode == 3u)      resident_gate_up_hi_run<true, true>(s, plane, x_raw, y, y_h, invalid, w0, w1, w2, w3, count, row, lane);
    else if (mode == 1u) resident_gate_up_hi_run<true, false>(s, plane, x_raw, y, nullptr, invalid, w0, w1, w2, w3, count, row, lane);
    else                 resident_gate_up_hi_run<false, false>(s, plane, x_raw, y, nullptr, invalid, w0, w1, w2, w3, count, row, lane);
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_PACKED_NUMERIC__)
// 4 KB SRAM Zero-Prep Metal 4.1 BM=16 BN=64 NSG=2 NAX Down-projection reading pre-converted
// hidden_h written directly by SIMT resident_paired_gate_up_{mid,hi}, computing group x_sum
// in registers while loading tg_x (3.25 KB live inside 4 KB smem, ZERO x_sum DRAM traffic!).
template <int M_MAX>
inline void resident_down_nax_body(constant ResidentMoE &s, ResidentPlane plane,
                                   device const half *x_h,
                                   device float *y, device atomic_uint *invalid,
                                   threadgroup const uint *tg_slots, threadgroup const uint *tg_tokens,
                                   int m_len, int n0, int n_rem, uint tid, threadgroup uint *smem) {
    constexpr int BM = 16, BN = 64, BK = 64, NSG = 2;
    threadgroup half *tg_x = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem + 512);
    threadgroup float *tg_xs = reinterpret_cast<threadgroup float *>(smem + 768);

    int K = int(s.hidden), G = K >> 6, G4 = G >> 2, K4 = K >> 2;
    ulong elements = ulong(s.hidden) * s.width;
    device uchar *wd_u4 = const_cast<device uchar *>(reinterpret_cast<device const uchar *>(plane.down));
    device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8u);
    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(sc_base);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(sc_base + elements / 64u);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(BK, m_len), array<int, 2>{1, 64});
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(wd_u4 + ulong(n0) * (K >> 1)), dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float bacc[M_MAX] = {};
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_h);
    threadgroup half4 *tg_x4 = reinterpret_cast<threadgroup half4 *>(tg_x);
    int c = int(tid);
    uint xr0 = tid >> 4;
    uint xv  = tid & 15u;

    for (int g = 0; g < G; g += 4) {
        float4 bv = float4(0.0f);
        if (c < n_rem) {
            ushort4 sv = sc4[ulong(n0 + c) * G4 + (g >> 2)];
            ushort4 bi = bi4[ulong(n0 + c) * G4 + (g >> 2)];
            tg_sc[0 * BN + c] = unpack_bf16_1(sv.x); tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
            tg_sc[2 * BN + c] = unpack_bf16_1(sv.z); tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
            bv = float4(unpack_bf16_1(bi.x), unpack_bf16_1(bi.y), unpack_bf16_1(bi.z), unpack_bf16_1(bi.w));
        } else {
            tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f; tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 4; ++sub) {
            int k = (g + sub) << 6;
            uint k4 = uint(k >> 2) + xv;
            for (int r = int(xr0); r < m_len; r += 4) {
                half4 hv = xh4[ulong(tg_slots[r]) * K4 + k4];
                tg_x4[r * 16 + int(xv)] = hv;
                float4 fv = float4(hv);
                float ps = (fv.x + fv.y) + (fv.z + fv.w);
                ps += simd_shuffle_xor(ps, 8);
                ps += simd_shuffle_xor(ps, 4);
                ps += simd_shuffle_xor(ps, 2);
                ps += simd_shuffle_xor(ps, 1);
                if (xv == 0u) tg_xs[r * 4 + sub] = ps;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                reinterpret_cast<WPtr>(wd_u4 + ulong(n0) * (K >> 1) + (k >> 1)),
                dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
            op.run(tA, tW, tmp);
            threadgroup const float *scg = tg_sc + sub * BN;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    acc[i] += tmp[i] * scg[idx[0]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (c < n_rem) {
            threadgroup const float4 *xs4 = reinterpret_cast<threadgroup const float4 *>(tg_xs);
            #pragma clang loop unroll(full)
            for (int r = 0; r < M_MAX; ++r) {
                if (r < m_len) bacc[r] += dot(bv, xs4[r]);
            }
        }
        // Synchronize before the next iteration overwrites tg_xs/tg_sc or
        // acc.store(tTmp) aliases smem[0..1024] over tg_xs (smem + 768).
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    auto tTmp = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc.store(tTmp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bad_mask = 0u;
    if (c < n_rem) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < M_MAX; ++r) {
            if (r < m_len) {
                float v = tg_c[r * BN + c] + bacc[r];
                bool ok = isfinite(v);
                if (!ok) bad_mask |= (1u << tg_tokens[r]);
                y[ulong(tg_slots[r]) * s.width + n0 + c] = ok ? v : 0.0f;
            }
        }
    }
    if (bad_mask) resident_error(invalid, bad_mask);
}

kernel void resident_paired_down_nax(constant ResidentMoE &s [[buffer(0)]],
                                     constant ResidentPlane *selected [[buffer(1)]],
                                     constant uint *matches [[buffer(2)]],
                                     device const half *x_h [[buffer(3)]], device float *y [[buffer(4)]],
                                     constant uint &stop [[buffer(5)]],
                                     constant uint &bkt_stride [[buffer(6)]],
                                     device atomic_uint *invalid [[buffer(7)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    if (stop) return;
    constexpr int BN = 64;
    uint base = (bkt_stride == 3u) ? (448u + group.y * 3u) : (608u + group.y * 5u);
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8;
    int m_len = int(min(hdr & 255u, 16u));
    int n0 = int(group.x) * BN;
    int n_rem = min(BN, int(s.width) - n0);
    if (n_rem <= 0 || m_len <= 0) return;

    uint w0 = matches[base + 1u], w1 = matches[base + 2u];
    uint w2 = (bkt_stride == 5u) ? matches[base + 3u] : 0u;
    uint w3 = (bkt_stride == 5u) ? matches[base + 4u] : 0u;
    threadgroup uint smem[1024];
    threadgroup uint tg_slots[16];
    threadgroup uint tg_tokens[16];
    if (tid < 16u) {
        uint sl = (tid < 4u) ? ((w0 >> (tid * 8u)) & 255u)
                : (tid < 8u) ? ((w1 >> ((tid - 4u) * 8u)) & 255u)
                : (tid < 12u) ? ((w2 >> ((tid - 8u) * 8u)) & 255u)
                              : ((w3 >> ((tid - 12u) * 8u)) & 255u);
        tg_slots[tid] = sl;
        tg_tokens[tid] = sl / (s.k + 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ResidentPlane plane = selected[lead];
    if (m_len <= 8) {
        resident_down_nax_body<8>(s, plane, x_h, y, invalid, tg_slots, tg_tokens, m_len, n0, n_rem, tid, smem);
    } else {
        resident_down_nax_body<16>(s, plane, x_h, y, invalid, tg_slots, tg_tokens, m_len, n0, n_rem, tid, smem);
    }
}
#endif

// Parallel K-reduction shared-expert gate+up+SiLU executed concurrently with
// top-k router selection: K4 (4 SIMDs/row) for count==1 and K2 (2 SIMDs/row,
// single weight read up to 8 tokens) for count>=2 using exact pure-float4 S=2 prefetch.
template <uint N, uint KSplit>
inline void resident_shared_gu_k_impl(constant ResidentMoE &s, ResidentPlane plane,
                                      device const float *x, device float *y,
                                      device atomic_uint *invalid, uint first_tok, uint row,
                                      uint lane, uint sg, threadgroup float (*partials)[8][2]) {
    uint chunk = s.width / KSplit;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    Seq4Row ru = expert_row(plane.up, row, s.width, s.hidden);
    Seq4Row rg = expert_row(plane.gate, row, s.width, s.hidden);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(first_tok) * cols4;
    float sum[N][2] = {};
    if (chunk % 512 == 0) {
        for (uint col = start; col < start + chunk; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pu0 = ru.words[wi0], pg0 = rg.words[wi0];
            uint pu1 = ru.words[wi1], pg1 = rg.words[wi1];
            half usc = half(unpack_bf16_1(ru.scales[gi0])), ubi = half(unpack_bf16_1(ru.biases[gi0]));
            half gsc = half(unpack_bf16_1(rg.scales[gi0])), gbi = half(unpack_bf16_1(rg.biases[gi0]));
            half4 wua = fma(half4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), usc, ubi);
            half4 wub = fma(half4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), usc, ubi);
            half4 wga = fma(half4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), gsc, gbi);
            half4 wgb = fma(half4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), gsc, gbi);
            uint xoff = (col >> 2) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                half4 xa = half4(x4[ulong(i) * cols4 + xoff]);
                half4 xb = half4(x4[ulong(i) * cols4 + xoff + 1]);
                sum[i][0] += float(dot(wua, xa) + dot(wub, xb));
                sum[i][1] += float(dot(wga, xa) + dot(wgb, xb));
            }
            usc = half(unpack_bf16_1(ru.scales[gi1])); ubi = half(unpack_bf16_1(ru.biases[gi1]));
            gsc = half(unpack_bf16_1(rg.scales[gi1])); gbi = half(unpack_bf16_1(rg.biases[gi1]));
            wua = fma(half4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), usc, ubi);
            wub = fma(half4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), usc, ubi);
            wga = fma(half4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), gsc, gbi);
            wgb = fma(half4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), gsc, gbi);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                half4 xa = half4(x4[ulong(i) * cols4 + xoff + 64u]);
                half4 xb = half4(x4[ulong(i) * cols4 + xoff + 65u]);
                sum[i][0] += float(dot(wua, xa) + dot(wub, xb));
                sum[i][1] += float(dot(wga, xa) + dot(wgb, xb));
            }
        }
    } else {
        for (uint col = start; col < start + chunk; col += 256) {
            uint wi = (col >> 3) + lane, gi = (col >> 6) + lg;
            uint pu = ru.words[wi], pg = rg.words[wi];
            float usc = unpack_bf16_1(ru.scales[gi]), ubi = unpack_bf16_1(ru.biases[gi]);
            float gsc = unpack_bf16_1(rg.scales[gi]), gbi = unpack_bf16_1(rg.biases[gi]);
            float4 wua = fma(float4(pu & 15u, (pu >> 4) & 15u, (pu >> 8) & 15u, (pu >> 12) & 15u), usc, ubi);
            float4 wub = fma(float4((pu >> 16) & 15u, (pu >> 20) & 15u, (pu >> 24) & 15u, pu >> 28), usc, ubi);
            float4 wga = fma(float4(pg & 15u, (pg >> 4) & 15u, (pg >> 8) & 15u, (pg >> 12) & 15u), gsc, gbi);
            float4 wgb = fma(float4((pg >> 16) & 15u, (pg >> 20) & 15u, (pg >> 24) & 15u, pg >> 28), gsc, gbi);
            uint xoff = (col >> 2) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(i) * cols4 + xoff];
                float4 xb = x4[ulong(i) * cols4 + xoff + 1];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float vu = simd_sum(sum[i][0]), vg = simd_sum(sum[i][1]);
        if (lane == 0) { partials[sg][i][0] = vu; partials[sg][i][1] = vg; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float up = (KSplit == 4)
            ? ((partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]))
            : (partials[0][lane][0] + partials[1][lane][0]);
        float gate = (KSplit == 4)
            ? ((partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]))
            : (partials[0][lane][1] + partials[1][lane][1]);
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        uint tok = first_tok + lane;
        if (bad) resident_error(invalid, 1u << tok);
        ulong slot = ulong(tok) * (s.k + 1u);
        y[slot * s.hidden + row] = bad ? 0.0f : v;
    }
}

kernel void resident_shared_gate_up_k4(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 4u;
    if (first >= count) return;
    uint n = min(4u, count - first);
    if (n == 1) resident_shared_gu_k_impl<1, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_k_impl<2, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_k_impl<3, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_k_impl<4, 4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

kernel void resident_shared_gate_up_k2(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[2][8][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 8u;
    if (first >= count) return;
    uint n = min(8u, count - first);
    if (n == 1) resident_shared_gu_k_impl<1, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_k_impl<2, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_k_impl<3, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 4) resident_shared_gu_k_impl<4, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 5) resident_shared_gu_k_impl<5, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 6) resident_shared_gu_k_impl<6, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 7) resident_shared_gu_k_impl<7, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_k_impl<8, 2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

// Router-independent shared-expert gate+up+SiLU executed concurrently with
// top-k router selection on otherwise idle GPU cores.
kernel void resident_shared_gate_up(constant ResidentMoE &s [[buffer(0)]],
                                    device const ResidentPlane *table [[buffer(1)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    device const uint *stop [[buffer(5)]],
                                    constant uint &count [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = pos.x / 32;
    if (count == 1) {
        uint slots[1] = {0u};
        resident_tile<1>(s, plane, x, y, 0u, invalid, slots, row, lane);
        return;
    }
    uint first = pos.y * 4u;
    if (first >= count) return;
    uint stride = s.k + 1;
    uint n = min(4u, count - first);
    if (n == 1) {
        uint slots[1] = {first * stride};
        resident_gate_up_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (n == 2) {
        uint slots[2] = {first * stride, (first + 1u) * stride};
        resident_gate_up_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (n == 3) {
        uint slots[3] = {first * stride, (first + 1u) * stride, (first + 2u) * stride};
        resident_gate_up_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint slots[4] = {first * stride, (first + 1u) * stride, (first + 2u) * stride, (first + 3u) * stride};
        resident_gate_up_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

// 2-rows-per-SIMD unrolled S=2 float4 down-projection for s.hidden == 512:
// doubles active SIMDs per expert and overlaps both 256-col weight bursts.
template <uint N>
inline void resident_down_2_n(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                              device float *y, device atomic_uint *invalid,
                              thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1);
    row *= 2;
    uint lg = lane >> 3;
    ulong elements = ulong(512u) * s.width;
    ulong ws = 64u, ps = 8u;
    device const uint *words = plane.down + ulong(row) * ws;
    device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
    device const ushort *scales = sc_base + ulong(row) * ps;
    device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    uint pA[2] = { words[lane], words[ws + lane] };
    uint pB[2] = { words[32u + lane], words[ws + 32u + lane] };
    float sum[N][2] = {};
    if (s.width >= 1024u) {
        half4 x0a[N], x0b[N], x1a[N], x1b[N];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device const float4 *xr = x4 + ulong(slots[i]) * 128u;
            x0a[i] = half4(xr[lane * 2u]);       x0b[i] = half4(xr[lane * 2u + 1u]);
            x1a[i] = half4(xr[64u + lane * 2u]); x1b[i] = half4(xr[64u + lane * 2u + 1u]);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
            half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
            uint pa = pA[r], pb = pB[r];
            half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                sum[i][r] = float(dot(wa0, x0a[i]) + dot(wb0, x0b[i]))
                          + float(dot(wa1, x1a[i]) + dot(wb1, x1b[i]));
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            float sc0 = unpack_bf16_1(scales[r * ps + lg]), bi0 = unpack_bf16_1(biases[r * ps + lg]);
            float sc1 = unpack_bf16_1(scales[r * ps + 4u + lg]), bi1 = unpack_bf16_1(biases[r * ps + 4u + lg]);
            uint pa = pA[r], pb = pB[r];
            float4 wa0 = fma(float4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            float4 wa1 = fma(float4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                device const float4 *xr = x4 + ulong(slots[i]) * 128u;
                sum[i][r] = (dot(wa0, xr[lane * 2u]) + dot(wb0, xr[lane * 2u + 1u]))
                          + (dot(wa1, xr[64u + lane * 2u]) + dot(wb1, xr[64u + lane * 2u + 1u]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0) for (uint i = 0; i < N; ++i) for (uint r = 0; r < 2; ++r) {
        float v = sum[i][r];
        if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
        y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
    }
}

// True 4-rows-per-SIMD half4 down-projection (s.hidden == 512, s.width >= 1024):
// loads x ONCE across all 4 rows for N <= 4 (21% faster than 2x resident_down_2_n!),
// and streams x4 cleanly for N = 5..8 (1 single weight read for hot/shared experts!).
template <uint N>
inline void resident_down_4_once(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                 device float *y, device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint row4, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint row = row4 * 4u;
    uint lg = lane >> 3;
    ulong elements = ulong(512u) * s.width;
    ulong ws = 64u, ps = 8u;
    device const uint *words = plane.down + ulong(row) * ws;
    device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
    device const ushort *scales = sc_base + ulong(row) * ps;
    device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    if constexpr (N <= 4) {
        half4 x0a[N], x0b[N], x1a[N], x1b[N];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device const float4 *xr = x4 + ulong(slots[i]) * 128u;
            x0a[i] = half4(xr[lane * 2u]);       x0b[i] = half4(xr[lane * 2u + 1u]);
            x1a[i] = half4(xr[64u + lane * 2u]); x1b[i] = half4(xr[64u + lane * 2u + 1u]);
        }
        // Issue all 8 32-bit weight fetches back-to-back across all 4 rows for full DRAM MLP!
        uint pA[4] = { words[lane], words[ws + lane], words[2u * ws + lane], words[3u * ws + lane] };
        uint pB[4] = { words[32u + lane], words[ws + 32u + lane], words[2u * ws + 32u + lane], words[3u * ws + 32u + lane] };
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            uint pa = pA[r], pb = pB[r];
            half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
            half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
            half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float v = simd_sum(float(dot(wa0, x0a[i]) + dot(wb0, x0b[i]))
                                 + float(dot(wa1, x1a[i]) + dot(wb1, x1b[i])));
                if (lane == 0) {
                    if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
                    y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            uint pa = words[r * ws + lane], pb = words[r * ws + 32u + lane];
            half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
            half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
            half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
            half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
            half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
            half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                device const float4 *xr = x4 + ulong(slots[i]) * 128u;
                float v = simd_sum(float(dot(wa0, half4(xr[lane * 2u])) + dot(wb0, half4(xr[lane * 2u + 1u])))
                                 + float(dot(wa1, half4(xr[64u + lane * 2u])) + dot(wb1, half4(xr[64u + lane * 2u + 1u]))));
                if (lane == 0) {
                    if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
                    y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
                }
            }
        }
    }
}

// Bucket 0 (cnt 1..2): ultra-low-register R=4 down via indirect dispatch (matches[32+u*3]).
kernel void resident_paired_down_lo(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row4 = group.x * 4u + sg;
    if (row4 * 4u >= s.width) return;
    uint base = 32u + group.y * 3u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u];
    ResidentPlane plane = selected[lead];
    if (count == 1u) {
        uint slots[1] = {w0 & 255u};
        resident_down_4_once<1>(s, plane, x, y, invalid, slots, row4, lane);
    } else {
        uint slots[2] = {w0 & 255u, (w0 >> 8) & 255u};
        resident_down_4_once<2>(s, plane, x, y, invalid, slots, row4, lane);
    }
}

// Bucket 1 (cnt 3..4): R=4 down via indirect dispatch (matches[448+u*3]).
kernel void resident_paired_down_mid(constant ResidentMoE &s [[buffer(0)]],
                                     constant ResidentPlane *selected [[buffer(1)]],
                                     constant uint *matches [[buffer(2)]],
                                     device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                     constant uint &stop [[buffer(5)]],
                                     device atomic_uint *invalid [[buffer(7)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row4 = group.x * 4u + sg;
    if (row4 * 4u >= s.width) return;
    uint base = 448u + group.y * 3u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u];
    ResidentPlane plane = selected[lead];
    if (count == 3u) {
        uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u};
        resident_down_4_once<3>(s, plane, x, y, invalid, slots, row4, lane);
    } else {
        uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24};
        resident_down_4_once<4>(s, plane, x, y, invalid, slots, row4, lane);
    }
}

// Zero-extra-register streaming R=4 down-projection for hot/shared experts with cnt = 9..16.
inline void resident_down_4_hi_dyn(constant ResidentMoE &s, ResidentPlane plane, device const float *x,
                                   device float *y, device atomic_uint *invalid,
                                   thread const uint (&slots)[16], uint count, uint row4, uint lane) {
    uint tokens[16];
    for (uint i = 0; i < count; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint row = row4 * 4u;
    uint lg = lane >> 3;
    ulong elements = ulong(512u) * s.width;
    ulong ws = 64u, ps = 8u;
    device const uint *words = plane.down + ulong(row) * ws;
    device const ushort *sc_base = reinterpret_cast<device const ushort *>(plane.down + elements / 8);
    device const ushort *scales = sc_base + ulong(row) * ps;
    device const ushort *biases = sc_base + elements / 64 + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        uint pa = words[r * ws + lane], pb = words[r * ws + 32u + lane];
        half sc0 = half(unpack_bf16_1(scales[r * ps + lg])), bi0 = half(unpack_bf16_1(biases[r * ps + lg]));
        half sc1 = half(unpack_bf16_1(scales[r * ps + 4u + lg])), bi1 = half(unpack_bf16_1(biases[r * ps + 4u + lg]));
        half4 wa0 = fma(half4(pa & 15u, (pa >> 4) & 15u, (pa >> 8) & 15u, (pa >> 12) & 15u), sc0, bi0);
        half4 wb0 = fma(half4((pa >> 16) & 15u, (pa >> 20) & 15u, (pa >> 24) & 15u, pa >> 28), sc0, bi0);
        half4 wa1 = fma(half4(pb & 15u, (pb >> 4) & 15u, (pb >> 8) & 15u, (pb >> 12) & 15u), sc1, bi1);
        half4 wb1 = fma(half4((pb >> 16) & 15u, (pb >> 20) & 15u, (pb >> 24) & 15u, pb >> 28), sc1, bi1);
        for (uint i = 0; i < count; ++i) {
            device const float4 *xr = x4 + ulong(slots[i]) * 128u;
            float v = simd_sum(float(dot(wa0, half4(xr[lane * 2u])) + dot(wb0, half4(xr[lane * 2u + 1u])))
                             + float(dot(wa1, half4(xr[64u + lane * 2u])) + dot(wb1, half4(xr[64u + lane * 2u + 1u]))));
            if (lane == 0) {
                if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
                y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
            }
        }
    }
}

// Bucket 2 (cnt 5..16): zero-spill streaming R=4 down via indirect dispatch (matches[608+u*5]).
kernel void resident_paired_down_hi(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (stop) return;
    uint row4 = group.x * 4u + sg;
    if (row4 * 4u >= s.width) return;
    uint base = 608u + group.y * 5u;
    uint hdr = matches[base + 0u];
    uint lead = hdr >> 8, count = hdr & 255u;
    uint w0 = matches[base + 1u];
    uint w1 = matches[base + 2u];
    ResidentPlane plane = selected[lead];
    if (count == 5u) {
        uint slots[5] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u};
        resident_down_4_once<5>(s, plane, x, y, invalid, slots, row4, lane);
    } else if (count == 6u) {
        uint slots[6] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u};
        resident_down_4_once<6>(s, plane, x, y, invalid, slots, row4, lane);
    } else if (count == 7u) {
        uint slots[7] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u};
        resident_down_4_once<7>(s, plane, x, y, invalid, slots, row4, lane);
    } else if (count == 8u) {
        uint slots[8] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24};
        resident_down_4_once<8>(s, plane, x, y, invalid, slots, row4, lane);
    } else {
        uint w2 = matches[base + 3u];
        uint w3 = matches[base + 4u];
        uint slots[16] = {
            w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24,
            w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24,
            w2 & 255u, (w2 >> 8) & 255u, (w2 >> 16) & 255u, w2 >> 24,
            w3 & 255u, (w3 >> 8) & 255u, (w3 >> 16) & 255u, w3 >> 24
        };
        resident_down_4_hi_dyn(s, plane, x, y, invalid, slots, min(count, 16u), row4, lane);
    }
}

kernel void resident_paired_down_r4(constant ResidentMoE &s [[buffer(0)]],
                                    constant ResidentPlane *selected [[buffer(1)]],
                                    constant uint *matches [[buffer(2)]],
                                    device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                    constant uint &stop [[buffer(5)]],
                                    constant uint &compact [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    (void)compact;
    if (stop) return;
    uint row4 = pos.x / 32;
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    ResidentPlane plane = selected[pos.y];
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_down_4_once<1>(s, plane, x, y, invalid, slots, row4, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_down_4_once<2>(s, plane, x, y, invalid, slots, row4, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_4_once<3>(s, plane, x, y, invalid, slots, row4, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_4_once<4>(s, plane, x, y, invalid, slots, row4, lane);
    }
}

kernel void resident_paired_down(constant ResidentMoE &s [[buffer(0)]],
                                 constant ResidentPlane *selected [[buffer(1)]],
                                 constant uint *matches [[buffer(2)]],
                                 device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                 constant uint &stop [[buffer(5)]],
                                 constant uint &compact [[buffer(6)]],
                                 device atomic_uint *invalid [[buffer(7)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint row = pos.x / 32;
    if (compact) {
        uint u_lim = matches[0];
        if (pos.y >= u_lim) return;
        uint hdr = matches[4u + pos.y * 3u + 0u];
        uint lead = hdr >> 8, count = hdr & 255u;
        uint w0 = matches[4u + pos.y * 3u + 1u];
        uint w1 = matches[4u + pos.y * 3u + 2u];
        ResidentPlane plane = selected[lead];
        if (s.hidden == 512 && (s.width & 1u) == 0u) {
            if (count == 1) { uint slots[1] = {w0 & 255u}; resident_down_2_n<1>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 2) { uint slots[2] = {w0 & 255u, (w0 >> 8) & 255u}; resident_down_2_n<2>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 3) { uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u}; resident_down_2_n<3>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 4) { uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24}; resident_down_2_n<4>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 5) { uint slots[5] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u}; resident_down_2_n<5>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 6) { uint slots[6] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u}; resident_down_2_n<6>(s, plane, x, y, invalid, slots, row, lane); }
            else if (count == 7) { uint slots[7] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u}; resident_down_2_n<7>(s, plane, x, y, invalid, slots, row, lane); }
            else { uint slots[8] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24}; resident_down_2_n<8>(s, plane, x, y, invalid, slots, row, lane); }
            return;
        }
        if (count == 1) { uint slots[1] = {w0 & 255u}; resident_down_n<1>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 2) { uint slots[2] = {w0 & 255u, (w0 >> 8) & 255u}; resident_down_n<2>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 3) { uint slots[3] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u}; resident_down_n<3>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 4) { uint slots[4] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24}; resident_down_n<4>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 5) { uint slots[5] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u}; resident_down_n<5>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 6) { uint slots[6] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u}; resident_down_n<6>(s, plane, x, y, invalid, slots, row, lane); }
        else if (count == 7) { uint slots[7] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u}; resident_down_n<7>(s, plane, x, y, invalid, slots, row, lane); }
        else { uint slots[8] = {w0 & 255u, (w0 >> 8) & 255u, (w0 >> 16) & 255u, w0 >> 24, w1 & 255u, (w1 >> 8) & 255u, (w1 >> 16) & 255u, w1 >> 24}; resident_down_n<8>(s, plane, x, y, invalid, slots, row, lane); }
        return;
    }
    uint match = matches[pos.y], count = match >> 8, cur = match & 255;
    if (!count) return;
    ResidentPlane plane = selected[pos.y];
    if (s.hidden == 512 && (s.width & 1u) == 0u) {
        if (count == 1) {
            uint slots[1] = {pos.y};
            resident_down_2_n<1>(s, plane, x, y, invalid, slots, row, lane);
        } else if (count == 2) {
            uint slots[2] = {pos.y, cur};
            resident_down_2_n<2>(s, plane, x, y, invalid, slots, row, lane);
        } else if (count == 3) {
            uint s2 = matches[cur] & 255;
            uint slots[3] = {pos.y, cur, s2};
            resident_down_2_n<3>(s, plane, x, y, invalid, slots, row, lane);
        } else {
            uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
            uint slots[4] = {pos.y, cur, s2, s3};
            resident_down_2_n<4>(s, plane, x, y, invalid, slots, row, lane);
        }
        return;
    }
    if (count == 1) {
        uint slots[1] = {pos.y};
        resident_down_n<1>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 2) {
        uint slots[2] = {pos.y, cur};
        resident_down_n<2>(s, plane, x, y, invalid, slots, row, lane);
    } else if (count == 3) {
        uint s2 = matches[cur] & 255;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_n<3>(s, plane, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255, s3 = matches[s2] & 255;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_n<4>(s, plane, x, y, invalid, slots, row, lane);
    }
}

kernel void resident_combine(constant ResidentMoE &s [[buffer(0)]],
                             device const float *y [[buffer(1)]],
                             device const float *scores [[buffer(2)]],
                             device const float *inject [[buffer(3)]],
                             device float *residual [[buffer(4)]],
                             constant uint &stop [[buffer(5)]],
                             device atomic_uint *invalid [[buffer(6)]],
                             uint i [[thread_position_in_grid]]) {
    // Rust's miss path rounds each weighted contribution before adding it.
    // Contracting here makes the continuation depend on cache residency.
    #pragma clang fp contract(off)
    if (stop) return;
    uint token = i / s.width, col = i % s.width;
    ulong base = ulong(token) * (s.k + 1);
    float sum = 0;
    for (uint rank = 0; rank <= s.k; ++rank) {
        ulong slot = base + rank;
        sum += scores[slot] * y[slot * s.width + col];
    }
    if (!isfinite(sum)) {
        resident_error(invalid, 1u << token);
        return;
    }
    for (uint j = 0; j < 4; ++j) {
        ulong stream = ulong(token) * 4 + j;
        ulong index = stream * s.width + col;
        float value = residual[index] + inject[stream] * sum;
        if (!isfinite(value)) {
            resident_error(invalid, 1u << token);
            return;
        }
        residual[index] = value;
    }
}

// ---------------------------------------------------------------------------
// Flexible mixed-quant resident MoE kernels (flags != 0):
//   flags bit 0: routed experts are 4-bit group-32 BF16 (else 4-bit group-64 BF16)
//   flags bit 1: shared expert is 8-bit group-64 BF16 (else 4-bit group-64 BF16)
//   flags bit 2: routed down projection is 5-bit group-64 BF16
//   flags bit 3: routed gate, up and down are all 8-bit group-64 BF16
// Keeps flags == 0 hot kernels completely untouched with zero overhead.
// ---------------------------------------------------------------------------

// Shared and routed Q8 planes have the same [bytes | BF16 scales | BF16 biases]
// layout. Grouping slots by expert lets one SIMD reuse a decoded row across up
// to four verification tokens for both gate+up+SiLU and paired down projections.
inline bool resident_plane_q8(uint flags, bool is_shared) {
    return (flags & (is_shared ? 2u : 8u)) != 0u;
}

// Match the uncached AffineByteK4 projection on Qwen4. Its half-precision
// dot and four independent K reductions matter near router top-k ties.
inline bool resident_match_q8_k4(constant ResidentMoE &s) {
    return (s.flags & 8u) != 0u && s.width == 2048u && s.hidden == 512u;
}

template <uint N, bool PackedInput = false>
inline void resident_q8_gu_k4_partial(ResidentPlane plane, device const float *x,
                                      thread const uint (&tokens)[N], uint row,
                                      uint lane, uint part, thread float (&sum)[N][2]) {
    constexpr uint cols = 2048u, elems = cols * 512u;
    auto u = reinterpret_cast<device const uchar *>(plane.up);
    auto g = reinterpret_cast<device const uchar *>(plane.gate);
    auto us = reinterpret_cast<device const ushort *>(u + elems);
    auto gs = reinterpret_cast<device const ushort *>(g + elems);
    Seq8Row up = seq8_row(u, us, us + elems / 64u, cols, row);
    Seq8Row gate = seq8_row(g, gs, gs + elems / 64u, cols, row);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    auto xh = reinterpret_cast<device const half4 *>(x);
    uint start = part * 512u;
    for (uint col = start; col < start + 512u; col += 256u) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + (lane >> 3);
        uint2 pu = up.words[wi], pg = gate.words[wi];
        half usc = half(unpack_bf16_1(up.scales[gi])), ubi = half(unpack_bf16_1(up.biases[gi]));
        half gsc = half(unpack_bf16_1(gate.scales[gi])), gbi = half(unpack_bf16_1(gate.biases[gi]));
        half4 ua = fma(half4(as_type<uchar4>(pu.x)), usc, ubi);
        half4 ub = fma(half4(as_type<uchar4>(pu.y)), usc, ubi);
        half4 ga = fma(half4(as_type<uchar4>(pg.x)), gsc, gbi);
        half4 gb = fma(half4(as_type<uchar4>(pg.y)), gsc, gbi);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            ulong off = ulong(tokens[i]) * (cols / 4u) + (col >> 2) + lane * 2u;
            half4 xa = PackedInput ? xh[off] : half4(x4[off]);
            half4 xb = PackedInput ? xh[off + 1u] : half4(x4[off + 1u]);
            sum[i][0] += float(dot(ua, xa) + dot(ub, xb));
            sum[i][1] += float(dot(ga, xa) + dot(gb, xb));
        }
    }
}

// One threadgroup per output row, one SIMD per K segment. The two-level
// reduction order is the same as AffineByteK4 and the one-SIMD Flex path.
template <uint N>
inline void resident_q8_gu_finish(constant ResidentMoE &s, device float *y,
                                  device atomic_uint *invalid, uint row, uint lane, uint sg,
                                  thread const uint (&slots)[N], thread const float (&sum)[N][2],
                                  threadgroup float (*partials)[4][2]) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float vu = simd_sum(sum[i][0]), vg = simd_sum(sum[i][1]);
        if (lane == 0u) { partials[sg][i][0] = vu; partials[sg][i][1] = vg; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < N) {
        float up   = (partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]);
        float gate = (partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]);
        float v = finish_row(gate, 1.0f) * up;
        bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
        uint slot = slots[lane];
        if (bad) resident_error(invalid, 1u << (slot / (s.k + 1u)));
        y[ulong(slot) * s.hidden + row] = bad ? 0.0f : v;
    }
}

// Qwen4 2048 x 512, all experts Q8 g64. The match owner computes a row
// for up to four tokens reusing its expert. A slot denotes a token/rank
// pair, so matches for the same expert need not have the same rank.
template <uint N>
inline void resident_q8_gu_match(constant ResidentMoE &s, ResidentPlane plane,
                                 constant uint *matches, device const float *x,
                                 device float *y, device atomic_uint *invalid,
                                 uint2 group, uint lane, uint sg,
                                 threadgroup float (*partials)[4][2]) {
    uint slots[N], tokens[N];
    slots[0] = group.y;
    #pragma clang loop unroll(full)
    for (uint i = 1; i < N; ++i) slots[i] = matches[slots[i - 1u]] & 255u;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    float sum[N][2] = {};
    resident_q8_gu_k4_partial<N>(plane, x, tokens, group.x, lane, sg, sum);
    resident_q8_gu_finish<N>(s, y, invalid, group.x, lane, sg, slots, sum, partials);
}

kernel void resident_gate_up_q8_k4(constant ResidentMoE &s [[buffer(0)]],
                                   constant ResidentPlane *selected [[buffer(1)]],
                                   constant uint *matches [[buffer(2)]],
                                   device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                   constant uint &stop [[buffer(5)]],
                                   constant uint &mode [[buffer(6)]],
                                   device atomic_uint *invalid [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][4][2];
    // All exits are uniform across the four SIMDs before the barrier.
    if (stop || ((mode & 1u) && group.y % (s.k + 1u) == 0u)) return;
    uint n = (mode & 2u) ? matches[group.y] >> 8 : 1u;
    if (!n) return;
    ResidentPlane plane = selected[group.y];
    if (n == 1u) resident_q8_gu_match<1>(s, plane, matches, x, y, invalid, group, lane, sg, partials);
    else if (n == 2u) resident_q8_gu_match<2>(s, plane, matches, x, y, invalid, group, lane, sg, partials);
    else if (n == 3u) resident_q8_gu_match<3>(s, plane, matches, x, y, invalid, group, lane, sg, partials);
    else resident_q8_gu_match<4>(s, plane, matches, x, y, invalid, group, lane, sg, partials);
}

// Parallel 4-SIMD-per-row 8-bit group-64 BF16 shared expert gate+up+SiLU,
// overlapped concurrently with top-k router selection for count = 1..16.
template <uint N>
inline void resident_shared_gu_q8_impl(constant ResidentMoE &s, ResidentPlane plane,
                                       device const float *x, device float *y,
                                       device atomic_uint *invalid, uint first_tok, uint row,
                                       uint lane, uint sg, threadgroup float (*partials)[4][2]) {
    uint chunk = s.width >> 2; // width % 1024 == 0 -> chunk % 256 == 0
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.width >> 2;
    ulong elems = ulong(s.width) * s.hidden;
    ulong ps = s.width >> 6;
    device const uchar4 *uw4 = reinterpret_cast<device const uchar4 *>(plane.up) + ulong(row) * cols4;
    device const ushort *u_sc_base = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.up) + elems);
    device const ushort *u_scales = u_sc_base + ulong(row) * ps;
    device const ushort *u_biases = u_sc_base + elems / 64u + ulong(row) * ps;
    device const uchar4 *gw4 = reinterpret_cast<device const uchar4 *>(plane.gate) + ulong(row) * cols4;
    device const ushort *g_sc_base = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.gate) + elems);
    device const ushort *g_scales = g_sc_base + ulong(row) * ps;
    device const ushort *g_biases = g_sc_base + elems / 64u + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(first_tok) * cols4;

    float sum[N][2] = {};
    if (resident_match_q8_k4(s)) {
        uint tokens[N];
        for (uint i = 0; i < N; ++i) tokens[i] = first_tok + i;
        resident_q8_gu_k4_partial<N>(plane, x, tokens, row, lane, sg, sum);
    } else for (uint col = start; col < start + chunk; col += 256u) {
        uint c4 = (col >> 2) + lane * 2u;
        uint gi = (col >> 6) + lg;
        uchar4 ua = uw4[c4], ub = uw4[c4 + 1u];
        uchar4 ga = gw4[c4], gb = gw4[c4 + 1u];
        float usc = unpack_bf16_1(u_scales[gi]), ubi = unpack_bf16_1(u_biases[gi]);
        float gsc = unpack_bf16_1(g_scales[gi]), gbi = unpack_bf16_1(g_biases[gi]);
        float4 wua = fma(float4(ua), usc, ubi), wub = fma(float4(ub), usc, ubi);
        float4 wga = fma(float4(ga), gsc, gbi), wgb = fma(float4(gb), gsc, gbi);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            float4 xa = x4[ulong(i) * cols4 + c4];
            float4 xb = x4[ulong(i) * cols4 + c4 + 1u];
            sum[i][0] += dot(wua, xa) + dot(wub, xb);
            sum[i][1] += dot(wga, xa) + dot(wgb, xb);
        }
    }
    uint slots[N];
    for (uint i = 0; i < N; ++i) slots[i] = (first_tok + i) * (s.k + 1u);
    resident_q8_gu_finish<N>(s, y, invalid, row, lane, sg, slots, sum, partials);
}

kernel void resident_shared_gate_up_q8(constant ResidentMoE &s [[buffer(0)]],
                                       device const ResidentPlane *table [[buffer(1)]],
                                       device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                       device const uint *stop [[buffer(5)]],
                                       constant uint &count [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][4][2];
    if (*stop) return;
    ResidentPlane plane = table[s.experts];
    if (plane.gate == nullptr || plane.up == nullptr || plane.down == nullptr) return;
    uint row = group.x;
    if (row >= s.hidden) return;
    uint first = group.y * 4u;
    if (first >= count) return;
    uint n = min(4u, count - first);
    if (n == 1) resident_shared_gu_q8_impl<1>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 2) resident_shared_gu_q8_impl<2>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else if (n == 3) resident_shared_gu_q8_impl<3>(s, plane, x, y, invalid, first, row, lane, sg, partials);
    else resident_shared_gu_q8_impl<4>(s, plane, x, y, invalid, first, row, lane, sg, partials);
}

template <uint N>
inline void resident_gate_up_flex_n(constant ResidentMoE &s, ResidentPlane plane,
                                    bool use_q8, bool use_g32,
                                    device const float *x, device float *y,
                                    device atomic_uint *invalid,
                                    thread const uint (&slots)[N], uint row, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint cols4 = s.width >> 2;
    ulong elems = ulong(s.width) * s.hidden;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};

    bool k4 = use_q8 && resident_match_q8_k4(s);
    if (k4) {
        // The flex grid assigns one SIMD per row. Reproduce the reference
        // four-SIMD reduction locally, with no extra dispatch or barrier.
        float partial[4][N][2] = {};
        #pragma clang loop unroll(full)
        for (uint p = 0; p < 4u; ++p) {
            resident_q8_gu_k4_partial<N>(plane, x, tokens, row, lane, p, partial[p]);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                partial[p][i][0] = simd_sum(partial[p][i][0]);
                partial[p][i][1] = simd_sum(partial[p][i][1]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            for (uint j = 0; j < 2; ++j)
                sum[i][j] = (partial[0][i][j] + partial[1][i][j]) +
                            (partial[2][i][j] + partial[3][i][j]);
        }
    } else if (use_q8) {
        uint lg = lane >> 3;
        ulong ps = s.width >> 6;
        device const uchar4 *uw4 = reinterpret_cast<device const uchar4 *>(plane.up) + ulong(row) * cols4;
        device const ushort *u_sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.up) + elems);
        device const ushort *u_sc = u_sb + ulong(row) * ps, *u_bi = u_sb + elems / 64u + ulong(row) * ps;
        device const uchar4 *gw4 = reinterpret_cast<device const uchar4 *>(plane.gate) + ulong(row) * cols4;
        device const ushort *g_sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.gate) + elems);
        device const ushort *g_sc = g_sb + ulong(row) * ps, *g_bi = g_sb + elems / 64u + ulong(row) * ps;
        for (uint col = 0; col < s.width; col += 256u) {
            uint c4 = (col >> 2) + lane * 2u;
            uint gi = (col >> 6) + lg;
            uchar4 ua = uw4[c4], ub = uw4[c4 + 1u];
            uchar4 ga = gw4[c4], gb = gw4[c4 + 1u];
            float usc = unpack_bf16_1(u_sc[gi]), ubi = unpack_bf16_1(u_bi[gi]);
            float gsc = unpack_bf16_1(g_sc[gi]), gbi = unpack_bf16_1(g_bi[gi]);
            float4 wua = fma(float4(ua), usc, ubi), wub = fma(float4(ub), usc, ubi);
            float4 wga = fma(float4(ga), gsc, gbi), wgb = fma(float4(gb), gsc, gbi);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(tokens[i]) * cols4 + c4];
                float4 xb = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wua, xa) + dot(wub, xb);
                sum[i][1] += dot(wga, xa) + dot(wgb, xb);
            }
        }
    } else {
        ulong ws = s.width >> 3;
        uint gshift = use_g32 ? 5u : 6u;
        uint lg = use_g32 ? (lane >> 2) : (lane >> 3);
        ulong ps = s.width >> gshift;
        ulong b_stride = elems >> gshift;
        device const uint *u_words = plane.up + ulong(row) * ws;
        device const ushort *u_sb = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
        device const ushort *u_sc = u_sb + ulong(row) * ps, *u_bi = u_sb + b_stride + ulong(row) * ps;
        device const uint *g_words = plane.gate + ulong(row) * ws;
        device const ushort *g_sb = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
        device const ushort *g_sc = g_sb + ulong(row) * ps, *g_bi = g_sb + b_stride + ulong(row) * ps;
        if (s.width % 512u == 0u) {
            uint gstep = use_g32 ? 8u : 4u;
            for (uint col = 0; col < s.width; col += 512u) {
                uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
                uint gi0 = (col >> gshift) + lg, gi1 = gi0 + gstep;
                uint pu0 = u_words[wi0], pg0 = g_words[wi0];
                uint pu1 = u_words[wi1], pg1 = g_words[wi1];
                uint c4 = (col >> 2) + lane * 2u;
                float4 xa[N], xb[N];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    xa[i] = x4[ulong(tokens[i]) * cols4 + c4];
                    xb[i] = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                }
                {
                    float sc = unpack_bf16_1(u_sc[gi0]), bi = unpack_bf16_1(u_bi[gi0]);
                    float4 wa = fma(float4(pu0 & 15u, (pu0 >> 4) & 15u, (pu0 >> 8) & 15u, (pu0 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pu0 >> 16) & 15u, (pu0 >> 20) & 15u, (pu0 >> 24) & 15u, pu0 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                {
                    float sc = unpack_bf16_1(g_sc[gi0]), bi = unpack_bf16_1(g_bi[gi0]);
                    float4 wa = fma(float4(pg0 & 15u, (pg0 >> 4) & 15u, (pg0 >> 8) & 15u, (pg0 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pg0 >> 16) & 15u, (pg0 >> 20) & 15u, (pg0 >> 24) & 15u, pg0 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    xa[i] = x4[ulong(tokens[i]) * cols4 + c4 + 64u];
                    xb[i] = x4[ulong(tokens[i]) * cols4 + c4 + 65u];
                }
                {
                    float sc = unpack_bf16_1(u_sc[gi1]), bi = unpack_bf16_1(u_bi[gi1]);
                    float4 wa = fma(float4(pu1 & 15u, (pu1 >> 4) & 15u, (pu1 >> 8) & 15u, (pu1 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pu1 >> 16) & 15u, (pu1 >> 20) & 15u, (pu1 >> 24) & 15u, pu1 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][0] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
                {
                    float sc = unpack_bf16_1(g_sc[gi1]), bi = unpack_bf16_1(g_bi[gi1]);
                    float4 wa = fma(float4(pg1 & 15u, (pg1 >> 4) & 15u, (pg1 >> 8) & 15u, (pg1 >> 12) & 15u), sc, bi);
                    float4 wb = fma(float4((pg1 >> 16) & 15u, (pg1 >> 20) & 15u, (pg1 >> 24) & 15u, pg1 >> 28), sc, bi);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) sum[i][1] += dot(wa, xa[i]) + dot(wb, xb[i]);
                }
            }
        } else {
            for (uint col = 0; col < s.width; col += 256u) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> gshift) + lg;
                uint pu = u_words[wi], pg = g_words[wi];
                float usc = unpack_bf16_1(u_sc[gi]), ubi = unpack_bf16_1(u_bi[gi]);
                float gsc = unpack_bf16_1(g_sc[gi]), gbi = unpack_bf16_1(g_bi[gi]);
                float4 wua = fma(float4(pu & 15u, (pu >> 4) & 15u, (pu >> 8) & 15u, (pu >> 12) & 15u), usc, ubi);
                float4 wub = fma(float4((pu >> 16) & 15u, (pu >> 20) & 15u, (pu >> 24) & 15u, pu >> 28), usc, ubi);
                float4 wga = fma(float4(pg & 15u, (pg >> 4) & 15u, (pg >> 8) & 15u, (pg >> 12) & 15u), gsc, gbi);
                float4 wgb = fma(float4((pg >> 16) & 15u, (pg >> 20) & 15u, (pg >> 24) & 15u, pg >> 28), gsc, gbi);
                uint c4 = (col >> 2) + lane * 2u;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(tokens[i]) * cols4 + c4];
                    float4 xb = x4[ulong(tokens[i]) * cols4 + c4 + 1u];
                    sum[i][0] += dot(wua, xa) + dot(wub, xb);
                    sum[i][1] += dot(wga, xa) + dot(wgb, xb);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float up = k4 ? sum[i][0] : simd_sum(sum[i][0]);
        float gate = k4 ? sum[i][1] : simd_sum(sum[i][1]);
        if (lane == 0u) {
            float v = finish_row(gate, 1.0f) * up;
            bool bad = !isfinite(up) || !isfinite(gate) || !isfinite(v);
            if (bad) resident_error(invalid, 1u << tokens[i]);
            y[ulong(slots[i]) * s.hidden + row] = bad ? 0.0f : v;
        }
    }
}

kernel void resident_gate_up_flex(constant ResidentMoE &s [[buffer(0)]],
                                  constant ResidentPlane *selected [[buffer(1)]],
                                  constant uint *matches [[buffer(2)]],
                                  device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                  constant uint &stop [[buffer(5)]],
                                  constant uint &mode [[buffer(6)]], // bit 0: skip_shared, bit 1: use_matches
                                  device atomic_uint *invalid [[buffer(7)]],
                                  uint3 pos [[thread_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    bool is_shared = (pos.y % (s.k + 1u) == 0u);
    if ((mode & 1u) && is_shared) return;
    uint row = pos.x / 32u;
    if (row >= s.hidden) return;
    ResidentPlane plane = selected[pos.y];
    bool use_q8 = resident_plane_q8(s.flags, is_shared);
    bool use_g32 = !is_shared && ((s.flags & 1u) != 0u);
    if (!(mode & 2u)) {
        uint slots[1] = {pos.y};
        resident_gate_up_flex_n<1>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
        return;
    }
    uint match = matches[pos.y], count = match >> 8, cur = match & 255u;
    if (!count) return;
    if (count == 1u) {
        uint slots[1] = {pos.y};
        resident_gate_up_flex_n<1>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else if (count == 2u) {
        uint slots[2] = {pos.y, cur};
        resident_gate_up_flex_n<2>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else if (count == 3u) {
        uint s2 = matches[cur] & 255u;
        uint slots[3] = {pos.y, cur, s2};
        resident_gate_up_flex_n<3>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    } else {
        uint s2 = matches[cur] & 255u, s3 = matches[s2] & 255u;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_gate_up_flex_n<4>(s, plane, use_q8, use_g32, x, y, invalid, slots, row, lane);
    }
}

template <uint N, bool FixedQ8 = false>
inline void resident_down_flex_n(constant ResidentMoE &s, ResidentPlane plane,
                                 bool use_q8, bool use_g32, bool use_q5,
                                 device const float *x, device float *y,
                                 device atomic_uint *invalid,
                                 thread const uint (&slots)[N], uint row_pair, uint lane) {
    uint tokens[N];
    for (uint i = 0; i < N; ++i) tokens[i] = slots[i] / (s.k + 1u);
    uint row = row_pair * 2u;
    uint hidden = FixedQ8 ? 512u : s.hidden;
    uint cols4 = hidden >> 2;
    ulong elems = ulong(hidden) * (FixedQ8 ? 2048u : s.width);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};

    if (FixedQ8 || use_q8) {
        uint lg = lane >> 3;
        ulong ps = hidden >> 6;
        device const uchar4 *w4 = reinterpret_cast<device const uchar4 *>(plane.down) + ulong(row) * cols4;
        device const ushort *sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(plane.down) + elems);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + elems / 64u + ulong(row) * ps;
        for (uint col = 0; col < hidden; col += 256u) {
            uint c4 = (col >> 2) + lane * 2u;
            uint gi = (col >> 6) + lg;
            uchar4 a0 = w4[c4], b0 = w4[c4 + 1u];
            uchar4 a1 = w4[cols4 + c4], b1 = w4[cols4 + c4 + 1u];
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(a0), sc0, bi0), wb0 = fma(float4(b0), sc0, bi0);
            float4 wa1 = fma(float4(a1), sc1, bi1), wb1 = fma(float4(b1), sc1, bi1);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    } else if (use_q5) {
        uint lg = lane >> 3;
        ulong ws = (ulong(s.hidden) >> 5) * 5ul;
        ulong ps = s.hidden >> 6;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sb = reinterpret_cast<device const ushort *>(plane.down + (elems / 32u) * 5u);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + (elems >> 6) + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256u) {
            uint bit0 = (col + lane * 8u) * 5u;
            uint wi = bit0 >> 5;
            uint sh = bit0 & 31u; // always 0, 8, 16, or 24 -> sh + 40 <= 64
            uint gi = (col >> 6) + lg;
            ulong b0 = (ulong(words[wi]) | (ulong(words[wi + 1u]) << 32)) >> sh;
            ulong b1 = (ulong(words[ws + wi]) | (ulong(words[ws + wi + 1u]) << 32)) >> sh;
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(uint(b0) & 31u, uint(b0 >> 5) & 31u, uint(b0 >> 10) & 31u, uint(b0 >> 15) & 31u), sc0, bi0);
            float4 wb0 = fma(float4(uint(b0 >> 20) & 31u, uint(b0 >> 25) & 31u, uint(b0 >> 30) & 31u, uint(b0 >> 35) & 31u), sc0, bi0);
            float4 wa1 = fma(float4(uint(b1) & 31u, uint(b1 >> 5) & 31u, uint(b1 >> 10) & 31u, uint(b1 >> 15) & 31u), sc1, bi1);
            float4 wb1 = fma(float4(uint(b1 >> 20) & 31u, uint(b1 >> 25) & 31u, uint(b1 >> 30) & 31u, uint(b1 >> 35) & 31u), sc1, bi1);
            uint c4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    } else {
        ulong ws = s.hidden >> 3;
        uint gshift = use_g32 ? 5u : 6u;
        uint lg = use_g32 ? (lane >> 2) : (lane >> 3);
        ulong ps = s.hidden >> gshift;
        ulong b_stride = elems >> gshift;
        device const uint *words = plane.down + ulong(row) * ws;
        device const ushort *sb = reinterpret_cast<device const ushort *>(plane.down + elems / 8u);
        device const ushort *sc = sb + ulong(row) * ps, *bi = sb + b_stride + ulong(row) * ps;
        for (uint col = 0; col < s.hidden; col += 256u) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> gshift) + lg;
            uint p0 = words[wi], p1 = words[ws + wi];
            float sc0 = unpack_bf16_1(sc[gi]), bi0 = unpack_bf16_1(bi[gi]);
            float sc1 = unpack_bf16_1(sc[ps + gi]), bi1 = unpack_bf16_1(bi[ps + gi]);
            float4 wa0 = fma(float4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u), sc0, bi0);
            float4 wb0 = fma(float4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28), sc0, bi0);
            float4 wa1 = fma(float4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u), sc1, bi1);
            float4 wb1 = fma(float4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28), sc1, bi1);
            uint c4 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(slots[i]) * cols4 + c4];
                float4 xb = x4[ulong(slots[i]) * cols4 + c4 + 1u];
                sum[i][0] += dot(wa0, xa) + dot(wb0, xb);
                sum[i][1] += dot(wa1, xa) + dot(wb1, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0u) {
        for (uint i = 0; i < N; ++i) {
            for (uint r = 0; r < 2u; ++r) {
                float v = sum[i][r];
                if (!isfinite(v)) resident_error(invalid, 1u << tokens[i]);
                y[ulong(slots[i]) * s.width + row + r] = isfinite(v) ? v : 0.0f;
            }
        }
    }
}

// Both indirect dispatches read the same packed slots. Keep the K4
// gate/up reduction and FP32 down projection in the same order as Flex.
template <uint N, bool GateUp>
inline void resident_q8_packed_rows(constant ResidentMoE &s, ResidentPlane plane,
                                    uint ids4, device const float *x, device float *y,
                                    device atomic_uint *invalid, uint row, uint lane, uint sg,
                                    threadgroup float (*partials)[4][2]) {
    uint slots[N];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) slots[i] = (ids4 >> (8u * i)) & 255u;
    if (GateUp) {
        uint tokens[N];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < N; ++i) tokens[i] = slots[i] / 9u;
        float sum[N][2] = {};
        resident_q8_gu_k4_partial<N, true>(plane, x, tokens, row, lane, sg, sum);
        resident_q8_gu_finish<N>(s, y, invalid, row, lane, sg, slots, sum, partials);
    } else {
        resident_down_flex_n<N, true>(s, plane, true, false, false, x, y, invalid, slots, row, lane);
    }
}

template <bool GateUp>
inline void resident_q8_packed_job(constant ResidentMoE &s, constant ResidentPlane *selected,
                                   constant uint *matches, device const float *x, device float *y,
                                   device atomic_uint *invalid, uint job, uint row, uint lane, uint sg,
                                   threadgroup float (*partials)[4][2]) {
    uint n = matches[8u + 2u * job], ids4 = matches[9u + 2u * job];
    ResidentPlane plane = selected[ids4 & 255u];
    if (n == 1u) resident_q8_packed_rows<1, GateUp>(s, plane, ids4, x, y, invalid, row, lane, sg, partials);
    else if (n == 2u) resident_q8_packed_rows<2, GateUp>(s, plane, ids4, x, y, invalid, row, lane, sg, partials);
    else if (n == 3u) resident_q8_packed_rows<3, GateUp>(s, plane, ids4, x, y, invalid, row, lane, sg, partials);
    else resident_q8_packed_rows<4, GateUp>(s, plane, ids4, x, y, invalid, row, lane, sg, partials);
}

kernel void resident_gate_up_q8_packed(constant ResidentMoE &s [[buffer(0)]],
                                        constant ResidentPlane *selected [[buffer(1)]],
                                        constant uint *matches [[buffer(2)]],
                                        device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                        constant uint &stop [[buffer(5)]], device atomic_uint *invalid [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][4][2];
    if (!stop) resident_q8_packed_job<true>(s, selected, matches, x, y, invalid, group.y, group.x, lane, sg, partials);
}

kernel void resident_down_q8_packed(constant ResidentMoE &s [[buffer(0)]],
                                     constant ResidentPlane *selected [[buffer(1)]],
                                     constant uint *matches [[buffer(2)]],
                                     device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                                     constant uint &stop [[buffer(5)]], device atomic_uint *invalid [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (!stop) resident_q8_packed_job<false>(s, selected, matches, x, y, invalid, group.y, 4u * group.x + sg, lane, sg, nullptr);
}

kernel void resident_down_flex(constant ResidentMoE &s [[buffer(0)]],
                               constant ResidentPlane *selected [[buffer(1)]],
                               constant uint *matches [[buffer(2)]],
                               device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                               constant uint &stop [[buffer(5)]],
                               constant uint &use_matches [[buffer(6)]],
                               device atomic_uint *invalid [[buffer(7)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (stop) return;
    uint row_pair = pos.x / 32u;
    if (row_pair * 2u >= s.width) return;
    bool is_shared = (pos.y % (s.k + 1u) == 0u);
    ResidentPlane plane = selected[pos.y];
    bool use_q8 = resident_plane_q8(s.flags, is_shared);
    bool use_g32 = !is_shared && ((s.flags & 1u) != 0u);
    bool use_q5 = !is_shared && ((s.flags & 4u) != 0u);
    if (!use_matches) {
        uint slots[1] = {pos.y};
        resident_down_flex_n<1>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
        return;
    }
    uint match = matches[pos.y], count = match >> 8, cur = match & 255u;
    if (!count) return;
    if (count == 1u) {
        uint slots[1] = {pos.y};
        resident_down_flex_n<1>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else if (count == 2u) {
        uint slots[2] = {pos.y, cur};
        resident_down_flex_n<2>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else if (count == 3u) {
        uint s2 = matches[cur] & 255u;
        uint slots[3] = {pos.y, cur, s2};
        resident_down_flex_n<3>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    } else {
        uint s2 = matches[cur] & 255u, s3 = matches[s2] & 255u;
        uint slots[4] = {pos.y, cur, s2, s3};
        resident_down_flex_n<4>(s, plane, use_q8, use_g32, use_q5, x, y, invalid, slots, row_pair, lane);
    }
}
