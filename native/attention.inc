// Part of linear.m: the attention chain reuses its staging layout, GEMV
// pipelines, command queue and completion counter. No intermediate readback.
typedef struct {
    uint32_t nk, heads, dk, dv, conv, gate, rotary, pos;
    float eps, theta, offset;
    int32_t rope_delta;
} AttentionShape;

typedef struct {
    uint64_t axis_lo;
    uint64_t axis_hi;
} MropeParams;

typedef struct {
    uint32_t n_heads, head_dim, compress_ratio, block_topk;
} QsaShape;

typedef struct {
    uint32_t pos0, span, score_stride, max_blocks;
    uint32_t tok_first, pad0, pad1, paired;
} QsaRunParams;

static id<MTLBuffer> qsa_grow_batched(EmlxLinear *linear, id<MTLCommandBuffer> command,
                                      id<MTLBlitCommandEncoder> __strong *blit_ref,
                                      id<MTLBuffer> old, size_t min_bytes, size_t initial_bytes) {
    if (old && old.length >= min_bytes) return old;
    size_t bytes = MAX(min_bytes, old ? old.length * 2 : initial_bytes);
    if (bytes > command.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    if (old) {
        if (!*blit_ref) {
            *blit_ref = [command blitCommandEncoder];
            if (!*blit_ref) return nil;
        }
        [*blit_ref copyFromBuffer:old sourceOffset:0 toBuffer:memory destinationOffset:0 size:old.length];
    }
    return memory;
}

static bool qsa_ensure_scratch(EmlxLinear *linear, size_t score_bytes, size_t sel_bytes) {
    id<MTLDevice> dev = linear->queue.device;
    if (score_bytes > 0 && (!linear->qsa_scores || linear->qsa_scores.length < score_bytes)) {
        // Pre-size to >= 2 MiB (covers 16 rows x 128K context QSA scores) so growth never
        // triggers a mid-pass Metal 4 residency commit while cb0 is in flight.
        size_t alloc = MAX(score_bytes, (size_t)(2u * 1024u * 1024u));
        if (alloc > dev.maxBufferLength) return false;
        if (linear->qsa_scores) mtl4_untrack_buffer(linear->qsa_scores);
        linear->qsa_scores = [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
        if (!linear->qsa_scores) return false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) (void)mtl4_ensure_resident((EmlxMtl4State *)linear->mtl4, linear->qsa_scores);
        }
#endif
    }
    if (sel_bytes > 0 && (!linear->qsa_sel_blocks || linear->qsa_sel_blocks.length < sel_bytes)) {
        size_t alloc = MAX(sel_bytes, (size_t)(256u * 1024u));
        if (alloc > dev.maxBufferLength) return false;
        if (linear->qsa_sel_blocks) mtl4_untrack_buffer(linear->qsa_sel_blocks);
        linear->qsa_sel_blocks = [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
        if (!linear->qsa_sel_blocks) return false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) (void)mtl4_ensure_resident((EmlxMtl4State *)linear->mtl4, linear->qsa_sel_blocks);
        }
#endif
    }
    return true;
}

static inline size_t gqa_kv_token_bytes(AttentionShape s) {
    if (s.gate == 3u) {
        size_t raw = 2u * (size_t)s.nk * (size_t)s.dk + 4u * (size_t)s.nk;
        return (raw + 15u) & ~(size_t)15u;
    }
    return 2u * (size_t)s.nk * (size_t)s.dk * ((s.gate == 2u) ? sizeof(uint16_t) : sizeof(float));
}

// One retained private allocation per layer per decoder. Grow interleaved KV
// or zero-fill fresh Delta state into a shared blit encoder so fresh requests
// never split compute encoders per layer.
static id<MTLBuffer> attention_memory_batched(EmlxLinear *linear, id<MTLCommandBuffer> command,
                                              id<MTLBlitCommandEncoder> __strong *blit_ref,
                                              id<MTLBuffer> old, AttentionShape s) {
    size_t width = s.nk * s.dk;
    size_t values = s.heads * s.dv;
    size_t qk_extra = (s.conv > 1) ? (s.conv - 1) * (2 * width) : 0;
    size_t bytes = s.conv
        ? (values * s.dk + (s.conv - 1) * (2 * width + values) + qk_extra) * sizeof(float)
        : (size_t)(s.pos + 1u) * gqa_kv_token_bytes(s);
    if (old && old.length >= bytes) return old;
    if (!s.conv) bytes = MAX(bytes, old ? old.length * 2 : 16u * gqa_kv_token_bytes(s));
    if (bytes > command.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    if (s.conv || old) {
        if (!*blit_ref) {
            *blit_ref = [command blitCommandEncoder];
            if (!*blit_ref) return nil;
        }
        if (old) [*blit_ref copyFromBuffer:old sourceOffset:0 toBuffer:memory destinationOffset:0 size:old.length];
        else [*blit_ref fillBuffer:memory range:NSMakeRange(0, bytes) value:0];
    }
    return memory;
}

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
API_AVAILABLE(macos(26.0))
static id<MTLBuffer> attention_memory_mtl4(EmlxLinear *linear, EmlxMtl4State *m4,
                                           id<MTL4ComputeCommandEncoder> enc4,
                                           bool *did_blit, id<MTLBuffer> old, AttentionShape s) {
    size_t width = s.nk * s.dk;
    size_t values = s.heads * s.dv;
    size_t qk_extra = (s.conv > 1) ? (s.conv - 1) * (2 * width) : 0;
    size_t bytes = s.conv
        ? (values * s.dk + (s.conv - 1) * (2 * width + values) + qk_extra) * sizeof(float)
        : (size_t)(s.pos + 1u) * gqa_kv_token_bytes(s);
    if (old && old.length >= bytes) return old;
    if (!s.conv) bytes = MAX(bytes, old ? old.length * 2 : 16u * gqa_kv_token_bytes(s));
    if (bytes > linear->queue.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    if (s.conv || old) {
        (void)mtl4_ensure_resident(m4, memory);
        if (old) {
            (void)mtl4_ensure_resident(m4, old);
            [enc4 copyFromBuffer:old sourceOffset:0 toBuffer:memory destinationOffset:0 size:old.length];
        } else {
            [enc4 fillBuffer:memory range:NSMakeRange(0, bytes) value:0];
        }
        *did_blit = true;
    }
    return memory;
}

API_AVAILABLE(macos(26.0))
static id<MTLBuffer> ple_memory_mtl4(EmlxLinear *linear, EmlxMtl4State *m4,
                                     id<MTL4ComputeCommandEncoder> enc4,
                                     bool *did_blit, id<MTLBuffer> old, size_t bytes) {
    if (old && old.length >= bytes) return old;
    if (bytes > linear->queue.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    (void)mtl4_ensure_resident(m4, memory);
    [enc4 fillBuffer:memory range:NSMakeRange(0, bytes) value:0];
    *did_blit = true;
    return memory;
}

API_AVAILABLE(macos(26.0))
static id<MTLBuffer> qsa_grow_mtl4(EmlxLinear *linear, EmlxMtl4State *m4,
                                   id<MTL4ComputeCommandEncoder> enc4,
                                   bool *did_blit, id<MTLBuffer> old,
                                   size_t min_bytes, size_t initial_bytes) {
    if (old && old.length >= min_bytes) return old;
    size_t bytes = MAX(min_bytes, old ? old.length * 2 : initial_bytes);
    if (bytes > linear->queue.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    if (old) {
        (void)mtl4_ensure_resident(m4, memory);
        (void)mtl4_ensure_resident(m4, old);
        [enc4 copyFromBuffer:old sourceOffset:0 toBuffer:memory destinationOffset:0 size:old.length];
        *did_blit = true;
    }
    return memory;
}
#endif

static void dispatch(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder, unsigned kernel, size_t groups) {
    [encoder setComputePipelineState:linear->pipelines[kernel]];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
    staging_barrier(linear, encoder);
}

#include "resident_moe.inc"

typedef struct {
    void *buffer;
    size_t offset, start, span;
} DeltaLog;

static size_t delta_row_bytes(AttentionShape s) {
    return (3 * s.nk * s.dk + s.heads * (2 * s.dv + 1)) * sizeof(float);
}

static bool fits_log(DeltaLog log, AttentionShape s) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)log.buffer;
    return buffer && s.conv && log.span && log.span <= 16 && log.offset <= buffer.length &&
        delta_row_bytes(s) <= (buffer.length - log.offset) / log.span;
}

typedef struct {
    void **states[8];
    void *sources[8];
    DeltaLog logs[8];
    uint32_t qk_slots[8];
    uint32_t seq_pos[8];
    int32_t seq_rope_delta[8];
    size_t sequences;
    AttentionShape shape;
    const Projection *jobs;
    const float *weights;
    void *weights_buf;
    size_t weight_count;
    const RouteChain *chain;
    CachedExperts *cache;
    float *capture;
    const PleLayer *ple;
    QsaShape qsa;
    void **qsa_raw_states[8];
    void **qsa_block_states[8];
    const uint32_t *mrope_pos;
    const uint32_t *qsa_blk_mrope_pos;
    uint64_t mrope_axis_lo;
    uint64_t mrope_axis_hi;
} AttentionLayer;

typedef struct {
    RoutePlan route;
    ExpertPlan experts;
    size_t result, invalid, capture;
    bool encoded;
} LayerOutput;

// Every layer has disjoint host-visible data except the live residual. A miss freezes
// that residual and all subsequent recurrent writes. KV only ever appends at
// uncommitted positions, which are overwritten when the next layer resumes.
bool emlx_attention_apply_tree(void *handle, const AttentionLayer *layers, size_t depth,
                               const float *const *inputs, float *const *outputs, size_t count,
                               void *const *slabs, size_t slab_count,
                               FinalTail *tail, const TreeMeta *tree, bool paired_prefill,
                               size_t *advanced, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        enum { MaxDepth = 48 };
        if (!depth || depth > MaxDepth) { report(error, capacity, @"Invalid attention depth"); return false; }
        TreeMeta tree_val;
        memset(&tree_val, 0, sizeof(tree_val));
        bool is_tree = (tree && tree->enabled != 0u);
        if (is_tree) tree_val = *tree;
        int prof_mode = emlx_profile_mode();
        double wall_t0 = prof_mode ? CFAbsoluteTimeGetCurrent() : 0.0;
        ProfCtx prof_ctx;
        prof_begin(&prof_ctx, linear->queue.device, slabs, slab_count);
        ProfCtx *prof = prof_ctx.detailed ? &prof_ctx : NULL;
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (!prof && m4) {
                use_mtl4 = true;
            } else if (m4) {
                mtl4_drain_repair(m4);
            }
        }
        int mtl4_slot = 0;
        bool mtl4_cb_open = false;
        bool mtl4_inflight = false;
        __block os_unfair_lock fb_lock = OS_UNFAIR_LOCK_INIT;
        __block double fb_min_s = 1e30, fb_max_e = 0.0;
        dispatch_semaphore_t fb_sem = (use_mtl4 && prof_mode == 2) ? dispatch_semaphore_create(0) : nil;
        int fb_expected = 0;
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) { report(error, capacity, @"Could not create Metal attention command"); return false; }
        id<MTLComputeCommandEncoder> encoder = nil;
        // Flatten equally long spans for projections only. Attention always
        // binds the owning sequence's private state and local token offset.
        size_t sequences = layers[0].sequences;
        if (!sequences || sequences > 8 || !count || count > 16 || count % sequences ||
            (is_tree && (sequences != 1 || tree_val.count != count || tree_val.n_branches == 0 || tree_val.n_branches > 16))) {
            report(error, capacity, @"Invalid attention batch");
            return false;
        }
        size_t span = count / sequences;
        id<MTLBuffer> memories[MaxDepth][8] = {{nil}};
        id<MTLBuffer> ple_memories[MaxDepth][8] = {{nil}};
        id<MTLBuffer> qsa_raw_mems[MaxDepth][8] = {{nil}};
        id<MTLBuffer> qsa_blk_mems[MaxDepth][8] = {{nil}};
        LayerOutput pending[MaxDepth] = {0};
        id<MTLCommandBuffer> issued[MaxDepth] = {nil};
        size_t inFlight = 0;
        size_t planned = 0, cursor = sizeof(uint32_t);
        size_t liveLimit = linear->staging.length;
        uint8_t *storage = linear->staging.contents;
        *(uint32_t *)storage = 0; // the first layer has no upstream miss
        bool tail_encoded = false, tail_has_head = false;
        size_t tail_mixed = 0, tail_winners = 0, tail_tiles = 0, tail_head_count = 0, tail_invalid = 0;
        if (tail) { tail->completed = false; tail->head_completed = false; }
        typedef struct {
            AttentionShape s;
            size_t last, aux, scores, invalid, capture;
            Slice slices[5];
            PlePlan ple_plan;
            RoutePlan route;
            ExpertPlan experts;
            uint32_t gqa_splits;
            uint32_t qsa_score_stride;
            bool has_qsa, use_qsa_sparse, paired_qsa;
            bool fused_gqa512, fused_gqa_flash, fused_gqa_split, fused_gqa, fits, defer_combine;
        } LayerPlan;
        LayerPlan plans[MaxDepth];
        size_t n_plan = 0;
        size_t streams0 = 0;
        size_t max_qsa_score_bytes = 0;
        size_t max_qsa_sel_bytes = 0;
        // Pass 1: pure CPU planning for all layers that fit in staging.
        for (size_t layer = 0; layer < depth; ++layer) {
            const AttentionLayer *item = &layers[layer];
            if (item->sequences != sequences) {
                report(error, capacity, @"Inconsistent attention batch");
                goto failed;
            }
            const Projection *jobs = item->jobs;
            const RouteChain *chain = item->chain;
            CachedExperts *cache = item->cache;
            const AttentionShape *shape = &item->shape;
            size_t weight_count = item->weight_count;
            uint32_t max_start = item->seq_pos[0];
            for (size_t r = 1; r < sequences; ++r) {
                if (item->seq_pos[r] > max_start) max_start = item->seq_pos[r];
            }
            AttentionShape s = *shape;
            s.pos = max_start + (uint32_t)span - 1u;
            size_t last = s.conv ? 4 : 3;
            bool has_qsa = !s.conv && item->qsa.block_topk > 0u && item->qsa.compress_ratio > 0u;
            uint32_t min_qsa_cb = UINT32_MAX, max_qsa_cb = 0u;
            if (has_qsa) {
                for (size_t r = 0; r < sequences; ++r) {
                    uint32_t cb = (is_tree ? item->seq_pos[r] : (item->seq_pos[r] + (uint32_t)span)) / item->qsa.compress_ratio;
                    if (cb < min_qsa_cb) min_qsa_cb = cb;
                    if (cb > max_qsa_cb) max_qsa_cb = cb;
                }
            }
            uint32_t qsa_cb = max_qsa_cb;
            bool use_qsa_sparse = has_qsa && (min_qsa_cb > item->qsa.block_topk);
            size_t plan_end = has_qsa ? 4 : last;
            size_t top = linear->staging.length, aux = 0, scores = 0, invalid = 0;
            Slice slices[5] = {0};
            for (size_t i = 0; i <= plan_end; ++i) {
                if (chain) {
                    if (!scratch_projection(&jobs[i], count, &top, &slices[i])) goto end_plan;
                    continue;
                }
                if (!plan_direct(&jobs[i], count, cursor, top, &slices[i]) &&
                    !plan(jobs[i].layout, jobs[i].rows, count, cursor, top, &slices[i])) {
                    report(error, capacity, @"Attention projections exceed staging capacity");
                    goto failed;
                }
                cursor = slices[i].end;
            }
            size_t limit = MIN(liveLimit, top);
            size_t capture = 0;
            bool kv_i8 = (!s.conv && s.gate == 3u);
            bool tree_dense_sram = is_tree && !use_qsa_sparse && !s.conv && s.gate == 2u && s.dk == 256u &&
                s.nk > 0u && (s.heads % s.nk) == 0u && (s.heads / s.nk) == 8u && span >= 2 && span <= 16 &&
                linear->pipelines[GqaFlashSplitSram].maxTotalThreadsPerThreadgroup >= 256 &&
                linear->pipelines[GqaFlashReduce].maxTotalThreadsPerThreadgroup >= 256;
            bool fused_gqa512 = !kv_i8 && !is_tree && !use_qsa_sparse && !s.conv && s.dk <= 256 && (s.pos + 1) <= 512 &&
                s.heads % 2 == 0 && (s.heads / s.nk) % 2 == 0 &&
                linear->pipelines[GqaFused512].maxTotalThreadsPerThreadgroup >= 256;
            bool fused_gqa2048 = !kv_i8 && !is_tree && !use_qsa_sparse && !fused_gqa512 && !s.conv && s.dk <= 256 && (s.pos + 1) <= 2048 &&
                linear->pipelines[GqaFused].maxTotalThreadsPerThreadgroup >= 256;
            bool fused_gqa_flash = !is_tree && !use_qsa_sparse && !fused_gqa512 && !fused_gqa2048 && !s.conv && s.dk <= 256 &&
                linear->pipelines[GqaFlash].maxTotalThreadsPerThreadgroup >= 256;
            bool fused_gqa_split = tree_dense_sram || (!is_tree && !use_qsa_sparse && fused_gqa_flash && s.dk % 4 == 0 && s.heads % s.nk == 0 && (s.heads / s.nk) <= 8 &&
                linear->pipelines[GqaFlashSplit].maxTotalThreadsPerThreadgroup >= 256 &&
                linear->pipelines[GqaFlashReduce].maxTotalThreadsPerThreadgroup >= 256);
            bool fused_gqa = (!s.conv && is_tree) || fused_gqa512 || fused_gqa2048 || fused_gqa_flash;
            if (!region(&cursor, 1, sizeof(uint32_t), limit, &invalid) ||
                (!item->weights_buf && !region(&cursor, weight_count, sizeof(float), limit, &aux)) ||
                (!s.conv && !use_qsa_sparse && !fused_gqa && !region(&cursor, s.heads * (s.pos + 1), count * sizeof(float), limit, &scores)) ||
                (chain && item->capture && !region(&cursor, count * jobs[0].layout.cols, sizeof(float), limit, &capture))) {
                if (chain) break;
                report(error, capacity, @"Attention scratch exceeds staging capacity");
                goto failed;
            }
            uint32_t qsa_score_stride = 0u;
            size_t qsa_union_base = 0u;
            if (use_qsa_sparse) {
                uint32_t max_blk = qsa_cb;
                qsa_score_stride = ((max_blk + 15u) / 16u) * 16u;
                size_t sb = count * (size_t)qsa_score_stride * sizeof(float);
                size_t selb = count * (size_t)item->qsa.block_topk * sizeof(uint32_t);
                qsa_union_base = (selb + BufferAlignment - 1) / BufferAlignment * BufferAlignment;
                size_t union_extra = (span >= 2 && span <= 16 && item->qsa.block_topk <= 512)
                    ? sequences * (size_t)(8192u * 2u + 64u) * sizeof(uint32_t) : 0u;
                if (sb > max_qsa_score_bytes) max_qsa_score_bytes = sb;
                if (qsa_union_base + union_extra > max_qsa_sel_bytes) max_qsa_sel_bytes = qsa_union_base + union_extra;
            }
            uint32_t gqa_splits = 16u;
            bool qsa_split_ok = use_qsa_sparse && (s.gate == 2u || s.gate == 3u) && s.dk == 256u &&
                item->qsa.compress_ratio == 4u && s.nk > 0u && (s.heads % s.nk) == 0u &&
                (s.heads / s.nk) <= 8u &&
                linear->pipelines[GqaQsaSparseSplit].maxTotalThreadsPerThreadgroup >= (s.heads / s.nk) * SimdWidth &&
                linear->pipelines[GqaFlashReduce].maxTotalThreadsPerThreadgroup >= 256;
            // Keep the 8-row SIMT split-K reduction order. A single 16-row
            // union changes every partition, even for masked-out future keys.
            bool paired_qsa = paired_prefill && !is_tree && sequences == 1 && span == 16 &&
                cache && (cache->shape.flags & ResidentRoutedQ8) && qsa_split_ok &&
                s.gate == 2u && s.nk <= 2u && s.heads == 8u * s.nk &&
                item->qsa.block_topk <= 512u && (max_start + 8u) / 4u > item->qsa.block_topk &&
                linear->gqa_qsa_sparse_split_nax == nil && linear->qsa_union_q8_pairs &&
                linear->pipelines[QsaUnionVerifyBlocks].maxTotalThreadsPerThreadgroup >= 256 &&
                linear->pipelines[GqaQsaSparseSplitMulti].maxTotalThreadsPerThreadgroup >= 256 &&
                linear->pipelines[GqaQsaSparseSplitSram].maxTotalThreadsPerThreadgroup >= 256;
            if (fused_gqa_split || qsa_split_ok) {
                uint32_t total_len = s.pos + 1u;
                bool qsa_nax_plan = qsa_split_ok && linear->gqa_qsa_sparse_split_nax != nil &&
                    s.nk > 0u && (s.heads / s.nk) == 8u && span >= 2u && span <= 16u;
                gqa_splits = qsa_nax_plan
                           ? ((s.nk <= 2u) ? 20u : 16u)
                           : qsa_split_ok
                           ? ((s.nk <= 2u && (count <= 8 || paired_qsa)) ? 32u : 16u)
                           : (total_len >= 16384u && count <= 8) ? 64u
                           : (total_len >= 2048u && count <= 12) ? 32u : 16u;
                bool placed = false;
                for (; gqa_splits >= 16u; ) {
                    size_t sp_bytes = (size_t)s.heads * gqa_splits * (size_t)(s.dk + 4u) * count * sizeof(float);
                    size_t aligned = (sp_bytes + BufferAlignment - 1) / BufferAlignment * BufferAlignment;
                    if (top >= aligned && top - aligned >= cursor) {
                        top -= aligned;
                        scores = top;
                        limit = MIN(limit, top);
                        placed = true;
                        break;
                    }
                    if (gqa_splits == 16u) break;
                    gqa_splits = (gqa_splits == 20u) ? 16u : (gqa_splits >> 1);
                }
                if (!placed) {
                    fused_gqa_split = false;
                    qsa_split_ok = false;
                }
            }
            if (chain && item->capture) slices[0].input = capture;
            PlePlan ple_plan = {0};
            if (item->ple) {
                if (!chain || !plan_ple(item->ple, count, &cursor, limit, &top, &ple_plan)) break;
                limit = MIN(limit, top);
            }
            RoutePlan route = {0};
            if (chain && !plan_routes(chain, count, cursor, limit, &top, streams0, &route)) break;
            if (layer == 0 && chain) streams0 = route.streams;
            ExpertPlan experts = {0};
            bool fits = cache && plan_cached(cache, count, route.jobs[7].end, MIN(limit, top), &top, &experts);
            if (layer && cache && !fits) break;
            liveLimit = MIN(liveLimit, top);
            for (size_t r = 0; r < sequences; ++r) {
                DeltaLog log = item->logs[r];
                uint32_t rpos = item->seq_pos[r];
                if (log.buffer && (!fits_log(log, s) || rpos < log.start || span > log.span ||
                                   rpos - log.start > log.span - span)) {
                    report(error, capacity, @"Invalid Delta factor capture range");
                    goto failed;
                }
            }
            plans[n_plan].s = s;
            plans[n_plan].last = last;
            plans[n_plan].aux = aux;
            plans[n_plan].scores = scores;
            plans[n_plan].invalid = invalid;
            plans[n_plan].capture = capture;
            memcpy(plans[n_plan].slices, slices, sizeof(slices));
            plans[n_plan].ple_plan = ple_plan;
            plans[n_plan].route = route;
            plans[n_plan].experts = experts;
            plans[n_plan].gqa_splits = gqa_splits;
            plans[n_plan].qsa_score_stride = qsa_score_stride;
            plans[n_plan].has_qsa = has_qsa;
            plans[n_plan].use_qsa_sparse = use_qsa_sparse;
            plans[n_plan].paired_qsa = paired_qsa && qsa_split_ok && gqa_splits == 32u;
            plans[n_plan].fused_gqa512 = fused_gqa512;
            plans[n_plan].fused_gqa_flash = fused_gqa_flash;
            plans[n_plan].fused_gqa_split = fused_gqa_split || qsa_split_ok;
            plans[n_plan].fused_gqa = fused_gqa;
            plans[n_plan].fits = fits;
            plans[n_plan].defer_combine = false;
            ++n_plan;
            if (!chain || !fits) break;
            cursor = experts.status + 2 * sizeof(uint32_t);
        }
    end_plan:
        // Fuse layer L's resident_combine into layer L+1's hc_norm_2048_moe when
        // count >= 2 (or count == 1 with flex MoE flags != 0), layer L+1 has no PLE,
        // and layer L+1's normed output buffer does not overlap layer L's MoE output slice.
        if (linear->pipelines[HcNorm2048Moe].maxTotalThreadsPerThreadgroup >= 512) {
            for (size_t l = 0; l + 1 < n_plan; ++l) {
                const CachedExperts *pc = layers[l].cache;
                const RouteChain *nc = layers[l + 1].chain;
                if (!plans[l].fits || !pc || !pc->shape.hidden || pc->shape.width != 2048 ||
                    (count == 1 && pc->shape.flags == 0u) ||
                    layers[l + 1].ple || !nc) continue;
                size_t prev_lo = plans[l].experts.output;
                size_t prev_hi = prev_lo + count * (size_t)(pc->shape.k + 1) * pc->shape.width * sizeof(float);
                size_t next_lo = plans[l + 1].route.jobs[0].input;
                size_t next_hi = next_lo + count * nc->jobs[0].layout.cols * sizeof(float);
                if (next_hi <= prev_lo || prev_hi <= next_lo) {
                    plans[l].defer_combine = true;
                }
            }
        }
        // Pass 2: allocate and zero-fill/copy ALL missing private state buffers
        // in ONE batched blit pass before starting compute kernels.
        if (!n_plan) {
            *advanced = 0;
            return true;
        }
        if ((max_qsa_score_bytes || max_qsa_sel_bytes) &&
            !qsa_ensure_scratch(linear, max_qsa_score_bytes, max_qsa_sel_bytes)) {
            report(error, capacity, @"Could not allocate private QSA scratch buffers");
            goto failed;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 attention encoder");
                    goto failed;
                }
                mtl4_slot = 0;
                mtl4_cb_open = true;
                bool did_blit = false;
                for (size_t layer = 0; layer < n_plan; ++layer) {
                    const AttentionLayer *item = &layers[layer];
                    AttentionShape s = plans[layer].s;
                    size_t ple_bytes = item->ple ? (size_t)item->ple->ring_cap * 4 * item->ple->value_proj->rows * sizeof(float) : 0;
                    for (size_t r = 0; r < sequences; ++r) {
                        AttentionShape rs = s;
                        rs.pos = item->seq_pos[r] + (uint32_t)span - 1u;
                        id<MTLBuffer> old = (__bridge id<MTLBuffer>)*item->states[r];
                        memories[layer][r] = attention_memory_mtl4(linear, m4, enc4, &did_blit, old, rs);
                        if (!memories[layer][r]) {
                            report(error, capacity, @"Could not allocate private Metal attention state");
                            goto failed;
                        }
                        if (item->ple) {
                            id<MTLBuffer> old_ple = (__bridge id<MTLBuffer>)*item->ple->states[r];
                            ple_memories[layer][r] = ple_memory_mtl4(linear, m4, enc4, &did_blit, old_ple, ple_bytes);
                            if (!ple_memories[layer][r]) {
                                report(error, capacity, @"Could not allocate private Metal PLE state");
                                goto failed;
                            }
                        }
                        if (plans[layer].has_qsa) {
                            size_t d = item->qsa.head_dim;
                            size_t raw_need = (size_t)(rs.pos + 1u) * d * sizeof(uint16_t);
                            size_t blk_count = MAX((size_t)(rs.pos + 1u) / item->qsa.compress_ratio, (size_t)1u);
                            size_t blk_need = blk_count * d * sizeof(uint16_t);
                            id<MTLBuffer> old_raw = (__bridge id<MTLBuffer>)*item->qsa_raw_states[r];
                            id<MTLBuffer> old_blk = (__bridge id<MTLBuffer>)*item->qsa_block_states[r];
                            qsa_raw_mems[layer][r] = qsa_grow_mtl4(linear, m4, enc4, &did_blit, old_raw, raw_need, 256u * d * sizeof(uint16_t));
                            qsa_blk_mems[layer][r] = qsa_grow_mtl4(linear, m4, enc4, &did_blit, old_blk, blk_need, 64u * d * sizeof(uint16_t));
                            if (!qsa_raw_mems[layer][r] || !qsa_blk_mems[layer][r]) {
                                report(error, capacity, @"Could not allocate private Metal QSA state");
                                goto failed;
                            }
                            (void)mtl4_ensure_resident(m4, qsa_raw_mems[layer][r]);
                            (void)mtl4_ensure_resident(m4, qsa_blk_mems[layer][r]);
                        }
                        // Pre-register all layer buffers BEFORE cb0 commits so cb1 never triggers
                        // a residency commit stall while cb0 is in flight on m4->q4.
                        (void)mtl4_ensure_resident(m4, memories[layer][r]);
                        if (item->sources[r]) (void)mtl4_ensure_resident(m4, (__bridge id<MTLBuffer>)item->sources[r]);
                        if (item->logs[r].buffer) (void)mtl4_ensure_resident(m4, (__bridge id<MTLBuffer>)item->logs[r].buffer);
                        if (ple_memories[layer][r]) (void)mtl4_ensure_resident(m4, ple_memories[layer][r]);
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
                if (slab_count && slabs) {
                    use_void_resources(encoder, slabs, slab_count);
                }
                mtl4_flush_residency(m4);
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = nil;
            for (size_t layer = 0; layer < n_plan; ++layer) {
                const AttentionLayer *item = &layers[layer];
                AttentionShape s = plans[layer].s;
                size_t ple_bytes = item->ple ? (size_t)item->ple->ring_cap * 4 * item->ple->value_proj->rows * sizeof(float) : 0;
                for (size_t r = 0; r < sequences; ++r) {
                    AttentionShape rs = s;
                    rs.pos = item->seq_pos[r] + (uint32_t)span - 1u;
                    id<MTLBuffer> old = (__bridge id<MTLBuffer>)*item->states[r];
                    memories[layer][r] = attention_memory_batched(linear, command, &blit, old, rs);
                    if (!memories[layer][r]) {
                        if (blit) [blit endEncoding];
                        report(error, capacity, @"Could not allocate private Metal attention state");
                        goto failed;
                    }
                    if (item->ple) {
                        id<MTLBuffer> old_ple = (__bridge id<MTLBuffer>)*item->ple->states[r];
                        ple_memories[layer][r] = ple_memory_batched(linear, command, &blit, old_ple, ple_bytes);
                        if (!ple_memories[layer][r]) {
                            if (blit) [blit endEncoding];
                            report(error, capacity, @"Could not allocate private Metal PLE state");
                            goto failed;
                        }
                    }
                    if (plans[layer].has_qsa) {
                        size_t d = item->qsa.head_dim;
                        size_t raw_need = (size_t)(rs.pos + 1u) * d * sizeof(uint16_t);
                        size_t blk_count = MAX((size_t)(rs.pos + 1u) / item->qsa.compress_ratio, (size_t)1u);
                        size_t blk_need = blk_count * d * sizeof(uint16_t);
                        id<MTLBuffer> old_raw = (__bridge id<MTLBuffer>)*item->qsa_raw_states[r];
                        id<MTLBuffer> old_blk = (__bridge id<MTLBuffer>)*item->qsa_block_states[r];
                        qsa_raw_mems[layer][r] = qsa_grow_batched(linear, command, &blit, old_raw, raw_need, 256u * d * sizeof(uint16_t));
                        qsa_blk_mems[layer][r] = qsa_grow_batched(linear, command, &blit, old_blk, blk_need, 64u * d * sizeof(uint16_t));
                        if (!qsa_raw_mems[layer][r] || !qsa_blk_mems[layer][r]) {
                            if (blit) [blit endEncoding];
                            report(error, capacity, @"Could not allocate private Metal QSA state");
                            goto failed;
                        }
                    }
                }
            }
            if (blit) [blit endEncoding];
        }
        // Pass 3: compute encoding with zero blit interruptions across layers.
        bool prev_deferred = false;
        PrevMoe prev_moe_data = {0};
        for (size_t layer = 0; layer < n_plan; ++layer) {
        const AttentionLayer *item = &layers[layer];
        const Projection *jobs = item->jobs;
        const RouteChain *chain = item->chain;
        CachedExperts *cache = item->cache;
        const AttentionShape *shape = &item->shape;
        size_t weight_count = item->weight_count;
        AttentionShape s = plans[layer].s;
        size_t last = plans[layer].last;
        size_t aux = plans[layer].aux;
        size_t scores = plans[layer].scores;
        size_t invalid = plans[layer].invalid;
        size_t capture = plans[layer].capture;
        Slice slices[5];
        memcpy(slices, plans[layer].slices, sizeof(slices));
        PlePlan ple_plan = plans[layer].ple_plan;
        RoutePlan route = plans[layer].route;
        ExpertPlan experts = plans[layer].experts;
        uint32_t gqa_splits = plans[layer].gqa_splits;
        uint32_t qsa_score_stride = plans[layer].qsa_score_stride;
        bool has_qsa = plans[layer].has_qsa;
        bool use_qsa_sparse = plans[layer].use_qsa_sparse;
        bool fused_gqa512 = plans[layer].fused_gqa512;
        bool fused_gqa_flash = plans[layer].fused_gqa_flash;
        bool fused_gqa_split = plans[layer].fused_gqa_split;
        bool fused_gqa = plans[layer].fused_gqa;
        bool fits = plans[layer].fits;
        // 2-CB overlap schedule (2, 38+tail): kicks off GPU after Layers 0..1
        // (~25us CPU encode, ~0.28-0.65ms GPU work) which hides CPU encoding of
        // Layers 2..39 (~0.30ms) with 1 fewer CB handoff and slab re-binding.
        if (!prof && layer == 2) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (use_mtl4) {
                if (@available(macOS 26.0, *)) {
                    if (m4->overflow) {
                        report(error, capacity, @"Metal 4 uniform buffer overflow");
                        goto failed;
                    }
                    MTL4CommitOptions *opts = nil;
                    if (fb_sem) {
                        opts = [MTL4CommitOptions new];
                        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                            os_unfair_lock_lock(&fb_lock);
                            if (fb.GPUStartTime > 0 && fb.GPUStartTime < fb_min_s) fb_min_s = fb.GPUStartTime;
                            if (fb.GPUEndTime > fb_max_e) fb_max_e = fb.GPUEndTime;
                            os_unfair_lock_unlock(&fb_lock);
                            dispatch_semaphore_signal(fb_sem);
                        }];
                        ++fb_expected;
                    }
                    mtl4_commit_cb(m4, 0, opts);
                    mtl4_cb_open = false;
                    mtl4_inflight = true;
                    encoder = nil;
                    if (!mtl4_begin_cb(m4, 1)) {
                        report(error, capacity, @"Could not create Metal 4 continuation encoder");
                        goto failed;
                    }
                    mtl4_slot = 1;
                    mtl4_cb_open = true;
                    encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
                }
            } else
#endif
            {
                if (encoder) { [encoder endEncoding]; encoder = nil; }
                [command commit];
                issued[inFlight++] = command;
                command = sync_command_buffer(linear->queue);
                if (!command) {
                    report(error, capacity, @"Could not create Metal attention command");
                    goto failed;
                }
            }
        }
        size_t stop = layer ? pending[layer - 1].experts.status : 0;
        // Reuse one encoder across layers in this command buffer, binding shared
        // expert slabs once per encoder instead of per layer.
        // At count == 1 on Metal 3, a Serial encoder eliminates ~480 explicit resource barriers.
        if (!encoder) {
            bool use_serial = (count == 1 && !prof);
            encoder = use_serial
                ? [command computeCommandEncoder]
                : [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Metal attention encoder");
                goto failed;
            }
            if (slab_count && slabs) {
                use_void_resources(encoder, slabs, slab_count);
            }
        } else if (layer > 0 && (!use_mtl4 || layer != 2)) {
            staging_barrier(linear, encoder);
        }
        id<MTLBuffer> weightsBuf = item->weights_buf ? (__bridge id<MTLBuffer>)item->weights_buf : linear->staging;
        size_t weightsOff = item->weights_buf ? 0 : aux;
        if (!item->weights_buf) memcpy(storage + aux, item->weights, weight_count * sizeof(float));
        size_t bytes = jobs[0].layout.cols * sizeof(float);
        memset(storage + invalid, 0, sizeof(uint32_t));
        bool attn_xh_ready = false;
        if (chain) {
            for (size_t i = 0; i < 2; ++i)
                if (!chain->norm_buf[i]) memcpy(storage + route.norm[i], chain->norm[i], 4 * bytes);
            if (!layer) for (size_t t = 0; t < count; ++t)
                memcpy(storage + route.streams + t * 4 * bytes, inputs[t], 4 * bytes);
            if (item->ple) {
                if (prof) prof_stage(prof, command, &encoder, ProfPle);
                encode_ple(linear, encoder, item->ple, &ple_plan, ple_memories[layer],
                           route.streams, count, sequences, invalid, stop, &tree_val);
            }
            attn_xh_ready = encode_mixer(linear, command, &encoder, prof, chain, &route,
                                         prev_deferred ? &prev_moe_data : NULL,
                                         count, 0, slices[last].result, slices[0].input, invalid, stop);
            prev_deferred = false;
        } else {
            for (size_t t = 0; t < count; ++t)
                memcpy(storage + slices[0].input + t * bytes, inputs[t], bytes);
        }
        if (prof) prof_stage(prof, command, &encoder, ProfAttnInProj);
        bool qsa_fused = false;
        if (has_qsa && last == 3) {
            Projection qsa_jobs[4] = {jobs[0], jobs[1], jobs[2], jobs[4]};
            Slice qsa_slices[4] = {slices[0], slices[1], slices[2], slices[4]};
            qsa_slices[3].input = slices[0].input;
            if (project_multi_ex(linear, encoder, qsa_jobs, qsa_slices, 4, count, attn_xh_ready)) {
                qsa_fused = true;
            }
        }
        if (!qsa_fused) {
            if (!project_multi_ex(linear, encoder, jobs, slices, last, count, attn_xh_ready)) {
                for (size_t i = 0; i < last; ++i) {
                    slices[i].input = slices[0].input;
                    project(linear, encoder, &jobs[i], slices[i], 0, jobs[i].rows, count);
                }
            }
            if (has_qsa) {
                slices[4].input = slices[0].input;
                project(linear, encoder, &jobs[4], slices[4], 0, jobs[4].rows, count);
            }
        }
        if (prof) prof_stage(prof, command, &encoder, s.conv ? ProfDeltaAttn : ProfGqaAttn);
        else if (linear->nax_scratch && encoder.dispatchType != MTLDispatchTypeSerial) {
            id<MTLResource> res2[2] = { linear->staging, linear->nax_scratch };
            [encoder memoryBarrierWithResources:res2 count:2];
        } else staging_barrier(linear, encoder);
        bool has_mrope = (item->mrope_pos != NULL && sequences == 1);
        MropeParams mp = {item->mrope_axis_lo, item->mrope_axis_hi};
        if (has_qsa) {
            QsaShape qsa = item->qsa;
            bool any_n_blocks = false;
            for (size_t r = 0; r < sequences; ++r) {
                uint32_t rpos = item->seq_pos[r];
                uint32_t bs = rpos / qsa.compress_ratio;
                uint32_t be = is_tree ? bs : ((rpos + (uint32_t)span) / qsa.compress_ratio);
                if (be > bs) any_n_blocks = true;
            }
            unsigned qsa_prep_k = is_tree ? QsaPrepareQkTree : (has_mrope ? QsaPrepareQkMrope : QsaPrepareQk);
            [encoder setComputePipelineState:linear->pipelines[qsa_prep_k]];
            [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
            [encoder setBuffer:weightsBuf offset:weightsOff atIndex:3];
            [encoder setBuffer:linear->staging offset:stop atIndex:6];
            [encoder setBuffer:linear->staging offset:invalid atIndex:7];
            if (is_tree) {
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:8];
            } else if (has_mrope) {
                [encoder setBytes:item->mrope_pos length:span * 3u * sizeof(uint32_t) atIndex:8];
                [encoder setBytes:&mp length:sizeof(mp) atIndex:9];
            }
            for (size_t r = 0; r < sequences; ++r) {
                size_t t = r * span;
                AttentionShape rs = *shape;
                rs.pos = item->seq_pos[r];
                rs.rope_delta = item->seq_rope_delta[r];
                uint32_t r_b_end = is_tree ? (rs.pos / qsa.compress_ratio) : ((rs.pos + (uint32_t)span) / qsa.compress_ratio);
                QsaRunParams qp = {rs.pos, (uint32_t)span, qsa_score_stride, r_b_end, (uint32_t)t, 0u, is_tree ? 1u : 0u, 0u};
                [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                [encoder setBuffer:linear->staging offset:slices[4].result + t * jobs[4].rows * sizeof(float) atIndex:4];
                [encoder setBuffer:qsa_raw_mems[layer][r] offset:0 atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(qsa.n_heads + 1u, span, 1)
                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
            bool overlap_gqa_prep = use_qsa_sparse && (is_tree || !any_n_blocks);
            if (!overlap_gqa_prep && encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (!is_tree && any_n_blocks) {
                bool blk_mrope = (has_mrope && item->qsa_blk_mrope_pos != NULL);
                [encoder setComputePipelineState:linear->pipelines[blk_mrope ? QsaPoolBlocksMrope : QsaPoolBlocks]];
                [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                [encoder setBuffer:weightsBuf offset:weightsOff atIndex:3];
                [encoder setBuffer:linear->staging offset:stop atIndex:6];
                if (blk_mrope) {
                    uint32_t b0_s = item->seq_pos[0] / qsa.compress_ratio;
                    uint32_t b0_e = (item->seq_pos[0] + (uint32_t)span) / qsa.compress_ratio;
                    uint32_t n_b0 = b0_e > b0_s ? (b0_e - b0_s) : 0u;
                    [encoder setBytes:item->qsa_blk_mrope_pos length:(size_t)n_b0 * 3u * sizeof(uint32_t) atIndex:7];
                    [encoder setBytes:&mp length:sizeof(mp) atIndex:8];
                }
                for (size_t r = 0; r < sequences; ++r) {
                    AttentionShape rs = *shape;
                    rs.pos = item->seq_pos[r];
                    rs.rope_delta = item->seq_rope_delta[r];
                    uint32_t r_bs = rs.pos / qsa.compress_ratio;
                    uint32_t r_be = (rs.pos + (uint32_t)span) / qsa.compress_ratio;
                    uint32_t r_nb = r_be > r_bs ? (r_be - r_bs) : 0u;
                    if (r_nb == 0u) continue;
                    size_t t = r * span;
                    QsaRunParams qp = {rs.pos, (uint32_t)span, qsa_score_stride, r_be, (uint32_t)t, 0u, 0u, 0u};
                    [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                    [encoder setBuffer:qsa_raw_mems[layer][r] offset:0 atIndex:4];
                    [encoder setBuffer:qsa_blk_mems[layer][r] offset:0 atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(r_nb, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
                if (encoder.dispatchType != MTLDispatchTypeSerial) {
                    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        }
        for (size_t i = 0; i < last; ++i) {
            [encoder setBuffer:linear->staging offset:slices[i].result atIndex:3 + i];
        }
        [encoder setBuffer:linear->staging offset:invalid atIndex:11];
        [encoder setBuffer:weightsBuf offset:weightsOff atIndex:2];
        [encoder setBuffer:linear->staging offset:stop atIndex:9];
        if (!s.conv && (!fused_gqa || fused_gqa_split)) [encoder setBuffer:linear->staging offset:scores atIndex:8];
        [encoder setBytes:shape length:sizeof(*shape) atIndex:0];
        [encoder setBuffer:linear->staging offset:slices[last].input atIndex:7];
        // A stage is independent across requests. Keep one barrier per stage,
        // not per request, and give every GQA history its own score region.
        size_t rowTile = s.dk == 128 && s.dv % 4 == 0 ? 4 : 1;
        const MTLSize delta[] = {
            MTLSizeMake((jobs[0].rows + 31) / 32, 1, 1), MTLSizeMake(2 * s.nk + s.heads, span, 1),
            MTLSizeMake(s.heads * s.dv / rowTile, 1, 1), MTLSizeMake(s.heads, span, 1),
        };
        const MTLSize gqa[] = {
            MTLSizeMake(s.heads + s.nk, span, 1), MTLSizeMake(s.heads * (s.pos + 1), span, 1),
            MTLSizeMake(s.heads, span, 1), MTLSizeMake((s.heads * s.dk + 31) / 32, span, 1),
        };
        bool fused_gqa_all = !is_tree && !s.conv && s.gate != 3u && !has_mrope && span == 1 && s.dk > 0 && s.dk <= 256 && s.dk % 4 == 0 &&
            s.rotary <= s.dk && s.rotary % 2 == 0 && s.pos < 512 && s.heads % s.nk == 0 &&
            linear->pipelines[GqaAll1].maxTotalThreadsPerThreadgroup >= 256;
        bool fused_delta_cp = s.conv == 4 && s.dk == 128 && s.dv == 128 &&
            linear->pipelines[DeltaConvPrepare].maxTotalThreadsPerThreadgroup >= 128;
        bool fused_delta_tree = is_tree && fused_delta_cp && s.heads % s.nk == 0 &&
            linear->pipelines[DeltaAllHeadTree].maxTotalThreadsPerThreadgroup >= 512;
        bool fused_delta_head1 = !is_tree && fused_delta_cp && span == 1 && s.heads % s.nk == 0 &&
            linear->pipelines[DeltaAllHead1].maxTotalThreadsPerThreadgroup >= 512;
        bool fused_delta_head = !is_tree && fused_delta_cp && span >= 2 && span <= 8 && s.heads % s.nk == 0 &&
            linear->pipelines[DeltaAllHead].maxTotalThreadsPerThreadgroup >= 512;
        bool fused_delta_all = !is_tree && !fused_delta_head1 && !fused_delta_head && fused_delta_cp && span <= 8 && s.heads == 2 * s.nk &&
            linear->pipelines[DeltaAllPair].maxTotalThreadsPerThreadgroup >= 1024;
        bool fused_delta_ug = !is_tree && !fused_delta_head1 && !fused_delta_head && !fused_delta_all && fused_delta_cp && span <= 16 && s.heads % 2 == 0 &&
            linear->pipelines[DeltaUpdateGate].maxTotalThreadsPerThreadgroup >= 512;
        unsigned stages = (fused_delta_tree || fused_delta_head1 || fused_delta_head || fused_delta_all || fused_gqa_all) ? 1
                        : fused_gqa_split ? 3
                        : (is_tree && !s.conv) ? 2
                        : (fused_gqa || fused_delta_ug) ? 2
                        : (!is_tree && fused_delta_cp) ? 3 : 4;
        bool gqa_h16 = (!s.conv && s.gate == 2u);
        bool gqa_h16_sram = gqa_h16 && s.dk == 256u && s.nk > 0u && (s.heads / s.nk) == 8u &&
            ((is_tree && span >= 2 && span <= 16) || (!is_tree && span >= 3 && span <= 16 && s.pos >= 512u)) &&
            linear->pipelines[GqaFlashSplitSram].maxTotalThreadsPerThreadgroup >= 256;
        bool gqa_h16_n2 = gqa_h16 && span >= 2 && s.dk == 256u && s.pos >= 2048u;
        unsigned gqa_split_kernel = gqa_h16_sram ? GqaFlashSplitSram
                                  : gqa_h16
                                  ? (span == 1 ? GqaFlashSplitH1
                                     : (span == 2 || gqa_h16_n2) ? GqaFlashSplitH2
                                     : (span == 3 || span == 5 || span == 6) ? GqaFlashSplitH3 : GqaFlashSplitH4)
                                  : (span == 1 ? GqaFlashSplit
                                     : (span == 2 || span == 4) ? GqaFlashSplit2
                                     : (span == 3 || span == 5 || span == 6) ? GqaFlashSplit3 : GqaFlashSplit4);
        size_t gqa_tok_tile = span == 1 ? 1u
                            : (span == 2 || gqa_h16_n2 || (span == 4 && !gqa_h16)) ? 2u
                            : (span == 3 || span == 5 || span == 6) ? 3u : 4u;
        bool out_xh_ready = false;
        const size_t out_xsum_off = 262144u;
        if (use_qsa_sparse) {
            // Stage 0: GqaPrepare (Q/K norm + RoPE + append KV)
            unsigned gqa_prep_k = is_tree ? GqaPrepareTree : (has_mrope ? GqaPrepareMrope : GqaPrepare);
            [encoder setComputePipelineState:linear->pipelines[gqa_prep_k]];
            if (is_tree) {
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:12];
            } else if (has_mrope) {
                [encoder setBytes:item->mrope_pos length:span * 3u * sizeof(uint32_t) atIndex:12];
                [encoder setBytes:&mp length:sizeof(mp) atIndex:13];
            }
            for (size_t t = 0; t < count; t += span) {
                size_t r = t / span;
                AttentionShape rs = *shape;
                rs.pos = item->seq_pos[r];
                rs.rope_delta = item->seq_rope_delta[r];
                uint32_t window[] = {(uint32_t)span, (uint32_t)t, 0u, 0u, 0u, 0u};
                [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                [encoder setBytes:window length:sizeof(window) atIndex:10];
                [encoder setBuffer:memories[layer][r] offset:0 atIndex:1];
                if (sequences > 1) {
                    for (size_t i = 0; i < last; ++i)
                        [encoder setBufferOffset:slices[i].result + t * jobs[i].rows * sizeof(float) atIndex:3 + i];
                }
                [encoder dispatchThreadgroups:gqa[0] threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
            if (encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            QsaShape qsa = item->qsa;
            uint32_t tree_flag = is_tree ? 1u : 0u;
            // Stage 1: QsaScoreBlocks (Metal 4.1 BM=16 BN=64 NAX when n_heads==4 or 16 & D==128, else SIMT)
            bool use_qsa_score_nax = (linear->qsa_score_blocks_nax != nil &&
                (qsa.n_heads == 4u || qsa.n_heads == 16u) && qsa.head_dim == 128u);
            // Four keys per SIMD amortize the query loads from the first
            // sparse tile at the 2048-token Qwen4 budget (512 blocks).
            bool tile_scores = plans[layer].paired_qsa && !use_qsa_score_nax && linear->qsa_score_q8_tile &&
                qsa.n_heads == 4u && qsa.head_dim == 128u && qsa_score_stride >= 512u;
            [encoder setComputePipelineState:use_qsa_score_nax ? linear->qsa_score_blocks_nax :
                (tile_scores ? linear->qsa_score_q8_tile : linear->pipelines[QsaScoreBlocks])];
            [encoder setBytes:&qsa length:sizeof(qsa) atIndex:0];
            [encoder setBuffer:linear->staging offset:stop atIndex:5];
            for (size_t r = 0; r < sequences; ++r) {
                size_t t = r * span;
                uint32_t rpos = item->seq_pos[r];
                uint32_t r_max_blk = is_tree ? (rpos / qsa.compress_ratio) : ((rpos + (uint32_t)span) / qsa.compress_ratio);
                QsaRunParams qp = {rpos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, 0u, tree_flag, 0u};
                [encoder setBytes:&qp length:sizeof(qp) atIndex:1];
                [encoder setBuffer:linear->staging offset:slices[4].result + t * jobs[4].rows * sizeof(float) atIndex:2];
                [encoder setBuffer:qsa_blk_mems[layer][r] offset:0 atIndex:3];
                [encoder setBuffer:linear->qsa_scores offset:t * (size_t)qsa_score_stride * sizeof(float) atIndex:4];
                if (use_qsa_score_nax) {
                    [encoder dispatchThreadgroups:MTLSizeMake((r_max_blk + 63u) / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (tile_scores) {
                    [encoder dispatchThreadgroups:MTLSizeMake((r_max_blk + 15u) / 16u, 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [encoder dispatchThreadgroups:MTLSizeMake((r_max_blk + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            if (encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            // Stage 2: QsaTopkBlocks (2-pass 2048-bin radix top-k)
            [encoder setComputePipelineState:linear->pipelines[QsaTopkBlocks]];
            [encoder setBytes:&qsa length:sizeof(qsa) atIndex:0];
            [encoder setBuffer:linear->staging offset:stop atIndex:4];
            for (size_t r = 0; r < sequences; ++r) {
                size_t t = r * span;
                uint32_t rpos = item->seq_pos[r];
                uint32_t r_max_blk = is_tree ? (rpos / qsa.compress_ratio) : ((rpos + (uint32_t)span) / qsa.compress_ratio);
                QsaRunParams qp = {rpos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, 0u, tree_flag, 0u};
                [encoder setBytes:&qp length:sizeof(qp) atIndex:1];
                [encoder setBuffer:linear->qsa_scores offset:t * (size_t)qsa_score_stride * sizeof(float) atIndex:2];
                [encoder setBuffer:linear->qsa_sel_blocks offset:t * (size_t)qsa.block_topk * sizeof(uint32_t) atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(span, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            // Stage 3: GqaQsaSparseSplitSram / Multi (union-block KV-shared for verify/tree span=2..16)
            if (fused_gqa_split) {
                uint32_t g_ratio = s.heads / s.nk;
                bool use_qsa_union = span >= 2 && span <= 16 && qsa.block_topk <= 512 &&
                    linear->pipelines[QsaUnionVerifyBlocks].maxTotalThreadsPerThreadgroup >= 256 &&
                    linear->pipelines[GqaQsaSparseSplitMulti].maxTotalThreadsPerThreadgroup >= (size_t)g_ratio * SimdWidth;
                if (use_qsa_union) {
                    bool paired = plans[layer].paired_qsa;
                    size_t selb_all = count * (size_t)qsa.block_topk * sizeof(uint32_t);
                    size_t union_base = (selb_all + BufferAlignment - 1) / BufferAlignment * BufferAlignment;
                    size_t union_stride = (size_t)(8192u * 2u + 64u) * sizeof(uint32_t);
                    size_t ucnt_rel = (size_t)(8192u * 2u) * sizeof(uint32_t);
                    [encoder setComputePipelineState:paired ? linear->qsa_union_q8_pairs : linear->pipelines[QsaUnionVerifyBlocks]];
                    [encoder setBytes:&qsa length:sizeof(qsa) atIndex:0];
                    [encoder setBuffer:linear->staging offset:stop atIndex:5];
                    for (size_t r = 0; r < sequences; ++r) {
                        size_t t = r * span;
                        size_t u_off = union_base + r * union_stride;
                        uint32_t rpos = item->seq_pos[r];
                        uint32_t r_max_blk = is_tree ? (rpos / qsa.compress_ratio) : ((rpos + (uint32_t)span) / qsa.compress_ratio);
                        QsaRunParams qp = {rpos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, 0u, tree_flag, paired};
                        [encoder setBytes:&qp length:sizeof(qp) atIndex:1];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:t * (size_t)qsa.block_topk * sizeof(uint32_t) atIndex:2];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:u_off atIndex:3];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:u_off + ucnt_rel atIndex:4];
                        [encoder dispatchThreadgroups:MTLSizeMake(paired ? 2 : 1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (encoder.dispatchType != MTLDispatchTypeSerial) {
                        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    // Metal 4.1 Hardware NAX Split-K QSA FlashAttention (BM=64 = all 8 Q-heads x 8 tokens, 4x less KV DRAM!),
                    // falling back to Shared-SRAM 8-Q-head x 4-token SIMT on Metal 3.2 or non-G8 shapes.
                    bool qsa_nax = (linear->gqa_qsa_sparse_split_nax != nil &&
                                    g_ratio == 8u && s.dk == 256u && (s.gate == 2u || s.gate == 3u) && span >= 2u && span <= 16u &&
                                    linear->gqa_qsa_sparse_split_nax.maxTotalThreadsPerThreadgroup >= 256);
                    bool qsa_sram = (!qsa_nax && g_ratio == 8u && s.dk == 256u && s.gate == 2u &&
                                     ((is_tree && span >= 2u && span <= 16u) || (!is_tree && span >= 3u && span <= 16u)) &&
                                     linear->pipelines[GqaQsaSparseSplitSram].maxTotalThreadsPerThreadgroup >= 256);
                    size_t qsa_tz = qsa_nax ? ((span + 7u) / 8u) : (qsa_sram ? ((span + 3u) / 4u) : ((span + 1u) / 2u));
                    size_t qsa_tx = (size_t)s.nk;
                    size_t qsa_th = qsa_nax ? 256u : ((size_t)g_ratio * SimdWidth);
                    [encoder setComputePipelineState:qsa_nax ? linear->gqa_qsa_sparse_split_nax
                                                             : linear->pipelines[qsa_sram ? GqaQsaSparseSplitSram : GqaQsaSparseSplitMulti]];
                    [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                    [encoder setBuffer:linear->staging offset:stop atIndex:7];
                    [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:9];
                    for (size_t r = 0; r < sequences; ++r) {
                        size_t t = r * span;
                        size_t u_off = union_base + r * union_stride;
                        AttentionShape rs = *shape;
                        rs.pos = item->seq_pos[r];
                        rs.rope_delta = item->seq_rope_delta[r];
                        uint32_t r_max_blk = is_tree ? (rs.pos / qsa.compress_ratio) : ((rs.pos + (uint32_t)span) / qsa.compress_ratio);
                        QsaRunParams qp = {rs.pos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, gqa_splits, tree_flag, paired};
                        size_t part_off = scores + t * (size_t)s.heads * gqa_splits * (size_t)(s.dk + 4u) * sizeof(float);
                        [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                        [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                        [encoder setBuffer:memories[layer][r] offset:0 atIndex:3];
                        [encoder setBuffer:linear->staging offset:slices[0].result + t * jobs[0].rows * sizeof(float) atIndex:4];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:u_off atIndex:5];
                        [encoder setBuffer:linear->staging offset:part_off atIndex:6];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:u_off + ucnt_rel atIndex:8];
                        [encoder dispatchThreadgroups:MTLSizeMake(qsa_tx, gqa_splits, qsa_tz)
                            threadsPerThreadgroup:MTLSizeMake(qsa_th, 1, 1)];
                    }
                } else {
                    [encoder setComputePipelineState:linear->pipelines[GqaQsaSparseSplit]];
                    [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                    [encoder setBuffer:linear->staging offset:stop atIndex:7];
                    for (size_t r = 0; r < sequences; ++r) {
                        size_t t = r * span;
                        AttentionShape rs = *shape;
                        rs.pos = item->seq_pos[r];
                        rs.rope_delta = item->seq_rope_delta[r];
                        uint32_t r_max_blk = is_tree ? (rs.pos / qsa.compress_ratio) : ((rs.pos + (uint32_t)span) / qsa.compress_ratio);
                        QsaRunParams qp = {rs.pos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, gqa_splits, tree_flag, 0u};
                        size_t part_off = scores + t * (size_t)s.heads * gqa_splits * (size_t)(s.dk + 4u) * sizeof(float);
                        [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                        [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                        [encoder setBuffer:memories[layer][r] offset:0 atIndex:3];
                        [encoder setBuffer:linear->staging offset:slices[0].result + t * jobs[0].rows * sizeof(float) atIndex:4];
                        [encoder setBuffer:linear->qsa_sel_blocks offset:t * (size_t)qsa.block_topk * sizeof(uint32_t) atIndex:5];
                        [encoder setBuffer:linear->staging offset:part_off atIndex:6];
                        [encoder dispatchThreadgroups:MTLSizeMake(s.nk, gqa_splits, span)
                            threadsPerThreadgroup:MTLSizeMake((size_t)g_ratio * SimdWidth, 1, 1)];
                    }
                }
                if (encoder.dispatchType != MTLDispatchTypeSerial) {
                    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                uint32_t gqa_wh = (count >= 2 && count <= 16 && linear->nax_scratch != nil &&
                                   s.dk == 256u && jobs[last].layout.cols == s.heads * 256u &&
                                   count * (size_t)jobs[last].layout.cols * sizeof(uint16_t) <= out_xsum_off &&
                                   out_xsum_off + count * (size_t)(jobs[last].layout.cols / 64u) * sizeof(float) <= 327680u &&
                                   linear->nax_scratch.length >= 327680u) ? 1u : 0u;
                out_xh_ready = (gqa_wh != 0u);
                [encoder setComputePipelineState:linear->pipelines[GqaFlashReduce]];
                [encoder setBytes:shape length:sizeof(*shape) atIndex:0];
                [encoder setBuffer:linear->staging offset:stop atIndex:9];
                [encoder setBuffer:gqa_wh ? linear->nax_scratch : linear->staging offset:0 atIndex:11];
                [encoder setBuffer:gqa_wh ? linear->nax_scratch : linear->staging offset:gqa_wh ? out_xsum_off : 0 atIndex:12];
                [encoder setBytes:&gqa_wh length:sizeof(gqa_wh) atIndex:13];
                for (size_t r = 0; r < sequences; ++r) {
                    size_t t = r * span;
                    uint32_t window[] = {(uint32_t)span, (uint32_t)t, 0u, 0u, 0u, gqa_splits};
                    size_t part_off = scores + t * (size_t)s.heads * gqa_splits * (size_t)(s.dk + 4u) * sizeof(float);
                    [encoder setBytes:window length:sizeof(window) atIndex:10];
                    [encoder setBuffer:linear->staging offset:slices[0].result + t * jobs[0].rows * sizeof(float) atIndex:3];
                    [encoder setBuffer:linear->staging offset:slices[last].input + t * jobs[last].layout.cols * sizeof(float) atIndex:7];
                    [encoder setBuffer:linear->staging offset:part_off atIndex:8];
                    if (gqa_wh && sequences > 1) {
                        [encoder setBufferOffset:t * jobs[last].layout.cols * sizeof(uint16_t) atIndex:11];
                        [encoder setBufferOffset:out_xsum_off + t * (jobs[last].layout.cols / 64u) * sizeof(float) atIndex:12];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake(s.heads, span, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                [encoder setComputePipelineState:linear->pipelines[is_tree ? GqaTreeAttn : GqaQsaSparseAttn]];
                [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                [encoder setBuffer:linear->staging offset:stop atIndex:7];
                if (is_tree) [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:8];
                for (size_t r = 0; r < sequences; ++r) {
                    size_t t = r * span;
                    AttentionShape rs = *shape;
                    rs.pos = item->seq_pos[r];
                    rs.rope_delta = item->seq_rope_delta[r];
                    uint32_t r_max_blk = is_tree ? (rs.pos / qsa.compress_ratio) : ((rs.pos + (uint32_t)span) / qsa.compress_ratio);
                    QsaRunParams qp = {rs.pos, (uint32_t)span, qsa_score_stride, r_max_blk, (uint32_t)t, 0u, tree_flag, 0u};
                    [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                    [encoder setBuffer:memories[layer][r] offset:0 atIndex:3];
                    [encoder setBuffer:linear->staging offset:slices[0].result + t * jobs[0].rows * sizeof(float) atIndex:4];
                    [encoder setBuffer:linear->qsa_sel_blocks offset:t * (size_t)qsa.block_topk * sizeof(uint32_t) atIndex:5];
                    [encoder setBuffer:linear->staging offset:slices[last].input + t * jobs[last].layout.cols * sizeof(float) atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake(s.heads, span, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            if (encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        } else for (unsigned stage = 0; stage < stages; ++stage) {
            unsigned gqa_prep_k = is_tree ? GqaPrepareTree : (has_mrope ? GqaPrepareMrope : GqaPrepare);
            unsigned delta_tree_k = (stage == 0) ? DeltaConvTree : (stage == 1) ? DeltaPrepare : (stage == 2) ? DeltaUpdateTree : DeltaGate;
            unsigned kernel = fused_gqa_all     ? GqaAll1
                            : fused_gqa_split   ? (stage == 0 ? gqa_prep_k : (stage == 1 ? gqa_split_kernel : GqaFlashReduce))
                            : (is_tree && !s.conv) ? (stage == 0 ? gqa_prep_k : GqaTreeAttn)
                            : fused_gqa         ? (stage == 0 ? gqa_prep_k : (fused_gqa512 ? GqaFused512 : fused_gqa_flash ? GqaFlash : GqaFused))
                            : fused_delta_tree  ? DeltaAllHeadTree
                            : fused_delta_head1 ? DeltaAllHead1
                            : fused_delta_head  ? DeltaAllHead
                            : fused_delta_all   ? DeltaAllPair
                            : fused_delta_ug    ? (stage == 0 ? DeltaConvPrepare : DeltaUpdateGate)
                            : (!is_tree && fused_delta_cp) ? (stage == 0 ? DeltaConvPrepare : (stage == 1 ? DeltaUpdate : DeltaGate))
                            : (is_tree && s.conv) ? delta_tree_k
                                                : (s.conv ? (DeltaConv + stage) : (stage == 0 ? gqa_prep_k : (GqaPrepare + stage)));
            [encoder setComputePipelineState:linear->pipelines[kernel]];
            if (kernel == GqaPrepareTree) {
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:12];
            } else if (kernel == GqaPrepareMrope) {
                [encoder setBytes:item->mrope_pos length:span * 3u * sizeof(uint32_t) atIndex:12];
                [encoder setBytes:&mp length:sizeof(mp) atIndex:13];
            } else if (kernel == GqaFlashSplitSram) {
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:11];
            } else if (kernel == DeltaAllHeadTree || kernel == DeltaConvTree || kernel == DeltaUpdateTree) {
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:14];
                if (kernel == DeltaAllHeadTree) {
                    uint32_t d_wh = (sequences == 1 && count >= 2 && count <= 16 && linear->nax_scratch != nil &&
                                     jobs[last].layout.cols == s.heads * 128u &&
                                     count * (size_t)jobs[last].layout.cols * sizeof(uint16_t) <= out_xsum_off &&
                                     out_xsum_off + count * (size_t)(jobs[last].layout.cols / 64u) * sizeof(float) <= 327680u &&
                                     linear->nax_scratch.length >= 327680u) ? 1u : 0u;
                    out_xh_ready = (d_wh != 0u);
                    [encoder setBuffer:d_wh ? linear->nax_scratch : linear->staging offset:0 atIndex:15];
                    [encoder setBuffer:d_wh ? linear->nax_scratch : linear->staging offset:d_wh ? out_xsum_off : 0 atIndex:16];
                    [encoder setBytes:&d_wh length:sizeof(d_wh) atIndex:17];
                }
            } else if (kernel == GqaFlashReduce) {
                uint32_t gqa_wh = (count >= 2 && count <= 16 && linear->nax_scratch != nil &&
                                   s.dk == 256u && jobs[last].layout.cols == s.heads * 256u &&
                                   count * (size_t)jobs[last].layout.cols * sizeof(uint16_t) <= out_xsum_off &&
                                   out_xsum_off + count * (size_t)(jobs[last].layout.cols / 64u) * sizeof(float) <= 327680u &&
                                   linear->nax_scratch.length >= 327680u) ? 1u : 0u;
                out_xh_ready = (gqa_wh != 0u);
                [encoder setBuffer:gqa_wh ? linear->nax_scratch : linear->staging offset:0 atIndex:11];
                [encoder setBuffer:gqa_wh ? linear->nax_scratch : linear->staging offset:gqa_wh ? out_xsum_off : 0 atIndex:12];
                [encoder setBytes:&gqa_wh length:sizeof(gqa_wh) atIndex:13];
            } else if (kernel == GqaTreeAttn) {
                QsaShape zero_qsa = {0, 0, 0, 0};
                QsaRunParams qp = {shape->pos, (uint32_t)span, 0u, 0u, 0u, 0u, 1u, 0u};
                [encoder setBytes:shape length:sizeof(*shape) atIndex:0];
                [encoder setBytes:&zero_qsa length:sizeof(zero_qsa) atIndex:1];
                [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                [encoder setBuffer:memories[layer][0] offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:slices[0].result atIndex:4];
                [encoder setBuffer:linear->staging offset:stop atIndex:5];
                [encoder setBuffer:linear->staging offset:slices[last].input atIndex:6];
                [encoder setBuffer:linear->staging offset:stop atIndex:7];
                [encoder setBytes:&tree_val length:sizeof(tree_val) atIndex:8];
                [encoder dispatchThreadgroups:MTLSizeMake(s.heads, span, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (encoder.dispatchType != MTLDispatchTypeSerial) {
                    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                continue;
            }
            for (size_t t = 0; t < count; t += span) {
                size_t r = t / span;
                AttentionShape rs = *shape;
                rs.pos = item->seq_pos[r];
                rs.rope_delta = item->seq_rope_delta[r];
                if (!stage || sequences > 1) {
                    id<MTLBuffer> source = (__bridge id<MTLBuffer>)item->sources[r];
                    DeltaLog log = item->logs[r];
                    id<MTLBuffer> factors = (__bridge id<MTLBuffer>)log.buffer;
                    bool toggles_qk = !source;
                    uint32_t qk_read = item->qk_slots[r] & 1u;
                    uint32_t qk_write = source ? 0u : (toggles_qk ? (qk_read ^ 1u) : qk_read);
                    uint32_t window[] = {(uint32_t)span, (uint32_t)t, source != nil, factors != nil, qk_read, s.conv ? qk_write : gqa_splits};
                    if (sequences > 1) {
                        [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    }
                    [encoder setBytes:window length:sizeof(window) atIndex:10];
                    [encoder setBuffer:memories[layer][r] offset:0 atIndex:1];
                    // For ordinary in-place updates bind an unused read-only
                    // slice, not a second alias of the writable state buffer.
                    if (s.conv) {
                        [encoder setBuffer:source ?: weightsBuf offset:source ? 0 : weightsOff atIndex:12];
                        size_t offset = factors ? log.offset + (rs.pos - log.start) * delta_row_bytes(s) : weightsOff;
                        [encoder setBuffer:factors ?: weightsBuf offset:offset atIndex:13];
                    }
                }
                if (sequences > 1) {
                    // All offsets here are device float arrays, including beta/decay.
                    for (size_t i = 0; i < last; ++i)
                        [encoder setBufferOffset:slices[i].result + t * jobs[i].rows * sizeof(float) atIndex:3 + i];
                    [encoder setBufferOffset:slices[last].input + t * jobs[last].layout.cols * sizeof(float) atIndex:7];
                    if (!s.conv && (!fused_gqa || fused_gqa_split)) {
                        size_t per_tok = fused_gqa_split ? (size_t)s.heads * gqa_splits * (size_t)(s.dk + 4u) : (size_t)s.heads * (size_t)(s.pos + 1u);
                        [encoder setBufferOffset:scores + t * per_tok * sizeof(float) atIndex:8];
                    }
                    if (kernel == GqaFlashReduce && out_xh_ready) {
                        [encoder setBufferOffset:t * jobs[last].layout.cols * sizeof(uint16_t) atIndex:11];
                        [encoder setBufferOffset:out_xsum_off + t * (jobs[last].layout.cols / 64u) * sizeof(float) atIndex:12];
                    }
                }
                bool is_gqa_split = (kernel == GqaFlashSplit || kernel == GqaFlashSplit2 ||
                                     kernel == GqaFlashSplit3 || kernel == GqaFlashSplit4 ||
                                     kernel == GqaFlashSplitH1 || kernel == GqaFlashSplitH2 ||
                                     kernel == GqaFlashSplitH3 || kernel == GqaFlashSplitH4 ||
                                     kernel == GqaFlashSplitSram);
                size_t gqa_tok_groups = (kernel == GqaFlashSplitSram) ? ((span + 3u) / 4u)
                                                                      : ((span + gqa_tok_tile - 1u) / gqa_tok_tile);
                MTLSize gqa_fallback = (!s.conv && stage == 1)
                    ? MTLSizeMake(s.heads * (rs.pos + (uint32_t)span), span, 1)
                    : gqa[stage];
                MTLSize groups = kernel == GqaAll1           ? MTLSizeMake(s.heads, 1, 1)
                               : kernel == GqaFused512       ? MTLSizeMake(s.heads / 2, span, 1)
                               : is_gqa_split                ? MTLSizeMake(s.nk, gqa_splits, gqa_tok_groups)
                               : (kernel == GqaFused || kernel == GqaFlash || kernel == GqaFlashReduce) ? MTLSizeMake(s.heads, span, 1)
                               : (kernel == DeltaAllHead || kernel == DeltaAllHead1 || kernel == DeltaAllHeadTree) ? MTLSizeMake(s.heads, 1, 1)
                               : kernel == DeltaAllPair      ? MTLSizeMake(s.nk, 1, 1)
                               : kernel == DeltaConvPrepare  ? MTLSizeMake(2 * s.nk + s.heads, 1, 1)
                               : kernel == DeltaUpdateGate   ? MTLSizeMake(s.heads, 1, 1)
                               : kernel == DeltaUpdateTree   ? MTLSizeMake(s.heads * s.dv, 1, 1)
                               : kernel == DeltaUpdate       ? delta[2]
                               : kernel == DeltaGate         ? delta[3]
                                                             : (s.conv ? delta[stage] : gqa_fallback);
                size_t ug_threads = linear->pipelines[DeltaUpdateGate].maxTotalThreadsPerThreadgroup >= 1024 ? 1024 : 512;
                size_t dh1_threads = linear->pipelines[DeltaAllHead1].maxTotalThreadsPerThreadgroup >= 1024 ? 1024 : 512;
                size_t dh_threads = (span <= 4 && linear->pipelines[DeltaAllHead].maxTotalThreadsPerThreadgroup >= 1024) ? 1024 : 512;
                size_t dt_threads = linear->pipelines[DeltaAllHeadTree].maxTotalThreadsPerThreadgroup >= 1024 ? 1024 : 512;
                size_t threads = is_gqa_split ? (size_t)(s.heads / s.nk) * 32u
                               : (kernel == GqaAll1 || kernel == GqaFused512 || kernel == GqaFused || kernel == GqaFlash || kernel == GqaFlashReduce) ? 256
                               : kernel == DeltaAllHead1    ? dh1_threads
                               : kernel == DeltaAllHead     ? dh_threads
                               : kernel == DeltaAllHeadTree ? dt_threads
                               : kernel == DeltaAllPair     ? 1024
                               : kernel == DeltaConvPrepare ? 128
                               : kernel == DeltaUpdateGate  ? ug_threads
                                                            : SimdWidth;
                if ((kernel == DeltaUpdate || kernel == DeltaConv || kernel == DeltaConvTree) && groups.width % 4 == 0 &&
                    linear->pipelines[kernel].maxTotalThreadsPerThreadgroup >= 4 * SimdWidth) {
                    groups.width /= 4;
                    threads *= 4;
                }
                [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            if (encoder.dispatchType != MTLDispatchTypeSerial) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        if (prof) prof_stage(prof, command, &encoder, ProfAttnOutProj);
        project_ex(linear, encoder, &jobs[last], slices[last], 0, jobs[last].rows, count, out_xh_ready);
        size_t result = slices[last].result;
        bool encoded = false;
        if (chain) {
            if (!prof) staging_barrier(linear, encoder);
            result = route.jobs[6].input;
            bool mlp_xh_ready = encode_mixer(linear, command, &encoder, prof, chain, &route, NULL,
                                             count, 1, slices[last].result, result, invalid, stop);
            route.jobs[6].input = result;
            route.jobs[7].input = result;
            SharedGate4 shared_gate = {0};
            id<MTLResource> __unsafe_unretained shared_buf = nil;
            bool fuse_shared = (encoder.dispatchType == MTLDispatchTypeSerial) &&
                fits && count >= 1 && cache->shape.experts == 256 && cache->shape.k <= 8 &&
                build_shared_gate4(linear, &chain->jobs[7], &route.jobs[7], cache->shape.width, &shared_gate, &shared_buf);
            if (prof) prof_stage(prof, command, &encoder, ProfRouterProj);
            project(linear, encoder, &chain->jobs[6], route.jobs[6], 0, chain->jobs[6].rows, count);
            if (!fuse_shared) {
                project(linear, encoder, &chain->jobs[7], route.jobs[7], 0, chain->jobs[7].rows, count);
            }
            if (count > 1) linear->batched_dispatches += 8;
            if (!prof) staging_barrier(linear, encoder);
            bool defer = plans[layer].defer_combine;
            if (fits) encoded = encode_cached(linear, command, &encoder, prof, cache, &route,
                                              fuse_shared ? &shared_gate : NULL, shared_buf,
                                              defer, mlp_xh_ready, paired_prefill, count, stop, route.jobs[3].result, &experts);
            if (encoded && defer) {
                prev_deferred = true;
                prev_moe_data = (PrevMoe){
                    experts.output, experts.scores, route.jobs[3].result, experts.status, cache->shape.k
                };
            }
        }
        if (count > 1) linear->batched_dispatches += last + 1;
        pending[layer] = (LayerOutput){route, experts, result, invalid, capture, encoded};
        ++planned;
        if (encoded && layer + 1 == depth && tail) {
            size_t tail_cursor = experts.status + 2 * sizeof(uint32_t);
            tail_encoded = encode_final_tail(linear, command, &encoder, prof, tail,
                prev_deferred ? &prev_moe_data : NULL, pending[0].route.streams,
                experts.status, count, sequences, tail_cursor, liveLimit, linear->staging.length,
                &tail_mixed, &tail_winners, &tail_tiles, &tail_head_count, &tail_invalid, &tail_has_head);
            prev_deferred = false;
            if (!encoder) {
                report(error, capacity, @"Could not create Metal tail encoder");
                goto failed;
            }
        }
        if (!encoded) break;
        }
        if (encoder) { [encoder endEncoding]; encoder = nil; }
        *advanced = 0;
        if (!planned) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (use_mtl4) {
                if (@available(macOS 26.0, *)) {
                    if (mtl4_cb_open) { [m4->cb[mtl4_slot] endCommandBuffer]; mtl4_cb_open = false; }
                    if (mtl4_inflight) (void)mtl4_signal_and_wait(m4, NULL, NULL, 0);
                }
            }
#endif
            return true;
        }
        double enc_done = prof_mode ? CFAbsoluteTimeGetCurrent() : 0.0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow");
                    goto failed;
                }
                MTL4CommitOptions *opts = nil;
                if (fb_sem) {
                    opts = [MTL4CommitOptions new];
                    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        os_unfair_lock_lock(&fb_lock);
                        if (fb.GPUStartTime > 0 && fb.GPUStartTime < fb_min_s) fb_min_s = fb.GPUStartTime;
                        if (fb.GPUEndTime > fb_max_e) fb_max_e = fb.GPUEndTime;
                        os_unfair_lock_unlock(&fb_lock);
                        dispatch_semaphore_signal(fb_sem);
                    }];
                    ++fb_expected;
                }
                mtl4_commit_cb(m4, mtl4_slot, opts);
                mtl4_cb_open = false;
                if (!mtl4_signal_and_wait(m4, &linear->waits, error, capacity)) goto failed;
                mtl4_inflight = false;
            }
        } else
#endif
        {
            if (!complete(linear, command, error, capacity)) goto failed;
            for (size_t j = 0; j < inFlight; ++j) {
                if (issued[j].status != MTLCommandBufferStatusCompleted) {
                    [issued[j] waitUntilCompleted];
                    if (issued[j].status != MTLCommandBufferStatusCompleted) {
                        report(error, capacity, issued[j].error.localizedDescription ?: @"Metal attention command failed");
                        goto failed;
                    }
                }
            }
        }
        bool all_resident = (planned >= 30) && pending[planned - 1].encoded && layers[planned - 1].cache &&
            (*(uint32_t *)(storage + pending[planned - 1].experts.status) == 0);
        if (prof_mode && all_resident) {
            double wall_t1 = CFAbsoluteTimeGetCurrent();
            double wall_ms = (wall_t1 - wall_t0) * 1000.0;
            double encode_ms = (enc_done - wall_t0) * 1000.0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (use_mtl4) {
                if (fb_sem) {
                    for (int f = 0; f < fb_expected; ++f) {
                        dispatch_semaphore_wait(fb_sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
                    }
                    double gpu_span = (fb_max_e > fb_min_s) ? (fb_max_e - fb_min_s) * 1000.0 : 0.0;
                    prof_record_mode2(count, wall_ms, encode_ms, gpu_span);
                }
            } else
#endif
            {
                double min_s = command.GPUStartTime, max_e = command.GPUEndTime;
                double sum_gpu = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
                for (size_t j = 0; j < inFlight; ++j) {
                    if (issued[j].GPUStartTime > 0 && issued[j].GPUStartTime < min_s) min_s = issued[j].GPUStartTime;
                    if (issued[j].GPUEndTime > max_e) max_e = issued[j].GPUEndTime;
                    sum_gpu += (issued[j].GPUEndTime - issued[j].GPUStartTime) * 1000.0;
                }
                double gpu_span = (max_e - min_s) * 1000.0;
                if (prof) {
                    prof_record_detailed(prof, count, wall_ms, encode_ms, sum_gpu);
                } else {
                    prof_record_mode2(count, wall_ms, encode_ms, gpu_span);
                }
            }
        }
        for (size_t i = 0; i < planned; ++i) {
        LayerOutput layer = pending[i];
        const RouteChain *chain = layers[i].chain;
        CachedExperts *cache = layers[i].cache;
        uint32_t invalid = *(uint32_t *)(storage + layer.invalid);
        uint32_t expert_errors = 0;
        if (invalid && sequences == 1) {
            report(error, capacity, @"non-finite attention projection or mixer");
            return false;
        }
        if (layer.encoded) {
            uint32_t status = *(uint32_t *)(storage + layer.experts.status);
            expert_errors = (status >> 1) | *(uint32_t *)(storage + layer.experts.status + sizeof(uint32_t));
            if (expert_errors && sequences == 1) {
                report(error, capacity, @"non-finite resident expert projection or router");
                return false;
            }
            cache->completed = status == 0;
            cache->selected = true;
            size_t slots = count * (cache->shape.k + 1);
            memcpy(cache->ids, storage + layer.experts.ids, slots * sizeof(uint32_t));
            if (status) memcpy(cache->scores, storage + layer.experts.scores, slots * sizeof(float));
        }
        if (chain && (invalid | expert_errors)) {
            for (size_t t = 0; t < count; ++t) {
                uint32_t bit = 1u << t;
                if (!chain->rows[t].failure && ((invalid | expert_errors) & bit))
                    chain->rows[t].failure = (invalid & bit) ? 1 : 2;
            }
        }
        for (size_t r = 0; r < sequences; ++r) {
            void **state = layers[i].states[r];
            if (memories[i][r] != (__bridge id<MTLBuffer>)*state) {
                if (*state) {
                    id<MTLBuffer> old_s = (__bridge_transfer id<MTLBuffer>)*state;
                    mtl4_untrack_buffer(old_s);
                }
                *state = (__bridge_retained void *)memories[i][r];
            }
            if (layers[i].ple) {
                void **pstate = layers[i].ple->states[r];
                if (ple_memories[i][r] != (__bridge id<MTLBuffer>)*pstate) {
                    if (*pstate) {
                        id<MTLBuffer> old_p = (__bridge_transfer id<MTLBuffer>)*pstate;
                        mtl4_untrack_buffer(old_p);
                    }
                    *pstate = (__bridge_retained void *)ple_memories[i][r];
                }
            }
            if (plans[i].has_qsa) {
                void **rstate = layers[i].qsa_raw_states[r];
                if (qsa_raw_mems[i][r] != (__bridge id<MTLBuffer>)*rstate) {
                    if (*rstate) {
                        id<MTLBuffer> old_r = (__bridge_transfer id<MTLBuffer>)*rstate;
                        mtl4_untrack_buffer(old_r);
                    }
                    *rstate = (__bridge_retained void *)qsa_raw_mems[i][r];
                }
                void **bstate = layers[i].qsa_block_states[r];
                if (qsa_blk_mems[i][r] != (__bridge id<MTLBuffer>)*bstate) {
                    if (*bstate) {
                        id<MTLBuffer> old_b = (__bridge_transfer id<MTLBuffer>)*bstate;
                        mtl4_untrack_buffer(old_b);
                    }
                    *bstate = (__bridge_retained void *)qsa_blk_mems[i][r];
                }
            }
        }
        if (layers[i].capture && layer.capture) {
            size_t cap_bytes = count * layers[i].jobs[0].layout.cols * sizeof(float);
            memcpy(layers[i].capture, storage + layer.capture, cap_bytes);
        }
        ++*advanced;
        if (layer.encoded && cache->completed && i + 1 < planned) continue;
        if (tail && tail_encoded && layer.encoded && cache->completed && i + 1 == depth && !(invalid | expert_errors)) {
            uint32_t tinv = *(uint32_t *)(storage + tail_invalid);
            if (!tinv) {
                size_t width_bytes = layers[i].jobs[0].layout.cols * sizeof(float);
                tail->completed = true;
                bool head_ok = false;
                if (tail_has_head && tail->top_k) {
                    // A nonfinite sorts first. Rust rejects it per row, not per batch.
                    memcpy(tail->candidates, storage + tail_winners, tail_head_count * tail->top_k * sizeof(Candidate));
                    tail->head_completed = head_ok = true;
                } else if (tail_has_head) {
                    typedef struct { uint32_t score, id; } Winner;
                    const Winner *winners = (const Winner *)(storage + tail_winners);
                    uint32_t vocab = (uint32_t)tail->lm_head->rows;
                    head_ok = true;
                    for (size_t r = 0; r < tail_head_count; ++r) {
                        Winner best = {0, vocab};
                        for (size_t t = 0; t < tail_tiles; ++t) {
                            Winner w = winners[r * tail_tiles + t];
                            if (w.score > best.score) best = w;
                        }
                        if (best.score == UINT32_MAX || best.id >= vocab) {
                            head_ok = false;
                            break;
                        }
                        tail->tokens[r] = best.id;
                    }
                    tail->head_completed = head_ok;
                }
                if (tail->hidden && (tail->need_hidden || !head_ok)) {
                    memcpy(tail->hidden, storage + tail_mixed, count * width_bytes);
                }
                if (tail->pre_mixer) {
                    memcpy(tail->pre_mixer, storage + layer.route.streams, count * 4u * width_bytes);
                }
                break;
            }
        }
        RoutePlan route = layer.route;
        size_t bytes = layers[i].jobs[0].layout.cols * sizeof(float);
        for (size_t t = 0; t < count; ++t) {
            if (!layer.encoded || !cache->completed) memcpy(outputs[t], storage + layer.result + t * bytes, bytes);
            if (chain) {
                RoutedRow row = chain->rows[t];
                size_t gates = chain->jobs[6].rows * sizeof(float);
                memcpy(row.residual, storage + route.streams + t * 4 * bytes, 4 * bytes);
                if (layer.encoded && cache->completed) continue;
                memcpy(row.inject, storage + route.jobs[3].result + t * 4 * sizeof(float), 4 * sizeof(float));
                memcpy(row.logits, storage + route.jobs[6].result + t * gates, gates);
                memcpy(row.shared, storage + route.jobs[7].result + t * sizeof(float), sizeof(float));
            }
        }
        break;
        }
        return true;
    failed:
        if (encoder) { [encoder endEncoding]; encoder = nil; }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (mtl4_cb_open) { [m4->cb[mtl4_slot] endCommandBuffer]; mtl4_cb_open = false; }
                if (mtl4_inflight) (void)mtl4_signal_and_wait(m4, NULL, NULL, 0);
            }
        }
#endif
        // Earlier commands may still reference borrowed expert planes or
        // mutate private state. Drain before Rust releases or recycles either.
        for (size_t j = 0; j < inFlight; ++j) [issued[j] waitUntilCompleted];
        return false;
    }
}

void *emlx_attention_log(void *handle, size_t bytes) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        if (!bytes || bytes > MIN(device.maxBufferLength, (size_t)64 << 20)) return NULL;
        return (__bridge_retained void *)pool_take(linear, bytes);
    }
}

typedef struct {
    AttentionShape shape;
    void *source, *memory;
    DeltaLog log;
    uint32_t src_qk_slot;
} DeltaRepair;

// Every layer reads its own old state and disjoint log. One async/queued
// command reconstructs all Delta layers, compacts accepted GQA/QSA/PLE tree slots,
// and pools newly completed QSA blocks in parallel.
typedef struct {
    AttentionShape shape;
    QsaShape qsa;
    void *memory;
    void *qsa_raw_k;
    void *qsa_block_k;
    void *weights_buf;
} GqaCompactItem;

typedef struct {
    void *ring;
    uint32_t width;
    uint32_t kernel;
    uint32_t dilation;
    uint32_t ring_cap;
    float eps;
} PleCompactItem;

bool emlx_attention_apply(void *handle, const AttentionLayer *layers, size_t depth,
                          const float *const *inputs, float *const *outputs, size_t count,
                          void *const *slabs, size_t slab_count,
                          FinalTail *tail, size_t *advanced, char *error, size_t capacity) {
    return emlx_attention_apply_tree(handle, layers, depth, inputs, outputs, count,
                                     slabs, slab_count, tail, NULL, false, advanced, error, capacity);
}

bool emlx_tree_accept(void *handle,
                      const DeltaRepair *delta_layers, size_t delta_count,
                      const GqaCompactItem *gqa_layers, size_t gqa_count,
                      const PleCompactItem *ple_layers, size_t ple_count,
                      const uint32_t *path, size_t keep, uint32_t base_pos,
                      char *error, size_t capacity) {
    @autoreleasepool {
        if (!keep || keep > 16 || !path) {
            report(error, capacity, @"Invalid tree accept path");
            return false;
        }
        bool identity = true;
        for (size_t j = 0; j < keep; ++j) {
            if (path[j] != (uint32_t)j) { identity = false; break; }
        }
        bool any_qsa_pool = false;
        for (size_t i = 0; i < gqa_count; ++i) {
            QsaShape qsa = gqa_layers[i].qsa;
            if (qsa.block_topk > 0u && qsa.compress_ratio > 0u && gqa_layers[i].qsa_raw_k && gqa_layers[i].qsa_block_k && gqa_layers[i].weights_buf) {
                if ((base_pos + (uint32_t)keep) / qsa.compress_ratio > base_pos / qsa.compress_ratio) {
                    any_qsa_pool = true;
                    break;
                }
            }
        }
        if (delta_count == 0 && (identity && !any_qsa_pool)) return true;

        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLComputePipelineState> k_delta = linear->pipelines[DeltaRepairKernel];
        id<MTLComputePipelineState> k_gqa_c = linear->pipelines[GqaTreeCompact];
        id<MTLComputePipelineState> k_qsa_p = linear->pipelines[QsaPoolBlocks];
        id<MTLComputePipelineState> k_ple_c = linear->pipelines[PleTreeCompact];
        TreeAcceptPath base_w;
        memset(&base_w, 0, sizeof(base_w));
        base_w.keep = (uint32_t)keep;
        base_w.base_pos = base_pos;
        for (size_t j = 0; j < keep; ++j) base_w.path[j] = path[j];

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4 && emlx_profile_mode() != 1) {
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                mtl4_drain_repair(m4);
                mtl4_arm(m4, Mtl4RepairSlot);
                [m4->repair_alloc reset];
                [m4->repair_cb beginCommandBufferWithAllocator:m4->repair_alloc];
                id<MTL4ComputeCommandEncoder> enc4 = [m4->repair_cb computeCommandEncoder];
                if (!enc4) {
                    [m4->repair_cb endCommandBuffer];
                    report(error, capacity, @"Could not encode Metal 4 tree accept");
                    return false;
                }
                [enc4 setArgumentTable:m4->repair_at];
                [enc4 barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                                 beforeStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
                mtl4_mark(m4, enc4, Mtl4RepairSlot, false);
                __block size_t ru_cur = 0;
                uint64_t (^push_u)(const void *, size_t) = ^uint64_t(const void *src, size_t len) {
                    size_t al = (len + 15u) & ~(size_t)15u;
                    if (ru_cur + al > m4->ru_cap) return 0;
                    memcpy(m4->ru_ptr + ru_cur, src, len);
                    uint64_t addr = m4->ru_gpu + ru_cur;
                    ru_cur += al;
                    return addr;
                };
                uint32_t zero_stop = 0u;
                uint64_t zero_addr = push_u(&zero_stop, sizeof(zero_stop));
                if (!zero_addr) {
                    [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                    report(error, capacity, @"Metal 4 repair uniform overflow");
                    return false;
                }
                if (delta_count > 0) {
                    [enc4 setComputePipelineState:k_delta];
                    for (size_t i = 0; i < delta_count; ++i) {
                        AttentionShape s = delta_layers[i].shape;
                        DeltaLog log = delta_layers[i].log;
                        id<MTLBuffer> memory = (__bridge id<MTLBuffer>)delta_layers[i].memory;
                        id<MTLBuffer> source = (__bridge id<MTLBuffer>)delta_layers[i].source;
                        size_t values = s.heads * s.dv;
                        size_t qk_extra = (s.conv > 1) ? (s.conv - 1) * (2 * s.nk * s.dk) : 0;
                        size_t mat_elems = values * s.dk;
                        size_t hist_elems = (s.conv - 1) * (2 * s.nk * s.dk + values);
                        size_t elements = mat_elems + hist_elems;
                        size_t dispatch_n = ((s.dk & 3u) == 0u) ? ((mat_elems >> 2) + hist_elems) : elements;
                        size_t needed = elements + qk_extra;
                        if (!fits_log(log, s) || keep > log.span || needed > memory.length / sizeof(float) ||
                            (log.start && needed > source.length / sizeof(float))) {
                            [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                            report(error, capacity, @"Invalid Delta repair buffers");
                            return false;
                        }
                        TreeAcceptPath w = base_w;
                        w.has_src = source != nil;
                        w.src_qk_slot = delta_layers[i].src_qk_slot & 1u;
                        uint64_t s_addr = push_u(&s, sizeof(s));
                        uint64_t w_addr = push_u(&w, sizeof(w));
                        if (!s_addr || !w_addr) {
                            [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                            report(error, capacity, @"Metal 4 repair uniform overflow");
                            return false;
                        }
                        id<MTLBuffer> log_buf = (__bridge id<MTLBuffer>)log.buffer;
                        uint64_t mem_addr = mtl4_ensure_resident(m4, memory);
                        uint64_t log_addr = mtl4_ensure_resident(m4, log_buf);
                        uint64_t src_addr = source ? mtl4_ensure_resident(m4, source) : log_addr;
                        [m4->repair_at setAddress:s_addr atIndex:0];
                        [m4->repair_at setAddress:mem_addr atIndex:1];
                        [m4->repair_at setAddress:src_addr atIndex:2];
                        [m4->repair_at setAddress:(log_addr + log.offset) atIndex:3];
                        [m4->repair_at setAddress:w_addr atIndex:4];
                        [enc4 dispatchThreads:MTLSizeMake(dispatch_n, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(MIN(256, k_delta.maxTotalThreadsPerThreadgroup), 1, 1)];
                    }
                }
                if (!identity && gqa_count > 0) {
                    uint64_t w_addr = push_u(&base_w, sizeof(base_w));
                    if (!w_addr) {
                        [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                        report(error, capacity, @"Metal 4 repair uniform overflow");
                        return false;
                    }
                    [enc4 setComputePipelineState:k_gqa_c];
                    for (size_t i = 0; i < gqa_count; ++i) {
                        AttentionShape s = gqa_layers[i].shape;
                        QsaShape qsa = gqa_layers[i].qsa;
                        id<MTLBuffer> kv = (__bridge id<MTLBuffer>)gqa_layers[i].memory;
                        id<MTLBuffer> rk = (__bridge id<MTLBuffer>)gqa_layers[i].qsa_raw_k;
                        if (!kv) continue;
                        uint64_t s_addr = push_u(&s, sizeof(s));
                        uint64_t q_addr = push_u(&qsa, sizeof(qsa));
                        if (!s_addr || !q_addr) {
                            [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                            report(error, capacity, @"Metal 4 repair uniform overflow");
                            return false;
                        }
                        uint64_t kv_addr = mtl4_ensure_resident(m4, kv);
                        uint64_t rk_addr = rk ? mtl4_ensure_resident(m4, rk) : kv_addr;
                        size_t total = (size_t)(2u * s.nk * s.dk) + ((qsa.block_topk > 0u && rk) ? (size_t)qsa.head_dim : 0u);
                        [m4->repair_at setAddress:s_addr atIndex:0];
                        [m4->repair_at setAddress:q_addr atIndex:1];
                        [m4->repair_at setAddress:w_addr atIndex:2];
                        [m4->repair_at setAddress:kv_addr atIndex:3];
                        [m4->repair_at setAddress:rk_addr atIndex:4];
                        [enc4 dispatchThreads:MTLSizeMake(total, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
                    }
                }
                if (!identity && ple_count > 0) {
                    uint64_t w_addr = push_u(&base_w, sizeof(base_w));
                    if (!w_addr) {
                        [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                        report(error, capacity, @"Metal 4 repair uniform overflow");
                        return false;
                    }
                    [enc4 setComputePipelineState:k_ple_c];
                    for (size_t i = 0; i < ple_count; ++i) {
                        id<MTLBuffer> ring = (__bridge id<MTLBuffer>)ple_layers[i].ring;
                        if (!ring) continue;
                        struct { uint32_t width, kernel_size, dilation, ring_cap, base_pos, span, first; float eps; } ps = {
                            ple_layers[i].width, ple_layers[i].kernel, ple_layers[i].dilation,
                            ple_layers[i].ring_cap, base_pos, (uint32_t)keep, 0u, ple_layers[i].eps
                        };
                        uint64_t p_addr = push_u(&ps, sizeof(ps));
                        if (!p_addr) {
                            [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                            report(error, capacity, @"Metal 4 repair uniform overflow");
                            return false;
                        }
                        uint64_t r_addr = mtl4_ensure_resident(m4, ring);
                        size_t channels = (size_t)ple_layers[i].width * 4u;
                        [m4->repair_at setAddress:p_addr atIndex:0];
                        [m4->repair_at setAddress:r_addr atIndex:1];
                        [m4->repair_at setAddress:w_addr atIndex:2];
                        [enc4 dispatchThreads:MTLSizeMake(channels, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, channels), 1, 1)];
                    }
                }
                if (any_qsa_pool) {
                    if (!identity) {
                        [enc4 barrierAfterEncoderStages:MTLStageDispatch
                                    beforeEncoderStages:MTLStageDispatch
                                      visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                    [enc4 setComputePipelineState:k_qsa_p];
                    for (size_t i = 0; i < gqa_count; ++i) {
                        QsaShape qsa = gqa_layers[i].qsa;
                        if (qsa.block_topk == 0u || qsa.compress_ratio == 0u || !gqa_layers[i].qsa_raw_k || !gqa_layers[i].qsa_block_k || !gqa_layers[i].weights_buf) continue;
                        uint32_t b_start = base_pos / qsa.compress_ratio;
                        uint32_t b_end = (base_pos + (uint32_t)keep) / qsa.compress_ratio;
                        if (b_end <= b_start) continue;
                        AttentionShape s = gqa_layers[i].shape;
                        QsaRunParams qp = {base_pos, (uint32_t)keep, 0u, b_end, 0u, 0u, 0u, 0u};
                        uint64_t s_addr = push_u(&s, sizeof(s));
                        uint64_t q_addr = push_u(&qsa, sizeof(qsa));
                        uint64_t qp_addr = push_u(&qp, sizeof(qp));
                        if (!s_addr || !q_addr || !qp_addr) {
                            [enc4 endEncoding]; [m4->repair_cb endCommandBuffer];
                            report(error, capacity, @"Metal 4 repair uniform overflow");
                            return false;
                        }
                        uint64_t wb_addr = mtl4_ensure_resident(m4, (__bridge id<MTLBuffer>)gqa_layers[i].weights_buf);
                        uint64_t rk_addr = mtl4_ensure_resident(m4, (__bridge id<MTLBuffer>)gqa_layers[i].qsa_raw_k);
                        uint64_t bk_addr = mtl4_ensure_resident(m4, (__bridge id<MTLBuffer>)gqa_layers[i].qsa_block_k);
                        [m4->repair_at setAddress:s_addr atIndex:0];
                        [m4->repair_at setAddress:q_addr atIndex:1];
                        [m4->repair_at setAddress:qp_addr atIndex:2];
                        [m4->repair_at setAddress:wb_addr atIndex:3];
                        [m4->repair_at setAddress:rk_addr atIndex:4];
                        [m4->repair_at setAddress:bk_addr atIndex:5];
                        [m4->repair_at setAddress:zero_addr atIndex:6];
                        [enc4 dispatchThreadgroups:MTLSizeMake(b_end - b_start, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    }
                }
                mtl4_mark(m4, enc4, Mtl4RepairSlot, true);
                [enc4 endEncoding];
                [m4->repair_cb endCommandBuffer];
                mtl4_flush_residency(m4);
                mtl4_submit(m4, m4->repair_cb, Mtl4RepairSlot, nil);
                m4->repair_ev_val = ++m4->ev_val;
                [m4->q4 signalEvent:m4->ev value:m4->repair_ev_val];
                return true;
            }
        }
#endif
        id<MTLCommandBuffer> cb = [linear->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) { report(error, capacity, @"Could not encode tree accept"); return false; }
        if (delta_count > 0) {
            [encoder setComputePipelineState:k_delta];
            for (size_t i = 0; i < delta_count; ++i) {
                AttentionShape s = delta_layers[i].shape;
                DeltaLog log = delta_layers[i].log;
                id<MTLBuffer> memory = (__bridge id<MTLBuffer>)delta_layers[i].memory;
                id<MTLBuffer> source = (__bridge id<MTLBuffer>)delta_layers[i].source;
                size_t values = s.heads * s.dv;
                size_t qk_extra = (s.conv > 1) ? (s.conv - 1) * (2 * s.nk * s.dk) : 0;
                size_t mat_elems = values * s.dk;
                size_t hist_elems = (s.conv - 1) * (2 * s.nk * s.dk + values);
                size_t elements = mat_elems + hist_elems;
                size_t dispatch_n = ((s.dk & 3u) == 0u) ? ((mat_elems >> 2) + hist_elems) : elements;
                size_t needed = elements + qk_extra;
                if (!fits_log(log, s) || keep > log.span || needed > memory.length / sizeof(float) ||
                    (log.start && needed > source.length / sizeof(float))) {
                    [encoder endEncoding];
                    report(error, capacity, @"Invalid Delta repair buffers");
                    return false;
                }
                TreeAcceptPath w = base_w;
                w.has_src = source != nil;
                w.src_qk_slot = delta_layers[i].src_qk_slot & 1u;
                id<MTLBuffer> log_buf = (__bridge id<MTLBuffer>)log.buffer;
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBuffer:memory offset:0 atIndex:1];
                [encoder setBuffer:source ?: log_buf offset:0 atIndex:2];
                [encoder setBuffer:log_buf offset:log.offset atIndex:3];
                [encoder setBytes:&w length:sizeof(w) atIndex:4];
                [encoder dispatchThreads:MTLSizeMake(dispatch_n, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(MIN(256, k_delta.maxTotalThreadsPerThreadgroup), 1, 1)];
            }
        }
        if (!identity && gqa_count > 0) {
            [encoder setComputePipelineState:k_gqa_c];
            [encoder setBytes:&base_w length:sizeof(base_w) atIndex:2];
            for (size_t i = 0; i < gqa_count; ++i) {
                AttentionShape s = gqa_layers[i].shape;
                QsaShape qsa = gqa_layers[i].qsa;
                id<MTLBuffer> kv = (__bridge id<MTLBuffer>)gqa_layers[i].memory;
                id<MTLBuffer> rk = (__bridge id<MTLBuffer>)gqa_layers[i].qsa_raw_k;
                if (!kv) continue;
                size_t total = (size_t)(2u * s.nk * s.dk) + ((qsa.block_topk > 0u && rk) ? (size_t)qsa.head_dim : 0u);
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                [encoder setBuffer:kv offset:0 atIndex:3];
                [encoder setBuffer:rk ?: kv offset:0 atIndex:4];
                [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
            }
        }
        if (!identity && ple_count > 0) {
            [encoder setComputePipelineState:k_ple_c];
            [encoder setBytes:&base_w length:sizeof(base_w) atIndex:2];
            for (size_t i = 0; i < ple_count; ++i) {
                id<MTLBuffer> ring = (__bridge id<MTLBuffer>)ple_layers[i].ring;
                if (!ring) continue;
                struct { uint32_t width, kernel_size, dilation, ring_cap, base_pos, span, first; float eps; } ps = {
                    ple_layers[i].width, ple_layers[i].kernel, ple_layers[i].dilation,
                    ple_layers[i].ring_cap, base_pos, (uint32_t)keep, 0u, ple_layers[i].eps
                };
                size_t channels = (size_t)ple_layers[i].width * 4u;
                [encoder setBytes:&ps length:sizeof(ps) atIndex:0];
                [encoder setBuffer:ring offset:0 atIndex:1];
                [encoder dispatchThreads:MTLSizeMake(channels, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, channels), 1, 1)];
            }
        }
        if (any_qsa_pool) {
            if (!identity) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t zero_stop = 0u;
            [encoder setComputePipelineState:k_qsa_p];
            [encoder setBytes:&zero_stop length:sizeof(zero_stop) atIndex:6];
            for (size_t i = 0; i < gqa_count; ++i) {
                QsaShape qsa = gqa_layers[i].qsa;
                if (qsa.block_topk == 0u || qsa.compress_ratio == 0u || !gqa_layers[i].qsa_raw_k || !gqa_layers[i].qsa_block_k || !gqa_layers[i].weights_buf) continue;
                uint32_t b_start = base_pos / qsa.compress_ratio;
                uint32_t b_end = (base_pos + (uint32_t)keep) / qsa.compress_ratio;
                if (b_end <= b_start) continue;
                AttentionShape s = gqa_layers[i].shape;
                QsaRunParams qp = {base_pos, (uint32_t)keep, 0u, b_end, 0u, 0u, 0u, 0u};
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBytes:&qsa length:sizeof(qsa) atIndex:1];
                [encoder setBytes:&qp length:sizeof(qp) atIndex:2];
                [encoder setBuffer:(__bridge id<MTLBuffer>)gqa_layers[i].weights_buf offset:0 atIndex:3];
                [encoder setBuffer:(__bridge id<MTLBuffer>)gqa_layers[i].qsa_raw_k offset:0 atIndex:4];
                [encoder setBuffer:(__bridge id<MTLBuffer>)gqa_layers[i].qsa_block_k offset:0 atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(b_end - b_start, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
        }
        [encoder endEncoding];
        [cb commit];
        return true;
    }
}

bool emlx_delta_repair(void *handle, const DeltaRepair *layers, size_t count, size_t keep,
                       char *error, size_t capacity) {
    uint32_t lin_path[16];
    for (size_t j = 0; j < keep && j < 16; ++j) lin_path[j] = (uint32_t)j;
    return emlx_tree_accept(handle, layers, count, NULL, 0, NULL, 0, lin_path, keep, 0u, error, capacity);
}

// Delta writes an entire new state during verification. The old one stays
// untouched until the caller accepts the window or swaps the buffers back.
void *emlx_attention_spare(void *handle, void *memory) {
    @autoreleasepool {
        if (!memory) return NULL;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)memory;
        if (handle) {
            EmlxLinear *linear = (__bridge EmlxLinear *)handle;
            return (__bridge_retained void *)pool_take(linear, src.length);
        }
        return (__bridge_retained void *)[src.device newBufferWithLength:src.length options:MTLResourceStorageModePrivate];
    }
}

void emlx_attention_destroy(void *handle) {
    @autoreleasepool {
        if (handle) {
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)handle;
            mtl4_untrack_buffer(b);
        }
    }
}
