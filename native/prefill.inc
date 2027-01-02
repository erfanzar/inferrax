// Batched GPU-resident layer-major Metal 4.1 NAX prefill bridge.
// Included at the end of linear.m. Reuses EmlxLinear's device, queue, priv_pool,
// nax_library, and packed weight buffers with zero format conversion.

typedef struct {
    uint32_t m, rows, cols, mode;
} PrefillGemmParams;

typedef struct {
    uint64_t w_addr, sc_addr, bi_addr, y_addr;
    uint32_t rows, tile_start, tile_end, pad;
} PrefillMultiTarget;

typedef struct {
    uint32_t m, cols, num_targets, total_n_tiles;
    PrefillMultiTarget targets[4];
} PrefillMultiGemmParams;

typedef struct {
    uint32_t expert_id, slot_start, len, pad;
} PrefillMoeTile;

typedef struct {
    uint32_t width, hidden, num_tiles, k;
} PrefillMoeParams;

typedef struct {
    uint32_t nk, heads, dk, span, pos, gate, rotary, pad;
    float eps, theta, offset;
    int32_t rope_delta;
} PrefillGqaParams;

typedef struct {
    uint32_t width, inject;
    float eps;
} PrefillHcShape;

typedef struct {
    uint32_t width, kernel_size, dilation, ring_cap, base_pos, span, first;
    float eps;
} PrefillPleShape;

static inline void prefill_pool_recycle(EmlxLinear *linear, id<MTLBuffer> buf) {
    if (!buf) return;
    emlx_pool_recycle((__bridge void *)linear->priv_pool, (__bridge_retained void *)buf);
}

typedef struct {
    void **ring_state;
    uint32_t base_pos, embed_dim, kernel, dilation, ring_cap;
    float eps;
    Projection key_proj, value_proj;
    const float *embeds;
    void *norm_key_buf, *norm_query_buf, *norm_conv_buf, *conv_w_buf;
} PrefillPleDesc;

typedef struct {
    void **attn_state;
    uint32_t *qk_slot;
    AttentionShape shape;
    const float *attn_weights;
    void *attn_weights_buf;
    size_t attn_weight_count;
    Projection attn_jobs[5];
    Projection hc_attn[3];
    Projection hc_mlp[3];
    Projection router_jobs[2];
    void *hc_norm_buf[2];
    float eps;
    uint32_t experts, top_k, normalize;
    const PrefillPleDesc *ple;
    QsaShape qsa;
    void **qsa_raw_state;
    void **qsa_block_state;
    const uint32_t *mrope_pos;
    const uint32_t *qsa_blk_mrope_pos;
    uint64_t mrope_axis_lo;
    uint64_t mrope_axis_hi;
    Projection shared_jobs[3];
    uint32_t shared_hidden;
    uint32_t kv_reserve_toks;
    void *gyro;
    size_t gyro_layer;
} PrefillPreMoeDesc;

typedef struct {
    const PrefillMoeTile *tiles;
    uint32_t num_tiles;
    uint32_t total_slots;
    const uint32_t *sorted_tok;
    const float *sorted_wt;
    const uint32_t *tok_slots;
    const uint64_t *expert_addrs;
    void *const *slabs;
    size_t slab_count;
} PrefillMoeWave;

typedef struct {
    uint32_t width, hidden, top_k, flags; // bit 0: run shared init, bit 1: run final inject
    Projection shared_jobs[3];
    const PrefillMoeWave *waves;
    size_t num_waves;
} PrefillMoeDesc;

typedef struct {
    void *norm_buf;
    Projection hc_down, hc_up;
    float eps;
    uint32_t start_tok, count;
} PrefillFinalDesc;

enum { PrefillSlabMax = 2048, PrefillMaxSlots = 69632 };

@interface EmlxPrefillArena : NSObject {
@public
    __unsafe_unretained EmlxLinear *linear;
    size_t cap_p;
    size_t slab_cap;
    size_t width;
    size_t cur_p;
    bool needs_broadcast;
    // Persistent across layers for the outer prompt slab [0..P]
    id<MTLBuffer> res_all;        // P * 4 * width * 4 (private!)
    id<MTLBuffer> emb_1s;         // P * width * 4 (shared 1-stream upload -> GPU broadcast!)
    id<MTLBuffer> accum;          // P * width * 4
    id<MTLBuffer> x_mlp_h_all;    // P * width * 2
    id<MTLBuffer> x_mlp_sum_all;  // P * (width/64) * 4
    id<MTLBuffer> inj_all;        // P * 4 * 4
    id<MTLBuffer> sh_scale_all;   // P * 4
    id<MTLBuffer> top_ids_all;    // P * 8 * 4
    id<MTLBuffer> top_wts_all;    // P * 8 * 4
    id<MTLBuffer> capture_buf;    // P * width * 4 (allocated lazily when DFlash2 capture requested)
    // Reusable per-slab (m <= 512) scratch buffers
    id<MTLBuffer> hc_norm;        // 512 * 4 * width * 4
    id<MTLBuffer> hc_h;           // 512 * 4 * width * 2
    id<MTLBuffer> hc_sum;         // 512 * (4*width/64) * 4
    id<MTLBuffer> hc_down_out;    // 512 * 256 * 4
    id<MTLBuffer> hc_down_h;      // 512 * 256 * 2
    id<MTLBuffer> hc_down_sum;    // 512 * 4 * 4
    id<MTLBuffer> hc_up_out;      // 512 * 4 * width * 4
    id<MTLBuffer> hc_inj_tmp;     // 512 * 4 * 4
    id<MTLBuffer> x_slab;         // 512 * width * 4
    id<MTLBuffer> x_slab_h;       // 512 * width * 2
    id<MTLBuffer> x_slab_sum;     // 512 * (width/64) * 4
    id<MTLBuffer> qkv;            // 512 * 8192 * 4 (also q for GQA)
    id<MTLBuffer> z_or_k;         // 512 * 4096 * 4
    id<MTLBuffer> b_or_v;         // 512 * 512 * 4
    id<MTLBuffer> a_buf;          // 512 * 64 * 4
    id<MTLBuffer> attn_out;       // 512 * 4096 * 4
    id<MTLBuffer> attn_out_h;     // 512 * 4096 * 2
    id<MTLBuffer> attn_out_sum;   // 512 * 64 * 4
    id<MTLBuffer> y_slab;         // 512 * width * 4 (o_proj / shared_down out)
    id<MTLBuffer> router_logits;  // 512 * 256 * 4
    id<MTLBuffer> ple_embeds;     // 512 * 256 * 4 (resized if embed_dim > 256)
    id<MTLBuffer> ple_embeds_h;   // 512 * 256 * 2
    id<MTLBuffer> ple_embeds_sum; // 512 * 4 * 4
    id<MTLBuffer> ple_key;        // 512 * 4 * width * 4
    id<MTLBuffer> ple_val;        // 512 * width * 4
    id<MTLBuffer> attn_w_tmp;     // small scratch if attn_weights_buf is NULL
    id<MTLBuffer> kv_h;           // (pos + P + 64) * 2 * nk * dk * 2 (transient half KV for NAX FlashAttn)
    id<MTLBuffer> q_h;            // slab_cap * heads * dk * 2 (group-major half Q for NAX FlashAttn)
    id<MTLBuffer> qsa_qk;         // slab_cap * (n_heads + 1) * head_dim * 4
    id<MTLBuffer> qsa_qk_h;       // slab_cap * (n_heads + 1) * head_dim * 2
    id<MTLBuffer> qsa_scores;     // sub_chunk * score_stride * 4
    id<MTLBuffer> qsa_sel_blocks; // sub_chunk * block_topk * 4
    id<MTLBuffer> qsa_union_blks; // ceil(sub_chunk/8) * 4096 * 4
    id<MTLBuffer> qsa_union_cnt;  // ceil(sub_chunk/8) * 4
    // Lazy Chunked WY-Form Metal 4.1 NAX GatedDeltaNet scratch (dk=128, dv=128)
    id<MTLBuffer> wy_u;           // heads * PrefillSlabMax * 128 * 4
    id<MTLBuffer> wy_w;           // heads * PrefillSlabMax * 128 * 2
    id<MTLBuffer> wy_q;           // heads * PrefillSlabMax * 128 * 2
    id<MTLBuffer> wy_k;           // heads * PrefillSlabMax * 128 * 2
    id<MTLBuffer> wy_m;           // heads * (PrefillSlabMax/64) * 4096 * 2
    id<MTLBuffer> wy_scales;      // heads * (PrefillSlabMax/64) * 8
    // MoE wave scratch (up to PrefillMaxSlots = 4096 slots, hidden <= 1024)
    id<MTLBuffer> sh_h;           // 512 * 1024 * 2
    id<MTLBuffer> sh_sum;         // 512 * 16 * 4
    id<MTLBuffer> moe_x_h;        // 4096 * width * 2 (contiguous gathered X_h per wave)
    id<MTLBuffer> moe_x_sum;      // 4096 * (width/64) * 4 (contiguous gathered X_sum per wave)
    id<MTLBuffer> moe_h;          // 4096 * 1024 * 2
    id<MTLBuffer> moe_h_sum;      // 4096 * 16 * 4
    id<MTLBuffer> moe_out;        // 4096 * width * 4
    id<MTLBuffer> moe_ranked;     // lazy P * k * width * 2 for deterministic multi-group rank combine
    id<MTLBuffer> moe_table;      // 256 * 3 * 8
    id<MTLBuffer> moe_tiles;      // dynamic total tiles * 16
    id<MTLBuffer> moe_sorted_tok; // dynamic total slots * 4
    id<MTLBuffer> moe_sorted_wt;  // dynamic total slots * 4
    id<MTLBuffer> moe_tok_slots;  // P * 8 * 4
    id<MTLBuffer> invalid_flag;   // 4 bytes
    id<MTLBuffer> mrope_pos;      // P * 3 * 4 bytes (lazy multimodal 3D MRoPE)
    id<MTLBuffer> qsa_blk_mrope;  // blocks * 3 * 4 bytes (lazy multimodal QSA)
    id<MTLCommandBuffer> pending_moe_cmd;    // Async layer-end MoE command buffer (drained before reuse/finish)
    id<MTLCommandBuffer> pending_shared_cmd; // Async overlapped shared-expert CB (runs while CPU sorts routing!)
    // Cached pipelines
    id<MTLComputePipelineState> pso_broadcast_4stream;
    id<MTLComputePipelineState> pso_f32_to_half_sum;
    id<MTLComputePipelineState> pso_f32_to_half_bulk;
    id<MTLComputePipelineState> pso_moe_gather_x;
    id<MTLComputePipelineState> pso_u4_nax;
    id<MTLComputePipelineState> pso_u4_nax_128x64;
    id<MTLComputePipelineState> pso_u4_nax_16x32;
    id<MTLComputePipelineState> pso_u4_nax_multi_128x64;
    id<MTLComputePipelineState> pso_u4_nax_multi_64x64;
    id<MTLComputePipelineState> pso_u4_small_n;
    id<MTLComputePipelineState> pso_q8_nax;
    id<MTLComputePipelineState> pso_q8_nax_128x64;
    id<MTLComputePipelineState> pso_q8_nax_16x32;
    id<MTLComputePipelineState> pso_q8_nax_multi_128x64;
    id<MTLComputePipelineState> pso_q8_nax_multi_64x64;
    id<MTLComputePipelineState> pso_q8_small_n;
    id<MTLComputePipelineState> pso_dense_gemm;
    id<MTLComputePipelineState> pso_hc_norm_2048;
    id<MTLComputePipelineState> pso_hc_mix;
    id<MTLComputePipelineState> pso_hc_up_mix_u4;
    id<MTLComputePipelineState> pso_hc_up_mix_q8;
    id<MTLComputePipelineState> pso_ple_gate_norm;
    id<MTLComputePipelineState> pso_ple_conv_add;
    id<MTLComputePipelineState> pso_delta_conv;
    id<MTLComputePipelineState> pso_delta_conv_par;
    id<MTLComputePipelineState> pso_delta_conv_commit_v;
    id<MTLComputePipelineState> pso_delta_prepare;
    id<MTLComputePipelineState> pso_delta_update;
    id<MTLComputePipelineState> pso_delta_wy_prep;
    id<MTLComputePipelineState> pso_delta_wy_recur;
    id<MTLComputePipelineState> pso_delta_gate;
    id<MTLComputePipelineState> pso_delta_gate_h;
    id<MTLComputePipelineState> pso_gqa_prepare;
    id<MTLComputePipelineState> pso_gqa_prepare_mrope;
    id<MTLComputePipelineState> pso_kv_int8_to_half;
    id<MTLComputePipelineState> pso_gqa_flash_nax;
    id<MTLComputePipelineState> pso_qsa_prepare_qk;
    id<MTLComputePipelineState> pso_qsa_prepare_qk_mrope;
    id<MTLComputePipelineState> pso_qsa_pool_blocks;
    id<MTLComputePipelineState> pso_qsa_pool_blocks_mrope;
    id<MTLComputePipelineState> pso_qsa_score_blocks;
    id<MTLComputePipelineState> pso_qsa_score_nax;
    id<MTLComputePipelineState> pso_qsa_score_nax_128;
    id<MTLComputePipelineState> pso_qsa_topk_blocks;
    id<MTLComputePipelineState> pso_qsa_topk_fast;
    id<MTLComputePipelineState> pso_gqa_qsa_sparse_attn;
    id<MTLComputePipelineState> pso_gqa_qsa_sparse_kv;
    id<MTLComputePipelineState> pso_gqa_qsa_sparse_nax;
    id<MTLComputePipelineState> pso_qsa_union_blocks;
    id<MTLComputePipelineState> pso_gqa_qsa_union_nax;
    id<MTLComputePipelineState> pso_router_select_256;
    id<MTLComputePipelineState> pso_moe_gate_up_u4;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_32;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_16;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_g32;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_g32_32;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_g32_16;
    id<MTLComputePipelineState> pso_moe_down_u4;
    id<MTLComputePipelineState> pso_moe_down_u4_32;
    id<MTLComputePipelineState> pso_moe_down_u4_16;
    id<MTLComputePipelineState> pso_moe_down_u4_g32;
    id<MTLComputePipelineState> pso_moe_down_u4_g32_32;
    id<MTLComputePipelineState> pso_moe_down_u4_g32_16;
    id<MTLComputePipelineState> pso_moe_down_u5;
    id<MTLComputePipelineState> pso_moe_down_u5_32;
    id<MTLComputePipelineState> pso_moe_down_u5_16;
    id<MTLComputePipelineState> pso_shared_gate_up_u4;
    id<MTLComputePipelineState> pso_shared_gate_up_q8;
    id<MTLComputePipelineState> pso_scale_init;
    id<MTLComputePipelineState> pso_moe_wave_add;
    id<MTLComputePipelineState> pso_moe_rank_store;
    id<MTLComputePipelineState> pso_moe_rank_combine;
    id<MTLComputePipelineState> pso_accum_inject;
    bool psos_ready;
}
@end

@implementation EmlxPrefillArena
@end

static id<MTLComputePipelineState> prefill_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso && err) {
        fprintf(stderr, "Metal prefill PSO error (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static bool prefill_ensure_psos(EmlxLinear *linear, EmlxPrefillArena *a) {
    if (a->psos_ready) return true;
    id<MTLDevice> dev = linear->queue.device;
    id<MTLLibrary> safe = linear->library;
    id<MTLLibrary> fast = linear->nax_library ?: safe;
    a->pso_broadcast_4stream = prefill_pso(dev, safe, @"prefill_broadcast_4stream");
    a->pso_f32_to_half_sum   = prefill_pso(dev, safe, @"prefill_f32_to_half_sum");
    a->pso_f32_to_half_bulk  = prefill_pso(dev, safe, @"prefill_f32_to_half_bulk");
    a->pso_moe_gather_x      = prefill_pso(dev, safe, @"prefill_moe_gather_x");
    a->pso_u4_nax            = prefill_pso(dev, fast, @"prefill_u4_nax");
    a->pso_u4_nax_128x64     = prefill_pso(dev, fast, @"prefill_u4_nax_128x64");
    a->pso_u4_nax_16x32      = prefill_pso(dev, fast, @"prefill_u4_nax_16x32");
    a->pso_u4_nax_multi_128x64 = prefill_pso(dev, fast, @"prefill_u4_nax_multi_128x64");
    a->pso_u4_nax_multi_64x64  = prefill_pso(dev, fast, @"prefill_u4_nax_multi_64x64");
    a->pso_u4_small_n        = prefill_pso(dev, safe, @"prefill_u4_small_n");
    a->pso_q8_nax            = prefill_pso(dev, fast, @"prefill_q8_nax");
    a->pso_q8_nax_128x64     = prefill_pso(dev, fast, @"prefill_q8_nax_128x64");
    a->pso_q8_nax_16x32      = prefill_pso(dev, fast, @"prefill_q8_nax_16x32");
    a->pso_q8_nax_multi_128x64 = prefill_pso(dev, fast, @"prefill_q8_nax_multi_128x64");
    a->pso_q8_nax_multi_64x64  = prefill_pso(dev, fast, @"prefill_q8_nax_multi_64x64");
    a->pso_q8_small_n        = prefill_pso(dev, safe, @"prefill_q8_small_n");
    a->pso_dense_gemm        = prefill_pso(dev, safe, @"prefill_dense_gemm");
    a->pso_hc_norm_2048      = prefill_pso(dev, safe, @"prefill_hc_norm_2048");
    a->pso_hc_mix            = prefill_pso(dev, safe, @"prefill_hc_mix");
    a->pso_hc_up_mix_u4      = prefill_pso(dev, fast, @"prefill_hc_up_mix_u4");
    a->pso_hc_up_mix_q8      = prefill_pso(dev, fast, @"prefill_hc_up_mix_q8");
    a->pso_ple_gate_norm     = prefill_pso(dev, safe, @"prefill_ple_gate_norm");
    a->pso_ple_conv_add      = prefill_pso(dev, safe, @"prefill_ple_conv_add");
    a->pso_delta_conv        = prefill_pso(dev, safe, @"prefill_delta_conv");
    a->pso_delta_conv_par    = prefill_pso(dev, safe, @"prefill_delta_conv_par");
    a->pso_delta_conv_commit_v = prefill_pso(dev, safe, @"prefill_delta_conv_commit_v");
    a->pso_delta_prepare     = prefill_pso(dev, safe, @"prefill_delta_prepare");
    a->pso_delta_update      = prefill_pso(dev, safe, @"prefill_delta_update");
    a->pso_delta_wy_prep     = prefill_pso(dev, fast, @"prefill_delta_wy_prep");
    a->pso_delta_wy_recur    = prefill_pso(dev, fast, @"prefill_delta_wy_recur");
    a->pso_delta_gate        = prefill_pso(dev, safe, @"prefill_delta_gate");
    a->pso_delta_gate_h      = prefill_pso(dev, safe, @"prefill_delta_gate_h");
    a->pso_gqa_prepare       = prefill_pso(dev, safe, @"prefill_gqa_prepare");
    a->pso_gqa_prepare_mrope = prefill_pso(dev, safe, @"prefill_gqa_prepare_mrope");
    a->pso_kv_int8_to_half   = prefill_pso(dev, safe, @"prefill_kv_int8_to_half");
    a->pso_gqa_flash_nax     = prefill_pso(dev, fast, @"prefill_gqa_flash_nax");
    a->pso_qsa_prepare_qk    = prefill_pso(dev, safe, @"qsa_prepare_qk");
    a->pso_qsa_prepare_qk_mrope = prefill_pso(dev, safe, @"qsa_prepare_qk_mrope");
    a->pso_qsa_pool_blocks   = prefill_pso(dev, safe, @"qsa_pool_blocks");
    a->pso_qsa_pool_blocks_mrope = prefill_pso(dev, safe, @"qsa_pool_blocks_mrope");
    a->pso_qsa_score_blocks  = prefill_pso(dev, safe, @"qsa_score_blocks");
    a->pso_qsa_score_nax     = prefill_pso(dev, fast, @"prefill_qsa_score_nax");
    a->pso_qsa_score_nax_128 = prefill_pso(dev, fast, @"prefill_qsa_score_nax_128");
    a->pso_qsa_topk_blocks   = prefill_pso(dev, safe, @"qsa_topk_blocks");
    a->pso_qsa_topk_fast     = prefill_pso(dev, safe, @"prefill_qsa_topk_fast");
    a->pso_gqa_qsa_sparse_attn = prefill_pso(dev, safe, @"gqa_qsa_sparse_attn");
    a->pso_gqa_qsa_sparse_kv   = prefill_pso(dev, safe, @"gqa_qsa_sparse_kv");
    a->pso_gqa_qsa_sparse_nax  = prefill_pso(dev, fast, @"prefill_gqa_qsa_sparse_nax");
    a->pso_qsa_union_blocks    = prefill_pso(dev, fast, @"prefill_qsa_union_blocks");
    a->pso_gqa_qsa_union_nax   = prefill_pso(dev, fast, @"prefill_gqa_qsa_union_nax");
    a->pso_router_select_256 = prefill_pso(dev, safe, @"prefill_router_select_256");
    a->pso_moe_gate_up_u4        = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4");
    a->pso_moe_gate_up_u4_32     = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_32");
    a->pso_moe_gate_up_u4_16     = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_16");
    a->pso_moe_gate_up_u4_g32    = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_g32");
    a->pso_moe_gate_up_u4_g32_32 = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_g32_32");
    a->pso_moe_gate_up_u4_g32_16 = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_g32_16");
    a->pso_moe_down_u4           = prefill_pso(dev, fast, @"prefill_moe_down_u4");
    a->pso_moe_down_u4_32        = prefill_pso(dev, fast, @"prefill_moe_down_u4_32");
    a->pso_moe_down_u4_16        = prefill_pso(dev, fast, @"prefill_moe_down_u4_16");
    a->pso_moe_down_u4_g32       = prefill_pso(dev, fast, @"prefill_moe_down_u4_g32");
    a->pso_moe_down_u4_g32_32    = prefill_pso(dev, fast, @"prefill_moe_down_u4_g32_32");
    a->pso_moe_down_u4_g32_16    = prefill_pso(dev, fast, @"prefill_moe_down_u4_g32_16");
    a->pso_moe_down_u5           = prefill_pso(dev, fast, @"prefill_moe_down_u5");
    a->pso_moe_down_u5_32        = prefill_pso(dev, fast, @"prefill_moe_down_u5_32");
    a->pso_moe_down_u5_16        = prefill_pso(dev, fast, @"prefill_moe_down_u5_16");
    a->pso_shared_gate_up_u4  = prefill_pso(dev, fast, @"prefill_shared_gate_up_u4");
    a->pso_shared_gate_up_q8  = prefill_pso(dev, fast, @"prefill_shared_gate_up_q8");
    a->pso_scale_init         = prefill_pso(dev, safe, @"prefill_scale_init");
    a->pso_moe_wave_add       = prefill_pso(dev, safe, @"prefill_moe_wave_add");
    a->pso_moe_rank_store     = prefill_pso(dev, safe, @"prefill_moe_rank_store");
    a->pso_moe_rank_combine   = prefill_pso(dev, safe, @"prefill_moe_rank_combine");
    a->pso_accum_inject       = prefill_pso(dev, safe, @"prefill_accum_inject");
    a->psos_ready = (a->pso_broadcast_4stream && a->pso_f32_to_half_sum && a->pso_f32_to_half_bulk && a->pso_moe_gather_x &&
                     a->pso_u4_nax && a->pso_q8_nax && a->pso_dense_gemm &&
                     a->pso_hc_norm_2048 && a->pso_hc_mix && a->pso_ple_gate_norm && a->pso_ple_conv_add &&
                     a->pso_delta_conv && a->pso_delta_prepare && a->pso_delta_update && a->pso_delta_gate &&
                     a->pso_gqa_prepare && a->pso_gqa_prepare_mrope && a->pso_gqa_flash_nax && a->pso_router_select_256 &&
                     a->pso_qsa_prepare_qk && a->pso_qsa_prepare_qk_mrope &&
                     a->pso_qsa_pool_blocks && a->pso_qsa_pool_blocks_mrope &&
                     a->pso_qsa_score_blocks && a->pso_qsa_topk_blocks && a->pso_gqa_qsa_sparse_attn &&
                     a->pso_moe_gate_up_u4 && a->pso_moe_gate_up_u4_g32 &&
                     a->pso_moe_down_u4 && a->pso_moe_down_u4_g32 && a->pso_moe_down_u5 &&
                     a->pso_shared_gate_up_u4 && a->pso_shared_gate_up_q8 &&
                     a->pso_scale_init && a->pso_moe_wave_add && a->pso_accum_inject);
    return a->psos_ready;
}

static id<MTLBuffer> prefill_alloc(id<MTLDevice> dev, id<MTLBuffer> cur, size_t bytes, MTLResourceOptions opts) {
    if (bytes < 256) bytes = 256;
    if (cur && cur.length >= bytes) return cur;
    return [dev newBufferWithLength:bytes options:opts];
}

static bool prefill_ensure_arena(EmlxLinear *linear, size_t P, size_t width, char *error, size_t capacity) {
    EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
    if (!a) {
        a = [EmlxPrefillArena new];
        linear->prefill_arena = a;
    }
    a->linear = linear;
    if (!prefill_ensure_psos(linear, a)) {
        report(error, capacity, @"Metal 4.1 NAX prefill pipelines unavailable");
        return false;
    }
    id<MTLDevice> dev = linear->queue.device;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    MTLResourceOptions shared = MTLResourceStorageModeShared;

    // Grow per-P buffers
    if (P > a->cap_p || width != a->width) {
        a->res_all       = prefill_alloc(dev, a->res_all,       P * 4 * width * sizeof(float), priv);
        a->emb_1s        = prefill_alloc(dev, a->emb_1s,        P * width * sizeof(float),     shared);
        a->accum         = prefill_alloc(dev, a->accum,         P * width * sizeof(float),     priv);
        a->x_mlp_h_all   = prefill_alloc(dev, a->x_mlp_h_all,   P * width * sizeof(uint16_t),  priv);
        a->x_mlp_sum_all = prefill_alloc(dev, a->x_mlp_sum_all, P * (width / 64) * sizeof(float), priv);
        a->inj_all       = prefill_alloc(dev, a->inj_all,       P * 4 * sizeof(float),         priv);
        a->sh_scale_all  = prefill_alloc(dev, a->sh_scale_all,  P * sizeof(float),             priv);
        a->top_ids_all   = prefill_alloc(dev, a->top_ids_all,   P * 8 * sizeof(uint32_t),      shared);
        a->top_wts_all   = prefill_alloc(dev, a->top_wts_all,   P * 8 * sizeof(float),         shared);
        a->moe_tok_slots = prefill_alloc(dev, a->moe_tok_slots, P * 8 * sizeof(uint32_t),      shared);
        if (!a->res_all || !a->emb_1s || !a->accum || !a->x_mlp_h_all || !a->x_mlp_sum_all ||
            !a->inj_all || !a->sh_scale_all || !a->top_ids_all || !a->top_wts_all || !a->moe_tok_slots) {
            report(error, capacity, @"Could not allocate Metal prefill per-token arena buffers");
            return false;
        }
        a->cap_p = P;
    }
    // Allocate per-slab buffers lazily up to MIN(P, PrefillSlabMax) (multiple of 64)
    size_t want_slab = ((MIN(MAX(P, (size_t)64u), (size_t)PrefillSlabMax) + 63u) / 64u) * 64u;
    if (want_slab > PrefillSlabMax) want_slab = PrefillSlabMax;
    if (!a->hc_norm || width != a->width || want_slab > a->slab_cap) {
        size_t S = MAX(want_slab, a->slab_cap);
        if (width != a->width) S = want_slab;
        size_t ch = 4 * width;
        a->hc_norm        = prefill_alloc(dev, a->hc_norm,        S * ch * sizeof(float),        priv);
        a->hc_h           = prefill_alloc(dev, a->hc_h,           S * ch * sizeof(uint16_t),     priv);
        a->hc_sum         = prefill_alloc(dev, a->hc_sum,         S * (ch / 64) * sizeof(float), priv);
        a->hc_down_out    = prefill_alloc(dev, a->hc_down_out,    S * 512 * sizeof(float),       priv);
        a->hc_down_h      = prefill_alloc(dev, a->hc_down_h,      S * 512 * sizeof(uint16_t),    priv);
        a->hc_down_sum    = prefill_alloc(dev, a->hc_down_sum,    S * 8 * sizeof(float),         priv);
        a->hc_up_out      = prefill_alloc(dev, a->hc_up_out,      S * ch * sizeof(float),        priv);
        a->hc_inj_tmp     = prefill_alloc(dev, a->hc_inj_tmp,     S * 4 * sizeof(float),         shared);
        a->x_slab         = prefill_alloc(dev, a->x_slab,         S * width * sizeof(float),     shared);
        a->x_slab_h       = prefill_alloc(dev, a->x_slab_h,       S * width * sizeof(uint16_t),  priv);
        a->x_slab_sum     = prefill_alloc(dev, a->x_slab_sum,     S * (width / 64) * sizeof(float), priv);
        a->qkv            = prefill_alloc(dev, a->qkv,            S * (width==2560?12288:8192) * sizeof(float),      priv);
        a->z_or_k         = prefill_alloc(dev, a->z_or_k,         S * (width==2560?6144:4096) * sizeof(float),      priv);
        a->b_or_v         = prefill_alloc(dev, a->b_or_v,         S * 1024 * sizeof(float),      priv);
        a->a_buf          = prefill_alloc(dev, a->a_buf,          S * 128 * sizeof(float),       priv);
        a->attn_out       = prefill_alloc(dev, a->attn_out,       S * (width==2560?6144:4096) * sizeof(float),      priv);
        a->attn_out_h     = prefill_alloc(dev, a->attn_out_h,     S * (width==2560?6144:4096) * sizeof(uint16_t),   priv);
        a->attn_out_sum   = prefill_alloc(dev, a->attn_out_sum,   S * (width==2560?96:64) * sizeof(float),        priv);
        a->y_slab         = prefill_alloc(dev, a->y_slab,         S * width * sizeof(float),     priv);
        a->router_logits  = prefill_alloc(dev, a->router_logits,  S * (width==2560?512:256) * sizeof(float),       priv);
        a->ple_embeds     = prefill_alloc(dev, a->ple_embeds,     S * 256 * sizeof(float),       shared);
        a->ple_embeds_h   = prefill_alloc(dev, a->ple_embeds_h,   S * 256 * sizeof(uint16_t),    priv);
        a->ple_embeds_sum = prefill_alloc(dev, a->ple_embeds_sum, S * 4 * sizeof(float),         priv);
        a->ple_key        = prefill_alloc(dev, a->ple_key,        S * ch * sizeof(float),        priv);
        a->ple_val        = prefill_alloc(dev, a->ple_val,        S * width * sizeof(float),     priv);
        a->sh_h           = prefill_alloc(dev, a->sh_h,           S * 1024 * sizeof(uint16_t),   priv);
        a->sh_sum         = prefill_alloc(dev, a->sh_sum,         S * 16 * sizeof(float),        priv);
        if (!a->moe_out || width != a->width) {
            size_t init_slots = 4096u;
            a->moe_x_h        = prefill_alloc(dev, a->moe_x_h,        init_slots * width * sizeof(uint16_t), priv);
            a->moe_x_sum      = prefill_alloc(dev, a->moe_x_sum,      init_slots * (width / 64u) * sizeof(float), priv);
            a->moe_h          = prefill_alloc(dev, a->moe_h,          init_slots * 1024 * sizeof(uint16_t), priv);
            a->moe_h_sum      = prefill_alloc(dev, a->moe_h_sum,      init_slots * 16 * sizeof(float), priv);
            a->moe_out        = prefill_alloc(dev, a->moe_out,        init_slots * width * sizeof(uint16_t), priv);
            a->moe_table      = prefill_alloc(dev, a->moe_table,      256 * 3 * sizeof(uint64_t),    shared);
            a->moe_tiles      = prefill_alloc(dev, a->moe_tiles,      init_slots * sizeof(PrefillMoeTile), shared);
            a->moe_sorted_tok = prefill_alloc(dev, a->moe_sorted_tok, init_slots * sizeof(uint32_t), shared);
            a->moe_sorted_wt  = prefill_alloc(dev, a->moe_sorted_wt,  init_slots * sizeof(float), shared);
            a->invalid_flag   = prefill_alloc(dev, a->invalid_flag,   256,                           shared);
        }
        if (!a->hc_norm || !a->hc_h || !a->hc_sum || !a->hc_down_out || !a->hc_down_h || !a->hc_down_sum ||
            !a->hc_up_out || !a->hc_inj_tmp || !a->x_slab || !a->x_slab_h || !a->x_slab_sum || !a->qkv ||
            !a->z_or_k || !a->b_or_v || !a->a_buf || !a->attn_out || !a->attn_out_h || !a->attn_out_sum ||
            !a->y_slab || !a->router_logits || !a->ple_embeds || !a->ple_embeds_h || !a->ple_embeds_sum ||
            !a->ple_key || !a->ple_val || !a->sh_h || !a->sh_sum || !a->moe_x_h || !a->moe_x_sum ||
            !a->moe_h || !a->moe_h_sum || !a->moe_out || !a->moe_table || !a->moe_tiles ||
            !a->moe_sorted_tok || !a->moe_sorted_wt || !a->invalid_flag) {
            report(error, capacity, @"Could not allocate Metal prefill arena buffers");
            return false;
        }
        a->slab_cap = S;
        a->width = width;
    }
    return true;
}

static bool prefill_drain_pending_moe(EmlxLinear *linear, EmlxPrefillArena *a, char *error, size_t capacity) {
    if (a && a->pending_shared_cmd) {
        id<MTLCommandBuffer> scmd = a->pending_shared_cmd;
        a->pending_shared_cmd = nil;
        if (scmd.status != MTLCommandBufferStatusCompleted) {
            [scmd waitUntilCompleted];
            linear->waits += 1;
        }
        if (scmd.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, scmd.error.localizedDescription ?: @"Prefill shared expert execution failed");
            return false;
        }
    }
    if (!a || !a->pending_moe_cmd) return true;
    id<MTLCommandBuffer> pcmd = a->pending_moe_cmd;
    a->pending_moe_cmd = nil;
    [pcmd waitUntilCompleted];
    linear->waits += 1;
    if (pcmd.status != MTLCommandBufferStatusCompleted) {
        report(error, capacity, pcmd.error.localizedDescription ?: @"Prefill MoE execution failed");
        return false;
    }
    return true;
}

typedef struct {
    uint32_t m, cols, write_back, pad;
    float silu_scale;
} PrefillCastParams;

static void prefill_encode_f32_to_half_sum(id<MTLComputeCommandEncoder> enc, EmlxPrefillArena *a,
                                           id<MTLBuffer> x, size_t x_off,
                                           id<MTLBuffer> x_h, size_t x_h_off,
                                           id<MTLBuffer> x_sum, size_t x_sum_off,
                                           uint32_t m, uint32_t cols, float silu_scale, uint32_t write_back) {
    PrefillCastParams cp = {m, cols, write_back, 0u, silu_scale};
    [enc setComputePipelineState:a->pso_f32_to_half_sum];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:x_h offset:x_h_off atIndex:1];
    [enc setBuffer:x_sum offset:x_sum_off atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(cols / 64u, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline bool prefill_proj_uses_half(const Projection *proj) {
    Layout s = proj->layout;
    if (s.quant_fmt != 0u) return true;
    return (s.bits == 4u || s.bits == 8u) && s.group == 64u && s.format == 2u && (s.cols % 64u) == 0u;
}

static bool prefill_encode_proj(id<MTLComputeCommandEncoder> enc, EmlxPrefillArena *a,
                                const Projection *proj,
                                id<MTLBuffer> x_f32, size_t x_f32_off,
                                id<MTLBuffer> x_h, size_t x_h_off,
                                id<MTLBuffer> x_sum, size_t x_sum_off,
                                id<MTLBuffer> y, size_t y_off,
                                uint32_t m, char *error, size_t capacity) {
    if (!proj->packed) {
        report(error, capacity, @"Prefill projection requires resident packed buffer");
        return false;
    }
    id<MTLBuffer> wbuf = (__bridge id<MTLBuffer>)proj->packed;
    size_t base = proj->packed_offset;
    Layout s = proj->layout;
    if (s.quant_fmt != 0u) {
        if (!a->linear) {
            report(error, capacity, @"Prefill arena missing linear context");
            return false;
        }
        uint32_t qfmt = s.quant_fmt - 1u;
        size_t need = quant_work_bytes_needed(m, (uint32_t)proj->rows, s.cols);
        id<MTLBuffer> work = quant_ensure_scratch(a->linear, need);
        if (!encode_quant_matmul(a->linear, enc, qfmt, 1u, 0u,
                                 x_h, x_h_off, wbuf, base, y, y_off,
                                 s.cols, (uint32_t)proj->rows, m, s.tensor_scale,
                                 work, 0, work ? work.length : 0, 0u)) {
            report(error, capacity, @"Quantized Qwen4 prefill projection failed");
            return false;
        }
        return true;
    }
    Slice sl = {0};
    if (!packed_regions(proj->rows * s.weight_stride, proj->rows * s.param_stride, wbuf.length - base, &sl)) {
        report(error, capacity, @"Prefill packed buffer layout mismatch");
        return false;
    }
    size_t w_off = base + sl.weights;
    size_t sc_off = base + sl.scales;
    size_t bi_off = base + sl.biases;
    PrefillGemmParams p = {m, (uint32_t)proj->rows, s.cols, s.format};

    if (s.bits == 4 && s.group == 64 && s.format == 2 && (s.cols % 64u) == 0) {
        if (proj->rows <= 8 && (s.cols % 128u) == 0 && a->pso_u4_small_n != nil) {
            [enc setComputePipelineState:a->pso_u4_small_n];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:wbuf offset:w_off atIndex:1];
            [enc setBuffer:wbuf offset:sc_off atIndex:2];
            [enc setBuffer:wbuf offset:bi_off atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, (m + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        if (proj->rows <= 32 && m >= 16u && a->pso_u4_nax_16x32 != nil) {
            [enc setComputePipelineState:a->pso_u4_nax_16x32];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wbuf offset:w_off atIndex:2];
            [enc setBuffer:wbuf offset:sc_off atIndex:3];
            [enc setBuffer:wbuf offset:bi_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 31u) / 32u, (m + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return true;
        }
        size_t tgs_128 = ((proj->rows + 63u) / 64u) * ((size_t)(m + 127u) / 128u);
        if (m >= 128u && proj->rows >= 64u && tgs_128 >= 80u && a->pso_u4_nax_128x64 != nil) {
            [enc setComputePipelineState:a->pso_u4_nax_128x64];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wbuf offset:w_off atIndex:2];
            [enc setBuffer:wbuf offset:sc_off atIndex:3];
            [enc setBuffer:wbuf offset:bi_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        [enc setComputePipelineState:a->pso_u4_nax];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
        [enc setBuffer:wbuf offset:w_off atIndex:2];
        [enc setBuffer:wbuf offset:sc_off atIndex:3];
        [enc setBuffer:wbuf offset:bi_off atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (s.bits == 8 && s.group == 64 && s.format == 2 && (s.cols % 64u) == 0) {
        if (proj->rows <= 8 && (s.cols % 128u) == 0 && a->pso_q8_small_n != nil) {
            [enc setComputePipelineState:a->pso_q8_small_n];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:wbuf offset:w_off atIndex:1];
            [enc setBuffer:wbuf offset:sc_off atIndex:2];
            [enc setBuffer:wbuf offset:bi_off atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, (m + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        if (proj->rows <= 32 && m >= 16u && a->pso_q8_nax_16x32 != nil) {
            [enc setComputePipelineState:a->pso_q8_nax_16x32];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wbuf offset:w_off atIndex:2];
            [enc setBuffer:wbuf offset:sc_off atIndex:3];
            [enc setBuffer:wbuf offset:bi_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 31u) / 32u, (m + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return true;
        }
        size_t tgs_128 = ((proj->rows + 63u) / 64u) * ((size_t)(m + 127u) / 128u);
        if (m >= 128u && proj->rows >= 64u && tgs_128 >= 80u && a->pso_q8_nax_128x64 != nil) {
            [enc setComputePipelineState:a->pso_q8_nax_128x64];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wbuf offset:w_off atIndex:2];
            [enc setBuffer:wbuf offset:sc_off atIndex:3];
            [enc setBuffer:wbuf offset:bi_off atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        [enc setComputePipelineState:a->pso_q8_nax];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
        [enc setBuffer:wbuf offset:w_off atIndex:2];
        [enc setBuffer:wbuf offset:sc_off atIndex:3];
        [enc setBuffer:wbuf offset:bi_off atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (s.bits == 0) {
        [enc setComputePipelineState:a->pso_dense_gemm];
        [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
        [enc setBuffer:wbuf offset:w_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(proj->rows, m, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }
    if (a->linear && x_f32 && x_f32 != x_h) {
        // Generic affine fallback for mixed-bit checkpoints (e.g. 4-bit/g32 or 6-bit/g64).
        Layout af = s;
        af.lane_tile = (uint32_t)proj->rows;
        id<MTLComputePipelineState> pso = a->linear->pipelines[Affine];
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
        [enc setBuffer:wbuf offset:w_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&af length:sizeof(af) atIndex:3];
        [enc setBuffer:wbuf offset:sc_off atIndex:4];
        [enc setBuffer:wbuf offset:bi_off atIndex:5];
        size_t threads = (proj->rows > 512 && pso.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake(proj->rows * SimdWidth, m, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }
    report(error, capacity, @"Unsupported quantization layout for batched NAX prefill");
    return false;
}

static bool prefill_try_encode_multi(id<MTLComputeCommandEncoder> enc, EmlxPrefillArena *a,
                                     const Projection *projs,
                                     id<MTLBuffer> __strong *y_bufs, const size_t *y_offs,
                                     uint32_t n,
                                     id<MTLBuffer> x_h, size_t x_h_off,
                                     uint32_t m) {
    if (n < 2u || n > 4u || m == 0u) return false;
    if (!a->linear || a->linear->queue.device.argumentBuffersSupport != MTLArgumentBuffersTier2) return false;
    Layout s0 = projs[0].layout;
    if (s0.quant_fmt != 0u || (s0.bits != 4u && s0.bits != 8u) ||
        s0.group != 64u || s0.format != 2u || (s0.cols % 64u) != 0u) return false;
    bool is_q8 = (s0.bits == 8u);
    id<MTLComputePipelineState> pso128 = is_q8 ? a->pso_q8_nax_multi_128x64 : a->pso_u4_nax_multi_128x64;
    id<MTLComputePipelineState> pso64  = is_q8 ? a->pso_q8_nax_multi_64x64  : a->pso_u4_nax_multi_64x64;
    if (!pso64) return false;

    PrefillMultiGemmParams mp = {0};
    mp.m = m;
    mp.cols = s0.cols;
    mp.num_targets = n;
    uint32_t tile_cur = 0u;
    id<MTLBuffer> wbufs[4] = {nil, nil, nil, nil};
    for (uint32_t i = 0u; i < n; ++i) {
        if (!projs[i].packed || !y_bufs[i]) return false;
        Layout s = projs[i].layout;
        if (s.quant_fmt != 0u || s.bits != s0.bits || s.group != 64u ||
            s.format != 2u || s.cols != s0.cols || projs[i].rows == 0u) return false;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)projs[i].packed;
        size_t base = projs[i].packed_offset;
        Slice sl = {0};
        if (!packed_regions(projs[i].rows * s.weight_stride,
                            projs[i].rows * s.param_stride,
                            wb.length - base, &sl)) return false;
        uint64_t gaddr = wb.gpuAddress + (uint64_t)base;
        uint32_t n_tiles = (uint32_t)((projs[i].rows + 63u) / 64u);
        mp.targets[i].w_addr     = gaddr + (uint64_t)sl.weights;
        mp.targets[i].sc_addr    = gaddr + (uint64_t)sl.scales;
        mp.targets[i].bi_addr    = gaddr + (uint64_t)sl.biases;
        mp.targets[i].y_addr     = y_bufs[i].gpuAddress + (uint64_t)y_offs[i];
        mp.targets[i].rows       = (uint32_t)projs[i].rows;
        mp.targets[i].tile_start = tile_cur;
        mp.targets[i].tile_end   = tile_cur + n_tiles;
        mp.targets[i].pad        = 0u;
        wbufs[i] = wb;
        tile_cur += n_tiles;
    }
    mp.total_n_tiles = tile_cur;

    for (uint32_t i = 0u; i < n; ++i) {
        bool dup_w = false;
        for (uint32_t j = 0u; j < i; ++j) if (wbufs[j] == wbufs[i]) { dup_w = true; break; }
        if (!dup_w) [enc useResource:wbufs[i] usage:MTLResourceUsageRead];
        bool dup_y = false;
        for (uint32_t j = 0u; j < i; ++j) if (y_bufs[j] == y_bufs[i]) { dup_y = true; break; }
        if (!dup_y) [enc useResource:y_bufs[i] usage:MTLResourceUsageWrite];
    }

    size_t tgs_128 = (size_t)tile_cur * ((size_t)(m + 127u) / 128u);
    if (m >= 128u && tgs_128 >= 80u && pso128 != nil) {
        [enc setComputePipelineState:pso128];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBytes:&mp length:sizeof(mp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(tile_cur, (m + 127u) / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:pso64];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBytes:&mp length:sizeof(mp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(tile_cur, (m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

bool emlx_prefill_supported(void *handle) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!linear) return false;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a) {
            a = [EmlxPrefillArena new];
            linear->prefill_arena = a;
        }
        return prefill_ensure_psos(linear, a);
    }
}

float *emlx_prefill_begin_1s_map(void *handle, size_t P, size_t width,
                                 char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!P || (width != 2048 && width != 2560)) {
            report(error, capacity, @"Invalid prefill begin shape");
            return NULL;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) mtl4_drain_repair((EmlxMtl4State *)linear->mtl4);
        }
#endif
        if (!prefill_ensure_arena(linear, P, width, error, capacity)) return NULL;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!prefill_drain_pending_moe(linear, a, error, capacity)) return NULL;
        a->cur_p = P;
        a->needs_broadcast = true;
        return (float *)a->emb_1s.contents;
    }
}

bool emlx_prefill_begin(void *handle, const float *res_host, size_t P, size_t width,
                        char *error, size_t capacity) {
    float *dst = emlx_prefill_begin_1s_map(handle, P, width, error, capacity);
    if (!dst) return false;
    // Extract stream 0 (all 4 streams are identical at prefill entry) and broadcast on GPU!
    for (size_t i = 0; i < P; ++i) {
        memcpy(dst + i * width, res_host + i * 4 * width, width * sizeof(float));
    }
    return true;
}

#include "gyro_slab.inc"
bool emlx_prefill_layer_pre_moe(void *handle, const PrefillPreMoeDesc *desc,
                                uint32_t *out_top_ids, float *out_top_wts,
                                float *capture_dst, uint32_t capture_start, uint32_t capture_len,
                                char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p) { report(error, capacity, @"Prefill arena not initialized"); return false; }
        size_t P = a->cur_p;
        size_t width = a->width;
        size_t ch = 4 * width;

        if (width==2560 && (!desc->gyro || desc->gyro_layer>=48 || desc->top_k!=10 ||
            desc->experts!=512 || P>2048 || a->pso_hc_norm_2048.maxTotalThreadsPerThreadgroup<640)) {
            report(error,capacity,@"Unsupported Gyro slab geometry"); return false;
        }
        // Ensure KV or DeltaNet state buffer can hold the full [pos0 .. pos0 + P - 1] range ONCE.
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { report(error, capacity, @"Could not create prefill command buffer"); return false; }
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLComputeCommandEncoder> enc = nil;

        // Round GQA KV & QSA allocations once up to the power-of-2 covering the full
        // prompt + decode headroom (`kv_reserve_toks`) so multi-slab prompts never
        // reallocate/blit KV 5x and single-slab prompts never realloc on decode token #1.
        AttentionShape grow_shape = desc->shape;
        size_t need_toks = (size_t)desc->shape.pos + P;
        size_t target_toks = MAX(need_toks + 256u, (size_t)desc->kv_reserve_toks);
        id<MTLBuffer> old_mem = *desc->attn_state ? (__bridge id<MTLBuffer>)*desc->attn_state : nil;
        bool has_qsa = (desc->shape.conv == 0 && desc->qsa.block_topk > 0u && desc->qsa.compress_ratio > 0u &&
                        desc->qsa_raw_state != NULL && desc->qsa_block_state != NULL);
        id<MTLBuffer> old_qsa_raw = nil, qsa_raw_mem = nil;
        id<MTLBuffer> old_qsa_blk = nil, qsa_blk_mem = nil;
        id<MTLBuffer> old_ple_ring = nil, ple_ring = nil;
        id<MTLBuffer> mem = nil;

        #define PREFILL_PRE_MOE_CLEANUP() do { \
            if (blit) { [blit endEncoding]; blit = nil; } \
            if (enc) { [enc endEncoding]; enc = nil; } \
            if (a->pending_moe_cmd) { \
                id<MTLCommandBuffer> _pm = a->pending_moe_cmd; \
                a->pending_moe_cmd = nil; \
                if (_pm.status != MTLCommandBufferStatusCompleted) [_pm waitUntilCompleted]; \
            } \
            if (a->pending_shared_cmd) { \
                id<MTLCommandBuffer> _ps = a->pending_shared_cmd; \
                a->pending_shared_cmd = nil; \
                if (_ps.status != MTLCommandBufferStatusCompleted) [_ps waitUntilCompleted]; \
            } \
            if (mem && mem != old_mem) { prefill_pool_recycle(linear, mem); mem = nil; } \
            if (has_qsa && qsa_raw_mem && qsa_raw_mem != old_qsa_raw) { prefill_pool_recycle(linear, qsa_raw_mem); qsa_raw_mem = nil; } \
            if (has_qsa && qsa_blk_mem && qsa_blk_mem != old_qsa_blk) { prefill_pool_recycle(linear, qsa_blk_mem); qsa_blk_mem = nil; } \
            if (desc->ple && ple_ring && ple_ring != old_ple_ring) { prefill_pool_recycle(linear, ple_ring); ple_ring = nil; } \
        } while (0)

        if (desc->shape.conv == 0) {
            size_t need_bytes = need_toks * gqa_kv_token_bytes(desc->shape);
            if (!old_mem || old_mem.length < need_bytes) {
                size_t cap_toks = 256u;
                while (cap_toks < target_toks) cap_toks <<= 1;
                grow_shape.pos = (uint32_t)(cap_toks - 1u);
            } else {
                grow_shape.pos += (uint32_t)P - 1u;
            }
        } else {
            grow_shape.pos += (uint32_t)P - 1u;
        }
        mem = attention_memory_batched(linear, cmd, &blit, old_mem, grow_shape);
        if (!mem) {
            PREFILL_PRE_MOE_CLEANUP();
            report(error, capacity, @"Could not grow attention state for prefill");
            return false;
        }
        if (has_qsa) {
            size_t qd = desc->qsa.head_dim;
            size_t total_toks = (size_t)grow_shape.pos + 1u;
            size_t raw_need = total_toks * qd * sizeof(uint16_t);
            size_t blk_count = MAX(total_toks / (size_t)desc->qsa.compress_ratio, (size_t)1u);
            size_t blk_need = blk_count * qd * sizeof(uint16_t);
            old_qsa_raw = *desc->qsa_raw_state ? (__bridge id<MTLBuffer>)*desc->qsa_raw_state : nil;
            old_qsa_blk = *desc->qsa_block_state ? (__bridge id<MTLBuffer>)*desc->qsa_block_state : nil;
            qsa_raw_mem = qsa_grow_batched(linear, cmd, &blit, old_qsa_raw, raw_need, 256u * qd * sizeof(uint16_t));
            qsa_blk_mem = qsa_grow_batched(linear, cmd, &blit, old_qsa_blk, blk_need, 64u * qd * sizeof(uint16_t));
            if (!qsa_raw_mem || !qsa_blk_mem) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not grow QSA state for prefill");
                return false;
            }
        }
        if (desc->ple) {
            size_t ring_bytes = (size_t)desc->ple->ring_cap * ch * sizeof(float);
            old_ple_ring = *desc->ple->ring_state ? (__bridge id<MTLBuffer>)*desc->ple->ring_state : nil;
            if (old_ple_ring && old_ple_ring.length >= ring_bytes) {
                ple_ring = old_ple_ring;
            } else {
                ple_ring = pool_take(linear, ring_bytes);
                if (!ple_ring) {
                    PREFILL_PRE_MOE_CLEANUP();
                    report(error, capacity, @"Could not allocate PLE ring for prefill");
                    return false;
                }
                if (!blit) blit = [cmd blitCommandEncoder];
                [blit fillBuffer:ple_ring range:NSMakeRange(0, ring_bytes) value:0];
            }
            // Resize ple_embeds buffer if embed_dim > 256
            size_t emb_bytes = a->slab_cap * (size_t)desc->ple->embed_dim * sizeof(float);
            a->ple_embeds = prefill_alloc(linear->queue.device, a->ple_embeds, emb_bytes, MTLResourceStorageModeShared);
            a->ple_embeds_h = prefill_alloc(linear->queue.device, a->ple_embeds_h,
                                            a->slab_cap * (size_t)desc->ple->embed_dim * sizeof(uint16_t),
                                            MTLResourceStorageModePrivate);
            a->ple_embeds_sum = prefill_alloc(linear->queue.device, a->ple_embeds_sum,
                                              a->slab_cap * ((size_t)desc->ple->embed_dim / 64u + 1u) * sizeof(float),
                                              MTLResourceStorageModePrivate);
            if (!a->ple_embeds || !a->ple_embeds_h || !a->ple_embeds_sum) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate PLE scratch buffers for prefill");
                return false;
            }
        }
        if (blit) { [blit endEncoding]; blit = nil; }

        // Attention weights buffer (packed or tiny scratch copy)
        id<MTLBuffer> attn_w_buf = desc->attn_weights_buf ? (__bridge id<MTLBuffer>)desc->attn_weights_buf : nil;
        if (!attn_w_buf) {
            size_t wb = desc->attn_weight_count * sizeof(float);
            a->attn_w_tmp = prefill_alloc(linear->queue.device, a->attn_w_tmp, wb, MTLResourceStorageModeShared);
            if (!a->attn_w_tmp) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill attention weights buffer");
                return false;
            }
            memcpy(a->attn_w_tmp.contents, desc->attn_weights, wb);
            attn_w_buf = a->attn_w_tmp;
        }
        id<MTLBuffer> norm0 = (__bridge id<MTLBuffer>)desc->hc_norm_buf[0];
        id<MTLBuffer> norm1 = (__bridge id<MTLBuffer>)desc->hc_norm_buf[1];
        if (!norm0 || !norm1) {
            PREFILL_PRE_MOE_CLEANUP();
            report(error, capacity, @"Missing resident HC norm buffer");
            return false;
        }

        if (capture_dst && capture_len > 0) {
            a->capture_buf = prefill_alloc(linear->queue.device, a->capture_buf,
                                           (size_t)capture_len * width * sizeof(float),
                                           MTLResourceStorageModeShared);
            if (!a->capture_buf) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill capture buffer");
                return false;
            }
        }

        memset(a->invalid_flag.contents, 0, 256);
        enc = [cmd computeCommandEncoder];
        if (!enc) {
            PREFILL_PRE_MOE_CLEANUP();
            report(error, capacity, @"Could not create prefill compute encoder");
            return false;
        }

        if (a->needs_broadcast) {
            uint32_t bdims[2] = {(uint32_t)P, (uint32_t)(width / 4u)};
            [enc setComputePipelineState:a->pso_broadcast_4stream];
            [enc setBuffer:a->emb_1s offset:0 atIndex:0];
            [enc setBuffer:a->res_all offset:0 atIndex:1];
            [enc setBytes:bdims length:sizeof(bdims) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(width / 4u, 1, 1)];
            a->needs_broadcast = false;
        }

        uint32_t qsa_sub_chunk = (uint32_t)MIN(a->slab_cap, (size_t)2048u);
        uint32_t qsa_max_stride = 0u;
        if (has_qsa) {
            id<MTLDevice> dev = linear->queue.device;
            size_t qk_bytes = a->slab_cap * (size_t)(desc->qsa.n_heads + 1u) * (size_t)desc->qsa.head_dim * sizeof(float);
            a->qsa_qk   = prefill_alloc(dev, a->qsa_qk,   qk_bytes,      MTLResourceStorageModePrivate);
            a->qsa_qk_h = prefill_alloc(dev, a->qsa_qk_h, qk_bytes / 2u, MTLResourceStorageModePrivate);
            size_t max_blk_all = ((size_t)desc->shape.pos + P) / (size_t)desc->qsa.compress_ratio;
            if (max_blk_all > (size_t)desc->qsa.block_topk) {
                if (max_blk_all > 32768u && !desc->gyro) qsa_sub_chunk = 256u;
                else if (max_blk_all > 16384u) qsa_sub_chunk = 512u;
                else if (max_blk_all > 8192u) qsa_sub_chunk = 1024u;
                else qsa_sub_chunk = (uint32_t)MIN(a->slab_cap, (size_t)2048u);
                if (qsa_sub_chunk > (uint32_t)a->slab_cap) qsa_sub_chunk = (uint32_t)a->slab_cap;
                qsa_max_stride = (uint32_t)(((max_blk_all + 15u) / 16u) * 16u);
                a->qsa_scores = prefill_alloc(dev, a->qsa_scores,
                                              (size_t)qsa_sub_chunk * (size_t)qsa_max_stride * sizeof(float),
                                              MTLResourceStorageModePrivate);
                a->qsa_sel_blocks = prefill_alloc(dev, a->qsa_sel_blocks,
                                                  (size_t)qsa_sub_chunk * (size_t)desc->qsa.block_topk * sizeof(uint32_t),
                                                  MTLResourceStorageModePrivate);
                if (!a->qsa_qk || !a->qsa_qk_h || !a->qsa_scores || !a->qsa_sel_blocks) {
                    PREFILL_PRE_MOE_CLEANUP();
                    report(error, capacity, @"Could not allocate prefill QSA scratch buffers");
                    return false;
                }
            } else if (!a->qsa_qk || !a->qsa_qk_h) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill QSA qk scratch");
                return false;
            }
        }

        uint32_t qk_slot = desc->qk_slot ? *desc->qk_slot : 0u;
        // For GQA layers: when persistent KV is already FP16 (gate == 2), read/write `mem`
        // directly with zero transient kv_h allocation and zero f32->f16 prefix hydration!
        bool gqa_kv_fp16 = (desc->shape.conv == 0 && desc->shape.gate == 2u);
        id<MTLBuffer> kv_half_buf = gqa_kv_fp16 ? mem : nil;
        if (desc->shape.conv == 0) {
            id<MTLDevice> dev = linear->queue.device;
            size_t kv_stride = 2u * (size_t)desc->shape.nk * (size_t)desc->shape.dk;
            size_t qh_bytes = a->slab_cap * (size_t)desc->shape.heads * (size_t)desc->shape.dk * sizeof(uint16_t);
            a->q_h  = prefill_alloc(dev, a->q_h,  qh_bytes, MTLResourceStorageModePrivate);
            if (!a->q_h) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill GQA query buffer");
                return false;
            }
            if (!gqa_kv_fp16) {
                size_t total_kv_rows = (size_t)desc->shape.pos + P + 64u;
                a->kv_h = prefill_alloc(dev, a->kv_h, total_kv_rows * kv_stride * sizeof(uint16_t), MTLResourceStorageModePrivate);
                if (!a->kv_h) {
                    PREFILL_PRE_MOE_CLEANUP();
                    report(error, capacity, @"Could not allocate prefill GQA half KV buffer");
                    return false;
                }
                kv_half_buf = a->kv_h;
                if (desc->shape.pos > 0) {
                    if (desc->shape.gate >= 3u && a->pso_kv_int8_to_half) {
                        uint32_t dims[4] = {
                            desc->shape.pos,
                            desc->shape.nk,
                            desc->shape.dk,
                            (uint32_t)gqa_kv_token_bytes(desc->shape) | (desc->shape.gate==4u ? 0x80000000u : 0u),
                        };
                        [enc setComputePipelineState:a->pso_kv_int8_to_half];
                        [enc setBuffer:mem offset:0 atIndex:0];
                        [enc setBuffer:a->kv_h offset:0 atIndex:1];
                        [enc setBytes:dims length:sizeof(dims) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(desc->shape.nk, desc->shape.pos, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        uint32_t n4 = (uint32_t)(((size_t)desc->shape.pos * kv_stride) >> 2);
                        [enc setComputePipelineState:a->pso_f32_to_half_bulk];
                        [enc setBuffer:mem offset:0 atIndex:0];
                        [enc setBuffer:a->kv_h offset:0 atIndex:1];
                        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
        }
        // If PLE is active with multiple slabs, upload the full P * embed_dim table once
        // so all slabs execute inside a single command buffer without host-GPU races!
        id<MTLBuffer> ple_all_embeds = nil;
        if (desc->ple) {
            size_t all_emb_bytes = P * (size_t)desc->ple->embed_dim * sizeof(float);
            a->ple_embeds = prefill_alloc(linear->queue.device, a->ple_embeds, all_emb_bytes, MTLResourceStorageModeShared);
            if (!a->ple_embeds) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill PLE embeds buffer");
                return false;
            }
            memcpy(a->ple_embeds.contents, desc->ple->embeds, all_emb_bytes);
            ple_all_embeds = a->ple_embeds;
        }
        bool has_mrope = (desc->mrope_pos != NULL);
        MropeParams mp = {desc->mrope_axis_lo, desc->mrope_axis_hi};
        uint32_t qsa_all_b_start = has_qsa ? (desc->shape.pos / desc->qsa.compress_ratio) : 0u;
        if (has_mrope) {
            size_t mp_bytes = P * 3u * sizeof(uint32_t);
            a->mrope_pos = prefill_alloc(linear->queue.device, a->mrope_pos, mp_bytes, MTLResourceStorageModeShared);
            if (!a->mrope_pos) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, @"Could not allocate prefill MRoPE buffer");
                return false;
            }
            memcpy(a->mrope_pos.contents, desc->mrope_pos, mp_bytes);
            if (has_qsa && desc->qsa_blk_mrope_pos != NULL) {
                uint32_t qsa_all_b_end = (desc->shape.pos + (uint32_t)P) / desc->qsa.compress_ratio;
                uint32_t total_blks = qsa_all_b_end > qsa_all_b_start ? (qsa_all_b_end - qsa_all_b_start) : 0u;
                if (total_blks > 0u) {
                    size_t blk_bytes = (size_t)total_blks * 3u * sizeof(uint32_t);
                    a->qsa_blk_mrope = prefill_alloc(linear->queue.device, a->qsa_blk_mrope, blk_bytes, MTLResourceStorageModeShared);
                    if (!a->qsa_blk_mrope) {
                        PREFILL_PRE_MOE_CLEANUP();
                        report(error, capacity, @"Could not allocate prefill QSA block MRoPE buffer");
                        return false;
                    }
                    memcpy(a->qsa_blk_mrope.contents, desc->qsa_blk_mrope_pos, blk_bytes);
                }
            }
        }

        bool stage_prof = (getenv("EMLX_PREFILL_STAGE_PROF") != NULL);
        static int prof_delta_cnt = 0;
        bool do_sp = false;
        if (stage_prof && desc->gyro) {
            // Sample a single slab across all layers. Later positions exercise sparse QSA.
            const char *sample_pos = getenv("IR_GYRO_PROFILE_POS");
            size_t pos = sample_pos ? strtoull(sample_pos, NULL, 10) : 0;
            do_sp = (P >= 1024 && desc->shape.pos == pos);
        } else if (stage_prof && P >= 3000) {
            if (desc->shape.conv && prof_delta_cnt == 0 && desc->shape.pos == 0) { do_sp = true; prof_delta_cnt = 1; }
            else if (!desc->shape.conv && desc->qsa.block_topk > 0) {
                static uint32_t last_gqa_pos = 0xffffffffu;
                if (desc->shape.pos != last_gqa_pos) { do_sp = true; last_gqa_pos = desc->shape.pos; }
            }
        }
        double sp_ms[9] = {0};
        #define SP_MARK(slot) do { \
            if (do_sp) { \
                [enc endEncoding]; \
                [cmd commit]; \
                [cmd waitUntilCompleted]; \
                sp_ms[slot] += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0; \
                cmd = sync_command_buffer(linear->queue); \
                enc = [cmd computeCommandEncoder]; \
            } \
        } while (0)
        size_t slab_step = a->slab_cap;
        const char *slab_env = getenv("EMLX_PREFILL_SLAB");
        if (slab_env) {
            size_t sv = (size_t)strtoul(slab_env, NULL, 10);
            if (sv >= 128u && sv <= slab_step) slab_step = (sv / 64u) * 64u;
        }
        for (size_t off = 0; off < P; off += slab_step) {
            uint32_t m = (uint32_t)MIN(slab_step, P - off);
            size_t res_off = off * ch * sizeof(float);

            // 0. Optional PLE (layer 2 only)
            if (desc->ple) {
                uint32_t edim = desc->ple->embed_dim;
                size_t emb_off = off * (size_t)edim * sizeof(float);
                if (desc->ple->key_proj.layout.bits != 0 || desc->ple->key_proj.layout.quant_fmt != 0) {
                    prefill_encode_f32_to_half_sum(enc, a, ple_all_embeds, emb_off,
                                                   a->ple_embeds_h, 0, a->ple_embeds_sum, 0, m, edim, 0.0f, 0u);
                }
                if (!prefill_encode_proj(enc, a, &desc->ple->key_proj, ple_all_embeds, emb_off,
                                         a->ple_embeds_h, 0, a->ple_embeds_sum, 0,
                                         a->ple_key, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->ple->value_proj, ple_all_embeds, emb_off,
                                         a->ple_embeds_h, 0, a->ple_embeds_sum, 0,
                                         a->ple_val, 0, m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
                PrefillPleShape ps = {(uint32_t)width, desc->ple->kernel, desc->ple->dilation,
                                      desc->ple->ring_cap, desc->ple->base_pos + (uint32_t)off, m, 0u, desc->ple->eps};
                [enc setComputePipelineState:a->pso_ple_gate_norm];
                [enc setBytes:&ps length:sizeof(ps) atIndex:0];
                [enc setBuffer:a->res_all offset:res_off atIndex:1];
                [enc setBuffer:a->ple_key offset:0 atIndex:2];
                [enc setBuffer:a->ple_val offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_key_buf offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_query_buf offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_conv_buf offset:0 atIndex:6];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:7];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:a->pso_ple_conv_add];
                [enc setBytes:&ps length:sizeof(ps) atIndex:0];
                [enc setBuffer:a->res_all offset:res_off atIndex:1];
                [enc setBuffer:a->ple_key offset:0 atIndex:2];
                [enc setBuffer:ple_ring offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->conv_w_buf offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((ch + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 1. Attention HyperConnection: fused norm+cast -> down/inject -> fused up+mix!
            const Projection *hc0_up = &desc->hc_attn[1];
            Layout hc0_ul = hc0_up->layout;
            id<MTLComputePipelineState> hc0_fuse_pso = nil;
            id<MTLBuffer> hc0_uw = nil;
            Slice hc0_usl = {0};
            if (hc0_up->packed && hc0_ul.quant_fmt == 0u && (hc0_ul.bits == 4u || hc0_ul.bits == 8u) &&
                hc0_ul.group == 64u && hc0_ul.format == 2u && (hc0_ul.cols % 64u) == 0u &&
                hc0_up->rows == 4u * width) {
                id<MTLComputePipelineState> cand = (hc0_ul.bits == 8u) ? a->pso_hc_up_mix_q8 : a->pso_hc_up_mix_u4;
                id<MTLBuffer> buf = (__bridge id<MTLBuffer>)hc0_up->packed;
                if (cand && packed_regions(hc0_up->rows * hc0_ul.weight_stride, hc0_up->rows * hc0_ul.param_stride,
                                           buf.length - hc0_up->packed_offset, &hc0_usl)) {
                    hc0_fuse_pso = cand;
                    hc0_uw = buf;
                }
            }
            bool hc0_needs_f32 = !hc0_fuse_pso ||
                !prefill_proj_uses_half(&desc->hc_attn[0]) ||
                !prefill_proj_uses_half(&desc->hc_attn[2]);
            PrefillHcShape hc0 = {(uint32_t)width, hc0_needs_f32 ? 0u : 2u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc0 length:sizeof(hc0) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm0 offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(width/4, 1, 1)];

            Projection hc0_pair[2] = {desc->hc_attn[0], desc->hc_attn[2]};
            id<MTLBuffer> hc0_y[2] = {a->hc_down_out, a->hc_inj_tmp};
            size_t hc0_yoff[2] = {0, 0};
            if (!prefill_try_encode_multi(enc, a, hc0_pair, hc0_y, hc0_yoff, 2u, a->hc_h, 0, m)) {
                if (!prefill_encode_proj(enc, a, &desc->hc_attn[0], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                         a->hc_down_out, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->hc_attn[2], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                         a->hc_inj_tmp, 0, m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
            }
            uint32_t down_dim = (uint32_t)desc->hc_attn[0].rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, down_dim,
                                           0.25f, !prefill_proj_uses_half(&desc->hc_attn[1]) ? 1u : 0u);
            bool fused_hc0 = false;
            if (hc0_fuse_pso) {
                bool attn_needs_f32 = (capture_dst && capture_len > 0);
                if (!attn_needs_f32) {
                    int n_in = desc->shape.conv ? 4 : 3;
                    for (int aj = 0; aj < n_in; ++aj) {
                        if (!prefill_proj_uses_half(&desc->attn_jobs[aj])) {
                            attn_needs_f32 = true;
                            break;
                        }
                    }
                    if (!desc->shape.conv && has_qsa &&
                        !prefill_proj_uses_half(&desc->attn_jobs[4])) {
                        attn_needs_f32 = true;
                    }
                }
                PrefillGemmParams fp = {m, (uint32_t)width, hc0_ul.cols, attn_needs_f32 ? 1u : 0u};
                [enc setComputePipelineState:hc0_fuse_pso];
                [enc setBuffer:a->hc_down_h offset:0 atIndex:0];
                [enc setBuffer:hc0_uw offset:hc0_up->packed_offset + hc0_usl.weights atIndex:1];
                [enc setBuffer:hc0_uw offset:hc0_up->packed_offset + hc0_usl.scales atIndex:2];
                [enc setBuffer:hc0_uw offset:hc0_up->packed_offset + hc0_usl.biases atIndex:3];
                [enc setBuffer:a->hc_h offset:0 atIndex:4];
                [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:5];
                [enc setBuffer:a->x_slab offset:0 atIndex:6];
                [enc setBuffer:a->x_slab_h offset:0 atIndex:7];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:8];
                [enc setBytes:&fp length:sizeof(fp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(width / 64u, (m + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_hc0 = true;
            }
            if (!fused_hc0) {
                if (!prefill_encode_proj(enc, a, &desc->hc_attn[1], a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                         a->hc_up_out, 0, m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
                uint32_t mix_dims[2] = {m, (uint32_t)width};
                [enc setComputePipelineState:a->pso_hc_mix];
                [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
                [enc setBuffer:a->hc_norm offset:0 atIndex:1];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
                [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:3];
                [enc setBuffer:a->x_slab offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->x_slab_h offset:0 atIndex:6];
                [enc setBuffer:a->x_slab_sum offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            SP_MARK(0); // hc0 (norm+down+up+mix)

            // Optional DFlash2 target feature capture for tokens intersecting [capture_start .. capture_start + capture_len)
            if (capture_dst && capture_len > 0) {
                size_t seg_s = MAX(off, (size_t)capture_start);
                size_t seg_e = MIN(off + (size_t)m, (size_t)capture_start + (size_t)capture_len);
                if (seg_e > seg_s) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> cblit = [cmd blitCommandEncoder];
                    [cblit copyFromBuffer:a->x_slab
                             sourceOffset:(seg_s - off) * width * sizeof(float)
                                 toBuffer:a->capture_buf
                        destinationOffset:(seg_s - (size_t)capture_start) * width * sizeof(float)
                                     size:(seg_e - seg_s) * width * sizeof(float)];
                    [cblit endEncoding];
                    enc = [cmd computeCommandEncoder];
                }
            }

            // 2. Attention Input Projections (NAX 4-bit/8-bit; x_slab_h already written by hc_mix!)
            AttentionShape s = desc->shape;
            s.pos += (uint32_t)off;
            const Projection *o_proj = &desc->attn_jobs[s.conv ? 4 : 3];
            bool o_proj_quant = prefill_proj_uses_half(o_proj);
            bool attn_out_is_half = false;
            if (s.conv) {
                id<MTLBuffer> dn_y[4] = {a->qkv, a->z_or_k, a->b_or_v, a->a_buf};
                size_t dn_yoff[4] = {0, 0, 0, 0};
                if (!prefill_try_encode_multi(enc, a, desc->attn_jobs, dn_y, dn_yoff, 4u, a->x_slab_h, 0, m)) {
                    if (!prefill_encode_proj(enc, a, &desc->attn_jobs[0], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qkv, 0, m, error, capacity) ||
                        !prefill_encode_proj(enc, a, &desc->attn_jobs[1], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->z_or_k, 0, m, error, capacity) ||
                        !prefill_encode_proj(enc, a, &desc->attn_jobs[2], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->b_or_v, 0, m, error, capacity) ||
                        !prefill_encode_proj(enc, a, &desc->attn_jobs[3], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->a_buf, 0, m, error, capacity)) {
                        PREFILL_PRE_MOE_CLEANUP();
                        return false;
                    }
                }
                SP_MARK(1); // qkvzba proj
                // DeltaNet conv -> prepare -> update -> gate
                uint32_t qk_read = qk_slot & 1u;
                uint32_t qk_write = qk_read ^ 1u;
                uint32_t conv_win[3] = {m, qk_read, qk_write};
                uint32_t qkv_ch = 2u * s.nk * s.dk + s.heads * s.dv;
                id<MTLBuffer> qkv_conv_buf = a->qkv;
                bool use_par_conv = (s.conv == 4u && m >= 16u && qkv_ch <= 4u * width &&
                                     a->pso_delta_conv_par != nil && a->pso_delta_conv_commit_v != nil);
                if (use_par_conv) {
                    qkv_conv_buf = a->hc_up_out; // 100% free during DeltaNet, exact 4*width*S size!
                    [enc setComputePipelineState:a->pso_delta_conv_par];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:mem offset:0 atIndex:1];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:2];
                    [enc setBuffer:a->qkv offset:0 atIndex:3];
                    [enc setBuffer:qkv_conv_buf offset:0 atIndex:4];
                    [enc setBytes:conv_win length:sizeof(conv_win) atIndex:5];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((qkv_ch + 127u) / 128u, (m + 15u) / 16u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    uint32_t v_ch = s.heads * s.dv;
                    [enc setComputePipelineState:a->pso_delta_conv_commit_v];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:mem offset:0 atIndex:1];
                    [enc setBuffer:a->qkv offset:0 atIndex:2];
                    [enc setBytes:&m length:sizeof(m) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((v_ch + 127u) / 128u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:a->pso_delta_conv];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:mem offset:0 atIndex:1];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:2];
                    [enc setBuffer:a->qkv offset:0 atIndex:3];
                    [enc setBytes:conv_win length:sizeof(conv_win) atIndex:4];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((qkv_ch + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (s.conv > 1u) qk_slot = qk_write;

                [enc setComputePipelineState:a->pso_delta_prepare];
                [enc setBytes:&s length:sizeof(s) atIndex:0];
                [enc setBuffer:attn_w_buf offset:0 atIndex:1];
                [enc setBuffer:qkv_conv_buf offset:0 atIndex:2];
                [enc setBuffer:a->b_or_v offset:0 atIndex:3];
                [enc setBuffer:a->a_buf offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * s.nk + s.heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                SP_MARK(2); // conv + prep

                const char *wy_env = getenv("EMLX_DELTA_WY");
                bool wy_allowed = (!wy_env || wy_env[0] != '0');
                bool use_wy_nax = (wy_allowed && s.dk == 128u && s.dv == 128u && m >= 16u &&
                                   a->pso_delta_wy_prep != nil && a->pso_delta_wy_recur != nil);
                if (use_wy_nax) {
                    uint32_t num_chunks = (m + 63u) / 64u;
                    size_t padded_rows = (size_t)s.heads * (size_t)num_chunks * 64u;
                    size_t total_chunks = (size_t)s.heads * (size_t)num_chunks;
                    id<MTLDevice> dev = linear->queue.device;
                    a->wy_u = prefill_alloc(dev, a->wy_u, padded_rows * 128u * sizeof(uint16_t), MTLResourceStorageModePrivate);
                    a->wy_w = prefill_alloc(dev, a->wy_w, padded_rows * 128u * sizeof(uint16_t), MTLResourceStorageModePrivate);
                    a->wy_q = prefill_alloc(dev, a->wy_q, padded_rows * 128u * sizeof(uint16_t), MTLResourceStorageModePrivate);
                    a->wy_k = prefill_alloc(dev, a->wy_k, padded_rows * 128u * sizeof(uint16_t), MTLResourceStorageModePrivate);
                    a->wy_m = prefill_alloc(dev, a->wy_m, total_chunks * 4096u * sizeof(uint16_t), MTLResourceStorageModePrivate);
                    a->wy_scales = prefill_alloc(dev, a->wy_scales, total_chunks * 4u * sizeof(float), MTLResourceStorageModePrivate);
                    if (a->wy_u && a->wy_w && a->wy_q && a->wy_k && a->wy_m && a->wy_scales) {
                        [enc setComputePipelineState:a->pso_delta_wy_prep];
                        [enc setBytes:&s length:sizeof(s) atIndex:0];
                        [enc setBuffer:qkv_conv_buf offset:0 atIndex:1];
                        [enc setBuffer:a->b_or_v offset:0 atIndex:2];
                        [enc setBuffer:a->a_buf offset:0 atIndex:3];
                        [enc setBytes:&m length:sizeof(m) atIndex:4];
                        [enc setBuffer:a->wy_u offset:0 atIndex:5];
                        [enc setBuffer:a->wy_w offset:0 atIndex:6];
                        [enc setBuffer:a->wy_q offset:0 atIndex:7];
                        [enc setBuffer:a->wy_k offset:0 atIndex:8];
                        [enc setBuffer:a->wy_m offset:0 atIndex:9];
                        [enc setBuffer:a->wy_scales offset:0 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(num_chunks, s.heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        SP_MARK(3); // wy_prep

                        [enc setComputePipelineState:a->pso_delta_wy_recur];
                        [enc setBytes:&s length:sizeof(s) atIndex:0];
                        [enc setBuffer:mem offset:0 atIndex:1];
                        [enc setBuffer:qkv_conv_buf offset:0 atIndex:2];
                        [enc setBytes:&m length:sizeof(m) atIndex:3];
                        [enc setBuffer:a->wy_u offset:0 atIndex:4];
                        [enc setBuffer:a->wy_w offset:0 atIndex:5];
                        [enc setBuffer:a->wy_q offset:0 atIndex:6];
                        [enc setBuffer:a->wy_k offset:0 atIndex:7];
                        [enc setBuffer:a->wy_m offset:0 atIndex:8];
                        [enc setBuffer:a->wy_scales offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(4, s.heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        SP_MARK(4); // wy_recur
                    } else {
                        use_wy_nax = false;
                    }
                }
                if (!use_wy_nax) {
                    size_t row_tile = (s.dk == 128u && (s.dv % 4u) == 0u) ? 4u : 1u;
                    [enc setComputePipelineState:a->pso_delta_update];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:mem offset:0 atIndex:1];
                    [enc setBuffer:qkv_conv_buf offset:0 atIndex:2];
                    [enc setBuffer:a->b_or_v offset:0 atIndex:3];
                    [enc setBuffer:a->a_buf offset:0 atIndex:4];
                    [enc setBytes:&m length:sizeof(m) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((size_t)s.heads * s.dv / row_tile, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    SP_MARK(4); // simt delta_update
                }

                if (o_proj_quant && a->pso_delta_gate_h != nil) {
                    [enc setComputePipelineState:a->pso_delta_gate_h];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:1];
                    [enc setBuffer:qkv_conv_buf offset:0 atIndex:2];
                    [enc setBuffer:a->z_or_k offset:0 atIndex:3];
                    [enc setBuffer:a->attn_out_h offset:0 atIndex:4];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(s.heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    attn_out_is_half = true;
                } else {
                    [enc setComputePipelineState:a->pso_delta_gate];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:1];
                    [enc setBuffer:qkv_conv_buf offset:0 atIndex:2];
                    [enc setBuffer:a->z_or_k offset:0 atIndex:3];
                    [enc setBuffer:a->attn_out offset:0 atIndex:4];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(s.heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                SP_MARK(5); // delta_gate
            } else {
                Projection gqa_projs[4] = {desc->attn_jobs[0], desc->attn_jobs[1], desc->attn_jobs[2], desc->attn_jobs[4]};
                id<MTLBuffer> gqa_y[4] = {a->qkv, a->z_or_k, a->b_or_v, a->qsa_qk};
                size_t gqa_yoff[4] = {0, 0, 0, 0};
                uint32_t gqa_n = has_qsa ? 4u : 3u;
                bool gqa_multi_ok = prefill_try_encode_multi(enc, a, gqa_projs, gqa_y, gqa_yoff, gqa_n, a->x_slab_h, 0, m);
                if (!gqa_multi_ok) {
                    if (!prefill_encode_proj(enc, a, &desc->attn_jobs[0], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qkv, 0, m, error, capacity) ||
                        !prefill_encode_proj(enc, a, &desc->attn_jobs[1], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->z_or_k, 0, m, error, capacity) ||
                        !prefill_encode_proj(enc, a, &desc->attn_jobs[2], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->b_or_v, 0, m, error, capacity)) {
                        PREFILL_PRE_MOE_CLEANUP();
                        return false;
                    }
                    if (has_qsa) {
                        if (!prefill_encode_proj(enc, a, &desc->attn_jobs[4], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qsa_qk, 0, m, error, capacity)) {
                            PREFILL_PRE_MOE_CLEANUP();
                            return false;
                        }
                    }
                }
                bool slab_sparse = has_qsa && (((s.pos + m) / desc->qsa.compress_ratio) > desc->qsa.block_topk);
                if (has_qsa) {
                    QsaShape qsa = desc->qsa;
                    uint32_t b_start = s.pos / qsa.compress_ratio;
                    uint32_t b_end = (s.pos + m) / qsa.compress_ratio;
                    QsaRunParams qp = {s.pos, m, qsa_max_stride, b_end, 0u, 0u, 0u, 0u};
                    [enc setComputePipelineState:has_mrope ? a->pso_qsa_prepare_qk_mrope : a->pso_qsa_prepare_qk];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:3];
                    [enc setBuffer:a->qsa_qk offset:0 atIndex:4];
                    [enc setBuffer:qsa_raw_mem offset:0 atIndex:5];
                    [enc setBuffer:a->invalid_flag offset:128 atIndex:6];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:7];
                    if (has_mrope) {
                        [enc setBuffer:a->mrope_pos offset:off * 3u * sizeof(uint32_t) atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(qsa.n_heads + 1u, m, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (slab_sparse && qsa.head_dim == 128u && a->pso_qsa_score_nax != nil) {
                        uint32_t qk_n4 = (uint32_t)(((size_t)m * (size_t)(qsa.n_heads + 1u) * (size_t)qsa.head_dim) >> 2);
                        [enc setComputePipelineState:a->pso_f32_to_half_bulk];
                        [enc setBuffer:a->qsa_qk offset:0 atIndex:0];
                        [enc setBuffer:a->qsa_qk_h offset:0 atIndex:1];
                        [enc setBytes:&qk_n4 length:sizeof(qk_n4) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((qk_n4 + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (b_end > b_start) {
                        bool blk_mrope = (has_mrope && desc->qsa_blk_mrope_pos != NULL);
                        [enc setComputePipelineState:blk_mrope ? a->pso_qsa_pool_blocks_mrope : a->pso_qsa_pool_blocks];
                        [enc setBytes:&s length:sizeof(s) atIndex:0];
                        [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                        [enc setBuffer:attn_w_buf offset:0 atIndex:3];
                        [enc setBuffer:qsa_raw_mem offset:0 atIndex:4];
                        [enc setBuffer:qsa_blk_mem offset:0 atIndex:5];
                        [enc setBuffer:a->invalid_flag offset:128 atIndex:6];
                        if (blk_mrope) {
                            [enc setBuffer:a->qsa_blk_mrope offset:(size_t)(b_start - qsa_all_b_start) * 3u * sizeof(uint32_t) atIndex:7];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(b_end - b_start, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                const char *qn_env = getenv("EMLX_QSA_NAX");
                bool qsa_nax_allowed = (!qn_env || qn_env[0] != '0');
                uint32_t ratio = (s.nk > 0 && (s.heads % s.nk) == 0) ? (s.heads / s.nk) : 1u;
                bool slab_use_union4 = (slab_sparse && qsa_nax_allowed &&
                                        (s.gate == 2u || s.gate >= 3u) && s.dk == 256u && desc->qsa.compress_ratio == 4u &&
                                        ratio == 8u && desc->qsa.block_topk <= 512u &&
                                        a->pso_qsa_union_blocks != nil && a->pso_gqa_qsa_union_nax != nil);
                uint32_t q_grp = slab_use_union4 ? 16u : (((ratio % 8u) == 0) ? 8u : ((ratio % 4u) == 0) ? 4u : 1u);
                uint32_t q_tok = (q_grp == 16u) ? 4u : (64u / q_grp);
                uint32_t q_blocks = (m + q_tok - 1u) / q_tok;
                uint32_t prep_rows = q_blocks * q_tok;
                PrefillGqaParams gp = {s.nk, s.heads, s.dk, m, s.pos, s.gate, s.rotary, q_grp, s.eps, s.theta, s.offset, s.rope_delta};
                [enc setComputePipelineState:has_mrope ? a->pso_gqa_prepare_mrope : a->pso_gqa_prepare];
                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                [enc setBuffer:mem offset:0 atIndex:1];
                [enc setBuffer:attn_w_buf offset:0 atIndex:2];
                [enc setBuffer:a->qkv offset:0 atIndex:3];
                [enc setBuffer:a->z_or_k offset:0 atIndex:4];
                [enc setBuffer:a->b_or_v offset:0 atIndex:5];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
                [enc setBuffer:kv_half_buf offset:0 atIndex:7];
                [enc setBuffer:a->q_h offset:0 atIndex:8];
                if (has_mrope) {
                    [enc setBuffer:a->mrope_pos offset:off * 3u * sizeof(uint32_t) atIndex:9];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:10];
                }
                [enc dispatchThreadgroups:MTLSizeMake(s.heads + s.nk, prep_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                SP_MARK(1); // qkv/idx proj + prep

                if (!slab_sparse) {
                    [enc setComputePipelineState:a->pso_gqa_flash_nax];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                    [enc setBuffer:kv_half_buf offset:0 atIndex:1];
                    [enc setBuffer:a->q_h offset:0 atIndex:2];
                    [enc setBuffer:a->qkv offset:0 atIndex:3];
                    [enc setBuffer:a->attn_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(s.heads / q_grp, q_blocks, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    SP_MARK(4); // dense flash
                } else {
                    QsaShape qsa = desc->qsa;
                    size_t qk_row_bytes = (size_t)(qsa.n_heads + 1u) * (size_t)qsa.head_dim * sizeof(float);
                    size_t qk_h_row_bytes = qk_row_bytes / 2u;
                    size_t q_row_bytes = (size_t)2u * s.heads * s.dk * sizeof(float);
                    size_t out_row_bytes = (size_t)s.heads * s.dk * sizeof(float);
                    // Gyro-M has 24 query heads and two KV heads. Only the 16-row
                    // NAX path can handle 12 heads, never route it to the 8-row fallback.
                    bool gyro12 = desc->gyro && ratio == 12u && qsa_nax_allowed &&
                                  a->pso_gqa_qsa_sparse_nax != nil && getenv("IR_GYRO_QSA12");
                    bool use_kv_shared = ((s.gate == 2u || s.gate >= 3u) && s.dk == 256u && qsa.compress_ratio == 4u &&
                                          s.nk > 0u && (s.heads % s.nk) == 0u && ((s.heads / s.nk) <= 8u || gyro12) &&
                                          a->pso_gqa_qsa_sparse_kv != nil);
                    AttentionShape s_qsa = s;
                    id<MTLBuffer> qsa_kv_buf = mem;
                    if (s.gate >= 3u) {
                        s_qsa.gate = 2u;
                        qsa_kv_buf = kv_half_buf;
                    }
                    bool use_score_nax = (qsa.head_dim == 128u && a->pso_qsa_score_nax != nil);
                    bool use_union_all = false;
                    if (slab_use_union4 && (qsa_sub_chunk % 4u) == 0u) {
                        uint32_t max_num_g = (qsa_sub_chunk + 3u) / 4u;
                        id<MTLDevice> dev = linear->queue.device;
                        a->qsa_union_blks = prefill_alloc(dev, a->qsa_union_blks,
                                                          (size_t)max_num_g * 2048u * sizeof(uint32_t),
                                                          MTLResourceStorageModePrivate);
                        a->qsa_union_cnt  = prefill_alloc(dev, a->qsa_union_cnt,
                                                          (size_t)max_num_g * sizeof(uint32_t),
                                                          MTLResourceStorageModePrivate);
                        use_union_all = (a->qsa_union_blks != nil && a->qsa_union_cnt != nil);
                    }
                    bool union_write_half = (use_union_all && o_proj_quant);
                    if (union_write_half) attn_out_is_half = true;
                    for (uint32_t sub = 0; sub < m; sub += qsa_sub_chunk) {
                        uint32_t sub_m = MIN(qsa_sub_chunk, m - sub);
                        uint32_t sub_pos0 = s.pos + sub;
                        uint32_t sub_max_blk = (sub_pos0 + sub_m) / qsa.compress_ratio;
                        uint32_t sub_stride = ((sub_max_blk + 15u) / 16u) * 16u;
                        QsaRunParams qp = {sub_pos0, sub_m, sub_stride, sub_max_blk, 0u, 0u, 0u, 0u};
                        if (sub_max_blk > qsa.block_topk) {
                            if (use_score_nax) {
                                if (sub_m >= 128u && a->pso_qsa_score_nax_128 != nil) {
                                    [enc setComputePipelineState:a->pso_qsa_score_nax_128];
                                    [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                                    [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                                    [enc setBuffer:a->qsa_qk_h offset:(size_t)sub * qk_h_row_bytes atIndex:2];
                                    [enc setBuffer:qsa_blk_mem offset:0 atIndex:3];
                                    [enc setBuffer:a->qsa_scores offset:0 atIndex:4];
                                    [enc setBuffer:a->invalid_flag offset:128 atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake((sub_max_blk + 63u) / 64u, (sub_m + 127u) / 128u, 1)
                                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    [enc setComputePipelineState:a->pso_qsa_score_nax];
                                    [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                                    [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                                    [enc setBuffer:a->qsa_qk_h offset:(size_t)sub * qk_h_row_bytes atIndex:2];
                                    [enc setBuffer:qsa_blk_mem offset:0 atIndex:3];
                                    [enc setBuffer:a->qsa_scores offset:0 atIndex:4];
                                    [enc setBuffer:a->invalid_flag offset:128 atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake((sub_max_blk + 63u) / 64u, (sub_m + 63u) / 64u, 1)
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            } else {
                                [enc setComputePipelineState:a->pso_qsa_score_blocks];
                                [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                                [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                                [enc setBuffer:a->qsa_qk offset:(size_t)sub * qk_row_bytes atIndex:2];
                                [enc setBuffer:qsa_blk_mem offset:0 atIndex:3];
                                [enc setBuffer:a->qsa_scores offset:0 atIndex:4];
                                [enc setBuffer:a->invalid_flag offset:128 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((sub_max_blk + 3u) / 4u, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            SP_MARK(2); // qsa_score

                            [enc setComputePipelineState:(a->pso_qsa_topk_fast ?: a->pso_qsa_topk_blocks)];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                            [enc setBuffer:a->qsa_scores offset:0 atIndex:2];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:3];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            SP_MARK(3); // qsa_topk
                        }
                        if (use_union_all) {
                            uint32_t num_g = (sub_m + 3u) / 4u;
                            QsaRunParams uqp = qp;
                            uqp.pad0 = sub / 4u;
                            uqp.pad1 = union_write_half ? 1u : 0u;
                            [enc setComputePipelineState:a->pso_qsa_union_blocks];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                            [enc setBytes:&uqp length:sizeof(uqp) atIndex:1];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:2];
                            [enc setBuffer:a->qsa_union_blks offset:0 atIndex:3];
                            [enc setBuffer:a->qsa_union_cnt offset:0 atIndex:4];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(num_g, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:a->pso_gqa_qsa_union_nax];
                            [enc setBytes:&s_qsa length:sizeof(s_qsa) atIndex:0];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                            [enc setBytes:&uqp length:sizeof(uqp) atIndex:2];
                            [enc setBuffer:qsa_kv_buf offset:0 atIndex:3];
                            [enc setBuffer:a->q_h offset:0 atIndex:4];
                            [enc setBuffer:a->qkv offset:(size_t)sub * q_row_bytes atIndex:5];
                            [enc setBuffer:a->qsa_union_blks offset:0 atIndex:6];
                            [enc setBuffer:a->qsa_union_cnt offset:0 atIndex:7];
                            [enc setBuffer:(union_write_half ? a->attn_out_h : a->attn_out)
                                    offset:(size_t)sub * (union_write_half ? (out_row_bytes / 2u) : out_row_bytes)
                                   atIndex:8];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(num_g, s.nk, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (qsa_nax_allowed && use_kv_shared && a->pso_gqa_qsa_sparse_nax != nil) {
                            if (gyro12 && desc->gyro_layer == 3 && off == 0 && sub == 0)
                                fprintf(stderr,"Gyro QSA12 active pos=%u rows=%u\n",s.pos,sub_m);
                            [enc setComputePipelineState:a->pso_gqa_qsa_sparse_nax];
                            [enc setBytes:&s_qsa length:sizeof(s_qsa) atIndex:0];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                            [enc setBuffer:qsa_kv_buf offset:0 atIndex:3];
                            [enc setBuffer:a->qkv offset:(size_t)sub * q_row_bytes atIndex:4];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:5];
                            [enc setBuffer:a->attn_out offset:(size_t)sub * out_row_bytes atIndex:6];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(sub_m, s.nk, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (use_kv_shared) {
                            uint32_t g_ratio = s.heads / s.nk;
                            [enc setComputePipelineState:a->pso_gqa_qsa_sparse_kv];
                            [enc setBytes:&s_qsa length:sizeof(s_qsa) atIndex:0];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                            [enc setBuffer:qsa_kv_buf offset:0 atIndex:3];
                            [enc setBuffer:a->qkv offset:(size_t)sub * q_row_bytes atIndex:4];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:5];
                            [enc setBuffer:a->attn_out offset:(size_t)sub * out_row_bytes atIndex:6];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(sub_m, s.nk, 1)
                                threadsPerThreadgroup:MTLSizeMake((size_t)g_ratio * SimdWidth, 1, 1)];
                        } else {
                            [enc setComputePipelineState:a->pso_gqa_qsa_sparse_attn];
                            [enc setBytes:&s_qsa length:sizeof(s_qsa) atIndex:0];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                            [enc setBuffer:qsa_kv_buf offset:0 atIndex:3];
                            [enc setBuffer:a->qkv offset:(size_t)sub * q_row_bytes atIndex:4];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:5];
                            [enc setBuffer:a->attn_out offset:(size_t)sub * out_row_bytes atIndex:6];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(s.heads, sub_m, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        SP_MARK(4); // qsa_attn
                    }
                }
            }

            // 3. Attention Output Projection (NAX 4-bit/8-bit; skip f32->half if already emitted in FP16!)
            uint32_t attn_cols = o_proj->layout.cols;
            if (!attn_out_is_half) {
                prefill_encode_f32_to_half_sum(enc, a, a->attn_out, 0, a->attn_out_h, 0, a->attn_out_sum, 0, m, attn_cols, 0.0f, 0u);
            }
            if (!prefill_encode_proj(enc, a, o_proj, a->attn_out, 0, a->attn_out_h, 0, a->attn_out_sum, 0,
                                     a->y_slab, 0, m, error, capacity)) {
                PREFILL_PRE_MOE_CLEANUP();
                return false;
            }
            SP_MARK(6); // o_proj

            // 4. MLP HyperConnection (fused Attention Residual Injection + norm+cast + fused up+mix!)
            const Projection *hc1_up = &desc->hc_mlp[1];
            Layout hc1_ul = hc1_up->layout;
            id<MTLComputePipelineState> hc1_fuse_pso = nil;
            id<MTLBuffer> hc1_uw = nil;
            Slice hc1_usl = {0};
            if (hc1_up->packed && hc1_ul.quant_fmt == 0u && (hc1_ul.bits == 4u || hc1_ul.bits == 8u) &&
                hc1_ul.group == 64u && hc1_ul.format == 2u && (hc1_ul.cols % 64u) == 0u &&
                hc1_up->rows == 4u * width) {
                id<MTLComputePipelineState> cand = (hc1_ul.bits == 8u) ? a->pso_hc_up_mix_q8 : a->pso_hc_up_mix_u4;
                id<MTLBuffer> buf = (__bridge id<MTLBuffer>)hc1_up->packed;
                if (cand && packed_regions(hc1_up->rows * hc1_ul.weight_stride, hc1_up->rows * hc1_ul.param_stride,
                                           buf.length - hc1_up->packed_offset, &hc1_usl)) {
                    hc1_fuse_pso = cand;
                    hc1_uw = buf;
                }
            }
            bool hc1_needs_f32 = !hc1_fuse_pso ||
                !prefill_proj_uses_half(&desc->hc_mlp[0]) ||
                !prefill_proj_uses_half(&desc->hc_mlp[2]);
            PrefillHcShape hc1 = {(uint32_t)width, hc1_needs_f32 ? 1u : 3u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc1 length:sizeof(hc1) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm1 offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(width/4, 1, 1)];

            size_t inj_off = off * 4 * sizeof(float);
            Projection hc1_pair[2] = {desc->hc_mlp[0], desc->hc_mlp[2]};
            id<MTLBuffer> hc1_y[2] = {a->hc_down_out, a->inj_all};
            size_t hc1_yoff[2] = {0, inj_off};
            if (!prefill_try_encode_multi(enc, a, hc1_pair, hc1_y, hc1_yoff, 2u, a->hc_h, 0, m)) {
                if (!prefill_encode_proj(enc, a, &desc->hc_mlp[0], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                         a->hc_down_out, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->hc_mlp[2], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                         a->inj_all, inj_off, m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
            }
            uint32_t mlp_down_dim = (uint32_t)desc->hc_mlp[0].rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, mlp_down_dim,
                                           0.25f, !prefill_proj_uses_half(&desc->hc_mlp[1]) ? 1u : 0u);
            size_t xh_off = off * width * sizeof(uint16_t);
            size_t xs_off = off * (width / 64u) * sizeof(float);
            bool fused_hc1 = false;
            if (hc1_fuse_pso) {
                bool rtr_needs_f32 = !prefill_proj_uses_half(&desc->router_jobs[0]) ||
                                     !prefill_proj_uses_half(&desc->router_jobs[1]);
                PrefillGemmParams fp = {m, (uint32_t)width, hc1_ul.cols, rtr_needs_f32 ? 1u : 0u};
                [enc setComputePipelineState:hc1_fuse_pso];
                [enc setBuffer:a->hc_down_h offset:0 atIndex:0];
                [enc setBuffer:hc1_uw offset:hc1_up->packed_offset + hc1_usl.weights atIndex:1];
                [enc setBuffer:hc1_uw offset:hc1_up->packed_offset + hc1_usl.scales atIndex:2];
                [enc setBuffer:hc1_uw offset:hc1_up->packed_offset + hc1_usl.biases atIndex:3];
                [enc setBuffer:a->hc_h offset:0 atIndex:4];
                [enc setBuffer:a->inj_all offset:inj_off atIndex:5];
                [enc setBuffer:a->x_slab offset:0 atIndex:6];
                [enc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:7];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:8];
                [enc setBytes:&fp length:sizeof(fp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(width / 64u, (m + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_hc1 = true;
            }
            if (!fused_hc1) {
                if (!prefill_encode_proj(enc, a, &desc->hc_mlp[1], a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                         a->hc_up_out, 0, m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
                uint32_t mix_dims[2] = {m, (uint32_t)width};
                [enc setComputePipelineState:a->pso_hc_mix];
                [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
                [enc setBuffer:a->hc_norm offset:0 atIndex:1];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
                [enc setBuffer:a->inj_all offset:inj_off atIndex:3];
                [enc setBuffer:a->x_slab offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:6];
                [enc setBuffer:a->x_mlp_sum_all offset:xs_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            id<MTLBuffer> rtr_y[2] = {a->router_logits, a->sh_scale_all};
            size_t rtr_yoff[2] = {0, off * sizeof(float)};
            if (!prefill_try_encode_multi(enc, a, desc->router_jobs, rtr_y, rtr_yoff, 2u, a->x_mlp_h_all, xh_off, m)) {
                if (!prefill_encode_proj(enc, a, &desc->router_jobs[0], a->x_slab, 0, a->x_mlp_h_all, xh_off, a->x_mlp_sum_all, xs_off,
                                         a->router_logits, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->router_jobs[1], a->x_slab, 0, a->x_mlp_h_all, xh_off, a->x_mlp_sum_all, xs_off,
                                         a->sh_scale_all, off * sizeof(float), m, error, capacity)) {
                    PREFILL_PRE_MOE_CLEANUP();
                    return false;
                }
            }
            if(desc->gyro){
                SP_MARK(7); // hc1 and router only
                if(!gyro_slab(linear,enc,desc,a,m,off)){
                    PREFILL_PRE_MOE_CLEANUP();
                    report(error,capacity,@"Gyro prefill scratch too small");
                    return false;
                }
                SP_MARK(8); // grouped Gyro MoE and combine
                continue;
            }
            struct { uint32_t width, hidden, experts, k, normalize, flags; } rs = {
                (uint32_t)width, 0u, desc->experts, desc->top_k, desc->normalize, 0u
            };
            [enc setComputePipelineState:a->pso_router_select_256];
            [enc setBytes:&rs length:sizeof(rs) atIndex:0];
            [enc setBuffer:a->router_logits offset:0 atIndex:1];
            [enc setBuffer:a->sh_scale_all offset:off * sizeof(float) atIndex:2];
            [enc setBuffer:a->inj_all offset:inj_off atIndex:3];
            [enc setBuffer:a->top_ids_all offset:off * (size_t)desc->top_k * sizeof(uint32_t) atIndex:4];
            [enc setBuffer:a->top_wts_all offset:off * (size_t)desc->top_k * sizeof(float) atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBytes:&m length:sizeof(m) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            SP_MARK(7); // hc1 + router + select
        }
        #undef SP_MARK
        if (do_sp) {
            if (desc->gyro) fprintf(stderr, "GYRO_MOE layer=%zu ms=%.3f\n",desc->gyro_layer,sp_ms[8]);
            if (desc->shape.conv) {
                fprintf(stderr, "STAGE_PROF DELTA P=%zu pos=%u: hc0=%.2f qkvzba=%.2f conv_prep=%.2f wy_prep=%.2f recur=%.2f gate=%.2f oproj=%.2f hc1_rtr=%.2f\n",
                        P, desc->shape.pos, sp_ms[0], sp_ms[1], sp_ms[2], sp_ms[3], sp_ms[4], sp_ms[5], sp_ms[6], sp_ms[7]);
            } else {
                fprintf(stderr, "STAGE_PROF GQA   P=%zu pos=%u sub=%u: hc0=%.2f qkv_prep=%.2f qsa_score=%.2f qsa_topk=%.2f attn=%.2f oproj=%.2f hc1_rtr=%.2f\n",
                        P, desc->shape.pos, qsa_sub_chunk, sp_ms[0], sp_ms[1], sp_ms[2], sp_ms[3], sp_ms[4], sp_ms[6], sp_ms[7]);
            }
        }

        [enc endEncoding];
        enc = nil;
        [cmd commit];

        // Queue shared expert IMMEDIATELY on the same serial queue BEFORE waiting on `cmd`,
        // so GPU executes shared_gate_up + shared_down concurrently with CPU routing sort + MoE prep!
        bool overlap_shared = (desc->shared_hidden > 0u && !stage_prof &&
                               desc->shared_jobs[0].packed && desc->shared_jobs[1].packed && desc->shared_jobs[2].packed);
        if (overlap_shared) {
            uint32_t sh_hidden = desc->shared_hidden;
            id<MTLDevice> dev = linear->queue.device;
            size_t sh_slab = MIN(P, (size_t)4096u);
            a->sh_h   = prefill_alloc(dev, a->sh_h,   sh_slab * (size_t)sh_hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
            a->sh_sum = prefill_alloc(dev, a->sh_sum, sh_slab * ((size_t)sh_hidden / 64u) * sizeof(float), MTLResourceStorageModePrivate);
            Slice sh_sl[3] = {0};
            id<MTLBuffer> sh_buf[3] = {nil, nil, nil};
            bool sh_ok = (a->sh_h != nil && a->sh_sum != nil);
            for (int j = 0; j < 3 && sh_ok; ++j) {
                sh_buf[j] = (__bridge id<MTLBuffer>)desc->shared_jobs[j].packed;
                Layout sl = desc->shared_jobs[j].layout;
                sh_ok = packed_regions(desc->shared_jobs[j].rows * sl.weight_stride,
                                       desc->shared_jobs[j].rows * sl.param_stride,
                                       sh_buf[j].length - desc->shared_jobs[j].packed_offset, &sh_sl[j]);
            }
            if (sh_ok) {
                id<MTLCommandBuffer> scmd = sync_command_buffer(linear->queue);
                id<MTLComputeCommandEncoder> senc = [scmd computeCommandEncoder];
                if (scmd && senc) {
                    size_t g_base = desc->shared_jobs[0].packed_offset;
                    size_t u_base = desc->shared_jobs[1].packed_offset;
                    bool sh_q8 = (desc->shared_jobs[0].layout.bits == 8u);
                    bool enc_ok = true;
                    for (size_t off = 0; off < P && enc_ok; off += sh_slab) {
                        uint32_t m = (uint32_t)MIN(sh_slab, P - off);
                        size_t xh_off = off * width * sizeof(uint16_t);
                        size_t xs_off = off * (width / 64u) * sizeof(float);
                        PrefillGemmParams gp = {m, sh_hidden, (uint32_t)width, 0u};
                        [senc setComputePipelineState:sh_q8 ? a->pso_shared_gate_up_q8 : a->pso_shared_gate_up_u4];
                        [senc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:0];
                        [senc setBuffer:a->x_mlp_sum_all offset:xs_off atIndex:1];
                        [senc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].weights atIndex:2];
                        [senc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].scales atIndex:3];
                        [senc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].biases atIndex:4];
                        [senc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].weights atIndex:5];
                        [senc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].scales atIndex:6];
                        [senc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].biases atIndex:7];
                        [senc setBuffer:a->sh_h offset:0 atIndex:8];
                        [senc setBuffer:a->sh_sum offset:0 atIndex:9];
                        [senc setBytes:&gp length:sizeof(gp) atIndex:10];
                        [senc dispatchThreadgroups:MTLSizeMake((sh_hidden + 63u) / 64u, (m + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        size_t acc_off = off * width * sizeof(float);
                        enc_ok = prefill_encode_proj(senc, a, &desc->shared_jobs[2], a->sh_h, 0, a->sh_h, 0, a->sh_sum, 0,
                                                     a->accum, acc_off, m, error, capacity);
                    }
                    [senc endEncoding];
                    if (enc_ok) {
                        [scmd commit];
                        a->pending_shared_cmd = scmd;
                    }
                }
            }
        }

        // Flush pending Metal 4 residency additions without submitting extra Metal 4
        // compute dispatches mid-prefill (avoids Metal 3 / Metal 4 GPU queue switching;
        // emlx_prefill_finish wakes m4->q4 once at the end of prefill).
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) {
                (void)mtl4_flush_residency((EmlxMtl4State *)linear->mtl4);
            }
        }
#endif

        [cmd waitUntilCompleted];
        linear->waits += 1;

        // Previous async MoE CB ran ahead of `cmd` on the same serial queue, so it is now guaranteed done!
        if (a->pending_moe_cmd) {
            id<MTLCommandBuffer> pcmd = a->pending_moe_cmd;
            a->pending_moe_cmd = nil;
            if (pcmd.status != MTLCommandBufferStatusCompleted) {
                [pcmd waitUntilCompleted];
            }
            if (pcmd.status != MTLCommandBufferStatusCompleted) {
                PREFILL_PRE_MOE_CLEANUP();
                report(error, capacity, pcmd.error.localizedDescription ?: @"Prefill MoE execution failed");
                return false;
            }
        }

        if (cmd.status != MTLCommandBufferStatusCompleted || *(uint32_t *)a->invalid_flag.contents != 0) {
            PREFILL_PRE_MOE_CLEANUP();
            report(error, capacity, cmd.error.localizedDescription ?: @"Non-finite value or GPU failure during prefill pre-MoE");
            return false;
        }
        #undef PREFILL_PRE_MOE_CLEANUP
        // Commit newly grown state buffers
        if (mem != old_mem) {
            if (old_mem) {
                id<MTLBuffer> drop_old = (__bridge_transfer id<MTLBuffer>)*desc->attn_state;
                prefill_pool_recycle(linear, drop_old);
            }
            *desc->attn_state = (__bridge_retained void *)mem;
        }
        if (has_qsa) {
            if (qsa_raw_mem != old_qsa_raw) {
                if (old_qsa_raw) {
                    id<MTLBuffer> drop_r = (__bridge_transfer id<MTLBuffer>)*desc->qsa_raw_state;
                    prefill_pool_recycle(linear, drop_r);
                }
                *desc->qsa_raw_state = (__bridge_retained void *)qsa_raw_mem;
            }
            if (qsa_blk_mem != old_qsa_blk) {
                if (old_qsa_blk) {
                    id<MTLBuffer> drop_b = (__bridge_transfer id<MTLBuffer>)*desc->qsa_block_state;
                    prefill_pool_recycle(linear, drop_b);
                }
                *desc->qsa_block_state = (__bridge_retained void *)qsa_blk_mem;
            }
        }
        if (desc->ple && ple_ring != old_ple_ring) {
            if (old_ple_ring) {
                id<MTLBuffer> drop_ple = (__bridge_transfer id<MTLBuffer>)*desc->ple->ring_state;
                prefill_pool_recycle(linear, drop_ple);
            }
            *desc->ple->ring_state = (__bridge_retained void *)ple_ring;
        }
        // Mark newly committed state buffers for Metal 4 residency (flushed asynchronously
        // overlapped with the next layer's GPU pre-MoE or final async MoE).
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                if (mem) (void)mtl4_ensure_resident(m4, mem);
                if (has_qsa) {
                    if (qsa_raw_mem) (void)mtl4_ensure_resident(m4, qsa_raw_mem);
                    if (qsa_blk_mem) (void)mtl4_ensure_resident(m4, qsa_blk_mem);
                }
                if (desc->ple && ple_ring) (void)mtl4_ensure_resident(m4, ple_ring);
            }
        }
#endif
        if (desc->qk_slot) *desc->qk_slot = qk_slot;
        if(!desc->gyro) memcpy(out_top_ids, a->top_ids_all.contents, P * (size_t)desc->top_k * sizeof(uint32_t));
        if(!desc->gyro) memcpy(out_top_wts, a->top_wts_all.contents, P * (size_t)desc->top_k * sizeof(float));
        if (capture_dst && capture_len > 0) {
            memcpy(capture_dst, a->capture_buf.contents, (size_t)capture_len * width * sizeof(float));
        }
        return true;
    }
}

bool emlx_prefill_layer_moe(void *handle, const PrefillMoeDesc *desc, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p) { report(error, capacity, @"Prefill arena not initialized"); return false; }
        bool shared_overlapped = ((desc->flags & 1u) != 0u && a->pending_shared_cmd != nil);
        // Do NOT drain pending_shared_cmd here — it is running concurrently on GPU right now
        // ahead of our new MoE command buffer on the exact same serial queue!
        id<MTLCommandBuffer> keep_shared = a->pending_shared_cmd;
        a->pending_shared_cmd = nil;
        if (!prefill_drain_pending_moe(linear, a, error, capacity)) {
            if (keep_shared) [keep_shared waitUntilCompleted];
            return false;
        }
        a->pending_shared_cmd = keep_shared;
        #define PREFILL_MOE_DRAIN_SHARED() do { \
            if (a->pending_shared_cmd) { \
                id<MTLCommandBuffer> _ps = a->pending_shared_cmd; \
                a->pending_shared_cmd = nil; \
                if (_ps.status != MTLCommandBufferStatusCompleted) [_ps waitUntilCompleted]; \
            } \
        } while (0)
        size_t P = a->cur_p;
        uint32_t width = desc->width;
        uint32_t hidden = desc->hidden;
        uint32_t k = desc->top_k;
        id<MTLDevice> dev = linear->queue.device;

        // Validate wave capacities and compute total/max slots BEFORE allocating buffers.
        size_t sum_tiles = 0, sum_slots = 0, max_wave_slots = 0;
        size_t first_nonempty_w = SIZE_MAX, last_nonempty_w = SIZE_MAX;
        const PrefillMoeWave *first_wv = NULL;
        for (size_t w = 0; w < desc->num_waves; ++w) {
            const PrefillMoeWave *wv = &desc->waves[w];
            if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
            if (wv->total_slots > PrefillMaxSlots) {
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Prefill MoE wave exceeds slot capacity");
                return false;
            }
            if (!first_wv) { first_wv = wv; first_nonempty_w = w; }
            last_nonempty_w = w;
            sum_tiles += wv->num_tiles;
            sum_slots += wv->total_slots;
            if (wv->total_slots > max_wave_slots) max_wave_slots = wv->total_slots;
        }

        // Grow wave scratch buffers lazily to max_wave_slots (up to PrefillMaxSlots = 32768).
        size_t sh_slab = MIN(P, (size_t)4096u);
        a->sh_h   = prefill_alloc(dev, a->sh_h,   sh_slab * (size_t)hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
        a->sh_sum = prefill_alloc(dev, a->sh_sum, sh_slab * ((size_t)hidden / 64u) * sizeof(float), MTLResourceStorageModePrivate);
        if (!a->sh_h || !a->sh_sum) {
            PREFILL_MOE_DRAIN_SHARED();
            report(error, capacity, @"Could not allocate prefill shared expert scratch");
            return false;
        }
        bool ranked_mode = ((desc->flags & 16u) != 0u) && a->pso_moe_rank_store && a->pso_moe_rank_combine;
        if (ranked_mode) {
            size_t ranked_bytes = P * (size_t)k * (size_t)width * sizeof(uint16_t);
            a->moe_ranked = prefill_alloc(dev, a->moe_ranked, ranked_bytes, MTLResourceStorageModePrivate);
            if (!a->moe_ranked) {
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Could not allocate prefill ranked MoE buffer");
                return false;
            }
        }
        if (max_wave_slots > 0) {
            a->moe_x_h   = prefill_alloc(dev, a->moe_x_h,   max_wave_slots * (size_t)width * sizeof(uint16_t), MTLResourceStorageModePrivate);
            a->moe_x_sum = prefill_alloc(dev, a->moe_x_sum, max_wave_slots * ((size_t)width / 64u) * sizeof(float), MTLResourceStorageModePrivate);
            a->moe_h     = prefill_alloc(dev, a->moe_h,     max_wave_slots * (size_t)hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
            a->moe_h_sum = prefill_alloc(dev, a->moe_h_sum, max_wave_slots * ((size_t)hidden / 64u) * sizeof(float), MTLResourceStorageModePrivate);
            a->moe_out   = prefill_alloc(dev, a->moe_out,   max_wave_slots * (size_t)width * sizeof(uint16_t), MTLResourceStorageModePrivate);
            if (!a->moe_x_h || !a->moe_x_sum || !a->moe_h || !a->moe_h_sum || !a->moe_out) {
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Could not allocate prefill MoE wave scratch buffers");
                return false;
            }
        }

        // Validate shared expert packed layouts
        Slice sh_sl[3] = {0};
        id<MTLBuffer> sh_buf[3] = {nil, nil, nil};
        for (int j = 0; j < 3; ++j) {
            if (!desc->shared_jobs[j].packed) {
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Prefill shared expert requires packed buffer");
                return false;
            }
            sh_buf[j] = (__bridge id<MTLBuffer>)desc->shared_jobs[j].packed;
            Layout s = desc->shared_jobs[j].layout;
            if (!packed_regions(desc->shared_jobs[j].rows * s.weight_stride,
                                desc->shared_jobs[j].rows * s.param_stride,
                                sh_buf[j].length - desc->shared_jobs[j].packed_offset, &sh_sl[j])) {
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Prefill shared expert layout mismatch");
                return false;
            }
        }

        // 1. Optional shared expert across all P tokens -> writes directly into accum[0..P, width]!
        //    Wave 0 of prefill_moe_wave_add multiplies accum by sh_scale in-place (zero scale_init pass!).
        bool moe_sp = (getenv("EMLX_PREFILL_STAGE_PROF") != NULL && P >= 3000);
        static size_t moe_sp_seen = 0;
        bool do_msp = false;
        if (moe_sp && moe_sp_seen != P) { do_msp = true; moe_sp_seen = P; }
        double msp_ms[6] = {0}; // 0=shared, 1=gather, 2=gate_up, 3=down, 4=wave_add
        #define MSP_MARK(slot) do { \
            if (do_msp) { \
                [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted]; \
                msp_ms[slot] += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0; \
                cmd = sync_command_buffer(linear->queue); enc = [cmd computeCommandEncoder]; \
                if (first_wv) { for (size_t si = 0; si < first_wv->slab_count; ++si) { id<MTLResource> r = (__bridge id<MTLResource>)first_wv->slabs[si]; if (r) [enc useResource:r usage:MTLResourceUsageRead]; } } \
            } \
        } while (0)
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { PREFILL_MOE_DRAIN_SHARED(); report(error, capacity, @"Could not create prefill MoE command buffer"); return false; }
        id<MTLComputeCommandEncoder> enc = do_msp
            ? [cmd computeCommandEncoder]
            : [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { PREFILL_MOE_DRAIN_SHARED(); report(error, capacity, @"Could not create prefill MoE compute encoder"); return false; }
        bool is_conc = (enc.dispatchType == MTLDispatchTypeConcurrent);

        if ((desc->flags & 1u) && !shared_overlapped) {
            size_t g_base = desc->shared_jobs[0].packed_offset;
            size_t u_base = desc->shared_jobs[1].packed_offset;
            bool sh_q8 = (desc->shared_jobs[0].layout.bits == 8u);
            for (size_t off = 0; off < P; off += sh_slab) {
                if (is_conc && off > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t m = (uint32_t)MIN(sh_slab, P - off);
                size_t xh_off = off * (size_t)width * sizeof(uint16_t);
                size_t xs_off = off * ((size_t)width / 64u) * sizeof(float);
                PrefillGemmParams gp = {m, hidden, width, 0u};
                [enc setComputePipelineState:sh_q8 ? a->pso_shared_gate_up_q8 : a->pso_shared_gate_up_u4];
                [enc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:0];
                [enc setBuffer:a->x_mlp_sum_all offset:xs_off atIndex:1];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].weights atIndex:2];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].scales atIndex:3];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].biases atIndex:4];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].weights atIndex:5];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].scales atIndex:6];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].biases atIndex:7];
                [enc setBuffer:a->sh_h offset:0 atIndex:8];
                [enc setBuffer:a->sh_sum offset:0 atIndex:9];
                [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, (m + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                size_t acc_off = off * (size_t)width * sizeof(float);
                if (!prefill_encode_proj(enc, a, &desc->shared_jobs[2], a->sh_h, 0, a->sh_h, 0, a->sh_sum, 0,
                                         a->accum, acc_off, m, error, capacity)) {
                    [enc endEncoding];
                    PREFILL_MOE_DRAIN_SHARED();
                    return false;
                }
            }
            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (sum_slots == 0 && !ranked_mode) {
                // Degenerate empty-routed fallback: scale accum in-place.
                uint32_t sp[3] = {(uint32_t)P, width, 0u};
                [enc setComputePipelineState:a->pso_scale_init];
                [enc setBuffer:a->accum offset:0 atIndex:0];
                [enc setBuffer:a->accum offset:0 atIndex:1];
                [enc setBuffer:a->sh_scale_all offset:0 atIndex:2];
                [enc setBytes:sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((width + 255u) / 256u, P, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            MSP_MARK(0);
        } else if ((desc->flags & 1u) && shared_overlapped && sum_slots == 0 && !ranked_mode) {
            uint32_t sp[3] = {(uint32_t)P, width, 0u};
            [enc setComputePipelineState:a->pso_scale_init];
            [enc setBuffer:a->accum offset:0 atIndex:0];
            [enc setBuffer:a->accum offset:0 atIndex:1];
            [enc setBuffer:a->sh_scale_all offset:0 atIndex:2];
            [enc setBytes:sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((width + 255u) / 256u, P, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Routed expert waves (each wave <= PrefillMaxSlots = 32768 slots, FP16 moe_out!).
        // Upload all waves' tiny metadata once before encoding so EVERY wave runs
        // inside the SAME command buffer with ZERO inter-wave CPU/GPU waits!
        if (first_wv && sum_tiles > 0 && sum_slots > 0) {
            a->moe_tiles      = prefill_alloc(dev, a->moe_tiles,      sum_tiles * sizeof(PrefillMoeTile), MTLResourceStorageModeShared);
            a->moe_sorted_tok = prefill_alloc(dev, a->moe_sorted_tok, sum_slots * sizeof(uint32_t),       MTLResourceStorageModeShared);
            a->moe_sorted_wt  = prefill_alloc(dev, a->moe_sorted_wt,  sum_slots * sizeof(float),          MTLResourceStorageModeShared);
            if (!a->moe_tiles || !a->moe_sorted_tok || !a->moe_sorted_wt) {
                [enc endEncoding];
                PREFILL_MOE_DRAIN_SHARED();
                report(error, capacity, @"Could not allocate prefill MoE wave metadata buffers");
                return false;
            }
            memcpy(a->moe_table.contents, first_wv->expert_addrs, 256 * 3 * sizeof(uint64_t));
            memcpy(a->moe_tok_slots.contents, first_wv->tok_slots, P * (size_t)k * sizeof(uint32_t));

            PrefillMoeTile *tiles_dst = (PrefillMoeTile *)a->moe_tiles.contents;
            uint32_t *tok_dst = (uint32_t *)a->moe_sorted_tok.contents;
            float *wt_dst = (float *)a->moe_sorted_wt.contents;
            bool routed_g32 = (desc->flags & 4u) != 0u;
            bool routed_q5  = (desc->flags & 8u) != 0u;
            id<MTLComputePipelineState> pso_gu64 = routed_g32 ? a->pso_moe_gate_up_u4_g32 : a->pso_moe_gate_up_u4;
            id<MTLComputePipelineState> pso_gu32 = routed_g32 ? a->pso_moe_gate_up_u4_g32_32 : a->pso_moe_gate_up_u4_32;
            id<MTLComputePipelineState> pso_gu16 = routed_g32 ? a->pso_moe_gate_up_u4_g32_16 : a->pso_moe_gate_up_u4_16;
            id<MTLComputePipelineState> pso_dn64 = routed_q5 ? a->pso_moe_down_u5
                                                             : (routed_g32 ? a->pso_moe_down_u4_g32 : a->pso_moe_down_u4);
            id<MTLComputePipelineState> pso_dn32 = routed_q5 ? a->pso_moe_down_u5_32
                                                             : (routed_g32 ? a->pso_moe_down_u4_g32_32 : a->pso_moe_down_u4_32);
            id<MTLComputePipelineState> pso_dn16 = routed_q5 ? a->pso_moe_down_u5_16
                                                             : (routed_g32 ? a->pso_moe_down_u4_g32_16 : a->pso_moe_down_u4_16);
            bool use_buckets = (pso_gu16 != nil && pso_gu32 != nil && pso_dn16 != nil && pso_dn32 != nil);
            uint32_t w_b16[256], w_b32[256], w_b64[256];
            if (desc->num_waves > 256) use_buckets = false;

            size_t t_cur = 0, s_cur = 0;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                if (use_buckets) {
                    uint32_t c16 = 0, c32 = 0, c64 = 0;
                    for (uint32_t ti = 0; ti < wv->num_tiles; ++ti) {
                        uint32_t ln = wv->tiles[ti].len;
                        if (ln <= 16u) ++c16;
                        else if (ln <= 32u) ++c32;
                        else ++c64;
                    }
                    uint32_t p16 = 0, p32 = c16, p64 = c16 + c32;
                    for (uint32_t ti = 0; ti < wv->num_tiles; ++ti) {
                        PrefillMoeTile tl = wv->tiles[ti];
                        if (tl.len <= 16u) tiles_dst[t_cur + p16++] = tl;
                        else if (tl.len <= 32u) tiles_dst[t_cur + p32++] = tl;
                        else tiles_dst[t_cur + p64++] = tl;
                    }
                    w_b16[w] = c16; w_b32[w] = c32; w_b64[w] = c64;
                } else {
                    memcpy(tiles_dst + t_cur, wv->tiles, (size_t)wv->num_tiles * sizeof(PrefillMoeTile));
                }
                memcpy(tok_dst + s_cur, wv->sorted_tok, (size_t)wv->total_slots * sizeof(uint32_t));
                memcpy(wt_dst + s_cur, wv->sorted_wt, (size_t)wv->total_slots * sizeof(float));
                t_cur += wv->num_tiles;
                s_cur += wv->total_slots;
            }
            for (size_t si = 0; si < first_wv->slab_count; ++si) {
                id<MTLResource> res = (__bridge id<MTLResource>)first_wv->slabs[si];
                if (res) [enc useResource:res usage:MTLResourceUsageRead];
            }

            uint32_t tile_off = 0, slot_off = 0;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                size_t slots_byte_off = (size_t)slot_off * sizeof(uint32_t);

                if (is_conc && w > first_nonempty_w) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t gdims[2] = {wv->total_slots, width};
                [enc setComputePipelineState:a->pso_moe_gather_x];
                [enc setBuffer:a->x_mlp_h_all offset:0 atIndex:0];
                [enc setBuffer:a->x_mlp_sum_all offset:0 atIndex:1];
                [enc setBuffer:a->moe_sorted_tok offset:slots_byte_off atIndex:2];
                [enc setBuffer:a->moe_x_h offset:0 atIndex:3];
                [enc setBuffer:a->moe_x_sum offset:0 atIndex:4];
                [enc setBytes:gdims length:sizeof(gdims) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(wv->total_slots, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MSP_MARK(1);

                if (use_buckets) {
                    uint32_t counts[3] = {w_b16[w], w_b32[w], w_b64[w]};
                    uint32_t offs[3] = {tile_off, tile_off + w_b16[w], tile_off + w_b16[w] + w_b32[w]};
                    id<MTLComputePipelineState> gus[3] = {pso_gu16, pso_gu32, pso_gu64};
                    id<MTLComputePipelineState> dns[3] = {pso_dn16, pso_dn32, pso_dn64};
                    for (int b = 0; b < 3; ++b) {
                        if (counts[b] == 0u) continue;
                        PrefillMoeParams mp = {width, hidden, counts[b], k};
                        size_t boff = (size_t)offs[b] * sizeof(PrefillMoeTile);
                        [enc setComputePipelineState:gus[b]];
                        [enc setBuffer:a->moe_x_h offset:0 atIndex:0];
                        [enc setBuffer:a->moe_x_sum offset:0 atIndex:1];
                        [enc setBuffer:a->moe_table offset:0 atIndex:2];
                        [enc setBuffer:a->moe_tiles offset:boff atIndex:3];
                        [enc setBuffer:a->moe_h offset:0 atIndex:4];
                        [enc setBuffer:a->moe_h_sum offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, counts[b], 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    MSP_MARK(2);
                    for (int b = 0; b < 3; ++b) {
                        if (counts[b] == 0u) continue;
                        PrefillMoeParams mp = {width, hidden, counts[b], k};
                        size_t boff = (size_t)offs[b] * sizeof(PrefillMoeTile);
                        [enc setComputePipelineState:dns[b]];
                        [enc setBuffer:a->moe_h offset:0 atIndex:0];
                        [enc setBuffer:a->moe_h_sum offset:0 atIndex:1];
                        [enc setBuffer:a->moe_table offset:0 atIndex:2];
                        [enc setBuffer:a->moe_tiles offset:boff atIndex:3];
                        [enc setBuffer:a->moe_out offset:0 atIndex:4];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((width + 63u) / 64u, counts[b], 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    MSP_MARK(3);
                } else {
                    PrefillMoeParams mp = {width, hidden, wv->num_tiles, k};
                    size_t tiles_byte_off = (size_t)tile_off * sizeof(PrefillMoeTile);
                    [enc setComputePipelineState:pso_gu64];
                    [enc setBuffer:a->moe_x_h offset:0 atIndex:0];
                    [enc setBuffer:a->moe_x_sum offset:0 atIndex:1];
                    [enc setBuffer:a->moe_table offset:0 atIndex:2];
                    [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:3];
                    [enc setBuffer:a->moe_h offset:0 atIndex:4];
                    [enc setBuffer:a->moe_h_sum offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, wv->num_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    MSP_MARK(2);

                    [enc setComputePipelineState:pso_dn64];
                    [enc setBuffer:a->moe_h offset:0 atIndex:0];
                    [enc setBuffer:a->moe_h_sum offset:0 atIndex:1];
                    [enc setBuffer:a->moe_table offset:0 atIndex:2];
                    [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:3];
                    [enc setBuffer:a->moe_out offset:0 atIndex:4];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((width + 63u) / 64u, wv->num_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    MSP_MARK(3);
                }

                uint32_t w_flags = ((w == first_nonempty_w && (desc->flags & 1u)) ? 1u : 0u)
                                 | ((w == last_nonempty_w && (desc->flags & 2u)) ? 2u : 0u);
                struct { uint32_t P, width, k, slot_base, slot_end, flags; } wp = {
                    (uint32_t)P, width, k, slot_off, slot_off + wv->total_slots, w_flags
                };
                if (ranked_mode) {
                    [enc setComputePipelineState:a->pso_moe_rank_store];
                    [enc setBuffer:a->moe_ranked offset:0 atIndex:0];
                    [enc setBuffer:a->moe_out offset:0 atIndex:1];
                    [enc setBuffer:a->moe_tok_slots offset:0 atIndex:2];
                    [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:a->pso_moe_wave_add];
                    [enc setBuffer:a->accum offset:0 atIndex:0];
                    [enc setBuffer:a->moe_out offset:0 atIndex:1];
                    [enc setBuffer:a->moe_tok_slots offset:0 atIndex:2];
                    [enc setBuffer:a->moe_sorted_wt offset:0 atIndex:3];
                    [enc setBytes:&wp length:sizeof(wp) atIndex:4];
                    [enc setBuffer:a->res_all offset:0 atIndex:5];
                    [enc setBuffer:a->sh_scale_all offset:0 atIndex:6];
                    [enc setBuffer:a->inj_all offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                MSP_MARK(4);

                tile_off += wv->num_tiles;
                slot_off += wv->total_slots;
            }
            if (ranked_mode && (desc->flags & 2u)) {
                if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                struct { uint32_t P, width, k, slot_base, slot_end, flags; } cp = {
                    (uint32_t)P, width, k, 0u, 0u, 0u
                };
                [enc setComputePipelineState:a->pso_moe_rank_combine];
                [enc setBuffer:a->accum offset:0 atIndex:0];
                [enc setBuffer:a->moe_ranked offset:0 atIndex:1];
                [enc setBuffer:a->top_wts_all offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc setBuffer:a->res_all offset:0 atIndex:4];
                [enc setBuffer:a->sh_scale_all offset:0 atIndex:5];
                [enc setBuffer:a->inj_all offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (desc->flags & 2u) {
            if (ranked_mode) {
                struct { uint32_t P, width, k, slot_base, slot_end, flags; } cp = {
                    (uint32_t)P, width, k, 0u, 0u, 0u
                };
                [enc setComputePipelineState:a->pso_moe_rank_combine];
                [enc setBuffer:a->accum offset:0 atIndex:0];
                [enc setBuffer:a->moe_ranked offset:0 atIndex:1];
                [enc setBuffer:a->top_wts_all offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc setBuffer:a->res_all offset:0 atIndex:4];
                [enc setBuffer:a->sh_scale_all offset:0 atIndex:5];
                [enc setBuffer:a->inj_all offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                // Fallback inject when no routed slots were present in this group.
                uint32_t ip[2] = {(uint32_t)P, width};
                [enc setComputePipelineState:a->pso_accum_inject];
                [enc setBuffer:a->res_all offset:0 atIndex:0];
                [enc setBuffer:a->accum offset:0 atIndex:1];
                [enc setBuffer:a->inj_all offset:0 atIndex:2];
                [enc setBytes:ip length:sizeof(ip) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        #undef MSP_MARK
        if (do_msp) {
            fprintf(stderr, "STAGE_PROF MOE   P=%zu waves=%zu tiles=%zu slots=%zu: shared=%.2f gather=%.2f gate_up=%.2f down=%.2f wave_add=%.2f (sum=%.2f)\n",
                    P, desc->num_waves, sum_tiles, sum_slots, msp_ms[0], msp_ms[1], msp_ms[2], msp_ms[3], msp_ms[4],
                    msp_ms[0]+msp_ms[1]+msp_ms[2]+msp_ms[3]+msp_ms[4]);
        }

        [enc endEncoding];
        #undef PREFILL_MOE_DRAIN_SHARED
        [cmd commit];
        bool can_async = ((desc->flags & 2u) != 0u) && (getenv("EMLX_PREFILL_SYNC_MOE") == NULL);
        if (can_async) {
            // Overlap GPU MoE execution with next layer's CPU pre-MoE prep on the same serial queue!
            a->pending_moe_cmd = cmd;
            return true;
        }
        [cmd waitUntilCompleted];
        linear->waits += 1;
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cmd.error.localizedDescription ?: @"Prefill MoE execution failed");
            return false;
        }
        return true;
    }
}

bool emlx_prefill_finish(void *handle, const PrefillFinalDesc *desc, float *out_hidden,
                         char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p || desc->count == 0 || (size_t)desc->start_tok + desc->count > a->cur_p) {
            report(error, capacity, @"Invalid prefill finish range");
            return false;
        }
        // Flush & prime any remaining Metal 4 residency entries (e.g., final layer GQA/QSA state)
        // overlapped with layer 39's async MoE execution before draining pending_moe_cmd!
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) {
                mtl4_prime_residency((EmlxMtl4State *)linear->mtl4, true);
            }
        }
#endif
        if (!prefill_drain_pending_moe(linear, a, error, capacity)) return false;
        size_t width = a->width;
        size_t ch = 4 * width;
        id<MTLBuffer> norm_buf = (__bridge id<MTLBuffer>)desc->norm_buf;
        if (!norm_buf) { report(error, capacity, @"Missing final mixer norm buffer"); return false; }

        *(uint32_t *)a->invalid_flag.contents = 0;
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) { report(error, capacity, @"Could not create prefill finish encoder"); return false; }

        // Process requested tail tokens in <= slab_cap slabs.
        size_t out_cursor = 0;
        uint32_t fin_slab = (uint32_t)a->slab_cap;
        for (uint32_t rel = 0; rel < desc->count; rel += fin_slab) {
            uint32_t m = MIN(fin_slab, desc->count - rel);
            size_t res_off = (size_t)(desc->start_tok + rel) * ch * sizeof(float);
            PrefillHcShape hc = {(uint32_t)width, 0u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc length:sizeof(hc) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm_buf offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(width/4, 1, 1)];

            if (!prefill_encode_proj(enc, a, &desc->hc_down, a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->hc_down_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            uint32_t down_dim = (uint32_t)desc->hc_down.rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, down_dim,
                                           0.25f, !prefill_proj_uses_half(&desc->hc_up) ? 1u : 0u);
            if (!prefill_encode_proj(enc, a, &desc->hc_up, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                     a->hc_up_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            // Zero inject logits for final mixer (unused by mix, checked finite)
            memset(a->hc_inj_tmp.contents, 0, (size_t)m * 4 * sizeof(float));
            uint32_t mix_dims[2] = {m, (uint32_t)width};
            [enc setComputePipelineState:a->pso_hc_mix];
            [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
            [enc setBuffer:a->hc_norm offset:0 atIndex:1];
            [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:3];
            [enc setBuffer:a->x_slab offset:0 atIndex:4];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
            [enc setBuffer:a->x_slab_h offset:0 atIndex:6];
            [enc setBuffer:a->x_slab_sum offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            linear->waits += 1;
            if (cmd.status != MTLCommandBufferStatusCompleted || *(uint32_t *)a->invalid_flag.contents != 0) {
                report(error, capacity, cmd.error.localizedDescription ?: @"Prefill final mixer failed");
                return false;
            }
            memcpy(out_hidden + out_cursor, a->x_slab.contents, (size_t)m * width * sizeof(float));
            out_cursor += (size_t)m * width;
            if (rel + m < desc->count) {
                cmd = sync_command_buffer(linear->queue);
                enc = [cmd computeCommandEncoder];
            }
        }
        return true;
    }
}

bool emlx_prefill_read_res(void *handle, uint32_t start_tok, uint32_t count, float *out_res,
                           char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p || count == 0 || (size_t)start_tok + count > a->cur_p || !out_res) {
            report(error, capacity, @"Invalid prefill residual read range");
            return false;
        }
        if (!prefill_drain_pending_moe(linear, a, error, capacity)) return false;
        size_t ch = 4u * a->width;
        size_t bytes = (size_t)count * ch * sizeof(float);
        id<MTLBuffer> tmp = [linear->queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!tmp) {
            report(error, capacity, @"Could not allocate prefill residual readback buffer");
            return false;
        }
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!cmd || !blit) {
            report(error, capacity, @"Could not create prefill residual blit encoder");
            return false;
        }
        [blit copyFromBuffer:a->res_all
                sourceOffset:(size_t)start_tok * ch * sizeof(float)
                    toBuffer:tmp
           destinationOffset:0
                        size:bytes];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        linear->waits += 1;
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cmd.error.localizedDescription ?: @"Prefill residual readback failed");
            return false;
        }
        memcpy(out_res, tmp.contents, bytes);
        return true;
    }
}
