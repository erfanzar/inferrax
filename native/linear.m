#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <arm_neon.h>
#include <mach/mach.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

typedef struct {
    uint32_t cols, bits, group, format;
    size_t weight_stride, param_stride;
    float silu_scale;
    uint32_t lane_tile;
    uint32_t quant_fmt;    // 0 = legacy affine/dense; >0 = 1 + QuantFormatCode
    float tensor_scale;    // NVFP4 global tensor scale (1.0 otherwise)
} Layout;

typedef struct {
    Layout layout;
    size_t rows;
    const float *x;
    const uint8_t *data, *scales, *biases;
    float *output;
    void *packed;
    size_t packed_offset;
} Projection;

typedef struct {
    size_t input, weights, result, scales, biases, end;
    bool direct;
} Slice;

typedef struct {
    float *output;
    size_t offset, bytes;
} ResultCopy;

typedef struct {
    uint32_t enabled;
    uint32_t count;
    uint32_t n_branches;
    uint32_t pad;
    int8_t parent[16];
    uint8_t depth[16];
    uint16_t anc_mask[16];
    uint8_t branch_len[16];
    uint8_t branch_fork[16];
    uint8_t branch_nodes[16][16];
} TreeMeta;

typedef struct {
    uint32_t keep;
    uint32_t has_src;
    uint32_t src_qk_slot;
    uint32_t base_pos;
    uint32_t path[16];
} TreeAcceptPath;

enum { SimdWidth = 32, ApplyBatchBytes = 32 * 1024 * 1024, BatchBytes = 64 * 1024 * 1024, BufferAlignment = 256 };
enum { Dense, Affine, SwiGlu, ExpertGrid, DeltaConv, DeltaPrepare, DeltaUpdate, DeltaGate,
       DeltaConvPrepare, DeltaUpdateGate, DeltaAllPair, DeltaAllHead, DeltaAllHead1,
       GqaPrepare, GqaScores, GqaSoftmax, GqaMix, GqaFused, GqaFused512, GqaFlash, GqaFlashSplit, GqaFlashSplit2, GqaFlashSplit3, GqaFlashSplit4, GqaFlashSplitH1, GqaFlashSplitH2, GqaFlashSplitH3, GqaFlashSplitH4, GqaFlashSplitSram, GqaFlashReduce, GqaAll1, HcNorm, HcNorm2048, HcNorm2048Moe, HcMix, AffineTile,
       ResidentSelect, ResidentSelect256, ResidentSelectMatch256, ResidentExpert, ResidentCombine, ResidentDownCombine,
       ResidentMatch, ResidentPairedGateUp, ResidentPairedGateUp4, ResidentPairedGateUpLo, ResidentPairedGateUpMid, ResidentPairedGateUpHi, ResidentPairedDown, ResidentPairedDownR4, ResidentPairedDownLo, ResidentPairedDownMid, ResidentPairedDownHi, ResidentSharedGateUp, ResidentSharedGateUpK2, ResidentSharedGateUpK4, ResidentSharedGateUpQ8, ResidentGateUpFlex, ResidentDownFlex, GreedyTiles, SampleTiles, SampleMerge, DeltaRepairKernel,
       PleGateNorm, PleConvAdd,
       DFlashNorm, DFlashConv, DFlashConvResNorm, DFlashCtxKv, DFlashAttn, DFlashAttn128, DFlashAttn128Q4, DFlashAttn128BlkSplit, DFlashAttn128BlkReduce, DFlashTopkTiles, DFlashTopkMerge,
       AffineLanesK8,
       AffineMultiK8R1,
       AffineByteK8,
       QsaPrepareQk,
       QsaPoolBlocks,
       QsaScoreBlocks,
       QsaTopkBlocks,
       QsaUnionVerifyBlocks,
       GqaQsaSparseAttn,
       GqaQsaSparseKv,
       GqaQsaSparseSplit,
       GqaQsaSparseSplitMulti,
       GqaQsaSparseSplitSram,
       GqaPrepareMrope,
       QsaPrepareQkMrope,
       QsaPoolBlocksMrope,
       DeltaConvTree,
       DeltaUpdateTree,
       DeltaAllHeadTree,
       GqaPrepareTree,
       QsaPrepareQkTree,
       GqaTreeAttn,
       GqaTreeCompact,
       PleConvAddTree,
       PleTreeCompact,
       HcUpMix16,
       HcUpMix,
       AffineLanes = HcUpMix + 8,
       AffineLanesK4 = AffineLanes + 12,
       AffinePairs = AffineLanesK4 + 8,
       AffinePairsHalf = AffinePairs + 8,
       AffinePairsK4 = AffinePairsHalf + 8,
       AffineQuadsK4 = AffinePairsK4 + 8,
       AffineQuads = AffineQuadsK4 + 8,
       AffineMultiPairs = AffineQuads + 8,
       AffineMultiPairsHalf = AffineMultiPairs + 8,
       AffineMultiQuads = AffineMultiPairsHalf + 8,
       AffineMultiK4 = AffineMultiQuads + 8,
       AffineMultiK4R2 = AffineMultiK4 + 8,
       AffineMultiK8R2 = AffineMultiK4R2 + 8,
       AffineMultiK8Half = AffineMultiK8R2 + 8,
       AffineByte = AffineMultiK8Half + 8,
       AffineBytePairs = AffineByte + 8,
       AffineByteK4 = AffineBytePairs + 8,
       Affine3Bit = AffineByteK4 + 8,
       Affine3BitPairs = Affine3Bit + 8,
       Affine5Bit = Affine3BitPairs + 8,
       Affine5BitPairs = Affine5Bit + 8,
       Affine6Bit = Affine5BitPairs + 8,
       Affine6BitPairs = Affine6Bit + 8,
       DenseBf16K4 = Affine6BitPairs + 8,
       DFlashGemm = DenseBf16K4 + 8,
       DFlashGemmK4 = DFlashGemm + 8,
       DFlashSwiGlu = DFlashGemmK4 + 8,
       DFlashQ8Gemm = DFlashSwiGlu + 8,
       DFlashQ8GemmK4 = DFlashQ8Gemm + 8,
       DFlashQ8SwiGlu = DFlashQ8GemmK4 + 8,
       DFlashBf16Multi = DFlashQ8SwiGlu + 8,
       DFlashQ8Multi = DFlashBf16Multi + 8,
       DFlashQ4Gemm = DFlashQ8Multi + 8,
       DFlashQ4Quad = DFlashQ4Gemm + 8,
       DFlashQ4GemmK4 = DFlashQ4Quad + 8,
       DFlashQ4SwiGlu = DFlashQ4GemmK4 + 8,
       DFlashQ4Multi = DFlashQ4SwiGlu + 8,
       DFlashHeadHalf = DFlashQ4Multi + 8,
       PipelineCount = DFlashHeadHalf + 8 };
// Tile width is a function constant so small grids do not pay the register
// cost of wider paths.
static const uint32_t LaneTiles[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
static const uint32_t PairTiles[] = {1, 2, 3, 4, 5, 6, 7, 8};

static void report(char *error, size_t capacity, NSString *message) {
    if (error && capacity) {
        snprintf(error, capacity, "%s", message.UTF8String ?: "Metal linear error");
    }
}

#include "mtl4.inc"

@interface EmlxPrivPool : NSObject {
@public
    NSMutableArray<id<MTLBuffer>> *bufs;
    size_t bytes;
}
@end
@implementation EmlxPrivPool
- (void)dealloc {
    for (id<MTLBuffer> b in bufs) mtl4_untrack_buffer(b);
}
@end

@interface EmlxLinear : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLLibrary> nax_library;
    id mtl4;
    id m5;
    id q35;
    id ops;
    id ds;
    id prefill_arena;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *quant_psos;
    uint32_t act_quant; // 0=Off, 1=Auto, 2=Int8, 3=Fp8, 4=MxFp4
    bool has_metal40;
    bool has_metal41;
    bool has_native_nax;
    bool has_macos_27_3;
    EmlxPrivPool *priv_pool;
    id<MTLComputePipelineState> pipelines[PipelineCount];
    id<MTLComputePipelineState> u4_nax_128;
    id<MTLComputePipelineState> u4_nax_64;
    id<MTLComputePipelineState> u4_nax_reduce;
    id<MTLComputePipelineState> u4_nax_multi_128;
    id<MTLComputePipelineState> u4_nax_multi_64;
    id<MTLComputePipelineState> u4_nax_multi_reduce;
    id<MTLComputePipelineState> u4_nax_half_128;
    id<MTLComputePipelineState> u56_nax_half_16x32;
    id<MTLComputePipelineState> u4_nax_xsum_h;
    id<MTLComputePipelineState> u4_nax_half_128_xsum;
    id<MTLComputePipelineState> u4_nax_multi_half_128_xsum;
    id<MTLComputePipelineState> u4_nax_prep_x_f16;
    id<MTLComputePipelineState> u4_nax_multi_f16_64;
    id<MTLComputePipelineState> u4_nax_f16_64;
    id<MTLComputePipelineState> u4_nax_inline_f16_128;
    id<MTLComputePipelineState> qsa_score_blocks_nax;
    id<MTLComputePipelineState> qsa_score_q8_tile;
    id<MTLComputePipelineState> qsa_union_q8_pairs;
    id<MTLComputePipelineState> gqa_qsa_sparse_split_nax;
    id<MTLComputePipelineState> resident_down_nax;
    id<MTLComputePipelineState> resident_gate_up_q8_k4;
    id<MTLComputePipelineState> resident_gate_up_q8_packed;
    id<MTLComputePipelineState> resident_down_q8_packed;
    id<MTLBuffer> nax_scratch;
    id<MTLBuffer> quant_scratch;
    id<MTLBuffer> qsa_scores;
    id<MTLBuffer> qsa_sel_blocks;
    id<MTLBuffer> staging;
    uint64_t waits;
    uint64_t batched_dispatches;
}
@end
@implementation EmlxLinear
- (void)dealloc {
    mtl4_untrack_buffer(staging);
    mtl4_untrack_buffer(nax_scratch);
    mtl4_untrack_buffer(quant_scratch);
    mtl4_untrack_buffer(qsa_scores);
    mtl4_untrack_buffer(qsa_sel_blocks);
    q35 = nil;
    m5 = nil;
    ops = nil;
    ds = nil;
    mtl4 = nil;
}
@end

static inline void linear_drain_mtl4_repair(EmlxLinear *linear) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (linear && linear->mtl4) {
        if (@available(macOS 26.0, *)) {
            mtl4_drain_repair((EmlxMtl4State *)linear->mtl4);
        }
    }
#else
    (void)linear;
#endif
}

static inline void linear_drain_mtl4_all(EmlxLinear *linear) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (linear && linear->mtl4) {
        if (@available(macOS 26.0, *)) {
            mtl4_drain_all((EmlxMtl4State *)linear->mtl4);
        }
    }
#else
    (void)linear;
#endif
}

static inline id<MTLCommandBuffer> sync_command_buffer(id<MTLCommandQueue> queue) {
    return [queue commandBufferWithUnretainedReferences] ?: [queue commandBuffer];
}

// Forward declarations for modular QuantFormat kernels defined in quant.inc.
static inline bool quant_layout_offsets(uint32_t fmt, uint32_t rows, uint32_t cols,
                                        size_t *scales_off, size_t *biases_off, size_t *total_bytes);
static inline size_t quant_work_bytes_needed(uint32_t inputs, uint32_t rows, uint32_t cols);
static id<MTLBuffer> quant_ensure_scratch(EmlxLinear *linear, size_t bytes);
static bool encode_quant_matmul(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                uint32_t fmt, uint32_t x_f16, uint32_t out_f16,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> w_buf, size_t w_off,
                                id<MTLBuffer> y_buf, size_t y_off,
                                uint32_t cols, uint32_t rows, uint32_t inputs,
                                float tensor_scale,
                                id<MTLBuffer> work_buf, size_t work_off, size_t work_bytes,
                                uint32_t force_mode);
static bool encode_quant_post_act(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                  NSString *kname, id<MTLBuffer> buf0, size_t off0,
                                  id<MTLBuffer> buf1, size_t off1, uint32_t count, float scale);

static inline void staging_barrier(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> res = linear->staging;
    [encoder memoryBarrierWithResources:&res count:1];
}

static inline int emlx_requested_metal_cap(void) {
    const char *env = getenv("EMLX_METAL_VERSION");
    if (!env || !env[0]) return 410;
    if (env[0] == '3') return 320;
    if (strcmp(env, "4.0") == 0 || strcmp(env, "400") == 0) return 400;
    return 410;
}

uint32_t emlx_metal_runtime_version(void) {
    int cap = emlx_requested_metal_cap();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (cap >= 410) {
        if (@available(macOS 27.0, *)) return 410u;
    }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (cap >= 400) {
        if (@available(macOS 26.0, *)) return 400u;
    }
#endif
    return 320u;
}

void *emlx_linear_create(const char *shader_source, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        EmlxLinear *linear = [EmlxLinear new];
        if (!device || !linear) {
            report(error, capacity, @"Could not initialize Metal linear device");
            return NULL;
        }
        linear->queue = [device newCommandQueue];
        linear->quant_psos = [NSMutableDictionary dictionary];
        linear->act_quant = 1u; // Auto
        linear->has_metal40 = false;
        linear->has_metal41 = false;
        NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
        linear->has_macos_27_3 = (os.majorVersion > 27) || (os.majorVersion == 27 && os.minorVersion >= 3);
        bool native_nax = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            native_nax = [device supportsFamily:MTLGPUFamilyApple10];
        }
#endif
        const char *force_nax = getenv("EMLX_FORCE_NATIVE_NAX");
        if (force_nax && force_nax[0] == '0') native_nax = false;
        else if (force_nax && force_nax[0] == '1') native_nax = true;
        linear->has_native_nax = native_nax;
        linear->priv_pool = [EmlxPrivPool new];
        linear->priv_pool->bufs = [NSMutableArray array];
        linear->priv_pool->bytes = 0;
        NSString *source = [NSString stringWithUTF8String:shader_source];
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (!linear->queue || !source || !options) {
            report(error, capacity, @"Could not initialize Metal linear queue or shader options");
            return NULL;
        }
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        options.mathMode = MTLMathModeSafe;
#else
        options.fastMathEnabled = NO;
#endif
        int metal_cap = emlx_requested_metal_cap();
        NSError *issue = nil;
        id<MTLLibrary> library = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
        if (metal_cap >= 410) {
            if (@available(macOS 27.0, *)) {
                options.languageVersion = MTLLanguageVersion4_1;
                library = [device newLibraryWithSource:source options:options error:&issue];
                if (library) {
                    linear->has_metal41 = true;
                    linear->has_metal40 = true;
                } else if (issue) {
                    fprintf(stderr, "Metal 4.1 library compile error: %s\n", issue.localizedDescription.UTF8String);
                }
            }
        }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (!library && metal_cap >= 400) {
            if (@available(macOS 26.0, *)) {
                options.languageVersion = MTLLanguageVersion4_0;
                issue = nil;
                library = [device newLibraryWithSource:source options:options error:&issue];
                if (library) {
                    linear->has_metal40 = true;
                } else if (issue) {
                    fprintf(stderr, "Metal 4.0 library compile error: %s\n", issue.localizedDescription.UTF8String);
                }
            }
        }
#endif
        if (!library) {
            // Fall back to default Metal language version if Metal 4 isn't supported.
            options.languageVersion = MTLLanguageVersion3_2;
            issue = nil;
            library = [device newLibraryWithSource:source options:options error:&issue];
        }
        if (!library) {
            report(error, capacity, issue.localizedDescription ?: @"Metal linear shader compilation failed");
            return NULL;
        }
        linear->library = library;
        NSString *names[] = {@"dense_gemv", @"affine_gemv", @"swiglu", @"expert_grid", @"delta_conv", @"delta_prepare",
                             @"delta_update", @"delta_gate", @"delta_conv_prepare", @"delta_update_gate", @"delta_all_pair", @"delta_all_head", @"delta_all_head_1",
                             @"gqa_prepare", @"gqa_scores",
                             @"gqa_softmax", @"gqa_mix", @"gqa_fused", @"gqa_fused512", @"gqa_flash", @"gqa_flash_split", @"gqa_flash_split_2", @"gqa_flash_split_3", @"gqa_flash_split_4", @"gqa_flash_split_h1", @"gqa_flash_split_h2", @"gqa_flash_split_h3", @"gqa_flash_split_h4", @"gqa_flash_split_sram", @"gqa_flash_reduce", @"gqa_all_1", @"hc_norm", @"hc_norm_2048", @"hc_norm_2048_moe", @"hc_mix", @"affine_tile",
                             @"resident_select", @"resident_select_256", @"resident_select_match_256", @"resident_expert", @"resident_combine", @"resident_down_combine",
                             @"resident_match", @"resident_paired_gate_up", @"resident_paired_gate_up_4", @"resident_paired_gate_up_lo", @"resident_paired_gate_up_mid", @"resident_paired_gate_up_hi", @"resident_paired_down", @"resident_paired_down_r4", @"resident_paired_down_lo", @"resident_paired_down_mid", @"resident_paired_down_hi", @"resident_shared_gate_up", @"resident_shared_gate_up_k2", @"resident_shared_gate_up_k4", @"resident_shared_gate_up_q8", @"resident_gate_up_flex", @"resident_down_flex", @"greedy_tiles", @"sample_tiles", @"sample_merge", @"delta_repair",
                             @"ple_gate_norm", @"ple_conv_add",
                             @"dflash_rms_norm", @"dflash_conv", @"dflash_conv_res_norm", @"dflash_ctx_kv_write",
                             @"dflash_attn", @"dflash_attn_128", @"dflash_attn_128_q4", @"dflash_attn_128_blk_split", @"dflash_attn_128_blk_reduce", @"dflash_topk_tiles", @"dflash_topk_merge",
                             @"affine_lanes_k8", @"affine_multi_k8_r1", @"affine_byte_k8",
                             @"qsa_prepare_qk", @"qsa_pool_blocks", @"qsa_score_blocks", @"qsa_topk_blocks", @"qsa_union_verify_blocks", @"gqa_qsa_sparse_attn", @"gqa_qsa_sparse_kv", @"gqa_qsa_sparse_split", @"gqa_qsa_sparse_split_multi", @"gqa_qsa_sparse_split_sram",
                             @"gqa_prepare_mrope", @"qsa_prepare_qk_mrope", @"qsa_pool_blocks_mrope",
                             @"delta_conv_tree", @"delta_update_tree", @"delta_all_head_tree",
                             @"gqa_prepare_tree", @"qsa_prepare_qk_tree", @"gqa_tree_attn", @"gqa_tree_compact",
                             @"ple_conv_add_tree", @"ple_tree_compact", @"hc_up_mix_16"};
        _Static_assert(sizeof(names) / sizeof(*names) == HcUpMix, "missing Metal pipeline");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineLanes - HcUpMix, "missing hc up mix tile");
        _Static_assert(sizeof(LaneTiles) / sizeof(*LaneTiles) == AffineLanesK4 - AffineLanes, "missing lane tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffinePairs - AffineLanesK4, "missing k4 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffinePairsHalf - AffinePairs, "missing pair tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffinePairsK4 - AffinePairsHalf, "missing pair half tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineQuadsK4 - AffinePairsK4, "missing pair k4 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineQuads - AffineQuadsK4, "missing quad k4 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiPairs - AffineQuads, "missing quad tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiPairsHalf - AffineMultiPairs, "missing multi pair tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiQuads - AffineMultiPairsHalf, "missing multi pair half tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiK4 - AffineMultiQuads, "missing multi quad tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiK4R2 - AffineMultiK4, "missing multi k4 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiK8R2 - AffineMultiK4R2, "missing multi k4 r2 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineMultiK8Half - AffineMultiK8R2, "missing multi k8 r2 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineByte - AffineMultiK8Half, "missing multi k8 half tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineBytePairs - AffineByte, "missing byte tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == AffineByteK4 - AffineBytePairs, "missing byte pairs tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine3Bit - AffineByteK4, "missing byte k4 tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine3BitPairs - Affine3Bit, "missing 3bit tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine5Bit - Affine3BitPairs, "missing 3bit pairs tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine5BitPairs - Affine5Bit, "missing 5bit tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine6Bit - Affine5BitPairs, "missing 5bit pairs tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == Affine6BitPairs - Affine6Bit, "missing 6bit tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == DenseBf16K4 - Affine6BitPairs, "missing 6bit pairs tile");
        _Static_assert(sizeof(PairTiles) / sizeof(*PairTiles) == DFlashGemm - DenseBf16K4, "missing dense bf16 k4 tile");
        for (NSUInteger i = 0; i < PipelineCount; ++i) {
            NSString *name = i < HcUpMix ? names[i]
                           : i < AffineLanes ? @"hc_up_mix"
                           : i < AffineLanesK4 ? @"affine_lanes"
                           : i < AffinePairs ? @"affine_lanes_k4"
                           : i < AffinePairsHalf ? @"affine_pairs"
                           : i < AffinePairsK4 ? @"affine_pairs_half"
                           : i < AffineQuadsK4 ? @"affine_pairs_k4"
                           : i < AffineQuads ? @"affine_quads_k4"
                           : i < AffineMultiPairs ? @"affine_quads"
                           : i < AffineMultiPairsHalf ? @"affine_multi_pairs"
                           : i < AffineMultiQuads ? @"affine_multi_pairs_half"
                           : i < AffineMultiK4 ? @"affine_multi_quads"
                           : i < AffineMultiK4R2 ? @"affine_multi_k4"
                           : i < AffineMultiK8R2 ? @"affine_multi_k4_r2"
                           : i < AffineMultiK8Half ? @"affine_multi_k8_r2"
                           : i < AffineByte ? @"affine_multi_k8_half"
                           : i < AffineBytePairs ? @"affine_byte_tile"
                           : i < AffineByteK4 ? @"affine_byte_pairs"
                           : i < Affine3Bit ? @"affine_byte_k4"
                           : i < Affine3BitPairs ? @"affine_3bit_tile"
                           : i < Affine5Bit ? @"affine_3bit_pairs"
                           : i < Affine5BitPairs ? @"affine_5bit_tile"
                           : i < Affine6Bit ? @"affine_5bit_pairs"
                           : i < Affine6BitPairs ? @"affine_6bit_tile"
                           : i < DenseBf16K4 ? @"affine_6bit_pairs"
                           : i < DFlashGemm ? @"dense_bf16_k4"
                           : i < DFlashGemmK4 ? @"dflash_bf16_gemm"
                           : i < DFlashSwiGlu ? @"dflash_bf16_gemm_k4"
                           : i < DFlashQ8Gemm ? @"dflash_bf16_swiglu"
                           : i < DFlashQ8GemmK4 ? @"dflash_q8_gemm"
                           : i < DFlashQ8SwiGlu ? @"dflash_q8_gemm_k4"
                           : i < DFlashBf16Multi ? @"dflash_q8_swiglu"
                           : i < DFlashQ8Multi ? @"dflash_bf16_multi"
                           : i < DFlashQ4Gemm ? @"dflash_q8_multi"
                           : i < DFlashQ4Quad ? @"dflash_q4_gemm"
                           : i < DFlashQ4GemmK4 ? @"dflash_q4_gemm_quad"
                           : i < DFlashQ4SwiGlu ? @"dflash_q4_gemm_k4"
                           : i < DFlashQ4Multi ? @"dflash_q4_swiglu"
                           : i < DFlashHeadHalf ? @"dflash_q4_multi"
                           : @"dflash_head_half";
            id<MTLFunction> fn;
            if (i < HcUpMix) fn = [library newFunctionWithName:name];
            else if (i < DFlashGemm) {
                uint32_t val = i < AffineLanes ? PairTiles[i - HcUpMix]
                             : i < AffineLanesK4 ? LaneTiles[i - AffineLanes]
                             : i < AffinePairs ? PairTiles[i - AffineLanesK4]
                             : i < AffinePairsHalf ? PairTiles[i - AffinePairs]
                             : i < AffinePairsK4 ? PairTiles[i - AffinePairsHalf]
                             : i < AffineQuadsK4 ? PairTiles[i - AffinePairsK4]
                             : i < AffineQuads ? PairTiles[i - AffineQuadsK4]
                             : i < AffineMultiPairs ? PairTiles[i - AffineQuads]
                             : i < AffineMultiPairsHalf ? PairTiles[i - AffineMultiPairs]
                             : i < AffineMultiQuads ? PairTiles[i - AffineMultiPairsHalf]
                             : i < AffineMultiK4 ? PairTiles[i - AffineMultiQuads]
                             : i < AffineMultiK4R2 ? PairTiles[i - AffineMultiK4]
                             : i < AffineMultiK8R2 ? PairTiles[i - AffineMultiK4R2]
                             : i < AffineMultiK8Half ? PairTiles[i - AffineMultiK8R2]
                             : i < AffineByte ? PairTiles[i - AffineMultiK8Half]
                             : i < AffineBytePairs ? PairTiles[i - AffineByte]
                             : i < AffineByteK4 ? PairTiles[i - AffineBytePairs]
                             : i < Affine3Bit ? PairTiles[i - AffineByteK4]
                             : i < Affine3BitPairs ? PairTiles[i - Affine3Bit]
                             : i < Affine5Bit ? PairTiles[i - Affine3BitPairs]
                             : i < Affine5BitPairs ? PairTiles[i - Affine5Bit]
                             : i < Affine6Bit ? PairTiles[i - Affine5BitPairs]
                             : i < Affine6BitPairs ? PairTiles[i - Affine6Bit]
                             : i < DenseBf16K4 ? PairTiles[i - Affine6BitPairs]
                             : PairTiles[i - DenseBf16K4];
                MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                [values setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
                fn = [library newFunctionWithName:name constantValues:values error:&issue];
            } else {
                uint32_t m = (uint32_t)(i < DFlashGemmK4 ? (i - DFlashGemm + 1)
                                      : i < DFlashSwiGlu ? (i - DFlashGemmK4 + 1)
                                      : i < DFlashQ8Gemm ? (i - DFlashSwiGlu + 1)
                                      : i < DFlashQ8GemmK4 ? (i - DFlashQ8Gemm + 1)
                                      : i < DFlashQ8SwiGlu ? (i - DFlashQ8GemmK4 + 1)
                                      : i < DFlashBf16Multi ? (i - DFlashQ8SwiGlu + 1)
                                      : i < DFlashQ8Multi ? (i - DFlashBf16Multi + 1)
                                      : i < DFlashQ4Gemm ? (i - DFlashQ8Multi + 1)
                                      : i < DFlashQ4Quad ? (i - DFlashQ4Gemm + 1)
                                      : i < DFlashQ4GemmK4 ? (i - DFlashQ4Quad + 1)
                                      : i < DFlashQ4SwiGlu ? (i - DFlashQ4GemmK4 + 1)
                                      : i < DFlashQ4Multi ? (i - DFlashQ4SwiGlu + 1)
                                      : i < DFlashHeadHalf ? (i - DFlashQ4Multi + 1)
                                      : (i - DFlashHeadHalf + 1));
                MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                [values setConstantValue:&m type:MTLDataTypeUInt atIndex:1];
                fn = [library newFunctionWithName:name constantValues:values error:&issue];
            }
            if (!fn) {
                report(error, capacity, issue.localizedDescription ?: [NSString stringWithFormat:@"Missing Metal kernel %@", name]);
                return NULL;
            }
            id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&issue];
            if (!pipeline) {
                report(error, capacity, issue.localizedDescription ?: @"Metal linear pipeline creation failed");
                return NULL;
            }
            if (pipeline.threadExecutionWidth != SimdWidth || pipeline.maxTotalThreadsPerThreadgroup < SimdWidth) {
                report(error, capacity, @"Metal linear kernels require 32-thread SIMD groups");
                return NULL;
            }
            linear->pipelines[i] = pipeline;
        }
        // Use the same safe-math library as the original Q8 K4 reduction.
        // The flex pipeline remains available for A/B tests and unsupported devices.
        if (!getenv("INFERRAX_DISABLE_Q8_PARALLEL")) {
            id<MTLFunction> fn = [library newFunctionWithName:@"resident_gate_up_q8_k4"];
            NSError *q8_error = nil;
            id<MTLComputePipelineState> gu = fn ? [device newComputePipelineStateWithFunction:fn error:&q8_error] : nil;
            if (gu && gu.threadExecutionWidth == SimdWidth && gu.maxTotalThreadsPerThreadgroup >= 128) {
                linear->resident_gate_up_q8_k4 = gu;
            } else if (q8_error) {
                fprintf(stderr, "resident_gate_up_q8_k4 unavailable, using flex: %s\n",
                        q8_error.localizedDescription.UTF8String);
            }
        }
        const char *wide_env = getenv("INFERRAX_Q8_WIDE_PREFILL");
        bool wide_prefill = wide_env && !strcmp(wide_env, "1");
        if (wide_prefill) {
            id<MTLFunction> fn = [library newFunctionWithName:@"qsa_score_q8_tile"];
            id<MTLComputePipelineState> score = fn ? [device newComputePipelineStateWithFunction:fn error:nil] : nil;
            if (score && score.threadExecutionWidth == SimdWidth && score.maxTotalThreadsPerThreadgroup >= 128) {
                linear->qsa_score_q8_tile = score;
            }
            id<MTLFunction> pair_fn = [library newFunctionWithName:@"qsa_union_q8_pairs"];
            id<MTLComputePipelineState> pairs = pair_fn ? [device newComputePipelineStateWithFunction:pair_fn error:nil] : nil;
            if (pairs && pairs.threadExecutionWidth == SimdWidth && pairs.maxTotalThreadsPerThreadgroup >= 256 &&
                pairs.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength) {
                linear->qsa_union_q8_pairs = pairs;
            }
        }
        if (wide_prefill && linear->resident_gate_up_q8_k4) {
            id<MTLFunction> g = [library newFunctionWithName:@"resident_gate_up_q8_packed"];
            id<MTLFunction> d = [library newFunctionWithName:@"resident_down_q8_packed"];
            id<MTLComputePipelineState> gu = g ? [device newComputePipelineStateWithFunction:g error:nil] : nil;
            id<MTLComputePipelineState> dn = d ? [device newComputePipelineStateWithFunction:d error:nil] : nil;
            if (gu && dn && gu.threadExecutionWidth == SimdWidth && dn.threadExecutionWidth == SimdWidth &&
                gu.maxTotalThreadsPerThreadgroup >= 128 && dn.maxTotalThreadsPerThreadgroup >= 128) {
                linear->resident_gate_up_q8_packed = gu;
                linear->resident_down_q8_packed = dn;
            }
        }
        // Fast-Math prefill & NAX library (Metal 4.1 / 4.0 MPP or Metal 3.2 simdgroup_matrix).
        {
            id<MTLLibrary> naxLib = library;
            MTLCompileOptions *naxOpts = [MTLCompileOptions new];
            if (naxOpts) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
                if (linear->has_metal41) {
                    if (@available(macOS 27.0, *)) naxOpts.languageVersion = MTLLanguageVersion4_1;
                } else
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                if (linear->has_metal40) {
                    if (@available(macOS 26.0, *)) naxOpts.languageVersion = MTLLanguageVersion4_0;
                } else
#endif
                {
                    naxOpts.languageVersion = MTLLanguageVersion3_2;
                }
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
                naxOpts.mathMode = MTLMathModeFast;
#else
                naxOpts.fastMathEnabled = YES;
#endif
                NSError *naxErr = nil;
                id<MTLLibrary> fastLib = [device newLibraryWithSource:source options:naxOpts error:&naxErr];
                if (fastLib) naxLib = fastLib;
                else if (naxErr) fprintf(stderr, "Metal 4.1 nax_library compile error: %s\n", naxErr.localizedDescription.UTF8String);
            }
            id<MTLFunction> fn;
            linear->nax_library = naxLib;
            // Gate Apple10 hardware NAX decode/verify pipelines so M1-M4 on macOS 26/27
            // stay on fast SIMD kernels instead of slow emulated NAX.
            if (linear->has_native_nax) {
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_inline_128"]))
                    linear->u4_nax_128 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_inline_64"]))
                    linear->u4_nax_64 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_reduce_splitk"]))
                    linear->u4_nax_reduce = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_multi_inline_128"]))
                    linear->u4_nax_multi_128 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_multi_inline_64"]))
                    linear->u4_nax_multi_64 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_multi_reduce"]))
                    linear->u4_nax_multi_reduce = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_half_128"]))
                    linear->u4_nax_half_128 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"ops_affine56_dflash_head_16x32"]))
                    linear->u56_nax_half_16x32 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_xsum_h"]))
                    linear->u4_nax_xsum_h = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_half_128_xsum"]))
                    linear->u4_nax_half_128_xsum = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_multi_half_128_xsum"]))
                    linear->u4_nax_multi_half_128_xsum = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_prep_x_f16"]))
                    linear->u4_nax_prep_x_f16 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_multi_f16_64"]))
                    linear->u4_nax_multi_f16_64 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_f16_64"]))
                    linear->u4_nax_f16_64 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"u4_nax_inline_f16_128"]))
                    linear->u4_nax_inline_f16_128 = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"qsa_score_blocks_nax"]))
                    linear->qsa_score_blocks_nax = [device newComputePipelineStateWithFunction:fn error:nil];
                if ((fn = [naxLib newFunctionWithName:@"gqa_qsa_sparse_split_nax"])) {
                    NSError *psoErr = nil;
                    linear->gqa_qsa_sparse_split_nax = [device newComputePipelineStateWithFunction:fn error:&psoErr];
                    if (!linear->gqa_qsa_sparse_split_nax && psoErr)
                        fprintf(stderr, "gqa_qsa_sparse_split_nax PSO error: %s\n", psoErr.localizedDescription.UTF8String);
                }
                if ((fn = [naxLib newFunctionWithName:@"resident_paired_down_nax"]))
                    linear->resident_down_nax = [device newComputePipelineStateWithFunction:fn error:nil];
            }
        }
        linear->nax_scratch = [device newBufferWithLength:(4u << 20) options:MTLResourceStorageModePrivate];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            EmlxMtl4State *m4s = mtl4_state_create(device, (2u << 20), true);
            if (m4s) {
                id<MTLFunction> wfn = [library newFunctionWithName:@"mtl4_wake_noop"];
                if (wfn) m4s->wake_pso = [device newComputePipelineStateWithFunction:wfn error:nil];
            }
            linear->mtl4 = m4s;
        }
#endif
        return (__bridge_retained void *)linear;
    }
}

// Every staging region starts on a 256-byte boundary, including unaligned source
// slices. Subtraction/division checks avoid overflow while planning huge rows.
static bool region(size_t *cursor, size_t count, size_t stride, size_t limit, size_t *offset) {
    if (*cursor > limit) return false;
    size_t pad = (BufferAlignment - *cursor % BufferAlignment) % BufferAlignment;
    if (pad > limit - *cursor) return false;
    size_t start = *cursor + pad;
    if (!stride || count > (limit - start) / stride) return false;
    *offset = start;
    *cursor = start + count * stride;
    return true;
}

static bool plan(Layout s, size_t rows, size_t inputs, size_t cursor, size_t limit, Slice *slice) {
    if (!region(&cursor, s.cols, inputs * sizeof(float), limit, &slice->input) ||
        !region(&cursor, rows, s.weight_stride, limit, &slice->weights) ||
        !region(&cursor, rows, inputs * sizeof(float), limit, &slice->result)) return false;
    if (s.bits && (!region(&cursor, rows, s.param_stride, limit, &slice->scales) ||
                   !region(&cursor, rows, s.param_stride, limit, &slice->biases))) return false;
    slice->end = cursor;
    return true;
}

// Store a whole projection in one Metal buffer. The same layout calculation
// is used at upload and binding time. Only the activations need staging.
static bool packed_regions(size_t weights, size_t params, size_t limit, Slice *slice) {
    size_t cursor = 0;
    if (!region(&cursor, weights, 1, limit, &slice->weights)) return false;
    if (params && (!region(&cursor, params, 1, limit, &slice->scales) ||
                   !region(&cursor, params, 1, limit, &slice->biases))) return false;
    slice->end = cursor;
    return true;
}

// Transpose each 8 x 32 stripe of nibbles so one uint contains an entire
// lane's work. The source can be unaligned mmap data or the destination itself.
void emlx_pack_lanes(uint8_t *dst, const uint8_t *src, size_t bytes) {
    const uint8x16_t mask = vdupq_n_u8(15);
    for (size_t i = 0; i < bytes; i += 128) {
        uint8x16x4_t lo, hi;
        for (size_t j = 0; j < 4; ++j) {
            uint8x16_t a = vld1q_u8(src + i + 32 * j);
            uint8x16_t b = vld1q_u8(src + i + 32 * j + 16);
            uint8x16_t even = vorrq_u8(vandq_u8(a, mask), vshlq_n_u8(b, 4));
            uint8x16_t odd = vorrq_u8(vshrq_n_u8(a, 4), vbicq_u8(b, mask));
            lo.val[j] = vzip1q_u8(even, odd);
            hi.val[j] = vzip2q_u8(even, odd);
        }
        vst4q_u8(dst + i, lo);
        vst4q_u8(dst + i + 64, hi);
    }
}

void *emlx_pack_weights(void *handle, const uint8_t *weights, size_t bytes,
                        const uint8_t *scales, const uint8_t *biases, size_t params,
                        size_t budget, size_t *used, bool lanes) {
    @autoreleasepool {
        if (lanes && bytes % 128) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        Slice layout = {0};
        if (!packed_regions(bytes, params, MIN(budget, device.maxBufferLength), &layout)) return NULL;
        id<MTLBuffer> buffer = [device newBufferWithLength:layout.end
                                                   options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buffer) return NULL;
        uint8_t *storage = buffer.contents;
        memcpy(storage, weights, bytes);
        if (params) {
            memcpy(storage + layout.scales, scales, params);
            memcpy(storage + layout.biases, biases, params);
        }
        *used = layout.end;
        return (__bridge_retained void *)buffer;
    }
}

// For selected planes whose file ranges concatenate to exactly the packed
// layout. The reader fills this allocation before the first GPU binding.
void *emlx_expert_storage(void *handle, size_t weights, size_t params, size_t bytes, uint8_t **data) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        Slice layout = {0};
        if (bytes > device.maxBufferLength || !packed_regions(weights, params, bytes, &layout) ||
            layout.end != bytes) return NULL;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buffer.contents) return NULL;
        *data = buffer.contents;
        return (__bridge_retained void *)buffer;
    }
}

void *emlx_slab_alloc(void *handle, size_t bytes, uint8_t **data, uint64_t *gpu_addr) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        if (!bytes || bytes > device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buffer || !buffer.contents) return NULL;
        *data = buffer.contents;
        if (@available(macOS 13.0, *)) *gpu_addr = buffer.gpuAddress;
        else *gpu_addr = 0;
        return (__bridge_retained void *)buffer;
    }
}

uint64_t emlx_packed_gpu_addr(void *buffer) {
    if (!buffer) return 0;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    if (@available(macOS 13.0, *)) return buf.gpuAddress;
    return 0;
}

// Wrap a read-only mmap'd byte range in a zero-copy shared MTLBuffer (0 bytes RAM copied).
// Caller MUST drop the returned buffer before the underlying mapping is unmapped!
void *emlx_wrap_readonly(void *handle, const uint8_t *ptr, size_t bytes, size_t *offset_out) {
    @autoreleasepool {
        if (!handle || !ptr || !bytes) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        size_t ps = (size_t)getpagesize();
        uintptr_t addr = (uintptr_t)ptr;
        uintptr_t start = addr & ~(ps - 1u);
        size_t lead = (size_t)(addr - start);
        size_t aligned = ((lead + bytes) + ps - 1u) & ~(ps - 1u);
        if (!aligned || aligned > device.maxBufferLength) return NULL;
        id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:(void *)start
                                                      length:aligned
                                                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                 deallocator:nil];
        if (!buf) return NULL;
        if (offset_out) *offset_out = lead;
        return (__bridge_retained void *)buf;
    }
}

void emlx_drop_weights(void *buffer) {
    @autoreleasepool {
        if (buffer) {
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)buffer;
            mtl4_untrack_buffer(b);
        }
    }
}

// Bind only whole matrices directly. A split still uses the original staging
// path, including its alignment rules for partial affine rows.
static bool plan_direct(const Projection *job, size_t inputs, size_t cursor, size_t limit, Slice *slice) {
    if (!job->packed) return false;
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)job->packed;
    size_t base = job->packed_offset;
    if (base > buffer.length) return false;
    Slice trial = {0};
    Layout s = job->layout;
    if (s.quant_fmt != 0u) {
        size_t total = 0;
        if (!quant_layout_offsets(s.quant_fmt - 1u, (uint32_t)job->rows, s.cols, NULL, NULL, &total) ||
            total > buffer.length - base ||
            !region(&cursor, s.cols, inputs * sizeof(float), limit, &trial.input) ||
            !region(&cursor, job->rows, inputs * sizeof(float), limit, &trial.result)) return false;
        trial.weights = base;
        trial.end = cursor;
        trial.direct = true;
        *slice = trial;
        return true;
    }
    if (!packed_regions(job->rows * s.weight_stride, job->rows * s.param_stride, buffer.length - base, &trial) ||
        !region(&cursor, s.cols, inputs * sizeof(float), limit, &trial.input) ||
        !region(&cursor, job->rows, inputs * sizeof(float), limit, &trial.result)) return false;
    trial.weights += base;
    trial.scales += base;
    trial.biases += base;
    trial.end = cursor;
    trial.direct = true;
    *slice = trial;
    return true;
}

static size_t fitting_rows(Layout s, size_t remaining, size_t inputs, size_t cursor, size_t limit, Slice *slice) {
    // The shader's grid row index is uint; split larger logical row counts.
    size_t low = 0, high = MIN(remaining, (size_t)UINT32_MAX);
    while (low < high) {
        size_t mid = low + (high - low + 1) / 2;
        Slice trial = {0};
        if (plan(s, mid, inputs, cursor, limit, &trial)) low = mid;
        else high = mid - 1;
    }
    if (low) (void)plan(s, low, inputs, cursor, limit, slice);
    return low;
}

static bool ensure_staging(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->staging) return true;
    id<MTLDevice> device = linear->queue.device;
    size_t limit = MIN(device.maxBufferLength, (size_t)BatchBytes);
    linear->staging = [device newBufferWithLength:limit options:MTLResourceStorageModeShared];
    if (linear->staging) return true;
    report(error, capacity, @"Could not allocate Metal linear staging buffer");
    return false;
}

static void project_opts_ex(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                            const Projection *job, Slice slice, size_t first, size_t count, size_t inputs,
                            bool fast_reduce, bool x_h_ready) {
    Layout s = job->layout;
    if (s.quant_fmt != 0u && slice.direct && first == 0) {
        uint32_t qfmt = s.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        size_t need = quant_work_bytes_needed((uint32_t)inputs, (uint32_t)count, s.cols);
        id<MTLBuffer> work = quant_ensure_scratch(linear, need);
        (void)encode_quant_matmul(linear, encoder, qfmt, 0u, 0u,
                                  linear->staging, slice.input, wb, slice.weights,
                                  linear->staging, slice.result,
                                  s.cols, (uint32_t)count, (uint32_t)inputs, s.tensor_scale,
                                  work, 0, work ? work.length : 0, 0u);
        if (s.silu_scale != 0.0f) {
            (void)encode_quant_post_act(linear, encoder, @"quant_apply_silu_scale",
                                        linear->staging, slice.result, nil, 0,
                                        (uint32_t)(inputs * count), s.silu_scale);
        }
        return;
    }
    id<MTLBuffer> weights = slice.direct ? (__bridge id<MTLBuffer>)job->packed : linear->staging;
    if (!slice.direct) {
        uint8_t *storage = linear->staging.contents;
        memcpy(storage + slice.weights, job->data + first * s.weight_stride, count * s.weight_stride);
        if (s.bits) {
            memcpy(storage + slice.scales, job->scales + first * s.param_stride, count * s.param_stride);
            memcpy(storage + slice.biases, job->biases + first * s.param_stride, count * s.param_stride);
        }
    }
    bool stripe = s.bits == 4 && s.format == 2 && s.group == 64 && s.cols % 256 == 0;
    bool lanes = slice.direct && stripe;
    bool byte_fast = s.bits == 8 && s.format == 2 && s.group == 64 && s.cols % 256 == 0;
    bool q3_fast = s.bits == 3 && s.format == 2 && s.group == 64 && s.cols % 256 == 0;
    bool q5_fast = s.bits == 5 && s.format == 2 && s.group == 64 && s.cols % 256 == 0;
    bool q6_fast = s.bits == 6 && s.format == 2 && s.group == 64 && s.cols % 256 == 0;
    bool pairs = lanes && count >= 1024 && count % 2 == 0;
    bool longRows = lanes && s.cols >= 4096 && s.cols % 1024 == 0 && count <= 512;
    size_t tile = stripe && inputs % 4 == 0 ? 4 : 1;
    s.lane_tile = (uint32_t)count;
    id<MTLComputePipelineState> pipeline = linear->pipelines[tile == 4 ? AffineTile : s.bits ? Affine : Dense];
    if (!lanes && !byte_fast && !q3_fast && !q5_fast && !q6_fast) [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:linear->staging offset:slice.input atIndex:0];
    [encoder setBuffer:weights offset:slice.weights atIndex:1];
    [encoder setBuffer:linear->staging offset:slice.result atIndex:2];
    [encoder setBytes:&s length:sizeof(s) atIndex:3];
    if (s.bits) {
        [encoder setBuffer:weights offset:slice.scales atIndex:4];
        [encoder setBuffer:weights offset:slice.biases atIndex:5];
        // A nonuniform final threadgroup still consists of whole SIMD rows.
        // A short tail must not force a separate weight read for *every*
        // input. Dispatch disjoint input/output spans against the same rows.
        for (size_t done = 0; done < inputs;) {
            size_t left = inputs - done;
            if (lanes) {
                // Barrier-free R=2 S=2 half4 stream-X Pairs reading L2-hot pre-converted half x_h directly
                // (0 barriers, 0 Split-K reduce!) for wide-K medium projections (attn_out 2048x4096) at M = 2..=8.
                if (fast_reduce && x_h_ready && done == 0u && linear->nax_scratch &&
                    left >= 2 && left <= 8 && count > 512 && count <= 4096 && count % 2 == 0 &&
                    s.cols >= 2048 && s.cols % 512 == 0) {
                    id<MTLComputePipelineState> pp = linear->pipelines[AffinePairsHalf + (left - 1)];
                    size_t pthreads = pp.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:pp];
                    [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
                    [encoder dispatchThreads:MTLSizeMake((count / 2) * SimdWidth, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(pthreads, 1, 1)];
                    done += left;
                    continue;
                }
                // 4 KB SRAM-fed Single-Half BM=16 BN=64 NSG=2 Split-K=8/4 Hardware NAX for wide-K medium projections
                // (e.g. attn_out 2048x4096 at M = 9..=16, or fallback when x_h not ready at M = 8..=16).
                size_t min_nax = x_h_ready ? 9u : 8u;
                if (fast_reduce && linear->u4_nax_f16_64 && linear->u4_nax_prep_x_f16 && linear->u4_nax_reduce &&
                    linear->nax_scratch && left >= min_nax && left <= 16 &&
                    count >= 1024 && count <= 4096 && s.cols >= 4096 && s.cols <= 8192 &&
                    ((s.cols / 64u) % 16u == 0u)) {
                    const size_t x_sum_off = 262144u, part_off = 524288u;
                    size_t avail_part = linear->nax_scratch.length > part_off ? (linear->nax_scratch.length - part_off) : 0u;
                    uint32_t splits = (((s.cols / 64u) % 32u == 0u) && (size_t)8u * left * count * sizeof(float) <= avail_part) ? 8u : 4u;
                    if ((size_t)splits * left * count * sizeof(float) <= avail_part) {
                        struct { uint32_t cols, rows, m, splits; float silu_scale; } np = {
                            s.cols, (uint32_t)count, (uint32_t)left, splits, s.silu_scale
                        };
                        id<MTLResource> nres = linear->nax_scratch;
                        if (!x_h_ready || done != 0u) {
                            if (encoder.dispatchType != MTLDispatchTypeSerial)
                                [encoder memoryBarrierWithResources:&nres count:1];
                            [encoder setComputePipelineState:linear->u4_nax_prep_x_f16];
                            [encoder setBuffer:linear->staging offset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                            [encoder setBuffer:linear->nax_scratch offset:0 atIndex:1];
                            [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:2];
                            [encoder setBytes:&np length:sizeof(np) atIndex:3];
                            [encoder dispatchThreadgroups:MTLSizeMake(s.cols / 64u, left, 1)
                                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (encoder.dispatchType != MTLDispatchTypeSerial)
                                [encoder memoryBarrierWithResources:&nres count:1];
                        }
                        [encoder setComputePipelineState:linear->u4_nax_f16_64];
                        [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
                        [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
                        [encoder setBuffer:weights offset:slice.weights atIndex:2];
                        [encoder setBuffer:weights offset:slice.scales atIndex:3];
                        [encoder setBuffer:weights offset:slice.biases atIndex:4];
                        [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:5];
                        [encoder setBytes:&np length:sizeof(np) atIndex:6];
                        [encoder dispatchThreadgroups:MTLSizeMake((count + 63u) / 64u, 1, splits)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        if (encoder.dispatchType != MTLDispatchTypeSerial)
                            [encoder memoryBarrierWithResources:&nres count:1];
                        [encoder setComputePipelineState:linear->u4_nax_reduce];
                        [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:0];
                        [encoder setBuffer:linear->staging offset:slice.result + done * count * sizeof(float) atIndex:1];
                        [encoder setBytes:&np length:sizeof(np) atIndex:2];
                        size_t total = left * count;
                        [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
                        done += left;
                        continue;
                    }
                }
                // Pre-converted Single-Half BM=16 BN=128 NSG=4 Hardware NAX with deterministic x_sum
                // for lm_head & tall matrices at M=5..16 (419 GB/s @ M=6, 392 GB/s @ M=8, 307 GB/s @ M=16!):
                if (fast_reduce && linear->u4_nax_half_128_xsum && linear->u4_nax_prep_x_f16 && linear->nax_scratch &&
                    left >= 5 && left <= 16 && s.cols >= 2048 && s.cols <= 8192 && ((s.cols / 64u) % 4u == 0u) &&
                    (count > 32768 || (count >= 4096 && left >= 6))) {
                    const size_t x_sum_off = 262144u;
                    struct { uint32_t cols, rows, m, splits; float silu_scale; } np = {
                        s.cols, (uint32_t)count, (uint32_t)left, 1u, s.silu_scale
                    };
                    id<MTLResource> nres = linear->nax_scratch;
                    if (encoder.dispatchType != MTLDispatchTypeSerial)
                        [encoder memoryBarrierWithResources:&nres count:1];
                    [encoder setComputePipelineState:linear->u4_nax_prep_x_f16];
                    [encoder setBuffer:linear->staging offset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                    [encoder setBuffer:linear->nax_scratch offset:0 atIndex:1];
                    [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:2];
                    [encoder setBytes:&np length:sizeof(np) atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(s.cols / 64u, left, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (encoder.dispatchType != MTLDispatchTypeSerial)
                        [encoder memoryBarrierWithResources:&nres count:1];
                    [encoder setComputePipelineState:linear->u4_nax_half_128_xsum];
                    [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
                    [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
                    [encoder setBuffer:weights offset:slice.weights atIndex:2];
                    [encoder setBuffer:weights offset:slice.scales atIndex:3];
                    [encoder setBuffer:weights offset:slice.biases atIndex:4];
                    [encoder setBuffer:linear->staging offset:slice.result + done * count * sizeof(float) atIndex:5];
                    [encoder setBytes:&np length:sizeof(np) atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake((count + 127) / 128, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    done += left;
                    continue;
                }
                // Zero-Prep Single-Half BM=16 BN=128 NSG=4 Hardware NAX fallback:
                if (fast_reduce && linear->u4_nax_inline_f16_128 && left >= 5 && left <= 16 &&
                    s.cols >= 2048 && s.cols <= 8192 && ((s.cols / 64u) % 4u == 0u) &&
                    (count > 32768 || (count >= 4096 && left >= 6))) {
                    struct { uint32_t cols, rows, m, splits; float silu_scale; } np = {
                        s.cols, (uint32_t)count, (uint32_t)left, 1u, s.silu_scale
                    };
                    [encoder setComputePipelineState:linear->u4_nax_inline_f16_128];
                    [encoder setBuffer:linear->staging offset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                    [encoder setBuffer:weights offset:slice.weights atIndex:1];
                    [encoder setBuffer:weights offset:slice.scales atIndex:2];
                    [encoder setBuffer:weights offset:slice.biases atIndex:3];
                    [encoder setBuffer:linear->staging offset:slice.result + done * count * sizeof(float) atIndex:4];
                    [encoder setBytes:&np length:sizeof(np) atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake((count + 127) / 128, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    done += left;
                    continue;
                }
                // Zero-Prep Metal 4.1 Hardware uint4b_format Dual-Half FP22 NAX:
                // 1 single dispatch, ZERO u4_prep, ZERO extra barriers for splits==1!
                if (fast_reduce && linear->u4_nax_128 && linear->u4_nax_64 && left <= 16 && s.cols <= 8192) {
                    bool is_vocab = count > 32768;
                    bool use_128 = ((is_vocab && left >= 5 && s.cols >= 2048) ||
                                    (!is_vocab && count >= 4096 && left >= 7 && s.cols >= 2048));
                    bool use_64_out = !use_128 && count >= 1024 && count <= 4096 && s.cols >= 4096 &&
                                      s.cols % 1024 == 0 && left >= 9 && linear->nax_scratch && linear->u4_nax_reduce;
                    bool use_64_down = !use_128 && !use_64_out && count <= 512 && s.cols >= 8192 &&
                                       s.cols % 4096 == 0 && left >= 9 && linear->nax_scratch && linear->u4_nax_reduce;
                    bool use_128_up = !use_128 && !use_64_out && !use_64_down && count >= 4096 &&
                                      s.cols == 256 && left >= 9;
                    if (use_128 || use_64_out || use_64_down || use_128_up) {
                        uint32_t splits = use_64_down ? 16u : (use_64_out ? 4u : 1u);
                        size_t part_need = (splits > 1u) ? ((size_t)splits * left * count * sizeof(float)) : 0u;
                        bool fit = ((s.cols / 64u) % (splits * 4u) == 0u) &&
                                   (splits == 1u || (linear->nax_scratch && part_need <= linear->nax_scratch.length));
                        if (fit) {
                            bool is_128 = use_128 || use_128_up;
                            struct { uint32_t cols, rows, m, splits; float silu_scale; } np = {
                                s.cols, (uint32_t)count, (uint32_t)left, splits, s.silu_scale
                            };
                            uint32_t bn = is_128 ? 128u : 64u;
                            uint32_t tg = is_128 ? 128u : 64u;
                            id<MTLBuffer> dstBuf = (splits > 1u) ? linear->nax_scratch : linear->staging;
                            size_t dstOff = (splits > 1u) ? 0u : (slice.result + done * count * sizeof(float));
                            if (splits > 1u && encoder.dispatchType != MTLDispatchTypeSerial) {
                                id<MTLResource> nres = linear->nax_scratch;
                                [encoder memoryBarrierWithResources:&nres count:1];
                            }
                            [encoder setComputePipelineState:is_128 ? linear->u4_nax_128 : linear->u4_nax_64];
                            [encoder setBuffer:linear->staging offset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                            [encoder setBuffer:weights offset:slice.weights atIndex:1];
                            [encoder setBuffer:weights offset:slice.scales atIndex:2];
                            [encoder setBuffer:weights offset:slice.biases atIndex:3];
                            [encoder setBuffer:dstBuf offset:dstOff atIndex:4];
                            [encoder setBytes:&np length:sizeof(np) atIndex:5];
                            [encoder dispatchThreadgroups:MTLSizeMake((count + bn - 1) / bn, (left + 7) / 8, splits)
                                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                            if (splits > 1u) {
                                if (encoder.dispatchType != MTLDispatchTypeSerial) {
                                    id<MTLResource> nres = linear->nax_scratch;
                                    [encoder memoryBarrierWithResources:&nres count:1];
                                }
                                [encoder setComputePipelineState:linear->u4_nax_reduce];
                                [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
                                [encoder setBuffer:linear->staging offset:slice.result + done * count * sizeof(float) atIndex:1];
                                [encoder setBytes:&np length:sizeof(np) atIndex:2];
                                size_t total = left * count;
                                [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
                            }
                            done += left;
                            continue;
                        }
                    }
                }
                // 8-SIMD-per-row parallel K-reduction for single-input wide-K narrow projections
                // (e.g. down 256x8192, inject 4x8192): 2x occupancy + 1 single S=4 burst.
                if (fast_reduce && left == 1 && count <= 512 && s.cols >= 8192 && s.cols % 8192 == 0) {
                    id<MTLComputePipelineState> k8p = linear->pipelines[AffineLanesK8];
                    if (k8p.maxTotalThreadsPerThreadgroup >= 256) {
                        [encoder setComputePipelineState:k8p];
                        if (done) {
                            [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                            [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                        }
                        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        done += left;
                        continue;
                    }
                }
                // Barrier-free R=1 S=4 for single-input square-ish wide-K projections
                // (e.g. out_proj 2048x4096): 2048 SIMDs with S=4 prefetch and zero TG barriers.
                if (fast_reduce && left == 1 && count > 512 && count <= 2048 && s.cols >= 4096 && s.cols % 1024 == 0) {
                    id<MTLComputePipelineState> lp = linear->pipelines[AffineLanes];
                    size_t lthreads = lp.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:lp];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    [encoder dispatchThreads:MTLSizeMake(count * SimdWidth, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(lthreads, 1, 1)];
                    done += left;
                    continue;
                }
                // Barrier-free half4 stream-X Pairs for medium-height wide-K projections (e.g. out_proj 2048x4096)
                // at left = 2..=4 (1024 SIMDs = full occupancy, zero TG barriers, faster than K4 on cold DRAM!).
                if (fast_reduce && left >= 2 && left <= 4 && count > 512 && count <= 4096 && count % 2 == 0 &&
                    s.cols >= 4096 && s.cols % 512 == 0) {
                    id<MTLComputePipelineState> pp = linear->pipelines[AffinePairs + (left - 1)];
                    size_t pthreads = pp.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:pp];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    [encoder dispatchThreads:MTLSizeMake((count / 2) * SimdWidth, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(pthreads, 1, 1)];
                    done += left;
                    continue;
                }
                if (fast_reduce && left >= 5 && left <= 8 && count > 512 && count <= 4096 && count % 2 == 0 &&
                    s.cols >= 4096 && s.cols % 512 == 0) {
                    id<MTLComputePipelineState> pp = linear->pipelines[AffinePairs + (left - 1)];
                    size_t pthreads = pp.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:pp];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    [encoder dispatchThreads:MTLSizeMake((count / 2) * SimdWidth, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(pthreads, 1, 1)];
                    done += left;
                    continue;
                }
                // 4-SIMD-per-row parallel K-reduction for wide-K narrow projections
                // (down 256x8192, inject 4x8192) at left = 1..=8.
                if (fast_reduce && left <= 8 && count <= 512 &&
                    s.cols >= 4096 && s.cols % 4096 == 0) {
                    id<MTLComputePipelineState> k4p = linear->pipelines[AffineLanesK4 + (left - 1)];
                    if (k4p.maxTotalThreadsPerThreadgroup >= 128) {
                        [encoder setComputePipelineState:k4p];
                        if (done) {
                            [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                            [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                        }
                        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        done += left;
                        continue;
                    }
                }
                // Single-pass barrier-free R=1 for narrow matrices (down 256x8192,
                // inject 4x8192, k/v 512x2048, a/b 32x2048): 1..12 in one pass
                // without register spills, or 8+8 for 13..16.
                if (!pairs) {
                    tile = left <= 12 ? left : 8;
                    pipeline = linear->pipelines[AffineLanes + (tile - 1)];
                    [encoder setComputePipelineState:pipeline];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    size_t groups = left / tile;
                    size_t threads = (!longRows && count > 512 && pipeline.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
                    [encoder dispatchThreads:MTLSizeMake(count * SimdWidth, groups, 1)
                            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                    done += groups * tile;
                    continue;
                }
                tile = MIN(left, 8);
                bool use_quads = pairs && tile >= 2 && tile <= 8 && count > 32768 && count % 4 == 0;
                pipeline = linear->pipelines[use_quads ? (AffineQuads + (tile - 1))
                                                       : ((pairs ? AffinePairs : AffineLanes) + (tile - 1))];
                [encoder setComputePipelineState:pipeline];
                if (done) {
                    [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                    [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                }
                size_t groups = left / tile;
                size_t threads = (!longRows && count > 512 && pipeline.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
                size_t row_div = use_quads ? 4 : (pairs ? 2 : 1);
                [encoder dispatchThreads:MTLSizeMake(count / row_div * SimdWidth, groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                done += groups * tile;
                continue;
            }
            // 8-SIMD-per-row (M=1, wide cols >= 4096) and 4-SIMD-per-row (M=1..=8) parallel K-reduction
            // for narrow 8-bit projections (Qwen4 mlp.gate 256x2048 uses K4 to cut barrier overhead).
            if (fast_reduce && byte_fast && left == 1 && (s.weight_stride & 7u) == 0u &&
                s.cols >= 4096 && s.cols % 2048 == 0 && count <= 512) {
                id<MTLComputePipelineState> b8p = linear->pipelines[AffineByteK8];
                if (b8p.maxTotalThreadsPerThreadgroup >= 256) {
                    [encoder setComputePipelineState:b8p];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    done += left;
                    continue;
                }
            }
            if (fast_reduce && byte_fast && (s.weight_stride & 7u) == 0u &&
                s.cols >= 1024 && s.cols % 1024 == 0 && count <= 1024) {
                size_t btile = MIN(left, (size_t)8);
                id<MTLComputePipelineState> b4p = linear->pipelines[AffineByteK4 + (btile - 1)];
                if (b4p.maxTotalThreadsPerThreadgroup >= 128) {
                    [encoder setComputePipelineState:b4p];
                    if (done) {
                        [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                        [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    done += btile;
                    continue;
                }
            }
            if (byte_fast) {
                tile = MIN(left, 8);
                bool bpairs = count >= 512 && count % 2 == 0;
                pipeline = linear->pipelines[(bpairs ? AffineBytePairs : AffineByte) + (tile - 1)];
                [encoder setComputePipelineState:pipeline];
                if (done) {
                    [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                    [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                }
                size_t groups = left / tile;
                size_t row_div = bpairs ? 2 : 1;
                size_t threads = count > 512 && pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [encoder dispatchThreads:MTLSizeMake(count / row_div * SimdWidth, groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                done += groups * tile;
                continue;
            }
            if (q3_fast || q5_fast || q6_fast) {
                tile = MIN(left, 8);
                bool qpairs = count >= 256 && count % 2 == 0;
                size_t base_k = q5_fast ? (qpairs ? Affine5BitPairs : Affine5Bit)
                              : q6_fast ? (qpairs ? Affine6BitPairs : Affine6Bit)
                                        : (qpairs ? Affine3BitPairs : Affine3Bit);
                pipeline = linear->pipelines[base_k + (tile - 1)];
                [encoder setComputePipelineState:pipeline];
                if (done) {
                    [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                    [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
                }
                size_t groups = left / tile;
                size_t row_div = qpairs ? 2 : 1;
                size_t threads = count > 256 && pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [encoder dispatchThreads:MTLSizeMake(count / row_div * SimdWidth, groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                done += groups * tile;
                continue;
            }
            size_t groups = left / tile;
            size_t threads = count > 512 && pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [encoder dispatchThreads:MTLSizeMake(count * SimdWidth, groups, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            done += groups * tile;
        }
        return;
    }
    if (fast_reduce && s.format == 2 && s.cols >= 1024 && s.cols % 512 == 0 && count <= 512 &&
        (s.weight_stride & 7u) == 0u &&
        linear->pipelines[DenseBf16K4].maxTotalThreadsPerThreadgroup >= 128) {
        for (size_t done = 0; done < inputs;) {
            size_t left = inputs - done;
            size_t dtile = MIN(left, 8);
            id<MTLComputePipelineState> dk4 = linear->pipelines[DenseBf16K4 + (dtile - 1)];
            [encoder setComputePipelineState:dk4];
            if (done) {
                [encoder setBufferOffset:slice.input + done * s.cols * sizeof(float) atIndex:0];
                [encoder setBufferOffset:slice.result + done * count * sizeof(float) atIndex:2];
            }
            size_t groups = left / dtile;
            [encoder dispatchThreadgroups:MTLSizeMake(count, groups, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            done += groups * dtile;
        }
        return;
    }
    [encoder dispatchThreadgroups:MTLSizeMake(count, inputs, 1)
            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
}

static void project_opts(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                         const Projection *job, Slice slice, size_t first, size_t count, size_t inputs,
                         bool fast_reduce) {
    project_opts_ex(linear, encoder, job, slice, first, count, inputs, fast_reduce, false);
}

static void project(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                    const Projection *job, Slice slice, size_t first, size_t count, size_t inputs) {
    project_opts_ex(linear, encoder, job, slice, first, count, inputs, true, false);
}

static void project_ex(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                       const Projection *job, Slice slice, size_t first, size_t count, size_t inputs,
                       bool x_h_ready) {
    project_opts_ex(linear, encoder, job, slice, first, count, inputs, true, x_h_ready);
}

// Model-agnostic fused multi-projection dispatchers: launch 2..=4 direct-packed
// 4-bit BF16 group-64 projections sharing input `slices[0].input` in 1 GPU dispatch.
typedef struct {
    uint64_t words, scales, biases;
    uint32_t out_off, rows, row_prefix;
    float silu_scale;
} MultiTarget;

typedef struct {
    uint32_t cols, count, inputs, total_rows;
    MultiTarget targets[4];
} MultiShape;

static bool build_multi_shape(EmlxLinear *linear, const Projection *jobs, const Slice *slices,
                              size_t n_jobs, size_t inputs, bool k4,
                              MultiShape *ms, id<MTLResource> __unsafe_unretained *bufs) {
    if (n_jobs < 2 || n_jobs > 4 || !inputs || inputs > 16) return false;
    if (@available(macOS 13.0, *)) {
        if (linear->queue.device.argumentBuffersSupport != MTLArgumentBuffersTier2) return false;
    } else { return false; }
    uint32_t cols = jobs[0].layout.cols;
    if (!cols || (k4 ? (cols < 4096 || cols % 4096 != 0) : (cols % 256 != 0))) return false;
    memset(ms, 0, sizeof(*ms));
    ms->cols = cols;
    ms->count = (uint32_t)n_jobs;
    ms->inputs = (uint32_t)inputs;
    uint32_t prefix = 0;
    for (size_t i = 0; i < n_jobs; ++i) {
        Layout s = jobs[i].layout;
        if (!slices[i].direct || !jobs[i].packed || s.quant_fmt != 0u || s.cols != cols ||
            s.bits != 4 || s.format != 2 || s.group != 64 ||
            jobs[i].rows == 0 || (!k4 && jobs[i].rows % 2 != 0) ||
            slices[i].result % sizeof(float) != 0) {
            return false;
        }
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)jobs[i].packed;
        uint64_t base = wb.gpuAddress;
        if (!base) return false;
        bufs[i] = wb;
        ms->targets[i].words = base + slices[i].weights;
        ms->targets[i].scales = base + slices[i].scales;
        ms->targets[i].biases = base + slices[i].biases;
        ms->targets[i].out_off = (uint32_t)(slices[i].result / sizeof(float));
        ms->targets[i].rows = (uint32_t)jobs[i].rows;
        ms->targets[i].row_prefix = prefix;
        ms->targets[i].silu_scale = s.silu_scale;
        prefix += (uint32_t)jobs[i].rows;
    }
    if (k4 && prefix > 512) return false;
    ms->total_rows = prefix;
    return true;
}

static bool project_multi_ex(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                             const Projection *jobs, const Slice *slices, size_t n_jobs, size_t inputs,
                             bool x_h_ready) {
    MultiShape ms;
    id<MTLResource> __unsafe_unretained bufs[4];
    if (!build_multi_shape(linear, jobs, slices, n_jobs, inputs, false, &ms, bufs)) return false;
    // Low-SRAM BM=16 BN=128 NSG=4 Hardware NAX reading L2-hot mixed_h + deterministic x_sum
    // for tall multi-projections (attn_in_proj) at M = 9..=16 (M = 2..=8 uses zero-barrier
    // AffineMultiPairsHalf to avoid 40 per-layer xsum barriers!).
    if (inputs >= 9 && inputs <= 16 && ms.total_rows >= 4096 && ms.cols >= 2048 && ms.cols <= 8192 &&
        ((ms.cols / 64u) % 4u == 0u) && linear->u4_nax_multi_half_128_xsum && linear->nax_scratch &&
        ((x_h_ready && linear->u4_nax_xsum_h) || (!x_h_ready && linear->u4_nax_prep_x_f16))) {
        const size_t x_h_off = x_h_ready ? 327680u : 0u;
        const size_t x_sum_off = x_h_ready ? 393216u : 262144u;
        struct { uint32_t cols, rows, m, splits; float silu_scale; } pp = {
            ms.cols, ms.total_rows, (uint32_t)inputs, 1u, 0.0f
        };
        id<MTLResource> nres = linear->nax_scratch;
        if (x_h_ready) {
            [encoder setComputePipelineState:linear->u4_nax_xsum_h];
            [encoder setBuffer:linear->nax_scratch offset:x_h_off atIndex:0];
            [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
            [encoder setBytes:&pp length:sizeof(pp) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(ms.cols / 64u, inputs, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            if (encoder.dispatchType != MTLDispatchTypeSerial)
                [encoder memoryBarrierWithResources:&nres count:1];
            [encoder setComputePipelineState:linear->u4_nax_prep_x_f16];
            [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
            [encoder setBuffer:linear->nax_scratch offset:0 atIndex:1];
            [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:2];
            [encoder setBytes:&pp length:sizeof(pp) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(ms.cols / 64u, inputs, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (encoder.dispatchType != MTLDispatchTypeSerial)
            [encoder memoryBarrierWithResources:&nres count:1];
        size_t total_blocks = 0;
        for (size_t i = 0; i < n_jobs; ++i) total_blocks += (ms.targets[i].rows + 127u) / 128u;
        [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
        [encoder setComputePipelineState:linear->u4_nax_multi_half_128_xsum];
        [encoder setBuffer:linear->nax_scratch offset:x_h_off atIndex:0];
        [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
        [encoder setBuffer:linear->staging offset:0 atIndex:2];
        [encoder setBytes:&ms length:sizeof(ms) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(total_blocks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    // Double-buffered, spill-free BM=16 BN=64 NSG=2 Single-Half Hardware NAX fallback for narrow M = 9..=16:
    if (inputs >= 9 && inputs <= 16 && ms.cols >= 2048 && ms.cols <= 8192 &&
        linear->u4_nax_multi_f16_64 && linear->u4_nax_prep_x_f16 && linear->u4_nax_multi_reduce && linear->nax_scratch) {
        const size_t x_h_off = 0u;
        const size_t x_sum_off = 262144u;
        const size_t part_off = 524288u;
        size_t avail_part = linear->nax_scratch.length > part_off ? (linear->nax_scratch.length - part_off) : 0u;
        uint32_t splits = 1u;
        if (ms.total_rows < 8192) {
            if (((ms.cols / 64u) % 16u == 0u) && (size_t)4u * inputs * ms.total_rows * sizeof(float) <= avail_part)
                splits = 4u;
        }
        if ((ms.cols / 64u) % (splits * 4u) == 0u) {
            size_t total_blocks = 0;
            for (size_t i = 0; i < n_jobs; ++i) total_blocks += (ms.targets[i].rows + 63u) / 64u;
            id<MTLResource> nres = linear->nax_scratch;
            {
                struct { uint32_t cols, rows, m, splits; float silu_scale; } pp = {
                    ms.cols, ms.total_rows, (uint32_t)inputs, splits, 0.0f
                };
                if (encoder.dispatchType != MTLDispatchTypeSerial)
                    [encoder memoryBarrierWithResources:&nres count:1];
                [encoder setComputePipelineState:linear->u4_nax_prep_x_f16];
                [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
                [encoder setBuffer:linear->nax_scratch offset:0 atIndex:1];
                [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:2];
                [encoder setBytes:&pp length:sizeof(pp) atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(ms.cols / 64u, inputs, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (encoder.dispatchType != MTLDispatchTypeSerial)
                    [encoder memoryBarrierWithResources:&nres count:1];
            }
            uint32_t sp_flags = splits;
            [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
            [encoder setComputePipelineState:linear->u4_nax_multi_f16_64];
            [encoder setBuffer:linear->nax_scratch offset:x_h_off atIndex:0];
            [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
            if (splits > 1u) [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:2];
            else [encoder setBuffer:linear->staging offset:0 atIndex:2];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:3];
            [encoder setBytes:&sp_flags length:sizeof(sp_flags) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(total_blocks, 1, splits)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (splits > 1u) {
                if (encoder.dispatchType != MTLDispatchTypeSerial)
                    [encoder memoryBarrierWithResources:&nres count:1];
                [encoder setComputePipelineState:linear->u4_nax_multi_reduce];
                [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:0];
                [encoder setBuffer:linear->staging offset:0 atIndex:1];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
                [encoder setBytes:&splits length:sizeof(splits) atIndex:3];
                size_t total = inputs * ms.total_rows;
                [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
            }
            return true;
        }
    }
    // Zero-Prep Metal 4.1 Hardware uint4b NAX Dual-Half FP22 for prefill (M = 9..16):
    if (inputs >= 9 && inputs <= 16 && ms.cols >= 2048 && ms.cols <= 8192 &&
        linear->u4_nax_multi_128) {
        size_t total_blocks = 0;
        for (size_t i = 0; i < n_jobs; ++i) total_blocks += (ms.targets[i].rows + 127) / 128;
        uint32_t splits = 1u;
        [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
        [encoder setComputePipelineState:linear->u4_nax_multi_128];
        [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
        [encoder setBuffer:linear->staging offset:0 atIndex:1];
        [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(total_blocks, (inputs + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (inputs > 8) return false;
    // Barrier-free R=2 S=2 half4 stream-X PairsHalf reading L2-hot mixed_h directly for M = 2..=8
    // (on Metal 4.1, M = 6..=16 tall attn_in_proj already took the faster u4_nax_multi_half_128_xsum path above).
    if (x_h_ready && inputs >= 2 && inputs <= 8 && linear->nax_scratch &&
        ms.cols >= 1024 && ms.cols % 512 == 0) {
        id<MTLComputePipelineState> p = linear->pipelines[AffineMultiPairsHalf + (inputs - 1)];
        size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
        [encoder setComputePipelineState:p];
        [encoder setBuffer:linear->nax_scratch offset:327680u atIndex:0];
        [encoder setBuffer:linear->staging offset:0 atIndex:1];
        [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake((size_t)(ms.total_rows / 2u) * SimdWidth, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }
    // Cold-DRAM proven: half4 stream-X Pairs (R=2) beats Quads (R=4) at M=2..4 (1.45ms vs 1.53ms)
    // with higher occupancy and zero xa[M] register spills!
    bool use_quads = false;
    if (use_quads) {
        for (size_t i = 0; i < n_jobs; ++i) {
            if (jobs[i].rows % 4 != 0) { use_quads = false; break; }
        }
    }
    id<MTLComputePipelineState> p = linear->pipelines[(use_quads ? AffineMultiQuads : AffineMultiPairs) + (inputs - 1)];
    size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    size_t row_div = use_quads ? 4u : 2u;
    [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
    [encoder setComputePipelineState:p];
    [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
    [encoder setBuffer:linear->staging offset:0 atIndex:1];
    [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
    [encoder dispatchThreads:MTLSizeMake((size_t)(ms.total_rows / row_div) * SimdWidth, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    return true;
}

static bool project_multi_k4_ex(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                                const Projection *jobs, const Slice *slices, size_t n_jobs, size_t inputs,
                                bool x_h_ready) {
    MultiShape ms;
    id<MTLResource> __unsafe_unretained bufs[4];
    if (!build_multi_shape(linear, jobs, slices, n_jobs, inputs, true, &ms, bufs)) return false;
    if (inputs == 1) {
        if (ms.cols >= 8192 && ms.cols % 8192 == 0) {
            id<MTLComputePipelineState> p = linear->pipelines[AffineMultiK8R1];
            if (p.maxTotalThreadsPerThreadgroup >= 256) {
                [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
                [encoder setComputePipelineState:p];
                [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
                [encoder setBuffer:linear->staging offset:0 atIndex:1];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
                [encoder dispatchThreadgroups:MTLSizeMake(ms.total_rows, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            }
        }
        return false;
    }
    // Zero-spill concurrent half4 K8R1 for wide-K M = 2..=16 when hc_norm wrote x_h:
    // splits 9..16 into 2 concurrent barrier-free tiles of <=8 sharing L2-hot weights (~1.0ms vs 1.88ms NAX!).
    if (x_h_ready && inputs >= 2 && inputs <= 16 && linear->nax_scratch &&
        ms.cols >= 8192 && ms.cols % 8192 == 0) {
        size_t t0 = MIN(inputs, (size_t)8);
        if (linear->pipelines[AffineMultiK8Half + (t0 - 1)].maxTotalThreadsPerThreadgroup >= 256) {
            [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
            for (size_t done = 0; done < inputs;) {
                size_t tile = MIN(inputs - done, (size_t)8);
                MultiShape ms_t = ms;
                ms_t.inputs = (uint32_t)tile;
                for (size_t i = 0; i < n_jobs; ++i) {
                    ms_t.targets[i].out_off = ms.targets[i].out_off + (uint32_t)(done * ms.targets[i].rows);
                }
                id<MTLComputePipelineState> p = linear->pipelines[AffineMultiK8Half + (tile - 1)];
                [encoder setComputePipelineState:p];
                [encoder setBuffer:linear->nax_scratch offset:done * (size_t)ms.cols * sizeof(uint16_t) atIndex:0];
                [encoder setBuffer:linear->staging offset:0 atIndex:1];
                [encoder setBytes:&ms_t length:sizeof(ms_t) atIndex:2];
                [encoder dispatchThreadgroups:MTLSizeMake(ms.total_rows, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                done += tile;
            }
            return true;
        }
    }
    // Single-Half BM=16 BN=64 NAX Split-K=16 for wide-K M=9..16 (fallback when x_h not ready).
    if (inputs >= 9 && inputs <= 16 && ms.cols == 8192 &&
        linear->nax_scratch && linear->u4_nax_multi_f16_64 && linear->u4_nax_prep_x_f16 && linear->u4_nax_multi_reduce) {
        const size_t x_sum_off = 262144u, part_off = 524288u;
        size_t avail_part = linear->nax_scratch.length > part_off ? (linear->nax_scratch.length - part_off) : 0u;
        uint32_t splits = 16u;
        size_t part_need = (size_t)splits * inputs * ms.total_rows * sizeof(float);
        if (((ms.cols / 64u) % (splits * 4u) == 0u) && part_need <= avail_part) {
            size_t total_blocks = 0;
            for (size_t i = 0; i < n_jobs; ++i) total_blocks += (ms.targets[i].rows + 63u) / 64u;
            id<MTLResource> nres = linear->nax_scratch;
            if (!x_h_ready) {
                struct { uint32_t cols, rows, m, splits; float silu_scale; } pp = {
                    ms.cols, ms.total_rows, (uint32_t)inputs, splits, 0.0f
                };
                if (encoder.dispatchType != MTLDispatchTypeSerial)
                    [encoder memoryBarrierWithResources:&nres count:1];
                [encoder setComputePipelineState:linear->u4_nax_prep_x_f16];
                [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
                [encoder setBuffer:linear->nax_scratch offset:0 atIndex:1];
                [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:2];
                [encoder setBytes:&pp length:sizeof(pp) atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(ms.cols / 64u, inputs, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (encoder.dispatchType != MTLDispatchTypeSerial)
                    [encoder memoryBarrierWithResources:&nres count:1];
            }
            [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
            [encoder setComputePipelineState:linear->u4_nax_multi_f16_64];
            [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
            [encoder setBuffer:linear->nax_scratch offset:x_sum_off atIndex:1];
            [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:2];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:3];
            [encoder setBytes:&splits length:sizeof(splits) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(total_blocks, 1, splits)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (encoder.dispatchType != MTLDispatchTypeSerial)
                [encoder memoryBarrierWithResources:&nres count:1];
            [encoder setComputePipelineState:linear->u4_nax_multi_reduce];
            [encoder setBuffer:linear->nax_scratch offset:part_off atIndex:0];
            [encoder setBuffer:linear->staging offset:0 atIndex:1];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
            [encoder setBytes:&splits length:sizeof(splits) atIndex:3];
            size_t total = inputs * ms.total_rows;
            [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
            return true;
        }
    }
    if (inputs > 8) return false;
    // Cold-DRAM proven: half4 K8R1 (0.432ms @ M=4, 0.624ms @ M=8 vs 0.772/0.886ms!) when hc_norm wrote x_h.
    if (x_h_ready && linear->nax_scratch && ms.cols >= 8192 && ms.cols % 8192 == 0) {
        id<MTLComputePipelineState> p = linear->pipelines[AffineMultiK8Half + (inputs - 1)];
        if (p.maxTotalThreadsPerThreadgroup >= 256) {
            [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
            [encoder setComputePipelineState:p];
            [encoder setBuffer:linear->nax_scratch offset:0 atIndex:0];
            [encoder setBuffer:linear->staging offset:0 atIndex:1];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(ms.total_rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
    }
    bool use_r2 = inputs <= 8;
    if (use_r2) {
        for (size_t i = 0; i < n_jobs; ++i) {
            if (jobs[i].rows % 2 != 0) { use_r2 = false; break; }
        }
    }
    bool use_k8 = use_r2 && ms.cols >= 8192 && ms.cols % 8192 == 0 &&
        linear->pipelines[AffineMultiK8R2 + (inputs - 1)].maxTotalThreadsPerThreadgroup >= 256;
    id<MTLComputePipelineState> p = linear->pipelines[(use_k8 ? AffineMultiK8R2 : use_r2 ? AffineMultiK4R2 : AffineMultiK4) + (inputs - 1)];
    size_t threads = use_k8 ? 256 : 128;
    if (p.maxTotalThreadsPerThreadgroup < threads) return false;
    [encoder useResources:bufs count:n_jobs usage:MTLResourceUsageRead];
    [encoder setComputePipelineState:p];
    [encoder setBuffer:linear->staging offset:slices[0].input atIndex:0];
    [encoder setBuffer:linear->staging offset:0 atIndex:1];
    [encoder setBytes:&ms length:sizeof(ms) atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(use_r2 ? (ms.total_rows / 2) : ms.total_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    return true;
}

static bool complete(EmlxLinear *linear, id<MTLCommandBuffer> command, char *error, size_t capacity) {
    [command commit];
    ++linear->waits;
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusCompleted) return true;
    report(error, capacity, command.error.localizedDescription ?: @"Metal linear command failed");
    return false;
}

static bool same_matrix(const Projection *a, const Projection *b) {
    Layout x = a->layout, y = b->layout;
    // Compare fields, not struct padding or matrix contents. Equal bytes in
    // different allocations are not a shared checkpoint entry.
    return a->data == b->data && a->scales == b->scales && a->biases == b->biases &&
        a->packed == b->packed && a->packed_offset == b->packed_offset && a->rows == b->rows &&
        x.cols == y.cols && x.bits == y.bits && x.group == y.group && x.format == y.format &&
        x.weight_stride == y.weight_stride && x.param_stride == y.param_stride &&
        x.silu_scale == y.silu_scale && x.quant_fmt == y.quant_fmt &&
        x.tensor_scale == y.tensor_scale;
}

static bool independent_host(const Projection *jobs, size_t index) {
    // Rust marks the producer of a ScaledSilu input. Neither that producer
    // nor its consumer may participate in automatic matrix sharing.
    return jobs[index].layout.silu_scale == 0 &&
        (index == 0 || jobs[index - 1].layout.silu_scale == 0);
}

static size_t group_inputs(const Projection *jobs, size_t jobCount, size_t index,
                           bool shared, size_t limit) {
    if (shared) return jobCount; // Explicit apply_batch retains its requested width.
    size_t inputs = 1;
    if (independent_host(jobs, index)) {
        while (inputs < 8 && inputs < jobCount - index &&
               independent_host(jobs, index + inputs) &&
               same_matrix(&jobs[index], &jobs[index + inputs])) ++inputs;
    }
    // Choose once against an empty arena, not the current submission's tail.
    // The identical choice in preflight and submission guarantees progress
    // when a singleton fits but the widest possible group does not.
    Slice trial = {0};
    if (jobs[index].layout.quant_fmt != 0u) {
        while (inputs > 1 && !plan_direct(&jobs[index], inputs, 0, limit, &trial)) --inputs;
    } else {
        while (inputs > 1 && !plan(jobs[index].layout, 1, inputs, 0, limit, &trial)) --inputs;
    }
    return inputs;
}

static bool submit_batches(EmlxLinear *linear, const Projection *jobs, size_t jobCount, bool shared,
                           ResultCopy *copies, char *error, size_t capacity) {
    size_t jobIndex = 0, first = 0, inputs = 0;
    size_t limit = MIN(linear->staging.length, (size_t)ApplyBatchBytes);
    uint8_t *storage = linear->staging.contents;
    while (jobIndex < jobCount) {
        @autoreleasepool {
            id<MTLCommandBuffer> command = sync_command_buffer(linear->queue);
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder) {
                report(error, capacity, @"Could not create Metal linear command buffer or encoder");
                return false;
            }
            size_t cursor = 0, copyCount = 0, sharedDispatches = 0;
            while (jobIndex < jobCount) {
                const Projection *job = &jobs[jobIndex];
                Layout s = job->layout;
                if (!first) inputs = group_inputs(jobs, jobCount, jobIndex, shared, limit);
                Slice slice = {0};
                size_t count = 0;
                if (s.quant_fmt != 0u) {
                    if (first != 0 || !plan_direct(job, inputs, cursor, limit, &slice)) {
                        if (cursor > 0) break;
                        [encoder endEncoding];
                        report(error, capacity, @"Quantized projection exceeds the 32 MiB staging or Metal buffer limit");
                        return false;
                    }
                    count = job->rows;
                } else {
                    count = first == 0 && plan_direct(job, inputs, cursor, limit, &slice)
                        ? job->rows : fitting_rows(s, job->rows - first, inputs, cursor, limit, &slice);
                }
                if (!count) break;
                if (inputs == 1 && copyCount && jobIndex && jobs[jobIndex - 1].layout.silu_scale > 0) {
                    // A serial encoder orders these dispatches. If only the
                    // producer's tail is here, finish and use its full CPU copy.
                    ResultCopy previous = copies[copyCount - 1];
                    if (previous.bytes != s.cols * sizeof(float)) break;
                    slice.input = previous.offset;
                } else {
                    for (size_t i = 0; i < inputs; ++i) {
                        memcpy(storage + slice.input + i * s.cols * sizeof(float), job[i].x, s.cols * sizeof(float));
                    }
                }
                project_opts(linear, encoder, job, slice, first, count, inputs, false);
                if (inputs > 1) ++sharedDispatches;
                for (size_t i = 0; i < inputs; ++i) {
                    copies[copyCount++] = (ResultCopy){job[i].output + first, slice.result + i * count * sizeof(float), count * sizeof(float)};
                }
                cursor = slice.end;
                first += count;
                // At most one fragment of each job occurs in a batch, bounding
                // CPU copy records by jobCount even for enormous matrices.
                if (first < job->rows) break;
                jobIndex += inputs;
                first = 0;
            }
            [encoder endEncoding];
            linear->batched_dispatches += sharedDispatches;
            if (!complete(linear, command, error, capacity)) return false;
            // Never reuse staging until all GPU reads/writes and CPU copies
            // finish; output pointers remain owned by the synchronous caller.
            for (size_t i = 0; i < copyCount; ++i) {
                memcpy(copies[i].output, storage + copies[i].offset, copies[i].bytes);
            }
        }
    }
    return true;
}

static bool apply_group(void *handle, const Projection *jobs, size_t jobCount, bool shared,
                        char *error, size_t capacity) {
    @autoreleasepool {
        if (!jobCount) return true;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> device = linear->queue.device;
        size_t limit = MIN(device.maxBufferLength, (size_t)ApplyBatchBytes);
        // Check the entire group before any submission, including jobs after
        // a valid prefix. The hard bound includes inputs, outputs and padding.
        for (size_t i = 0; i < jobCount;) {
            size_t inputs = group_inputs(jobs, jobCount, i, shared, limit);
            Slice slice = {0};
            bool fits = (jobs[i].layout.quant_fmt != 0u)
                ? plan_direct(&jobs[i], inputs, 0, limit, &slice)
                : plan(jobs[i].layout, 1, inputs, 0, limit, &slice);
            if (!fits) {
                report(error, capacity, @"Linear input plus one row exceeds the 32 MiB staging or Metal buffer limit");
                return false;
            }
            i += inputs;
        }
        if (!ensure_staging(linear, error, capacity)) return false;
        ResultCopy *copies = calloc(jobCount, sizeof(*copies));
        if (!copies) {
            report(error, capacity, @"Could not allocate linear result copy records");
            return false;
        }
        bool ok = submit_batches(linear, jobs, jobCount, shared, copies, error, capacity);
        free(copies);
        return ok;
    }
}

typedef struct { uint32_t id; float logit; } Candidate;
typedef struct { size_t a, b; } SampleScratch;

// Two alternating workspaces suffice for any number of 32-way merge passes.
static bool plan_sample(uint32_t vocab, uint32_t k, size_t rows, size_t cursor, size_t limit, SampleScratch *s) {
    size_t lists = (vocab + 255) / 256;
    return k && k <= MIN(32u, vocab) &&
        region(&cursor, rows * lists * k, sizeof(Candidate), limit, &s->a) &&
        region(&cursor, rows * ((lists + 31) / 32) * k, sizeof(Candidate), limit, &s->b);
}

static size_t encode_sample(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                            size_t logits, uint32_t vocab, uint32_t k, size_t rows, SampleScratch s) {
    size_t input = logits, output = s.a;
    uint32_t shape[2] = {vocab, k};
    uint32_t lists = (vocab + 255) / 256;
    for (int pipeline = SampleTiles;; pipeline = SampleMerge) {
        [encoder setComputePipelineState:linear->pipelines[pipeline]];
        [encoder setBuffer:linear->staging offset:input atIndex:0];
        [encoder setBuffer:linear->staging offset:output atIndex:1];
        [encoder setBytes:shape length:sizeof(shape) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(lists, rows, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        if (lists == 1) return output;
        staging_barrier(linear, encoder);
        input = output;
        output = input == s.a ? s.b : s.a;
        shape[0] = lists;
        lists = (lists + 31) / 32;
    }
}

// Keep packed vocabulary logits in staging. Only tile maxima (greedy) or the
// final k pairs are read. A non-fitting matrix falls back before submission.
bool emlx_linear_head(void *handle, const Projection *job, const float *const *inputs,
                      size_t count, uint32_t *tokens, Candidate *candidates, uint32_t k,
                      bool *submitted, char *error, size_t capacity) {
    @autoreleasepool {
        *submitted = false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        id<MTLBuffer> staging = linear->staging;
        Slice slice = {0};
        if (!plan_direct(job, count, 0, staging.length, &slice)) return true;
        uint32_t vocab = (uint32_t)job->rows;
        size_t tiles = (vocab + 511) / 512, result;
        typedef struct { uint32_t score, id; } Winner;
        SampleScratch scratch = {0};
        if (k) {
            if (!plan_sample(vocab, k, count, slice.end, staging.length, &scratch)) return true;
        } else if (!region(&slice.end, count * tiles, sizeof(Winner), staging.length, &result)) return true;
        id<MTLCommandBuffer> command = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) { report(error, capacity, @"Could not encode vocabulary projection"); return false; }
        uint8_t *storage = staging.contents;
        size_t bytes = job->layout.cols * sizeof(float);
        for (size_t i = 0; i < count; ++i) memcpy(storage + slice.input + i * bytes, inputs[i], bytes);
        project_opts(linear, encoder, job, slice, 0, vocab, count, !k);
        if (k) {
            result = encode_sample(linear, encoder, slice.result, vocab, k, count, scratch);
        } else {
            [encoder setComputePipelineState:linear->pipelines[GreedyTiles]];
            [encoder setBuffer:staging offset:slice.result atIndex:0];
            [encoder setBuffer:staging offset:result atIndex:1];
            [encoder setBytes:&vocab length:sizeof(vocab) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(tiles, count, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        }
        [encoder endEncoding];
        *submitted = true;
        if (count > 1) ++linear->batched_dispatches;
        if (!complete(linear, command, error, capacity)) return false;
        if (k) {
            memcpy(candidates, storage + result, count * k * sizeof(Candidate));
            return true;
        }
        const Winner *winners = (const Winner *)(storage + result);
        for (size_t i = 0; i < count; ++i) {
            Winner best = {0, vocab};
            for (size_t j = 0; j < tiles; ++j) {
                Winner w = winners[i * tiles + j];
                if (w.score > best.score) best = w;
            }
            if (best.score == UINT32_MAX || best.id >= vocab) {
                report(error, capacity, @"non-finite linear result");
                return false;
            }
            tokens[i] = best.id;
        }
        return true;
    }
}

bool emlx_linear_apply_many(void *handle, const Projection *jobs, size_t jobCount,
                            char *error, size_t capacity) {
    return apply_group(handle, jobs, jobCount, false, error, capacity);
}

bool emlx_linear_apply_batch(void *handle, const Projection *jobs, size_t inputs,
                             char *error, size_t capacity) {
    if (!inputs) return true;
    if (inputs > 8) {
        report(error, capacity, @"Shared linear batch supports at most eight inputs");
        return false;
    }
    // Rust validates every input and supplies identical matrix descriptors.
    // Only the first descriptor drives row tiling; all inputs share its tile.
    return apply_group(handle, jobs, inputs, true, error, capacity);
}

uint64_t emlx_linear_batched_dispatches(void *handle) {
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    return linear->batched_dispatches;
}

uint64_t emlx_linear_waits(void *handle) {
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    return linear->waits;
}

// Id of the latest background state repair, 0 if there was none.
uint64_t emlx_linear_last_repair(void *handle) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    if (linear->mtl4) {
        if (@available(macOS 26.0, *)) return ((EmlxMtl4State *)linear->mtl4)->repairs;
    }
#else
    (void)handle;
#endif
    return 0;
}

// Whether that repair never completed. `drain` first waits for one in flight.
bool emlx_linear_repair_lost(void *handle, uint64_t repair, bool drain) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    if (linear->mtl4) {
        if (@available(macOS 26.0, *)) {
            EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
            if (drain) mtl4_drain_repair(m4);
            return [m4->lost_repairs containsIndex:(NSUInteger)repair];
        }
    }
#else
    (void)handle;
    (void)repair;
    (void)drain;
#endif
    return false;
}

// Tests only: lose the next submission of a Metal 4 slot, or just its finish
// mark. Returns false without a Metal 4 queue.
bool emlx_linear_inject_fault(void *handle, int slot, bool partial) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    if (linear->mtl4) {
        if (@available(macOS 26.0, *)) {
            ((EmlxMtl4State *)linear->mtl4)->drop_slot = partial ? -(slot + 1) : slot + 1;
            return true;
        }
    }
#else
    (void)handle;
    (void)slot;
    (void)partial;
#endif
    return false;
}

static id<MTLBuffer> pool_take(EmlxLinear *linear, size_t bytes) {
    if (linear && linear->priv_pool) {
        id<MTLBuffer> recycled = nil;
        @synchronized(linear->priv_pool) {
            NSMutableArray<id<MTLBuffer>> *arr = linear->priv_pool->bufs;
            for (NSUInteger i = arr.count; i > 0; --i) {
                id<MTLBuffer> b = arr[i - 1];
                if (b.length == bytes) {
                    recycled = b;
                    [arr removeObjectAtIndex:i - 1];
                    linear->priv_pool->bytes = (linear->priv_pool->bytes >= b.length)
                        ? (linear->priv_pool->bytes - b.length)
                        : 0;
                    break;
                }
            }
        }
        if (recycled) {
            linear_drain_mtl4_repair(linear);
            return recycled;
        }
    }
    return [linear->queue.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

void *emlx_pool_retain(void *handle) {
    @autoreleasepool {
        if (!handle) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        return linear->priv_pool ? (__bridge_retained void *)linear->priv_pool : NULL;
    }
}

void emlx_pool_recycle(void *pool_handle, void *memory) {
    @autoreleasepool {
        if (!memory) return;
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)memory;
        if (!pool_handle) {
            mtl4_untrack_buffer(buf);
            return;
        }
        EmlxPrivPool *pool = (__bridge EmlxPrivPool *)pool_handle;
        bool kept = false;
        @synchronized(pool) {
            // Bound pooled memory; exact-size reuse only, so an unbounded pool
            // accumulates multi-GiB KV buffers across requests of varying lengths.
            const size_t cap = (size_t)2 << 30;
            if (pool->bufs.count < 32 && buf.length <= cap && pool->bytes <= cap - buf.length) {
                [pool->bufs addObject:buf];
                pool->bytes += buf.length;
                kept = true;
            }
        }
        if (!kept) mtl4_untrack_buffer(buf);
    }
}

void emlx_pool_release(void *pool_handle) {
    @autoreleasepool {
        if (pool_handle) (void)(__bridge_transfer EmlxPrivPool *)pool_handle;
    }
}

void *emlx_clone_buffers(void *handle, void *const *bufs, size_t count) {
    @autoreleasepool {
        if (!handle || !bufs || count == 0) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> dev = linear->queue.device;
        NSUInteger maxLen = dev.maxBufferLength;
        uint64_t maxWorkingSet = dev.recommendedMaxWorkingSetSize;
        uint64_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!bufs[i]) return NULL;
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            NSUInteger n = src.length;
            if (n == 0 || n > maxLen) return NULL;
            if (maxWorkingSet > 0 && ((uint64_t)n > maxWorkingSet || total > maxWorkingSet - (uint64_t)n)) {
                return NULL;
            }
            total += (uint64_t)n;
        }
        NSMutableArray<id<MTLBuffer>> *copies = [NSMutableArray arrayWithCapacity:count];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            MTLResourceOptions opts = (src.storageMode == MTLStorageModePrivate)
                ? MTLResourceStorageModePrivate
                : MTLResourceStorageModeShared;
            id<MTLBuffer> dst = [dev newBufferWithLength:src.length options:opts];
            if (!dst) return NULL;
            [copies addObject:dst];
        }
        linear_drain_mtl4_all(linear);
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) return NULL;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return NULL;
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:copies[i] destinationOffset:0 size:src.length];
        }
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return NULL;
        return (__bridge_retained void *)copies;
    }
}

bool emlx_restore_buffers(void *handle, void *snapshot, void *const *dst_bufs, size_t count) {
    @autoreleasepool {
        if (!handle || !snapshot || !dst_bufs || count == 0) return false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        NSArray<id<MTLBuffer>> *copies = (__bridge NSArray<id<MTLBuffer>> *)snapshot;
        if (copies.count != count) return false;
        for (size_t i = 0; i < count; ++i) {
            if (!dst_bufs[i]) return false;
            id<MTLBuffer> src = copies[i];
            id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_bufs[i];
            if (dst.length < src.length) return false;
        }
        linear_drain_mtl4_all(linear);
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) return false;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return false;
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = copies[i];
            id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_bufs[i];
            if (src.length > 0) {
                [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:src.length];
            }
        }
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

void emlx_drop_snapshot(void *snapshot) {
    @autoreleasepool {
        if (snapshot) (void)(__bridge_transfer NSArray *)snapshot;
    }
}

// Persistent prefix cache: copy the leading `lens[i]` bytes (0 = whole buffer) of
// each source buffer into fresh CPU-visible Shared buffers in one blit, so a
// background thread can stream them to SSD without touching the GPU again.
void *emlx_snapshot_shared(void *handle, void *const *bufs, const size_t *lens, size_t count) {
    @autoreleasepool {
        if (!handle || !bufs || !lens || count == 0) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> dev = linear->queue.device;
        NSUInteger maxLen = dev.maxBufferLength;
        uint64_t maxWorkingSet = dev.recommendedMaxWorkingSetSize;
        uint64_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!bufs[i]) return NULL;
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            NSUInteger n = lens[i] ? (NSUInteger)lens[i] : src.length;
            if (n == 0 || n > src.length || n > maxLen) return NULL;
            if (maxWorkingSet > 0 && ((uint64_t)n > maxWorkingSet || total > maxWorkingSet - (uint64_t)n)) {
                return NULL;
            }
            total += (uint64_t)n;
        }
        NSMutableArray<id<MTLBuffer>> *copies = [NSMutableArray arrayWithCapacity:count];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            NSUInteger n = lens[i] ? (NSUInteger)lens[i] : src.length;
            id<MTLBuffer> dst = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (!dst) return NULL;
            [copies addObject:dst];
        }
        linear_drain_mtl4_all(linear);
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) return NULL;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return NULL;
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)bufs[i];
            id<MTLBuffer> dst = copies[i];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:dst.length];
        }
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return NULL;
        return (__bridge_retained void *)copies;
    }
}

// Allocate zero-filled CPU-visible Shared buffers of the given lengths (restore staging).
void *emlx_snapshot_alloc_shared(void *handle, const size_t *lens, size_t count) {
    @autoreleasepool {
        if (!handle || !lens || count == 0) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> dev = linear->queue.device;
        NSUInteger maxLen = dev.maxBufferLength;
        uint64_t maxWorkingSet = dev.recommendedMaxWorkingSetSize;
        uint64_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (lens[i] == 0 || lens[i] > maxLen) return NULL;
            if (maxWorkingSet > 0 && ((uint64_t)lens[i] > maxWorkingSet || total > maxWorkingSet - (uint64_t)lens[i])) {
                return NULL;
            }
            total += (uint64_t)lens[i];
        }
        NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray arrayWithCapacity:count];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> b = [dev newBufferWithLength:lens[i] options:MTLResourceStorageModeShared];
            if (!b) return NULL;
            [bufs addObject:b];
        }
        return (__bridge_retained void *)bufs;
    }
}

size_t emlx_buffer_length(void *buf) {
    if (!buf) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return b.length;
}

// Allocate a retained Private state buffer from the decoder pool (same allocator
// the native forwards use, so the owner's pool recycle/release paths apply).
void *emlx_alloc_private(void *handle, size_t bytes) {
    @autoreleasepool {
        if (!handle || bytes == 0) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> dev = linear->queue.device;
        if (bytes > dev.maxBufferLength) return NULL;
        uint64_t maxWorkingSet = dev.recommendedMaxWorkingSetSize;
        if (maxWorkingSet > 0 && (uint64_t)bytes > maxWorkingSet) return NULL;
        id<MTLBuffer> b = pool_take(linear, bytes);
        return b ? (__bridge_retained void *)b : NULL;
    }
}

size_t emlx_snapshot_count(void *snapshot) {
    if (!snapshot) return 0;
    NSArray<id<MTLBuffer>> *arr = (__bridge NSArray<id<MTLBuffer>> *)snapshot;
    return arr.count;
}

// Expose the CPU contents of buffer `idx` (Shared storage only).
bool emlx_snapshot_contents(void *snapshot, size_t idx, void **contents, size_t *length) {
    if (!snapshot || !contents || !length) return false;
    NSArray<id<MTLBuffer>> *arr = (__bridge NSArray<id<MTLBuffer>> *)snapshot;
    if (idx >= arr.count) return false;
    id<MTLBuffer> b = arr[idx];
    if (b.storageMode != MTLStorageModeShared) return false;
    *contents = b.contents;
    *length = b.length;
    return *contents != NULL;
}

// Allocate independent Metal buffer clones of `src_bufs[0..count]` in one single blit CB.
// On success, writes retained `id<MTLBuffer>` handles into `dst_bufs[i]` (owned by caller).
bool emlx_clone_buffers_raw(void *handle, void *const *src_bufs, void **dst_bufs, size_t count) {
    @autoreleasepool {
        if (!handle || !src_bufs || !dst_bufs || count == 0) return false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLDevice> dev = linear->queue.device;
        NSUInteger maxLen = dev.maxBufferLength;
        uint64_t maxWorkingSet = dev.recommendedMaxWorkingSetSize;
        uint64_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!src_bufs[i]) return false;
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_bufs[i];
            NSUInteger n = src.length;
            if (n == 0 || n > maxLen) return false;
            if (maxWorkingSet > 0 && ((uint64_t)n > maxWorkingSet || total > maxWorkingSet - (uint64_t)n)) {
                return false;
            }
            total += (uint64_t)n;
        }
        NSMutableArray<id<MTLBuffer>> *copies = [NSMutableArray arrayWithCapacity:count];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_bufs[i];
            MTLResourceOptions opts = (src.storageMode == MTLStorageModePrivate)
                ? MTLResourceStorageModePrivate
                : MTLResourceStorageModeShared;
            id<MTLBuffer> dst = [dev newBufferWithLength:src.length options:opts];
            if (!dst) return false;
            [copies addObject:dst];
        }
        linear_drain_mtl4_all(linear);
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) return false;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return false;
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_bufs[i];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:copies[i] destinationOffset:0 size:src.length];
        }
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        for (size_t i = 0; i < count; ++i) {
            dst_bufs[i] = (__bridge_retained void *)copies[i];
        }
        return true;
    }
}

void emlx_rdadvise_batch(const int *fds, const int64_t *offs, const int32_t *lens, size_t count) {
    if (!fds || !offs || !lens || count == 0) return;
    // Deduplicate 16 KiB VM pages in O(1) via a small stack table so repeated
    // n-grams/tokens never issue redundant F_RDADVISE syscalls.
    enum { TabSize = 2048, TabMask = TabSize - 1 };
    uint64_t seen[TabSize];
    memset(seen, 0, sizeof(seen));
    for (size_t i = 0; i < count; ++i) {
        int fd = fds[i];
        int32_t len = lens[i];
        int64_t off = offs[i];
        if (fd < 0 || len <= 0 || off < 0) continue;
        int64_t pg_start = off & ~(int64_t)16383;
        int64_t pg_end = (off + (int64_t)len + 16383) & ~(int64_t)16383;
        int32_t pg_len = (int32_t)(pg_end - pg_start);
        if (pg_len <= 16384) {
            uint64_t key = (((uint64_t)(uint32_t)fd) << 40) | ((uint64_t)(pg_start >> 14) + 1ULL);
            size_t slot = (size_t)((key * 11400714819323198485ULL) >> 53) & TabMask;
            if (seen[slot] == key) continue;
            seen[slot] = key;
        }
        struct radvisory ra;
        ra.ra_offset = (off_t)pg_start;
        ra.ra_count = (int)pg_len;
        (void)fcntl(fd, F_RDADVISE, &ra);
    }
}

void emlx_linear_destroy(void *handle) {
    @autoreleasepool {
        (void)(__bridge_transfer EmlxLinear *)handle;
    }
}

void emlx_memory_stats(void *handle, uint64_t *phys_cur, uint64_t *phys_peak,
                       uint64_t *rss_peak, uint64_t *metal_cur) {
    uint64_t cur = 0, peak = 0, rss = 0, metal = 0;
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS) {
        cur = vm.phys_footprint;
        peak = vm.ledger_phys_footprint_peak;
        if (peak < cur) peak = cur;
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        // On macOS, ru_maxrss is in bytes.
        rss = (uint64_t)ru.ru_maxrss;
    }
    if (handle) {
        @autoreleasepool {
            EmlxLinear *linear = (__bridge EmlxLinear *)handle;
            if (linear && linear->queue && linear->queue.device) {
                metal = (uint64_t)linear->queue.device.currentAllocatedSize;
            }
        }
    }
    if (phys_cur) *phys_cur = cur;
    if (phys_peak) *phys_peak = peak;
    if (rss_peak) *rss_peak = rss;
    if (metal_cur) *metal_cur = metal;
}

#include "profile.inc"
#include "hyper.inc"
#include "attention.inc"
#include "swiglu.inc"
#include "quant.inc"
#include "dflash2.inc"
#include "prefill.inc"
#include "mistral5.inc"
#include "qwen35.inc"
#include "ops.inc"
#include "deepseek.inc"
