# Qwen3.8 Flash Next on Apple Silicon

Experimental text inference for the Gyro-M 48-layer TQ2_T GGUF with external Q8_0 PLE. The model ID is `qwen38_flash_next` with text decoder `qwen38_flash_next_text`. The implementation reuses the four-stream decoder, GDN and indexed attention, with 512 experts per layer and top-10 routing plus a shared expert. Other expert quantizations, vision and production deployment are outside this test.

## Prepare once

Build from this branch using the repository's normal Apple Silicon toolchain. The importer requires NumPy, a trusted Strata source checkout containing the GGUF reader and TQ codebook, and tokenizer files from a compatible Qwen4 checkpoint. It checks the token IDs and merge list. Use a new destination directory on a volume with at least 11 GiB free.

```sh
cargo build --locked --release
python3 tools/import_qwen38.py --main "$MAIN_GGUF" --ple "$PLE_GGUF" \
  --strata "$STRATA_SOURCE" --tokenizer "$TOKENIZER_DIR" --out "$MODEL"
```

Dense projection weights are expanded to BF16, with parameter layout conversion for GDN, normalization and the attention indexer. This is not bit-identical to Strata. Expert and PLE files remain symlinked to the originals. Keep both files immutable and accessible for the entire process lifetime. A changed GGUF requires a fresh import. The runtime launches no external engine.

## Run a local test

Free memory by stopping other large models first. Bind only to loopback for local testing.

```sh
target/release/inferrax serve --model "$MODEL" --offline --cc 1 \
  --max-model-len 4096 --kv-cache int8 --thinking off --no-draft \
  --host 127.0.0.1 --port 18095 --no-disk-cache --prefix-cache-entries 0
```

Use /health and /v1/models, then POST to /v1/chat/completions. The default shared projection budget for this model is 12 GiB. A small explicit cache may overflow staging on large BF16 projections. The mapped experts are excluded from the generic expert-cache counter. Resident inference chains routing, rotations, shared and routed experts and reduction on the decoder's command encoder. The process footprint alone understates file-backed residency.

## Verify

```sh
cargo test --locked --release --lib
IR_GYRO_DIR="$MODEL" cargo test --locked --release --lib gyro::tests::metal_matches_scalar -- --ignored
```

The second test checks two routes on layer 47 including experts 0 and 511 against scalar decoding, sampling four output dimensions per row. It also checks invalid expert rejection. The K8V4 test checks the two-head stride and signed values through three positions.

## M5 Max experimental fast path

Set MODEL to the imported checkpoint and DRAFT to the local compatible DFlash2 checkpoint with layer taps 5, 15, 25, 35 and 45.

```sh
IR_GYRO_SLAB=1 target/release/inferrax serve --model "$MODEL" --offline --cc 1 \
  --draft "$DRAFT" --draft-format int8 --lookahead 5 --quant int8-row \
  --max-model-len 4096 --kv-cache int8 --thinking off \
  --host 127.0.0.1 --port 18095 --no-disk-cache --prefix-cache-entries 0
```

- IR_GYRO_SLAB enables grouped prefill with 16-row expert matrix tiles. IR_GYRO_LEGACY selects the initial synchronous route for debugging. IR_GYRO_FAST selects experimental paired unpacking. Unset these variables to disable them.
- IR_GYRO_K8V4=1 with --kv-cache int8 selects signed packed V4 and K8 for Gyro attention with head dimension 256. Each head has separate half scales for K and V. Keep caches isolated across formats. This experimental mode is internal and the CLI still reports int8.
- The 262144 limit was tested with 16166 actual input tokens in K8V4 mode. Full-length quality, logit parity, prefix and disk cache reuse, concurrency, tools and vision remain unverified. Keep this build isolated from production.

## Expert matrix tiles on M5

Set both IR_GYRO_SLAB=1 and IR_GYRO_MPP=1 for the optional Metal 4 register path.
The M5 kernel uses one SIMD group for a 16-by-32 tile and gathers 64 features
at a time. It decodes TQ2_T into a cooperative right operand and accumulates
in FP32. Short verification windows still use the existing dot kernels.
Check for "Gyro: MPP register tiles enabled" in the log. Unset IR_GYRO_MPP
to keep the simdgroup matrix implementation.

Validate on the target device using a local imported codebook. This checks
scrambled routes, partial groups, shared weights and excess dispatches.

```sh
clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/gyro_tiles.m -o /tmp/tiles
/tmp/tiles "$MODEL/codebook.bin"
```

EMLX_PREFILL_STAGE_PROF=1 samples the first Gyro slab of 1024 or more tokens.
It splits command buffers and waits at boundaries, so collect throughput
with profiling disabled. The GYRO_MOE line includes expert selection, rotation,
shared and routed computation and the final combination. The hc1_rtr field
includes the second mixer and both router projections. QKV preparation and
prefix work can be charged to the first interval after a command split.

Two further flags are independent of the expert kernel. IR_GYRO_HC320=1
allows the 10240-by-320 row-INT8 mixer to use the dynamic-K W8A16 path
for batches of at least 64 half inputs, without relaxing INT8 activation
alignment for other kernels. IR_GYRO_ROUTER=1 keeps the 512-by-2560
router at checkpoint precision and packs it for the batched dense path.
The latter can change rounding at routing boundaries. Leave the flags
unset for the original dispatch policy. They are experimental and the
stage profiler should be off for latency measurements.

## Small-window decode on Gyro-M

Set `IR_GYRO_DUAL=both` before starting InferraX to enable the paired
output kernels for routed experts. For profiling, `gu` or `down`
selects just one stage. Unset the variable to restore the original
kernels. Leave `IR_GYRO_FAST` unset because its route-pairing scheduler
takes precedence. Grouped prefill uses its own kernels.

Each SIMD lane reads one trellis byte and obtains the previous byte
from its neighbour, wrapping lane 0 to lane 31. Gate and Up use one
input vector and independent accumulators. Down computes adjacent
output rows together and dispatches 1280 groups instead of 2560.
The shared expert stays BF16. This does not change the number of
experts, the routing rule, the KV layout or draft generation.

The gyro_tiles tool above also checks every output element of the
original and paired Gate/Up and Down kernels for counts 1 through 16.
The test uses the imported codebook and synthetic activations and
weights. It checks equality before the final mixing step. The model
test should separately exercise greedy generation and compare content
hashes for a fixed draft format and lookahead.

## Gyro-M sparse prefill with twelve queries per KV head

Set `IR_GYRO_QSA12=1` and `IR_GYRO_SLAB=1` to opt into the existing
16-row Metal tensor attention kernel for 24 Q heads and 2 KV heads.
The earlier dispatch guard allowed at most 8 Q heads per KV head.
Queries for all 12 heads fit in a tile with 4 padded rows. The host checks
the 256-wide head shape, compression ratio 4, packed or half KV and
pipeline availability. K8V4 and K8V8 prefill both use the transient
half-precision view of KV. This does not change the persistent format.
The 8-head union and non-NAX fallback paths keep their original limits.
Unsetting IR_GYRO_QSA12 restores the previous dispatch. EMLX_QSA_NAX=0
also disables this path.

Look for "Gyro QSA12 active" in the server log. Sparse selection starts
when more than 512 complete groups of four tokens are available.
For per-stage timing, use EMLX_PREFILL_STAGE_PROF=1 and set
IR_GYRO_PROFILE_POS to the starting token of a complete slab (e.g. 12288).
Use separate runs without instrumentation for end-to-end measurements.

The standalone check builds the production attention shader directly and
compares all 24 heads with a CPU double-precision oracle. It exercises the
selection boundary, 0 to 3 trailing tokens, noncontiguous selected blocks and
the two KV heads. It does not test the indexer or checkpoint loading.

```sh
clang -Wall -O2 -fobjc-arc -framework Foundation -framework Metal tools/gyro_qsa.m -o /tmp/gyro_qsa
/tmp/gyro_qsa
```

### Experimental sparse verification for K8V4

Set IR_GYRO_SPLIT12=1 with IR_GYRO_K8V4=1 to try grouped Split-K
on single-sequence Gyro-M sparse attention (24 query heads, two KV
heads, dimension 256, 512 selected blocks). This is independent of the
IR_GYRO_QSA12 prefill option. Look for "Gyro sparse split12 active".
The tree path requires the union mask kernel and a 384-thread group.
Unsupported shapes, masks or scratch budgets use the original dispatch.
Remove IR_GYRO_SPLIT12 to revert. Leave both options off for the default.

IR_GYRO_SPLIT12_FP32=1 keeps Q and the QK dot products in float
during multi-token split verification. Storage remains K8V4. It does
not change the single-query fallback. Floating-point reduction order
can change greedy choices. Compare completed tasks and fixed-output
throughput separately. To check synthetic attention with an independent
double-precision reference, run these from the source directory.

```sh
clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/gyro_split.m -o /tmp/gyro_split
/tmp/gyro_split
TEST_FP32_QK=1 /tmp/gyro_split
```

The fixture feeds the production multi-token and final reduction kernels
a known union of 519 blocks. Each of seven tree nodes selects 512 blocks
and its own ancestors. It covers both 16 and 32 splits, non-aligned
prefix tails and a partially occupied token pair. It does not validate
the upstream block selection kernel or whole-model accuracy.

## Sharing decoded expert weights across verification rows

Set `IR_GYRO_SLAB=1 IR_GYRO_DUAL=both IR_GYRO_GROUP=both` and leave
`IR_GYRO_FAST` unset. For 3–8 rows, the first occurrence of each routed
expert decodes its weights for all matching rows. Each row retains its
own accumulation and original routing order. The shared expert runs
separately. Use `gu` or `down` to isolate one stage. Unset
`IR_GYRO_GROUP` to return to the dual-output path. The grouping pass
reuses the existing route scratch buffer.

On an M5 Max with 64 GiB, test synthetic weights and the imported codebook
with the following commands. The test covers repeated routes and compares
both stages with the original kernels byte for byte.

```sh
clang -O2 -fobjc-arc -framework Foundation -framework Metal tools/gyro_tiles.m -o target/gyro_tiles
target/gyro_tiles "$MODEL/codebook.bin"
```
