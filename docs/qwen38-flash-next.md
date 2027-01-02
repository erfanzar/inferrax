# Qwen3.8 Flash Next on Apple Silicon

Experimental text inference for the Gyro-M 48-layer TQ2_T GGUF with external Q8_0 PLE. The model ID is `qwen38_flash_next` with text decoder `qwen38_flash_next_text`. The implementation reuses the four-stream decoder, GDN and indexed attention, with 512 experts per layer and top-10 routing plus a shared expert. Other quantizations, vision, speculative decoding and production deployment are outside this test.

## Prepare once

Build from this branch using the repository's normal Apple Silicon toolchain. The importer requires NumPy, a trusted Strata source checkout containing the GGUF reader and TQ codebook, and tokenizer files from a compatible Qwen4 checkpoint. It checks the token IDs and merge list. Use a new destination directory on a volume with at least 11 GiB free.

```sh
cargo build --locked --release
python3 tools/import_qwen38.py --main "$MAIN_GGUF" --ple "$PLE_GGUF" \
  --strata "$STRATA_SOURCE" --tokenizer "$TOKENIZER_DIR" --out "$MODEL"
```

Dense projection weights are expanded to BF16, with parameter layout conversion for GDN, normalization and the attention indexer. This is not bit-identical to Strata. Expert and PLE files remain symlinked to the originals. Keep both files immutable and accessible for the entire process lifetime. A changed GGUF requires a fresh import. The runtime launches no external engine.

## Run a local test

Free memory by stopping other large models first. This fork requires an X-Bridge-Secret header when IR_WEB_SECRET is set. Set it to a nonempty private value shared with the client.

```sh
export IR_WEB_SECRET="${IR_WEB_SECRET:?set a private bridge secret}"
target/release/inferrax serve --model "$MODEL" --offline --cc 1 \
  --max-model-len 4096 --kv-cache int8 --thinking off --no-draft \
  --host 127.0.0.1 --port 18095 --no-disk-cache --prefix-cache-entries 0
```

Use /health and /v1/models, then POST to /v1/chat/completions. The default shared projection budget for this model is 12 GiB. A small explicit cache may overflow staging on large BF16 projections. The expert mappings use a separate Metal queue and are excluded from the generic expert-cache counter. The process footprint alone understates file-backed residency.

## Verify

```sh
cargo test --locked --release --lib
IR_GYRO_DIR="$MODEL" cargo test --locked --release --lib gyro::tests::metal_matches_scalar -- --ignored
```

The second test checks two routes on layer 47 including experts 0 and 511 against scalar decoding, sampling four output dimensions per row. It also checks invalid expert rejection. Full-logit parity, 262K inference, concurrent scheduling, disk snapshots, multimodal input and draft verification are unverified. The current path performs one synchronous routed submission per layer, host input rotation and reduction, and direct PLE reads. Do not infer production performance from short completions.
