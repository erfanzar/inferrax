<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Inferrax" width="320">
  </picture>
</p>

# Inferrax

Rust and native Metal inference engine and OpenAI/Anthropic server for Apple Silicon. Reads MLX SafeTensors, pre-packed `.rax` checkpoints, and Hugging Face repos directly with no Python, MLX runtime, or `llama.cpp` dependency.

Runs 763B MoE checkpoints (`DeepSeek-V4.1`) at up to `36.7 tok/s` (`29.8 tok/s` live server) and 95B MoE checkpoints (`Mistral 5`) in `~23 GiB` RAM with `0 B` macOS swap, and persists prefix KV caches to SSD with zero idle RAM footprint so long prompts are not recomputed across turns or restarts.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-overview-dark.png">
    <img src="docs/bench-overview-light.png" alt="Inferrax overview benchmarks on Apple M5 Max across Qwen4-35B-A3B, Inkling-2-Mini, Mistral 5 95B-A7B, Muse Glimmer 1.5 30B, and DeepSeek-V4.1 763B." width="900">
  </picture>
</p>

Apple Silicon macOS only, inference-only. Benchmarked on Apple M5 Max (Metal 4.1 NAX `tensor_ops::matmul2d`). Metal 4.0 and Metal 3.2 fallback paths (`simdgroup_matrix` prefill and resident GPU MoE) are tested via `EMLX_METAL_VERSION=3`; M1-M4 coverage is still being verified on hardware.

## Quick start

Pre-packed `.rax` checkpoints with bundled speculative drafters (DFlash2 / DSpark / MTP) and SHA-256 verification are available on the **[Inferrax Hugging Face Hub](https://huggingface.co/Inferrax)** and auto-attach their drafters out of the box. You are **not** locked to the hub — `--model` and `--draft` accept **any** local MLX SafeTensors directory, local `.rax` archive, or any Hugging Face `org/repo` you want.

| Hub Checkpoint | Bundled Speculation & Format | Disk Size |
| --- | --- | ---: |
| [`Inferrax/Qwen4-35B-A3B-rax`](https://huggingface.co/Inferrax/Qwen4-35B-A3B-rax) | 4-bit MoE + auto-attached **DFlash2** + float ViT | `30.7 GiB` |
| [`Inferrax/Inkling-2-Mini-rax`](https://huggingface.co/Inferrax/Inkling-2-Mini-rax) | NVFP4 + MXFP8 looped MoE + **DFlash2** & **DSpark** (`mtp.safetensors`) | `17.6 GiB` |
| [`Inferrax/Muse-Glimmer-1.5-30B-rax`](https://huggingface.co/Inferrax/Muse-Glimmer-1.5-30B-rax) | 4-bit dense + auto-attached **DFlash2** (`block_size=16`) | `21.4 GiB` |
| [`Inferrax/Mistral-Large-5-95B-A7B-mxfp4-rax`](https://huggingface.co/Inferrax/Mistral-Large-5-95B-A7B-mxfp4-rax) | 95B-A7B MoE, pre-packed **MXFP4** shared + built-in **MTP** | `44.9 GiB` |
| [`Inferrax/DeepSeek-V4.1-Flash-1.4bit-rax`](https://huggingface.co/Inferrax/DeepSeek-V4.1-Flash-1.4bit-rax) | 763B 1.4-bit JANGHT + folded **DSpark** + SSD FP8 **Engram** | `283.7 GiB` |

```bash
cargo build --release --locked

# Serve a .rax hub repo (or any local path / HF org/repo) and attach an agent CLI
./target/release/inferrax --model Inferrax/Qwen4-35B-A3B-rax --harness opencode --cc 1 --max-model-len 131k
./target/release/inferrax launch claude   --model Inferrax/Qwen4-35B-A3B-rax --max-model-len 131k --kv-cache int8
./target/release/inferrax launch codex    --model Inferrax/Qwen4-35B-A3B-rax --max-model-len 131k --kv-cache int8
./target/release/inferrax launch hermes   --model Inferrax/Inkling-2-Mini-rax --expert-cap 16g --max-model-len 131k
./target/release/inferrax launch xerxes   --model Inferrax/Qwen4-35B-A3B-rax --cc 4 --max-model-len 131k --kv-cache int8

# Run 763B DeepSeek-V4.1 (1.4-bit, folded DSpark + SSD Engram) on a 64 GiB Mac
./target/release/inferrax serve --model Inferrax/DeepSeek-V4.1-Flash-1.4bit-rax \
  --cc 1 --kv-cache int8 --max-model-len 131k --prefix-cache-entries 0 --prefix-cache-disk-size 32g --port 11559

# Run 95B-A7B Mistral 5 (pre-packed MXFP4 + built-in MTP) in ~23 GiB RAM on 32-36 GiB Macs
./target/release/inferrax serve --model Inferrax/Mistral-Large-5-95B-A7B-mxfp4-rax \
  --expert-cap 19g --kv-cache int8 --max-model-len 131k --cc 4 --port 11559

# Serve Qwen4-35B-A3B (auto-attaches bundled DFlash2; or pass any custom --model / --draft)
./target/release/inferrax serve --model Inferrax/Qwen4-35B-A3B-rax \
  --draft-format mxfp4 --kv-cache int8 --cc 4 --max-model-len 131k --port 11559

# Serve Muse Glimmer 1.5 30B (auto-attaches bundled DFlash2; 17.3 GiB @ 131K with --kv-cache int8)
./target/release/inferrax serve --model Inferrax/Muse-Glimmer-1.5-30B-rax \
  --kv-cache int8 --max-model-len 131k --port 11559

# Serve Inkling-2-Mini (auto-attaches DFlash2; or select bundled DSpark via :mtp.safetensors)
./target/release/inferrax serve --model Inferrax/Inkling-2-Mini-rax \
  --draft-format mxfp8 --expert-cap 16g --max-model-len 131k --port 11559

# Or point directly at any local SafeTensors checkpoint or third-party Hugging Face repo
./target/release/inferrax serve --model /path/to/any-mlx-model --draft /path/to/optional-draft --port 11559

# Interactive terminal chat or persistent SSD cache inspection
./target/release/inferrax chat  --model Inferrax/Qwen4-35B-A3B-rax --thinking high
./target/release/inferrax cache status
./target/release/inferrax cache clear

# Pack any checkpoint into pre-quantized .rax format and push to HF Hub
./target/release/inferrax pack    /path/to/model --out ./model-mxfp4.rax --quant mxfp4
./target/release/inferrax inspect ./model-mxfp4.rax --verify
./target/release/inferrax push    ./model-mxfp4.rax your-org/model-rax --private
```

Connect Anthropic or OpenAI clients manually (`--config-only` writes harness config without launching):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:11559 ANTHROPIC_AUTH_TOKEN=inferrax ANTHROPIC_API_KEY="" claude --model Qwen4-35B-A3B
```

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
    <img src="docs/pipeline-light.png" alt="Inferrax execution architecture across zero-eager mmap storage, route-only async I/O, bounded SLRU slabs with zero-RAM SSD prefix KV cache, and Metal 4.1 NAX speculative verification." width="900">
  </picture>
</p>

- **Bounded selective MoE residency**: SafeTensors shards are `mmap`-ed read-only without eagerly loading experts. A ~0.8 ms Metal router pass selects `top_k` experts per layer and prefetches only misses into a hard-capped Ghost-LFU-SLRU GPU slab pool while attention and shared FFNs run in parallel. Swap stays at `0 B` across every tested budget and context length.
- **Persistent zero-RAM SSD prefix cache (`IRXKV001`)**: Full decoder state (attention KV, INT8 KV scales, DeltaNet/GDN/GDP/conv recurrence, DeepSeek MLA/indexer/Engram history, and MTP state) is serialized asynchronously to `~/.cache/inferrax/kv-cache` (`0o600` files, atomic rename, hardware `aarch64` CRC32C checksums, hard LRU disk cap defaulting to `32g`). Boot scans headers only (`0 B` payload RAM read); matching prefixes load lazily on demand across sessions and server restarts with 100% bit-exact greedy parity. Corrupt or truncated files unlink and fall back transparently to prefill.
- **Pre-packed `.rax` checkpoints & native HF Hub client**: 256-byte-aligned pre-quantized single-file or sharded `.rax` archives with embedded config/tokenizer/vision metadata and SHA-256 checksums, plus a pure-Rust TLS Hugging Face Hub client (`Range` resume, `--offline`, LFS/multipart `push`).
- **Agent harnesses & endpoints**: OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), `/health`, loopback-only `POST /v1/cache/clear`, native float ViT + 3D MRoPE image input (Qwen4/Qwen3.5), and `launch` integration for `xerxes`, `hermes`, `claude`, `codex`, and `opencode`.
- **Sampling & tool names**: Requests accept `temperature`, `top_p`, `top_k`, `min_p`, and `seed`; omitted fields use the model's `generation_config.json` (send `"temperature": 0` for greedy). Only tools declared in the request are returned as tool calls. Qwen, Mistral, and Inkling-2 cannot generate other names; for DeepSeek and Muse, undeclared calls are returned as text.
- **Tools added mid-chat**: `/v1/chat/completions` accepts `{"role": "system", "tools": [...]}` messages. The new tools become callable from that point, and the prompt before it stays cached. `/v1/models` advertises this as `supports_dynamic_tools`.

## Persistent SSD prefix cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-ssd-cache-dark.png">
    <img src="docs/bench-ssd-cache-light.png" alt="Cross-restart SSD prefix cache TTFT comparison on DeepSeek-V4.1 763B, Muse Glimmer 1.5 30B, Qwen4-35B-A3B, and Inkling-2-Mini." width="900">
  </picture>
</p>

Measured across a full process restart (`--prefix-cache-entries 0`, Server #1 prefills and exits, Server #2 starts fresh with `disk_bytes_read = 0` and `ram_entries = 0`, `0 B` swap):

| Model | Restored Prefix | Cold TTFT | SSD-Hit TTFT | Speedup | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek-V4.1 763B (1.4-bit) | 25,308 tok | 71.97 s | **3.72 s** | **19.3×** | Bit-exact |
| Muse Glimmer 1.5 30B | 24,296 tok | 29.84 s | **0.65 s** | **45.6×** | Bit-exact |
| DeepSeek-V4.1 763B (1.4-bit) | 6,245 tok | 15.63 s | **1.60 s** | **9.8×** | Bit-exact |
| Muse Glimmer 1.5 30B | 5,883 tok | 6.99 s | **0.43 s** | **16.2×** | Bit-exact |
| Qwen4-35B-A3B (cross-session) | 6,979 tok | 4.54 s | **1.05 s** | **4.3×** | Bit-exact |
| Inkling-2-Mini | 6,787 tok | 4.33 s | **1.41 s** | **3.1×** | Bit-exact |

Flags: `--prefix-cache-dir <PATH>`, `--prefix-cache-disk-size <SIZE>` (default `32g`, `0` disables), `--no-disk-cache`, `--prefix-cache-entries <N>` (`0` for pure zero-RAM SSD).

## Benchmarks

Measured on **Apple M5 Max** (40-core GPU, 18-core CPU, 64 GiB unified memory, macOS 27.3, Metal 4.1), release builds, greedy decoding, Mach `phys_footprint` peak memory. Complete tables, KLD methodology, and reproduction commands are in **[BENCHMARKS.md](BENCHMARKS.md)**.

### DeepSeek-V4.1 (763B, 384 experts) in 64 GiB RAM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-deepseek-dark.png">
    <img src="docs/bench-deepseek-light.png" alt="DeepSeek-V4.1 763B decode and single-pass Metal 4.1 NAX prefill throughput on a 64 GiB Apple M5 Max." width="900">
  </picture>
</p>

Runs all 384 routed experts on a 64 GiB Mac with `0 B` swap using SSD-streamed Engram tables, bounded SLRU slabs, single-pass NAX prefill, and adaptive DSpark MTP (`64/64` bit-exact parity across Metal 4.1 and Metal 3.2; `256/256` identical FP16 vs INT8 KV):

| Checkpoint & Workload | Prefill (`pp`) | Decode (`tg`) | Peak RAM / Cap | Swap Δ |
| --- | ---: | ---: | ---: | ---: |
| 1.4-bit JANGHT `bench-decode` (256 tok, INT8 / FP16 KV) | — | **36.7 / 35.4 tok/s** | 28.8 GiB dyn cap | 0 B |
| 1.4-bit JANGHT live `serve` (warm / cold, FP16 KV) | — | **29.8 / 24.9 tok/s** | 28.8 GiB cap | 0 B |
| 1.4-bit JANGHT 4K / 16K / 32K Needle (`100%` recall) | **352 / 362 / 460 tok/s** | **14.0 / — / 12.4 tok/s** | ~33 GiB | 0 B |
| 3-bit affine single-pass NAX 4K / 16K / 32K Needle | **230 / 448 / 503 tok/s** | **6.0 tok/s** *(4K)* | **18.5 GiB** *(32K)* | 0 B |
| 3-bit affine adaptive DSpark (cold / warm) & `12g` cap | **144 tok/s** *(2.3K, 12g)* | **8.2 / 10.6 tok/s** | 16.7 / ~38–39 GiB | 0 B |

### Muse Glimmer 1.5 30B (30 tokens to 131K)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-muse-dark.png">
    <img src="docs/bench-muse-light.png" alt="Muse Glimmer 1.5 30B prefill and decode throughput from 30 tokens to 131K context." width="900">
  </picture>
</p>

4-bit dense MLX checkpoint + DFlash2 (`block_size=16`, `0 B` swap, `100%` needle recall and `100%` bit-exact Plain == DFlash2 parity across all 6 lengths; `0.00001` FP16 / `0.00016` INT8 decode KLD vs MLX):

| Context | MLX 0.32.5 NAX + DF2 (`pp` / `tg`) | Inferrax Plain FP16 (`pp` / `tg`) | **Inferrax DF2 FP16 (`pp` / `tg`)** | DF2 Gain (`pp` / `tg`) | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 tok | 300 / 65.0 | **371 / 32.1** | **324 / 85.9** | **+8% / +32%** | 14.5 / 22.6 GiB |
| 4K | 782 / 74.4 | **1,188 / 30.8** | **1,149 / 87.5** | **+47% / +18%** | 15.1 / 23.9 GiB |
| 16K | 724 / 58.3 | **1,109 / 30.3** | **1,106 / 87.2** | **+53% / +49%** | 15.5 / 24.4 GiB |
| 32K | 647 / 49.6 | **1,018 / 29.7** | **973 / 79.2** | **+50% / +60%** | 16.3 / 24.4 GiB |
| 65K | 692 / 50.6 | **898 / 28.3** | **875 / 78.0** | **+27% / +54%** | 17.7 / 24.4 GiB |
| 131K | 628 / 39.6 | **770 / 26.7** | **745 / 68.7** | **+19% / +73%** | 17.5–20.0 / 24.4 GiB |

With `--kv-cache int8`, Plain peaks at **`17.3 GiB`** at 131K (`-2.9 GiB`) and DF2 reaches **`95.3 tok/s`** at 4K (`1.68 s` plain cold boot).

### Qwen4-35B-A3B, Inkling-2-Mini & Mistral 5 95B-A7B

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-dark.png">
    <img src="docs/bench-qwen4-light.png" alt="Qwen4-35B-A3B short decode and 4K to 113K prefill and decode scaling." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-caps-dark.png">
    <img src="docs/bench-qwen4-caps-light.png" alt="Qwen4-35B-A3B bounded 4 GB and 8 GB caps and 4x16K concurrent shared-prefix burst." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-inkling2-dark.png">
    <img src="docs/bench-inkling2-light.png" alt="Inkling-2-Mini decode throughput, 16K TTFT, and peak memory comparison." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-mistral5-dark.png">
    <img src="docs/bench-mistral5-light.png" alt="Mistral 5 95B-A7B bounded residency memory comparison and 4K to 104K prefill throughput." width="900">
  </picture>
</p>

| Model & Mode | Decode (`tg`) | Prefill / TTFT | Peak RAM | Notes |
| --- | ---: | ---: | ---: | --- |
| **Qwen4-35B-A3B** (INT8 / FP16 + DF2) | **320.6 / 288.0 tok/s** | **5,771 pp** @ 61K (`10.6 s`) · **5,014 pp** @ 113K (`22.6 s`) | **12.5–25.7 GiB** | `0.22 s` boot (vs `16.7–24.6 s` LM Studio); `0 B` swap |
| **Qwen4-35B-A3B** (4G / 8G cap & 4×16K) | **31–32 / 47–49 tok/s** · **110.6 agg** | **2.5 s** (9.8K) · **0.31 s** warm 4×16K mean TTFT | **8.0–13.0 / 25.4 GiB** | Ordinary greedy (no draft) on caps; 4/4 warm blit hits |
| **Inkling-2-Mini** (DFlash2 / DSpark) | **207.0 / 148.1 tok/s** *(150.0 @ 16K)* | **1.26 s** @ 4K · **5.27 s** @ 16K | **16.0–19.0 GiB** | `4.76×` Apple MLX (`46 GiB` @ 16K), `3.58×` LM Studio; `0.00235` KLD |
| **Mistral 5 95B-A7B** (`19G` / `28G` cap) | **91.1 / 160.1 tok/s** | **1,437–1,585 pp** flat to `104K` | **23.2 / 25.0 GiB** | Fits 32–36 GiB Macs; `2.72×` MLX (`42.6 GiB` + `5.2 GiB` swap) |

### On-load quantization fidelity (`Qwen3.5-9B-BF16` vs Apple MLX BF16)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-summary-dark.png">
    <img src="docs/kld-summary-light.png" alt="Full-vocabulary KL divergence Pareto curve and exact metrics on Qwen3.5-9B-BF16 plus cross-engine 4-bit fidelity." width="900">
  </picture>
</p>

On `Qwen3.5-9B-BF16`, on-load `--quant nvfp4` reaches **`71.1 tok/s`** in **`5.9 GiB`** (`0.04895` KLD vs Apple MLX BF16 at `26.2 tok/s` / `15.2 GiB`), and `--quant int8-row` hits **`54.3 tok/s`** in **`8.8 GiB`** (`0.00138` KLD, `98.5%` Top-1). Cross-engine 4-bit KLD vs Apple MLX: **`0.00001`** Muse Glimmer 1.5, **`0.00235`** Inkling-2-Mini, **`0.01862`** Qwen4.

## Telemetry HUD

`inferrax serve` renders a live terminal telemetry HUD (`--plain` for scrolling logs):

<p align="center">
  <img src="docs/hud-dark.gif" alt="Live terminal telemetry HUD in inferrax serve." width="820">
</p>

## macOS app

[`app/`](app/README.md) is a native macOS app that loads models, sets their `serve` arguments, and shows live usage charts in a window and at the MacBook notch.

## Supported architectures

| Architecture | Execution path | Context, vision & speculation |
| --- | --- | --- |
| **DeepSeek-V4.1 & V3 / V3.2 / V4** (`deepseek_v41*`, `deepseek_v3*`) | 4-stream mHC, MLA + softmax-pooled compressed KV, 2-level DSA indexer, SSD-streamed 4-bit/FP8 Engram, single-pass NAX prefill, 3-bit affine + 1–2.5-bit JANGT/JANGH + 6-bit affine | Up to **1M** config limit (tested to 32K Needle); FP16 & INT8 KV; native 3-stage **DSpark MTP** (`confidence_head`); persistent SSD prefix cache |
| **Muse Glimmer 1.0 & 1.5** (`muse_glimmer*`) | Modular `ops` layer, single-CB decode (`1 wait/tok`), SmoothQuant W4I8 + BM=32 HYB NAX prefill, sliding + global attention | Up to **131K**; FP16 & INT8 KV; **DFlash2** (`block_size=16`) & DFlash1; persistent SSD prefix cache |
| **Inkling-2 & Inkling-2-Mini** (`inkling2*`, `inkling2_loop*`) | Modular `ops` layer (`OpsTape`), 3-pass looped core, NVFP4 + MXFP8 + Affine4 MoE, sliding + global banded rel-bias attention, short convs, AttentionResidual | Up to **131K**; FP16 & INT8 KV; branching-tree **DFlash2** & native 8-token **DSpark/MTP**; persistent SSD prefix cache |
| **Mistral Large 5** (`mistral_large5`) | Metal 4.1 NAX & Metal 3 prefill/decode, 3-stream residual, multi-step GDP, sparse-indexer MQA, bounded SLRU MoE | Up to **131K**; native **MTP**; persistent SSD prefix cache |
| **Qwen4 MoE** (`qwen4_moe_text`) | 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, hit/miss GPU-I/O MoE overlap | Up to **1M** via **Sparse QSA**; FP16 & INT8 KV; **native ViT + 3D MRoPE**; **DFlash2** & native **MTP**; persistent SSD prefix cache |
| **Qwen3.5 / Qwen3-Next** (`qwen3_5*`, `qwen3_next`) | Metal 4.1 single-CB execution (BF16, 8-bit, 4-bit, Walsh-Hadamard 2-bit NAX prefill) | Dense & hybrid MoE; **native ViT + 3D MRoPE**; persistent SSD prefix cache |

## Repository layout

- `src/kv_store.rs` — zero-RAM lazy-loaded `IRXKV001` persistent SSD prefix cache (hardware CRC32C, atomic `0o600` writer, global LRU disk cap, multi-process reconciliation).
- `src/ops.rs`, `native/ops.{metal,inc}` — shared Metal 4.1 `MTL4` auto-hazard GPU primitives (`OpsTape`: norms, short convs, AttentionResidual, NAX FlashAttention, SmoothQuant W4I8, multi-proj, MoE, LoRA).
- `src/lora.rs` — validated PEFT LoRA adapter loader (`--lora <DIR>`) and shared GPU BF16 packer for unmerged dense 2D and 3D stacked MoE expert LoRAs on `OpsTape`.
- `src/deepseek.rs`, `native/deepseek.{metal,inc}` — DeepSeek-V4.1 (763B) & V3/V3.2/V4 decoder, SSD Engram reader, single-pass NAX prefill, JANGT/JANGH + 3-bit + 6-bit kernels, native DSpark MTP.
- `src/muse_glimmer.rs`, `src/inkling2.rs`, `src/mistral5.rs`, `src/qwen4.rs`, `src/qwen35.rs`, `src/decoder.rs` — model execution graphs and complete SSD state codecs.
- `src/dflash2.rs`, `src/dspark.rs`, `native/dflash2.{metal,inc}` — DFlash2 tree speculation (adaptive Dinkelbach depth) and native DSpark/MTP drafter.
- `src/quant.rs`, `native/quant.{metal,inc}` — 12-format weight quantization, dynamic activation quant, Metal 4.1 NAX and 4-row SIMD kernels.
- `src/vision.rs`, `native/vision.{metal,m}` — Apple `ImageIO`/`CoreGraphics` image decode, single-CB Metal 3.2/4 NAX ViT encoder with zero-copy weights, 3D interleaved MRoPE.
- `src/experts.rs`, `src/checkpoint.rs` — read-only mmap SafeTensors loader, content-sampled `kv_fingerprint`, on-load requantization, Ghost-LFU-SLRU GPU slab pool.
- `src/scheduler.rs`, `vendor/surgecore/` — continuous batching, two-tier RAM + SSD prefix caching with multimodal hashing, cold burst coalescing, speculative verification.
- `src/rax.rs`, `src/hf.rs`, `src/harness.rs`, `src/cli.rs`, `src/server.rs`, `src/ui.rs` — `.rax` archive format, pure-Rust HF Hub client, agent CLI launchers, OpenAI/Anthropic HTTP/SSE server, telemetry HUD.
- `app/` — standalone macOS app ([README](app/README.md)).

## Build & test

```bash
cargo test --release --locked -p surgecore                  # Scheduler core (52 tests)
cargo test --release --locked --workspace                   # Metal 4.1 suite (411 tests)
EMLX_METAL_VERSION=3 cargo test --release --locked --workspace  # Metal 3.2 suite (411 tests)
```

### Fuzzing

`fuzz/` holds [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) targets for the two parsers that handle untrusted input: `http_request` (request line, headers, `Content-Length`, chunked bodies) and `tool_call` (tool-call blocks in model output). They need a nightly toolchain and Apple Silicon, like the rest of the crate; the main build stays on stable.

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run http_request -- -max_total_time=300
cargo +nightly fuzz run tool_call -- -max_total_time=300
```

`fuzz/corpus/` seeds each target with valid inputs. A crash input from `fuzz/artifacts/` should become a normal regression test.

## License

MIT — see [LICENSE](LICENSE) (and [vendor/surgecore/README.md](vendor/surgecore/README.md) for the vendored scheduler crate).
