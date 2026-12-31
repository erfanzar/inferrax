# Inferrax Benchmarks

All measurements were collected on Apple Silicon using release builds (`cargo build --release --locked --offline`), greedy decoding, and macOS Mach physical memory footprint (`task_vm_info.phys_footprint` / `/usr/bin/time -l peak memory footprint`), with no Python or MLX runtime inside `inferrax`.

## Test environment

- **Hardware**: Apple M5 Max (40-core GPU, 18-core CPU, 64 GiB unified memory)
- **OS / Metal**: macOS 27.3, Metal 4.1 (NAX `tensor_ops::matmul2d`)
- **Comparison baselines**: Apple MLX (`mlx 0.32.5`, `mlx-vlm 0.8.3`, `mlx-lm`), LM Studio (`0.4.31`), `mlx-rs` (`v1.2.0`, SSD PLE offload), `llama.cpp` (`2.89.0`, commit `b4db4eb`)

Reproduce short-prompt sweeps with [`benchmarks/compare.py`](benchmarks/compare.py) and full-vocabulary KLD sweeps with [`examples/quant_kld.rs`](examples/quant_kld.rs).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-overview-dark.png">
    <img src="docs/bench-overview-light.png" alt="Inferrax overview benchmarks on Apple M5 Max." width="900">
  </picture>
</p>

---

## Persistent SSD Prefix Cache (Cross-Restart TTFT)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-ssd-cache-dark.png">
    <img src="docs/bench-ssd-cache-light.png" alt="Persistent SSD prefix cache cross-restart TTFT comparison." width="900">
  </picture>
</p>

Protocol: `--prefix-cache-entries 0` (zero in-RAM live decoders). Server #1 prefills a long prompt and exits cleanly; Server #2 starts fresh (`disk_bytes_read = 0`, `ram_entries = 0` at boot), matches the prefix header lazily, restores full GPU/CPU state from SSD, and verifies greedy tokens against a cold no-cache run.

| Model | Prompt (Restored) | Cold TTFT | SSD-Hit TTFT | Speedup | SSD Read | Peak Phys (SSD vs Cold) | Swap Δ | Parity |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| DeepSeek-V4.1 763B (1.4-bit) | 25,330 (25,308) | 71.97 s | **3.72 s** | **19.33×** | 105.5 MiB | 33.37 vs 35.96 GiB | 0 B | Bit-exact |
| Muse Glimmer 1.5 30B | 24,344 (24,296) | 29.84 s | **0.65 s** | **45.57×** | 464.5 MiB | 17.16 vs 15.32 GiB | 0 B | Bit-exact |
| DeepSeek-V4.1 763B (1.4-bit) | 6,300 (6,245) | 15.63 s | **1.60 s** | **9.75×** | 105.4 MiB | 30.53 vs 33.61 GiB | 0 B | Bit-exact |
| Muse Glimmer 1.5 30B | 5,900 (5,883) | 6.99 s | **0.43 s** | **16.22×** | 253.1 MiB | — | 0 B | Bit-exact |
| Qwen4-35B-A3B *(cross-session)* | 7,000 (6,979) | 4.54 s | **1.05 s** | **4.34×** | 152.1 MiB | 9.83 vs 16.79 GiB | 0 B | Bit-exact |
| Inkling-2-Mini | 6,800 (6,787) | 4.33 s | **1.41 s** | **3.08×** | 844.2 MiB | 15.21 vs 16.92 GiB | 0 B | Bit-exact |

Corrupt-file recovery check (Muse Glimmer 1.5 30B): flipping payload bytes in cached `.kvcache` files triggered CRC32C detection (`disk_corrupt`), automatic unlink, transparent fallback to prefill, `HTTP 200`, and bit-exact output.

---

## DeepSeek-V4.1 (763B, 384 Experts) on 64 GiB Unified Memory

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-deepseek-dark.png">
    <img src="docs/bench-deepseek-light.png" alt="DeepSeek-V4.1 763B decode and single-pass prefill throughput on Apple M5 Max 64 GiB." width="900">
  </picture>
</p>

All runs keep all 384 routed experts active with `0 B` macOS swap via bounded Ghost-LFU-SLRU GPU slabs, SSD-streamed Engram tables, single-pass Metal 4.1 NAX prefill, and adaptive DSpark MTP (`confidence_head`). Bit-exact greedy parity (`64/64` identical tokens) verified across `Metal 4.1 L0 == Metal 4.1 adaptive == Metal 3.2 L0 == Metal 3.2 adaptive`; `256/256` identical FP16 vs INT8 KV on 1.4-bit.

### 1.4-bit JANGHT (`94.6 GiB` backbone + `189.1 GiB` SSD FP8 Engram, resident `1.92 GiB` DSpark)

| Workload | Prefill (`pp`) | Decode (`tg`) | Peak Phys / Cap | Swap Δ | Notes |
| --- | ---: | ---: | --- | ---: | --- |
| `bench-decode` (256 tok, INT8 KV) | — | **36.68 tok/s** | dyn 28.8 GiB cap | 0 B | 256/256 identical to FP16 |
| `bench-decode` (256 tok, FP16 KV) | — | **35.37 tok/s** | dyn 28.8 GiB cap | 0 B | 0 SSD misses on DSpark |
| `inferrax serve` (FP16 KV, warm / cold) | — | **29.80 / 24.94 tok/s** | 28.75 GiB cap | 0 B | `25.40` warm-diff, ~66% MTP acc |
| `inferrax serve` (INT8 KV, warm / cold) | — | **29.21 / 23.82 tok/s** | 28.75 GiB cap | 0 B | `24.40` warm-diff |
| 4K Needle (`749281` @ 35% depth) | **351.5 tok/s** | **13.96 tok/s** | ~33 GiB | 0 B | PASS |
| 16K Needle (`749281` @ 35% depth) | **361.5 tok/s** | — | ~33 GiB | 0 B | PASS |
| 32K Needle (`749281` @ 35% depth) | **459.9 tok/s** | **12.35 tok/s** | ~33 GiB | 0 B | PASS |

### 3-bit Affine (`355 GiB` total: `221.5 GiB` routed experts + `114.4 GiB` SSD 4-bit Engram)

| Workload | Prior Multi-Pass | Single-Pass NAX | Speedup | Peak Phys | Swap Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.3K Needle (`--expert-cap 12g`) | 52.50 s (`45 tok/s`) | **17.12 s (`144.4 tok/s`)** | **3.03×** | **16.65 GiB** | 0 B |
| 4K Needle (`p = 4,390` + 63t dec) | 71.6 s (`45 tok/s`, TG `3.68`) | **19.06 s (`230.3 tok/s`, TG `6.03`)** | **5.1× PP / +64% TG** | **21.56 GiB** | 0 B |
| 16K Needle (`p = 17,169`) | 223.8 s (`73.2 tok/s`) | **38.34 s (`447.9 tok/s`)** | **5.8×** | **17.41 GiB** | 0 B |
| 32K Needle (`p = 34,263`, 1 pass) | 439.0 s (`74.6 tok/s`) | **68.15 s (`502.7 tok/s`)** | **6.4×** | **18.54 GiB** | 0 B |
| Short decode (64t cold, adaptive) | 6.58 tok/s (`L0`) | **8.21 tok/s** *(83.3% acc)* | **+25%** | ~38 GiB | 0 B |
| Warm decode (280t, adaptive) | 6.58 tok/s (`L0`) | **10.56 tok/s** *(85.9% acc)* | **+60%** | ~39 GiB | 0 B |

---

## Muse Glimmer 1.5 30B (30 Tokens to 131K Context)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-muse-dark.png">
    <img src="docs/bench-muse-light.png" alt="Muse Glimmer 1.5 30B prefill and decode throughput from 30 tokens to 131K." width="900">
  </picture>
</p>

4-bit affine MLX checkpoint + 4-bit DFlash2 (`block_size=16`, also verified with BF16 assistant `--draft-format bf16`). Single-CB decode (`1 wait/tok`), `BM=32` HYB NAX short prefill, SmoothQuant (`alpha=0.45`) W4I8 NAX long prefill, `0 B` swap, 100% needle recall (`ORCHID-7492-QUARTZ`), and **100% bit-exact Plain == DFlash2 SHA-256 parity** across all 6 lengths.

- **Fidelity vs Apple MLX reference logits**: 64-step decode Mean KLD = **`0.00001`** FP16 (`100.0%` Top-1, PPL `20.368` vs `20.370`) / **`0.00016`** INT8 (`98.4%` Top-1); `prefill64` KLD = `0.00444` (Metal 4.1) / `0.00001` (Metal 3.2), `top1_eq = true`.

| Context | MLX 0.32.5 NAX Plain (`pp` / `tg`) | **Inferrax Plain FP16 (`pp` / `tg`, RAM)** | MLX 0.32.5 NAX + DF2 (`pp` / `tg`) | **Inferrax DF2 FP16 (`pp` / `tg`, RAM)** | DF2 Gain (`pp` / `tg`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boot | 2.67 s | **1.68 s** | 4.09 s | **4.0–7.6 s** | — |
| 30 tok | 230.5 / 28.75 | **371.1 / 32.12** *(14.5G)* | 299.6 / 64.99 | **323.5 / 85.85** *(22.6G)* | **+8.0% / +32.1%** |
| 4K (`4,117`) | 915.5 / 27.88 | **1,187.8 / 30.78** *(15.1G)* | 781.9 / 74.38 | **1,149.3 / 87.47** *(23.9G)* | **+47.0% / +17.6%** |
| 16K (`16,416`) | 758.0 / 29.46 | **1,109.4 / 30.31** *(15.5G)* | 723.6 / 58.34 | **1,105.5 / 87.15** *(24.4G)* | **+52.8% / +49.4%** |
| 32K (`32,785`) | 618.8 / 25.09 | **1,018.0 / 29.65** *(16.3G)* | 646.8 / 49.59 | **972.9 / 79.18** *(24.4G)* | **+50.4% / +59.7%** |
| 65K (`65,523`) | 591.8 / 24.95 | **897.5 / 28.32** *(17.7G)* | 692.0 / 50.61 | **875.4 / 77.96** *(24.4G)* | **+26.5% / +54.0%** |
| 131K (`131,048`) | 586.3 / 19.73 | **770.2 / 26.66** *(17.5–20.0G)* | 628.4 / 39.64 | **745.3 / 68.70** *(24.4G)* | **+18.6% / +73.3%** |

*With `--kv-cache int8`, Plain peaks at **`17.33 GiB`** at 131K (`-2.86 GiB` vs baseline) with `0 B` swap and 100% needle pass; DF2 INT8 reaches `95.3 tok/s` at 4K with 100% Plain == DF2 parity.*

---

## Qwen4-35B-A3B (Short, 4K–113K, Bounded Caps & 4×16K Concurrent)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-dark.png">
    <img src="docs/bench-qwen4-light.png" alt="Qwen4-35B-A3B short decode and 4K to 113K scaling." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-caps-dark.png">
    <img src="docs/bench-qwen4-caps-light.png" alt="Qwen4-35B-A3B bounded 4 GB and 8 GB caps and 4x16K concurrent shared-prefix burst." width="900">
  </picture>
</p>

### Short-prompt decode (41-tok coding / 54-tok chat, 128 output tokens)

| Engine & Mode | Coding Decode | Coding TTFT | Chat Decode | Chat TTFT | Cold Boot | Peak Phys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx-rs` (SSD PLE) | 77.1 tok/s | 259.9 ms | 76.7 tok/s | 225.1 ms | 2.3–3.1 s | 19.80 GiB |
| Apple MLX (`mlx 0.32.5`, full) | 81.5 tok/s | 55.4 ms | 84.9 tok/s | 65.4 ms | ~4.5 s | 19.72 GiB |
| **Inferrax** (ordinary, no draft) | **182.8 tok/s** | 71.0 ms | **181.1 tok/s** | 88.2 ms | **0.22 s** | **11.0–12.5 GiB** |
| LM Studio (`Splash 1.8.0` + DF2) | 258.4 tok/s | — | — | — | 16.7–24.6 s | 22.52 GiB |
| **Inferrax + DFlash2** (FP16 KV) | **264.0–288.0 tok/s** | 74–84 ms | **227.5 tok/s** | 92.7 ms | **0.22 s** | **12.5–13.0 GiB** |
| **Inferrax + DFlash2** (`--kv-cache int8`) | **320.6 tok/s** | 92.0 ms | **176.7 tok/s** | 114.9 ms | **0.22 s** | **19.0 GiB** |

### Long-context scaling (4K to 113K, prefix cache disabled, 0 B swap on Inferrax)

| Prompt Tokens | `mlx-rs` `pp` / `tg` | Apple MLX `pp` / `tg` | LM Studio Splash `pp` / `tg` | **Inferrax FP16 + DF2 `pp` (TTFT) / `tg` (`peak`)** | **Inferrax INT8 ord `pp` (TTFT) / DF2 `tg`** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,713 | 1,128 / 51.4 | 1,364 / 56.8 | 4,979 / 262.0 | **4,918** (0.76 s) / **215.8** *(20.3G)* | 3,157 (1.18 s) / **200.6** |
| 15,167 | 698 / 15.0 *(+6.6G sw)* | 1,935 / 44.6 | 4,350 / 178.8 | **4,777** (3.18 s) / **161.5** *(21.3G)* | 3,766 (4.03 s) / **185.9** |
| 30,496 | *(stopped)* | 1,985 / 53.9 | 4,231 / 223.5 | **4,646** (6.56 s) / **214.7** *(21.7G)* | 3,813 (8.00 s) / **231.5** |
| 61,346 | *(stopped)* | 1,550 / 20.1 | 3,588 / 212.3 | **4,430** (13.85 s) / **175.6** *(23.2G)* | **5,771** (**10.63 s**) / **192.8** |
| 113,244 | *(stopped)* | *(not run)* | 3,422 / 237.6 | **4,139** (27.36 s) / **196.3** *(25.7G)* | **5,014** (**22.58 s**) / **212.6** |

### Tight bounded caps (`4 GB` / `8 GB`, ordinary greedy, no draft) & 4×16K concurrent burst

| Profile | Decode | 9.8K / 15.2K TTFT | Peak Phys | Swap Δ |
| --- | ---: | ---: | ---: | ---: |
| `--expert-cap 4g` (2 rounds × 8 prompts) | **31.0–32.1 tok/s** | **2.50 s** (`3,928 pp`) | **8.00–8.56 GiB** | 0 B |
| `--expert-cap 8g` (2 rounds × 8 prompts) | **46.8–49.1 tok/s** | **2.47–2.92 s** (`3,981 pp`) | **12.00–13.00 GiB** | 0 B |
| 4×16K Cold Wave (`--cc 4`, coalesced) | **22.7 agg tok/s** | **7.88 s** mean *(10× v0.1.0)* | 23.45 GiB | 0 B |
| 4×16K Warm Wave (`--cc 4`, 4/4 GPU blit-clone) | **110.6 agg tok/s** | **0.31 s** mean *(256× v0.1.0)* | 25.36 GiB | 0 B |

---

## Inkling-2-Mini (Looped 48-Visit MoE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-inkling2-dark.png">
    <img src="docs/bench-inkling2-light.png" alt="Inkling-2-Mini decode, TTFT, and peak memory comparison." width="900">
  </picture>
</p>

Mixed NVFP4 + MXFP8 looped 48-visit MoE (`17.3 GiB` on disk). Cross-engine fidelity vs `mlx_vlm 0.8.3` (64 full-vocab 200,058-token steps): **`0.00235`** FP16 / **`0.00548`** INT8 Mean KLD, **`100.0%` Top-1** on both; `30/30` 100% bit-exact parity across ordinary, DSpark, and branching-tree DFlash2; `0 B` swap.

| Engine & Mode | Short (128 / 512 tok) | 4K Decode (TTFT) | 16K Decode (TTFT) | Peak Phys (Short / 16K) |
| --- | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx_vlm 0.8.3`) | 43.5 tok/s / — | 40.6 tok/s (3.39 s) | 39.1 tok/s (11.51 s) | 17.0 / **46.0 GiB** |
| LM Studio (`15.4 s` load) | 57.8 tok/s / — | 46.2 tok/s (9.11 s) | 52.1 tok/s (21.16 s) | 17.0 / 19.0 GiB |
| **Inferrax** (ordinary, 16 GiB cap) | 75.2 / 73.6 tok/s | 73.2 tok/s (**1.23 s**) | 67.8 tok/s (**5.12 s**) | **16.0 / 17.0 GiB** |
| **Inferrax + DSpark** (`0.43 s` boot) | **144.7 / 148.1 tok/s** | 124.2 tok/s (**1.30 s**) | 118.4 tok/s (**5.55 s**) | **16.0 / 18.0 GiB** |
| **Inferrax + DFlash2** (INT8 KV) | **186.8 / 116.0 tok/s** | **136.8 tok/s** (**2.01 s**) | **112.7 tok/s** (**7.50 s**) | **17.0 / 18.0 GiB** |
| **Inferrax + DFlash2** (FP16 KV) | **207.0 / 153.1 tok/s** | **168.4 tok/s** (**1.26 s**) | **150.0 tok/s** (**5.27 s**) | **17.0 / 19.0 GiB** |
| **Inferrax** (8 GiB cap, fits 16G Mac) | 24.4–25.5 tok/s | 24.6 tok/s (11.4 s) | — | **9.4 / 10.0 GiB** |

---

## Mistral 5 95B-A7B (Bounded SLRU Residency & 104K Context)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-mistral5-dark.png">
    <img src="docs/bench-mistral5-light.png" alt="Mistral 5 95B-A7B bounded residency memory and 4K to 104K prefill throughput." width="900">
  </picture>
</p>

46.55 GiB on disk (512 routed experts/layer, 10 active/token). On the 64 GiB M5 Max, Apple MLX full load peaked at `42.62 GiB` (`+5.20 GiB` swap) and LM Studio refused to load at 55% (`48.88 GB > 37.02 GB` ceiling).

| Engine & Cap | Warm Decode | Warm TTFT | MTP Acc | Peak Phys | Swap Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple MLX (full load) | 58.8 tok/s | 72–82 ms | — | 42.62 GiB | +5.20 GiB |
| **Inferrax** `MXFP4` + MTP (`12 GiB` cap) | 25.5 tok/s | 572 ms | 61.4% | **16.08 GiB** | **0 B** |
| **Inferrax** `MXFP4` + MTP (`16 GiB` cap) | 52.8 tok/s | 253 ms | 61.2% | **20.32 GiB** | **0 B** |
| **Inferrax** `MXFP4` + MTP (`19 GiB` cap) | **91.1 tok/s** | 166 ms | 66.4% | **23.19 GiB** | **0 B** |
| **Inferrax** `MXFP4` + MTP (`28 GiB` cap) | **160.1 tok/s** | 105 ms | 61.3% | **24.95 GiB** | **0 B** |
| **Inferrax** `NVFP4` + MTP (`28 GiB` cap) | **145.8 tok/s** | 112 ms | 56.0% | **24.96 GiB** | **0 B** |

**Long context (`--quant mxfp4 --expert-cap 19g --lookahead 4`, `3.58 s` boot, `0 B` swap)**:

| Prompt Tokens | Prefill `pp` | TTFT | Decode `tg` | MTP Acc | Peak Phys |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,464 | **1,437.2 tok/s** | 2.41 s | 40.8 tok/s | 52.8% | 23.74 GiB |
| 13,940 | **1,537.1 tok/s** | 9.07 s | 66.6 tok/s | 52.8% | 24.38 GiB |
| 27,936 | **1,557.3 tok/s** | 17.94 s | 58.2 tok/s | 52.8% | 24.94 GiB |
| 56,126 | **1,584.7 tok/s** | 35.42 s | 52.4 tok/s | 52.5% | 26.06 GiB |
| 103,602 | **1,532.4 tok/s** | 67.61 s | 59.4 tok/s | 53.5% | 28.14 GiB |

---

## Quantization Quality & Cross-Engine Fidelity (Full-Vocabulary KLD)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-summary-dark.png">
    <img src="docs/kld-summary-light.png" alt="Full-vocabulary KL divergence Pareto curve and metrics on Qwen3.5-9B-BF16 and cross-engine 4-bit checkpoints." width="900">
  </picture>
</p>

Measured with [`examples/quant_kld.rs`](examples/quant_kld.rs) over 261 full-vocabulary steps (`f64` `log_softmax`). Routers, hyperconnection mixers, PLE, indexers, `.mtp.` layers, routed experts, and 4-bit `lm_head` stay at native precision by default.

### 1. True BF16 Reference (`Qwen3.5-9B-BF16` vs Apple MLX BF16)

| Format (`--quant`) | Weight RAM | Peak Phys | Warm Decode | Mean KLD (vs MLX BF16) | p95 / Max KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple MLX BF16 *(ref)* | — | — | 26.2 tok/s | `0.00000` | `0.00000` / `0.00000` | 100.0% / 100.0% | 8.943 |
| `native` *(BF16, default)* | 14.79 GiB | 15.20 GiB | 27.1 tok/s | `0.00043` | `0.00123` / `0.00571` | 98.5% / 100.0% | 8.958 |
| `int8-row` | 7.41 GiB | 8.79 GiB | 54.3 tok/s | `0.00138` | `0.00452` / `0.01154` | 98.5% / 100.0% | 8.996 |
| `mxfp8` | 7.64 GiB | 9.04 GiB | 56.1 tok/s | `0.00415` | `0.01372` / `0.04700` | 98.1% / 100.0% | 9.009 |
| `nvfp4` *(native `lm_head`)* | 5.54 GiB | 5.92 GiB | **71.1 tok/s** | `0.04895` | `0.14695` / `0.75115` | 90.8% / 99.6% | 9.195 |
| `mxfp4` *(native `lm_head`)* | 5.33 GiB | 5.71 GiB | 65.8 tok/s | `0.07928` | `0.29681` / `0.67429` | 88.9% / 100.0% | 10.060 |
| `int4-row` *(native `lm_head`)* | 5.14 GiB | 5.52 GiB | 65.6 tok/s | `0.24249` | `0.82820` / `4.91569` | 79.7% / 96.9% | 11.890 |

### 2. 8-Bit MoE Reference (`Qwen4-35B-A3B-8bit`)

| Format (`--quant`) | Shared RAM | Mean KLD | p95 KLD | Max KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8bit` `native` *(ref)* | 2.30 GiB | `0.00000` | `0.00000` | `0.00000` | 100.0% / 100.0% | 5.693 |
| `8bit` `int8-row` | 2.20 GiB | `0.04691` | `0.13932` | `2.81578` | 93.1% / 99.6% | 5.740 |
| `8bit` `mxfp8` | 2.25 GiB | `0.05308` | `0.11204` | `4.05190` | 93.1% / 99.2% | 5.836 |
| `8bit` `nvfp4` *(native `lm_head`)* | 1.71 GiB | `0.09119` | `0.31764` | `4.30744` | 85.4% / 98.9% | 5.916 |
| `8bit` `mxfp4` *(native `lm_head`)* | 1.67 GiB | `0.11194` | `0.42982` | `1.24913` | 85.4% / 98.5% | 5.971 |
| `8bit` `int4-row` *(native `lm_head`)* | 1.64 GiB | `0.49209` | `1.98311` | `4.26021` | 75.1% / 92.7% | 7.787 |
| Offline `4bit` checkpoint (`native`) | 1.24 GiB | `0.65684` | `2.82442` | `8.12706` | 73.2% / 93.5% | 8.985 |

### 3. Cross-Engine Fidelity on 4-bit Checkpoints vs Apple MLX

| Model & Engine | Mean KLD | Top-1 / Top-5 | PPL |
| --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B — Inferrax FP16 / INT8 KV (vs MLX) | **`0.00001` / `0.00016`** | **100.0% / 98.4%** | 20.368 / 20.343 |
| Inkling-2-Mini — Inferrax FP16 / INT8 KV (vs MLX) | **`0.00235` / `0.00548`** | **100.0% / 100.0%** | 9.836 / 9.944 |
| Qwen4-35B-A3B — Inferrax FP32 / FP16 KV (vs MLX FP32) | **`0.01862` / `0.02029`** | **94.3% / 93.1%** | 8.808 / 8.985 |
| Qwen4-35B-A3B — Apple MLX default BF16 (vs MLX FP32) | `0.06750` | 90.4% / 100.0% | 8.990 |

---

## `llama.cpp` Comparison

`llama.cpp` (`2.89.0`, commit `b4db4eb`) requires GGUF checkpoints rather than MLX SafeTensors and uses OS `mmap` rather than a bounded SLRU GPU expert slab pool. For GGUF checkpoints, [`benchmarks/compare.py`](benchmarks/compare.py) provides an OpenAI SSE runner measuring `/usr/bin/time -l` peak footprint:

```sh
python3 benchmarks/compare.py llama --llama-server /path/to/llama-server --gguf /path/to/model.gguf
```

---

## CPU-Only Micro-Benchmarks (`criterion`)

`benchmarks/compare.py` and the `examples/` benches measure the whole system: they need an Apple Silicon Mac and downloaded checkpoints, and a small CPU-side regression disappears in GPU time and run-to-run noise. For the CPU-only parts of `surgecore`, use [`criterion`](https://crates.io/crates/criterion) instead. It needs no GPU and no model, and it compares against a saved baseline statistically.

| Use | When |
| --- | --- |
| `cargo bench -p surgecore --bench kv` | You touched prefix hashing (`KeyHasher::chain`), the page pool (`PagePool::get_new`, `release`) or the waiting queues (`Queue::remove`) and want to know whether those paths got slower or faster. |
| `benchmarks/compare.py` and `examples/` | You want end-to-end tokens/s, TTFT or memory against MLX or `llama.cpp`. |

Compare a change against `main` on one idle machine:

```sh
cargo bench -p surgecore --bench kv -- --save-baseline main
# switch to the branch under test
cargo bench -p surgecore --bench kv -- --baseline main
```

Shared CI runners are too noisy for these numbers, so they are not gated in CI. The `kv` bench covers `prefix_chain` at 2K, 32K and 128K tokens, `get_new` from the front of the free list and from the last data-parallel shard, `release` for 16 to 1,024 pages, and `Queue::remove` for both policies at 100 to 10,000 waiting requests.
