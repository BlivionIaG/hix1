# hix1

Bare-metal Zig (`0.17.0`) inference engine for **Vektor-1** on **AMD Radeon RX Vega 56 (`gfx900`, Wave64)** via `hipmac` / UT4G, following `BlivionIaG/hix2`'s philosophy (zero Python runtime, zero ROCm userspace, offline `.hsaco` kernel compilation + mandatory ISA audit gate, native Zig host/HAL/loader/tokenizer) adapted to Vega 56 ISA reality.

## Why a separate `hix1` repo instead of modifying `hix2`?

`hix2` assumes RDNA (`gfx103x` / `gfx11xx` / `gfx12xx`, Wave32, `sdot4`/`v_dot2`, Linux `/dev/kfd`). Vega 56 (`gfx900`, GCN5) is architecturally incompatible with those assumptions:

- **Native Wave64**: 64-lane wavefronts (`__shfl_xor(..., 64)`), matching Vektor-1's `head_dim = 64` cleanly (1 Wave64 per `(token, head)`).
- **No `sdot4` / `v_dot2` / FP8**: FP16 weights (`wte`, `qkv.w`, `attn_out.w`, `fc.w`, `proj.w`) accumulated into FP32, with FP32 auxiliary tensors (`ln`, `canon`, `qkv.b`, `attn_out.b`, `fc.b`, `attn_gate.w`, `residual_scalars`, `ln_f`) and **FP16 KV cache**.
- **macOS `hipmac` (`ut4g`)**: Loads `libamdhip64.dylib` dynamically via `std.DynLib` with default concurrency, non-blocking stream, `hipGraph` replay, `hipEvent` 1-step lookahead pipelining, pinned zero-copy ring writeback, and `hipmacGetMetrics` telemetry.

## Default Engine Stack & Optimizations (`gfx900` Wave64)

- **Default Concurrency & Async Pipeline**: Sets `HIPMAC_BATCH=64`, `HIPMAC_IB=1`, and `HIPMAC_IB_ELIDE=1` (`setenv(..., 0)` so user env vars win), uses a `hipStreamNonBlocking` stream, pipelines `KvState.resetAsync` into safetensors/RoPE `htodAsync` uploads (`95.1 ms` cold load), and keeps host<->device copies stream-ordered (`htodAsync`/`dtohAsync` + `sync()`).
- **1-Step Lookahead Pipelined Decode + Pinned Ring Buffer**: `hix1_argmax_stage2_f32` writes the winning token to a 64-slot `hipHostMalloc` mapped ring buffer (`h_pinned_tok[cur_pos & 63]`). `decodeGreedyPipelined` double-buffers two `hipEventDisableTiming` events so GPU step `N + 1` starts before the CPU synchronizes step `N` and runs O(1) zero-malloc `tok_decode_piece` detokenization (`--no-pipeline` supported to disable lookahead).
- **Parallel Tokenizer Open & Multi-Threaded Encode**: Overlaps `Tokenizer.open` on a background `std.Thread` with GPU initialization & model upload (`0.253s` total CLI wall time for cold launch + 48-token decode), enables auto multi-threading in `tok_encode_mem` (`threads = 0`, parallelizes `>= 64 KiB` inputs), and uses zero-malloc `tok_decode_piece` during pipelined decoding.
- **Persistent System-Prefix Cache (`~/.cache/hix1` by default, `--no-cache` / `--cache-dir DIR`)**: Keyed by SHA-256 over `model.safetensors` `(size, mtime)`, `ModelConfig`, and `<|system|>...<|end|>` IDs. Snapshots FP16 `k_cache`/`v_cache` slices, `kpos`, and Canon-4 tails atomically (`HIX1KV01`) without redundant zeroing or mid-restore stream stalls, restoring `96` tokens in **`1.94 ms`** (`0.0` bitwise logit diff).
- **Parallel Prefill QKV Canon (`hix1_canon4_qkv_prefill_f32`)**: Fuses Q, K, and V Canon-4 + bias into a single launch per layer (`12` launches instead of `36`), cutting 512-tok prefill latency by `~6 ms` to **`51.74 ms` (`9,895.6 tok/s`)**.
- **FlashAttention-2 Prefill (`hix1_fa2_prefill_swa_gate_f16kv`)**: `BQ = 8` queries/WG (`2` per Wave64), `BK = 32` FP16 KV tile loaded coalesced via `128-bit` `h8` vectors into LDS, 2-key online `exp2f` (`v_exp_f32`) rescaling, causal/SWA tile skipping, and fused `AttnGate`.
- **Tiled LDS Prefill GEMM (`hix1_gemm_tiled_f16_f32`)**: `64x64x16` LDS-tiled outer-product GEMM (`4x4` explicit register accumulators, padded `+4` LDS stride).
- **Split-KV FlashDecoding (`hix1_attn_decode_splitk_f16kv` + `hix1_attn_decode_reduce_gate_f32`) + FP16 KV**: `16` KV splits/head (`192` Wave64s across all `56` CUs) over FP16 KV (`315.4 MiB` @ `32768` ctx).
- **128-bit Vectorized Multi-Row Decode GEMV (`hix1_gemv_f16_f32`) + Batched Decode (`B >= 2`)**: At `B=1`, `h8` loads (`2` rows/Wave64) + fused `resmix_ln`, `canon_qkv_post_kv_f16_decode`, `canon_resadd_ln`, `canon_swiglu`, and `proj` residual epilogue run inside a `hipGraph` IB (`--no-graph` supported). For `B >= 2`, `hix1_gemm_smallm_f16_f32` (`32x32x16` LDS GEMM), 3D Split-KV FlashDecoding (`grid.z = B`), per-slot Canon-4/KV state, and 2-stage multi-row argmax (`hix1_argmax_rows_stage1_f32` + `hix1_argmax_rows_stage2_f32`) share one `hipGraph` per batch slot count.

## Repository Layout

```text
hix1/
├── abi/kernel_args.h              # Host/device ABI constants (Wave64, head_dim=64, 16 splits, log2e)
├── kernels/
│   ├── check_isa.py               # Offline llvm-readobj/llvm-objdump Wave64 + 0B-scratch ISA audit gate
│   └── hip/vektor1_gfx900.hip     # 25 gfx900 Wave64 HIP kernels
├── src/
│   ├── hal/{hal.zig,hip_thin.zig} # Dynamic HIP + hipGraph + hipEvent + hipHostMalloc + hipMemGetInfo + hipmacGetMetrics
│   ├── loader/{config.zig,safetensors.zig}
│   ├── mem/kv_cache.zig           # Batched ring SWA + global FP16 KV cache + async reset + Canon4 tail state
│   ├── mem/prefix_cache.zig       # SHA-256 keyed HIX1KV01 prefix KV + Canon4 snapshot cache
│   ├── model/vektor1.zig          # Vektor-1 async loader, FA2 prefill, pipelined single & batched hipGraph decode
│   ├── tokenizer/{tok.c,tokenizer.zig}
│   ├── main.zig                   # CLI (--smoke, --verify-batch, --bench, --bench-scale, --skip-ctx, --max-seq, --no-graph, --no-pipeline, --no-cache, --cache-dir)
│   └── tests.zig                  # Offline U-Net skip, SWA schedule, KV sizing, YaRN RoPE, and prefix cache key tests
├── build.zig                      # Offline hipcc -> check_isa.py gate -> Zig 0.17.0 binary & tests
├── build.zig.zon
├── .zig-version                   # 0.17.0
└── LICENSE                        # Apache-2.0
```

## Build & Test

Requires Zig `0.17.0`, Xcode Command Line Tools (`DEVELOPER_DIR=/Library/Developer/CommandLineTools`), LLVM (`llvm-readobj` / `llvm-objdump`), and the `gfx900` `hipcc` toolchain (configurable via `-Dhipmac-root`, `-Dhipcc`, `-Dllvm-objdump`, `-Dllvm-readobj`, or `HIPMAC_ROOT` / `HIPCC` env vars):

```zsh
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast test
```

## Verified ISA Audit (`gfx900`, Wave64, `0B` Private Scratch)

`kernels/check_isa.py` gates every build (`vektor1_gfx900.hsaco`, `--max-vgprs 64`, 25 kernels):

| Kernel | VGPRs | SGPRs | Wavefront | Scratch |
|---|---:|---:|---|---:|
| `hix1_argmax_rows_stage1_f32` | 8 | 24 | Wave64 | 0B |
| `hix1_argmax_rows_stage2_f32` | 12 | 24 | Wave64 | 0B |
| `hix1_argmax_stage2_f32` | 12 | 21 | Wave64 | 0B |
| `hix1_attn_decode_reduce_gate_f32` | 13 | 26 | Wave64 | 0B |
| `hix1_attn_decode_splitk_f16kv` | 30 | 56 | Wave64 | 0B |
| `hix1_canon4_bias_f32` | 31 | 28 | Wave64 | 0B |
| `hix1_canon4_qkv_prefill_f32` | 30 | 34 | Wave64 | 0B |
| `hix1_canon_qkv_post_kv_f16_decode` | 34 | 56 | Wave64 | 0B |
| `hix1_canon_resadd_ln_f32` | 30 | 30 | Wave64 | 0B |
| `hix1_canon_swiglu_f32` | 23 | 20 | Wave64 | 0B |
| `hix1_embed_f16` | 6 | 20 | Wave64 | 0B |
| `hix1_fa2_prefill_swa_gate_f16kv` | 54 | 47 | Wave64 | 0B |
| `hix1_gemm_f16_f32` | 20 | 20 | Wave64 | 0B |
| `hix1_gemm_smallm_f16_f32` | 32 | 26 | Wave64 | 0B |
| `hix1_gemm_tiled_f16_f32` | 52 | 21 | Wave64 | 0B |
| `hix1_gemv_f16_f32` | 32 | 20 | Wave64 | 0B |
| `hix1_layernorm_f32` | 23 | 26 | Wave64 | 0B |
| `hix1_lm_head_argmax_stage1_f16_f32` | 44 | 36 | Wave64 | 0B |
| `hix1_lm_head_softcap_f16_f32` | 32 | 20 | Wave64 | 0B |
| `hix1_ping` | 2 | 11 | Wave64 | 0B |
| `hix1_qkv_post_kv_write_f16kv` | 20 | 40 | Wave64 | 0B |
| `hix1_residual_add_f32` | 5 | 18 | Wave64 | 0B |
| `hix1_residual_mix_f32` | 7 | 22 | Wave64 | 0B |
| `hix1_resmix_ln_f32` | 22 | 40 | Wave64 | 0B |
| `hix1_swiglu_f32` | 10 | 14 | Wave64 | 0B |

## Measured Vega 56 Verification (`Vektor-1-132M-Instruct`)

- **`--smoke`**: `gfx900 Wave64 ping=0xcafebabe`, `sclk=849MHz mclk=167MHz power=34W/180W edge=34C hotspot=37C hbm=36C fan=1288rpm`
- **`--verify-batch` (heterogeneous multi-sequence batch parity)**:
  - Simultaneously decodes `batch_slot[0]` (`pos0=22`, 48 RoPE tokens) and `batch_slot[1]` (`pos0=99`, 18 Tool tokens `<|tool_call|>{"name":"read_file","arguments":{"path":"/etc/hosts"}}<|end|>`) in one `B=2` batch with **48/48 + 18/18 exact token + text match**.
- **`--bench` (`--max-seq 32768`, `HIPMAC_STATS=1`)**:
  - Load time: **`94.9 ms`** | VRAM allocated: **`625.2 MiB`** (`KV=315.4 MiB @ 32768 ctx`) | `124 kernel nodes in 1 IB segment(s)`
  - Prefill `512 tok`: **`53.06 ms` (`9,650.4 tok/s`)**
  - Decode `128 tok` @ ctx `16..144`: **`456.2 tok/s` (`2.19 ms/tok`)** (`1-lookahead` pipeline)
  - Decode `128 tok` @ ctx `512..640`: **`421.1 tok/s` (`2.37 ms/tok`)** (`1-lookahead` pipeline)
  - Prefix cache (`96-tok` snapshot): **`restore=2.32 ms`**, **`cached+16tok TTFT=13.72 ms`**
  - `hipmac` counters: `peak VRAM in use 625.6 MiB; 32781 dispatches, 1346 copies, 1455 fences, 1504 doorbells`
  - Telemetry: `sclk=1337MHz mclk=800MHz power=167W/180W edge=40C hotspot=48C hbm=40C`

### Full Context Scaling (`--bench-scale --max-seq 32768`, `B=1`)

Measured incremental prefill and 64-token (128-token at `32k`) pipelined decode up to the full `32,768` context window (`Vega 56`, `KV = 315.4 MiB` with `3` global layers + `9` SWA-1024 layers):

| Context Window | Incremental Prefill | Prefill Speed | Decode Speed | Step Latency |
|---|---:|---:|---:|---:|
| `512 -> 576` | `+512 tok` (`55.89 ms`) | `9,161.7 tok/s` | `426.8 tok/s` | `2.34 ms/tok` |
| `1024 -> 1088` | `+448 tok` (`78.29 ms`) | `5,722.5 tok/s` | `381.3 tok/s` | `2.62 ms/tok` |
| `2048 -> 2112` | `+960 tok` (`202.10 ms`) | `4,750.1 tok/s` | `367.8 tok/s` | `2.72 ms/tok` |
| `4096 -> 4160` | `+1,984 tok` (`513.76 ms`) | `3,861.8 tok/s` | `338.7 tok/s` | `2.95 ms/tok` |
| `8192 -> 8256` | `+4,032 tok` (`1,431.98 ms`) | `2,815.7 tok/s` | `282.8 tok/s` | `3.54 ms/tok` |
| `16384 -> 16448` | `+8,128 tok` (`4,465.33 ms`) | `1,820.2 tok/s` | `218.1 tok/s` | `4.59 ms/tok` |
| `32640 -> 32768` | `+16,192 tok` (`15,204.85 ms`) | `1,064.9 tok/s` | `170.8 tok/s` | `5.86 ms/tok` |

### Concurrency Scaling (`--bench-scale`, `512 -> 640` ctx/seq)

At `B=1`, decode uses the `h8`-vectorized GEMV + fused `lm_head_argmax`. At `B >= 2`, decode switches to the `32x32x16` LDS GEMM (`hix1_gemm_smallm_f16_f32`) + 2-stage row argmax, so `B=2..32` pays the fixed `32`-row tile cost upfront (`6.63 ms`) and scales almost linearly in aggregate throughput up to the 8 GiB HBM2 budget:

#### Full 32k Context (`--max-seq 32768`, `316.7 MiB/seq`, `max_batch=22`)

| Batch `B` | VRAM Used | Step Latency | Per-User Speed | Aggregate Throughput |
|---:|---:|---:|---:|---:|
| `1` | `625.2 MiB` | `2.38 ms` | `420.6 tok/s` | **`420.6 tok/s`** |
| `2` | `941.8 MiB` | `6.64 ms` | `150.7 tok/s` | `301.4 tok/s` |
| `4` | `1,575.1 MiB` | `7.00 ms` | `142.9 tok/s` | `571.6 tok/s` |
| `8` | `2,841.7 MiB` | `7.67 ms` | `130.3 tok/s` | `1,042.5 tok/s` |
| `16` | `5,374.8 MiB` | `8.89 ms` | `112.5 tok/s` | `1,799.6 tok/s` |
| `22` (`max`) | `7,274.7 MiB` | `9.79 ms` | `102.2 tok/s` | **`2,247.4 tok/s`** (`5.34x`) |

#### High Concurrency at `4096` and `1024` Context (`--bench-scale --skip-ctx`)

| `max_seq` | Max Safe `B` (`VRAM`) | `B=1` | `B=16` | `B=32` | `B=64` | `B=128` | `B=max` Aggregate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` (`64.3 MiB/seq`) | `112` (`7,505.0 MiB`) | `423.9 tok/s` | `1,800.7 tok/s` | `2,924.2 tok/s` | `3,719.8 tok/s` | `—` | **`4,576.3 tok/s`** (`10.80x`, `40.9/user`) |
| `1024` (`37.3 MiB/seq`) | `194` (`7,533.4 MiB`) | `424.1 tok/s` | `1,805.3 tok/s` | `2,936.5 tok/s` | `3,733.2 tok/s` | `4,854.2 tok/s` | **`4,931.9 tok/s`** (`11.63x`, `25.4/user`) |
