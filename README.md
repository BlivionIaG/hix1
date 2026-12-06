# hix1

Bare-metal Zig (`0.17.0`) inference engine for **Vektor-1** and **Qwen4** (`hi2_v5` sub-4-bit quantized, MoE + GDN + QSA + HyperConnections + PLE) on **AMD Radeon RX Vega 56 (`gfx900`, Wave64)** for both **macOS (`hipmac` / UT4G)** and **Linux (`/dev/kfd` zero-ROCm AQL or `libamdhip64.so`)**, adapting `BlivionIaG/hix2`'s zero-Python architecture, offline `.hsaco` ISA gate, and 3-tier KV/MoE offloading to Vega 56 hardware reality.

## Hardware Adaptation: `gfx900` (GCN5 Wave64) + Cross-Platform HAL

`BlivionIaG/hix2` originally targeted RDNA (`gfx103x` / `gfx11xx` / `gfx12xx`, Wave32, native `v_dot4_i32_i8` / `v_dot2_f32_f16` / `v_wmma`, and Linux `/dev/kfd`). `hix1` adapts the full stack to Vega 56 (`gfx900`) on macOS and Linux:

- **Native Wave64 & `0B` Private Scratch**: 64-lane wavefronts (`__shfl_xor(..., 64)` and `ds_swizzle` 32-lane subwave stages for 128-point FWHT), with every kernel across all 9 `.hsaco` modules verified at `<= 63` VGPRs and `0B` scratch spill.
- **No `v_dot2` / `v_dot4` / `v_wmma` Hardware Instructions**: Emulated INT8 dot4 (`sdot4_i8`), explicit unpacked FP16->FP32 FMAs, and `kV5GemmNT=256` (`4` Wave64s, 63 VGPRs) for `hi2_v5` I2/I3/I4 dequant + matrix multiply.
- **Dual-OS Unified HAL (`src/hal/device.zig`)**:
  - **Linux (`--backend kfd|auto`, zero HIP/ROCm)**: Pure `/dev/kfd` AQL compute queues + hardware SDMA v4.0 copy queues (`KFD_IOC_QUEUE_TYPE_SDMA`, `src/hal/kfd_aql.zig`) for `gfx900` CU/wave topology (with automatic compute-blit fallback if an SDMA queue fails self-test, KFD GTT CWSR fallback when `AMDKFD_IOC_SVM` is unavailable, and direct KFD error propagation on Linux rather than silent `libamdhip64.so` fallback), plus `io_uring` async disk reads when running natively on Linux.
  - **macOS (`hipmac`) & explicit `--backend hip`**: Dynamic `libamdhip64.dylib` / `libamdhip64.so` loader (`src/hal/hip_thin.zig`, `src/hal/hip_backend.zig`) using mapped pinned host buffers (`hipHostMallocMapped` + `hipHostGetDevicePointer`), async copy streams (`createCopyQueue`), `hipGraph`, `hipEvent` lookahead pipelining, and `hipmacGetMetrics` telemetry on macOS.
  - **`--smoke` via Unified HAL**: Verifies both `createQueue` (`hix1_ping`) and `createCopyQueue` (async H2D -> D2H roundtrip) across the selected backend (`kfd_aql` on Linux, `hip_thin` on macOS).
- **3-Tier KV-Cache & MoE Expert Offloading**: SLRU radix tree (`VRAM` -> `RAM` -> `Disk`) with live preemption KV swap-out/swap-in (`src/mem/vpage.zig`, `src/mem/radix_tree.zig`, `src/mem/kv_offload.zig`, `src/mem/kv_pager.zig`) and demand-paged MoE expert cache with direct router lookahead (`src/mem/expert_pager.zig`).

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
├── abi/                           # C/Zig shared ABI structs (hix2_abi.h, Qwen4, hi2_v5, Wave64)
├── kernels/
│   ├── check_isa.py               # Offline llvm-readobj/llvm-objdump Wave64 + 0B-scratch + forbidden-insn audit
│   └── hip/
│       ├── vektor1_gfx900.hip     # 25 Vektor-1 gfx900 Wave64 HIP kernels
│       ├── hi2_v5_gfx900.hip      # 7 hi2_v5 FWHT + I2/I3/I4 GEMV/GEMM/SplitK gfx900 kernels
│       ├── qwen4_{hc,ple,gdn,qsa,moe}_gfx900.hip # 32 Qwen4 hybrid attention/GDN/MoE/HC/PLE kernels
│       └── {common_ops,blit_copy}_gfx900.hip     # 16 shared GEMM/norm/argmax/sampling/blit kernels
├── src/
│   ├── hal/                       # Unified HAL: kfd_aql (Linux /dev/kfd), hip_backend, hip_thin, elf_hsaco
│   ├── loader/                    # safetensors, hix2pack streaming, hi2_v5, hf_tokenizer, model_config
│   ├── mem/                       # Vektor-1 kv_cache/prefix_cache + 3-tier vpage/radix_tree/kv_offload/kv_pager/expert_pager
│   ├── model/
│   │   ├── vektor1.zig            # Vektor-1 async loader, FA2 prefill, pipelined single & batched hipGraph decode
│   │   └── qwen4/                 # Qwen4 config, packer, PLE disk/RAM streaming, continuous batch runner, verify
│   ├── util/                      # Portable POSIX os.zig (macOS + Linux), sampling, common helpers
│   ├── tokenizer/{tok.c,tokenizer.zig}
│   ├── main.zig                   # Unified Vektor-1 & Qwen4 CLI (--smoke, --verify-batch, --verify-qwen4, offload flags)
│   └── tests.zig                  # 47 offline unit tests across HAL/SDMA, 3-tier offload, hi2_v5, pack, Qwen4 & Vektor-1
├── build.zig                      # Offline hipcc (9 modules) -> check_isa.py -> Zig 0.17.0 macOS & Linux targets
├── build.zig.zon
├── .zig-version                   # 0.17.0
└── LICENSE                        # Apache-2.0
```

## Build & Test (macOS & Linux)

Requires Zig `0.17.0`, LLVM (`llvm-readobj` / `llvm-objdump`), and the `gfx900` `hipcc` toolchain (`-Dhipcc`, `-Dllvm-objdump`, `-Dllvm-readobj`, `-Dhipmac-root`):

```zsh
# macOS native build + offline unit tests (47 tests, no GPU required)
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast test --summary all

# Cross-compile Linux x86_64 ELF binary (supports both /dev/kfd kfd_aql and libamdhip64.so)
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast
```

On a Linux host with `/dev/kfd` (no ROCm userspace required), run `zig build -Doptimize=ReleaseFast` natively (defaults to `--backend auto` -> pure `/dev/kfd` AQL compute + SDMA v4.0 copy queues; pass `--backend hip` only if explicitly targeting an external `libamdhip64.so`).

### Quick Start: Optimized Qwen4-35B-A3B Launch Recipe (Vega 56 8 GiB)

These flags deliver **~30.9 tok/s decode** and **~197 tok/s prefill** on an 8 GiB Vega 56 (`--backend auto` uses pure `/dev/kfd` AQL + SDMA v4.0 on Linux or `hipmac` on macOS). On first run, `hix1` automatically calibrates and saves `<model_dir>/moe_profile.bin` and enables `--moe-prefetch` by default:

```zsh
# 1. Build native ReleaseFast binary + audited gfx900 .hsaco kernels
#    (on Linux, omit DEVELOPER_DIR=...)
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast

# 2. One-time pack of HuggingFace Qwen4 safetensors into model.hix2pack (skip if already packed)
./zig-out/bin/hix1 --model /path/to/Qwen4-35B-A3B-HI2-4bpw --pack-qwen4 /path/to/Qwen4-35B-A3B-HI2-4bpw/model.hix2pack

# 3. Launch Qwen4 inference (recommended for >= 32 GiB host RAM; ~30.9 tok/s decode)
./zig-out/bin/hix1 \
  --model /path/to/Qwen4-35B-A3B-HI2-4bpw \
  --max-seq 4096 \
  --moe-vram-mb 4352 \
  --moe-ram-mb 17408 \
  --ple-storage disk \
  --max-chunk 256 \
  --prompt "Explain how AMD Vega 56 Wave64 differs from RDNA Wave32:" \
  --max-new 256

# 3b. Low host-RAM variant (< 32 GiB system RAM)
./zig-out/bin/hix1 \
  --model /path/to/Qwen4-35B-A3B-HI2-4bpw \
  --max-seq 4096 --moe-vram-mb 4096 --moe-ram-mb 8192 \
  --ple-storage disk --max-chunk 256 \
  --prompt "Explain how AMD Vega 56 Wave64 differs from RDNA Wave32:" --max-new 256
```

Additional utilities:

```zsh
# Smoke test compute + copy queues on your GPU backend
./zig-out/bin/hix1 --smoke

# Verify all Qwen4 kernels, hi2_v5, PLE RAM/disk, 3-tier KV offload, preempt swap & MoE offload
./zig-out/bin/hix1 --verify-qwen4 --hsaco-dir ./zig-out/hsaco

# Run explicit MoE profile calibration (optional; otherwise runs automatically on first launch)
./zig-out/bin/hix1 --model /path/to/Qwen4-35B-A3B-HI2-4bpw --max-seq 4096 \
  --ple-storage disk --moe-vram-mb 4352 --moe-ram-mb 17408 --profile-moe

# Benchmark Qwen4 prefill/decode + per-stage profile
./zig-out/bin/hix1 --model /path/to/Qwen4-35B-A3B-HI2-4bpw --max-seq 4096 \
  --moe-vram-mb 4352 --moe-ram-mb 17408 --ple-storage disk --max-chunk 256 \
  --bench-qwen4 --bench-prefill 256 --bench-decode 32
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

## Qwen4, `hi2_v5` & Offloading Verification (Vega 56 `gfx900`)

All 9 `.hsaco` modules (**80 kernels total**: 25 `vektor1`, 7 `hi2_v5`, 32 `qwen4_{hc,ple,gdn,qsa,moe}`, 15 `common_ops`, 1 `blit_copy`) pass `kernels/check_isa.py` with **Wave64**, **`0B` private scratch**, **`<= 63` VGPRs**, and zero `v_dot2`/`v_dot4`/`v_wmma` instructions (`hix2_v5_gemm_a8` / `hix2_v5_gemm_a8_splitk` peak at `63` VGPRs).

- **Offline Unit Tests (`zig build -Doptimize=ReleaseFast test --summary all`)**: **`47/47 passed`** (HAL `parseGfxTarget`, ELF/HSACO loader, AQL dispatch headers, SDMA v4.0 packet encoding/wrap-pad/chunking, `vpage` 3-tier slab + batched H2D fence queue, SLRU `radix_tree`, `kv_offload`, `hi2_v5` pack/unpack, streaming `safetensors`, `hix2pack` SHA-256 + mmap, `expert_profile` / `expert_pager`, Qwen4 `pack_test` & `ngram` mmap/parallel gather, and Vektor-1 config/RoPE/KV/prefix key tests).
- **Linux Cross-Compile (`zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast`)**: Builds clean `ELF 64-bit LSB executable, x86-64` binary with zero errors.
- **Live Vega 56 `--verify-qwen4 --hsaco-dir ./zig-out/hsaco`**:
  - `pack_qwen4_checkpoint`: `entries=121 payload=0.29 GiB sha256_ok=true`
  - `qwen4_e2e_forward`: `4L synth, chunk3+2 vs single5 rel_l2=0.000e0, single=90,11,104, chunk=90,11,104`
  - `qwen4_e2e_ple_ram_vs_disk`: `rel_l2=0.000e0, 3/3 tok exact`
  - `qwen4_kv_radix_offload_3tier`: `demotions=11 spills=6 promotions=4 hits=1 saved_tok=64: exact=true`
  - `qwen4_kv_live_preempt_swap`: `preempts=1 swaps_out=1 swaps_in=1 ram_free=32/32: exact=true`
  - `qwen4_combined_moe_and_kv_offload`: `moe_miss=751 moe_evict=719 kv_demote=13 kv_prom=4: exact=true`
  - `qwen4_dense_gemm_vs_gemv`: `M=32, N=640, K=2048, max_diff=1.953e-3`
  - `qwen4_v5_gemv_k4_exact`: `N=256, K=2048, max_diff=0.000e0`
  - `qwen4_hc_down_k4_exact`: `R=256, HC=4, K=2048, max_diff=0.000e0`
  - `qwen4_router_w64_exact`: `H=2048, n_exp=256, top_k=8, max_diff_wt=0.000e0`
  - `qwen4_gdn_m1_exact`: `hv=8, d=128, max_diff=0.000e0`
  - `qwen4_prefill_m16_waves`: `m16 waves vs 4x4 rel_l2=0.000e0, 3/3 tok exact`

### Real Checkpoint Verification & Tuning (`BlivionIaG/Qwen4-35B-A3B-HI2-4bpw`)

Packed from the 35-file `42.9 GiB` HuggingFace checkpoint into `model.hix2pack` (`1,234` entries, `37.50 GiB` payload, `sha256_ok=true`, including `hi2v5` `self_attn.indexer.index_qk_proj`), verified on live **Vega 56 (`gfx900`, 8,176 MiB HBM2)** with exact 48-token greedy parity (`--max-seq 4096 --max-new 48`).

Optimizations implemented on top of the baseline:
- **macOS Tier-2 Pageable Host RAM Slab (`vpage.zig`, `kv_offload.zig`)**: Avoids UT4G `hipHostMalloc` DMA-aperture OOM when sizing 17 GiB host MoE pools; streams async H2D via `hipMemcpyAsync`.
- **Batched Missing-Expert Barriers & Async Overlap (`expert_pager.zig`, `vpage.zig`, `runner.zig`)**: Coalesces missing-expert H2D waits per layer, uses `.host_pinned` staging for router IDs (`d2h: 47.65 ms -> 0.27-0.48 ms`) and patched MoE descriptors, overlaps `advanceSharedExpert` before router synchronization, caches current HIP device, and defaults `--moe-lookahead` off (`--moe-lookahead` remains opt-in).
- **4×-Unrolled `nb=4` Decode GEMV (`hi2_v5_gfx900.hip`)**: Specializes `n_m == 1` outside K loops and issues 4 concurrent SLC weight loads + `uint4` input loads (`39` VGPRs, `0B` private scratch).

| Configuration (`--max-seq 4096 --bench-prefill 128 --bench-decode 32`) | Prefill (`128 tok`) | Decode (`31 steps`) | MoE Hit Rate (`dec`) | Peak VRAM |
|---|---:|---:|---:|---:|
| Baseline (`3584M` MoE, `ple=disk`, lookahead on) | `20.16 tok/s` (`6,350.7 ms`) | `9.92 tok/s` (`100.81 ms/tok`) | `77.5%` (`3,978.2 MiB` H2D) | `7,038.0 MiB` |
| Baseline (`4480M` MoE, `ple=disk`, lookahead on) | `24.08 tok/s` (`5,315.7 ms`) | `9.43 tok/s` (`106.10 ms/tok`) | `2,543.7 MiB` H2D | `—` |
| Baseline (`4480M` MoE, `ple=disk`, `--moe-no-lookahead`) | `30.52 tok/s` (`4,193.4 ms`) | `13.72 tok/s` (`72.89 ms/tok`) | `93.5%` (`970.0 MiB` H2D) | `—` |
| Pass A (`4352M` MoE, `ple=disk`, batched barriers + pinned staging) | `64.55 tok/s` (`1,983.0 ms`) | `15.62 tok/s` (`64.04 ms/tok`) | `99.1%` (`137.7 MiB` H2D) | `7,806.6 MiB` |
| **Pass B (`4096M` MoE, `ple=disk`, `+ gemv_a8` 4× unroll)** | `89.21 tok/s` (`1,434.8 ms`) | **`17.08 tok/s`** (`58.56 ms/tok`) | `99.1%` (`137.7 MiB` H2D) | `7,549.5 MiB` |
| **Pass B (`4352M` MoE, `ple=disk`, `+ gemv_a8` 4× unroll)** | `69.25 tok/s` (`1,848.3 ms`) | **`17.09 tok/s`** (`58.50 ms/tok`) | `99.1%` (`137.7 MiB` H2D) | `7,806.6 MiB` |
| **Pass B (`4352M` MoE, `ple=ram`, `+ gemv_a8` 4× unroll)** | **`90.13 tok/s`** (`1,420.1 ms`) | **`17.72 tok/s`** (`56.42 ms/tok`) | `99.1%` (`137.7 MiB` H2D) | `7,806.6 MiB` |
| **Pass B (`4480M` MoE, `ple=disk`, `HIPMAC_BATCH=16`)** | `89.97 tok/s` (`1,422.7 ms`) | **`17.97 tok/s`** (`55.66 ms/tok`) | `99.1%` (`136.2 MiB` H2D) | `7,933.7 MiB` |
| **Pass B + Profile + `--moe-prefetch` (`3584M`, `ple=disk`)** | `76.97 tok/s` (`1,663.0 ms`) | **`17.93 tok/s`** (`55.79 ms/tok`) | `98.6%` (`moe_prep=30.95 ms`) | `—` |
| **Pass B + Profile + `--moe-prefetch` (`4352M`, `ple=ram`)** | **`120.60 tok/s`** (`1,061.4 ms`) | **`18.10 tok/s`** (`55.25 ms/tok`) | `99.0%` (`moe_prep=23.03 ms`) | `—` |

#### Adaptive MoE Placement & Prefill Pipeline (`--moe-prefetch`, Auto-Calibration, Ping-Pong Expert Waves, `--max-chunk`)

Implemented across [expert_profile.zig](file:///Users/kletorch/Projects/Infra/hix1/src/mem/expert_profile.zig), [vpage.zig](file:///Users/kletorch/Projects/Infra/hix1/src/mem/vpage.zig), [expert_pager.zig](file:///Users/kletorch/Projects/Infra/hix1/src/mem/expert_pager.zig), [ngram.zig](file:///Users/kletorch/Projects/Infra/hix1/src/model/qwen4/ngram.zig), and [runner.zig](file:///Users/kletorch/Projects/Infra/hix1/src/model/qwen4/runner.zig):
- **Default Auto-Calibration + Live Auto-Improve**: Automatically loads `<model_dir>/moe_profile.bin` (opt out with `--no-moe-profile`). If no profile exists when MoE offloading is active, `hix1` automatically runs calibration first (`[hix1] No MoE profile found ... -- tuning hot expert placement first...`), saves `moe_profile.bin`, pre-warms hottest experts into SLRU `.protected`, and continues seamlessly into the user's command. Applies entropy-weighted knapsack slot allocation, `0.95` EWMA decay every 1,024 tokens, and atomic persistence on exit.
- **Default Protected-Preserving Advisory Prefetch (`--moe-prefetch` on by default, opt out `--moe-no-prefetch`)**: Tracks online cross-layer co-activations (`layer l -> layer l+1`, capped at `4` prefetches/layer) and supplements with unresident top profile experts into free or clean probationary slots only (never evicts `.protected` hot experts).
- **Prefill Fast Paths (`gfx900` Wave64)**:
  - `hix2_dense_gemm_f16` (`64x64x16` LDS-tiled FP16 GEMM for `m >= 32`, `v=53`, `0B` scratch) for PLE projections, HyperConnections (`hc_down`/`hc_up` + `hc_silu_div`/`hc_gate_mix`), GDN `in_proj_{a,b}`, QSA indexer, and MoE router (`hix2_qwen4_router_topk8_from_logits_f32`).
  - Split precomputed `hix2_qwen4_gdn_prep_f32` + barrier-free VGPR recurrence `hix2_qwen4_gdn_recurrence_fast_f32` (`m >= 8`, `0B` LDS/barriers inside token loop).
  - **Batched H2D Fences + Async Ping-Pong MoE Waves**: Replaces token-by-token serial fallback when unique layer experts exceed `slot_cap` with 2-half (`slot_cap / 2`) double-buffered expert waves, single-barrier `commitH2DBatch` fences, async `.host_pinned` descriptor/metadata staging, and `hix2_v5_fwht_quant_i8` `0xFFFFFFFF` sentinel skipping so Wave `w` H2D DMA on `q_copy` overlaps Wave `w-1` compute on `q_compute`.
  - **Parallel mmap `DiskPleReader` + RAM Reservation**: Maps `model.hix2pack` read-only with `MADV_RANDOM` and gathers prefill PLE rows (`>= 256` rows) across up to 8 worker threads (`ple=auto` reserves full MoE RAM allocation to avoid host swap on 48 GiB macOS).
- **Measured Vega 56 Impact (exact 48-token baseline parity preserved, `moe=4096M..4352M`):**
  - **First-run auto-tune UX (`4096M`, 19+48 tok prompt)**: Auto-calibrated `302` tokens (`top-96=85.9%`), pre-warmed `2,386` experts, and completed generation in `5,061.65 ms` (vs `8,710.34 ms` unprofiled baseline = **`1.72x`** speedup) with exact 48/48 token parity.
  - **Diverse technical prefill (`--bench-qwen4`, `--moe-prefetch`, `ple=disk`)**: Improved from **`26.72 tok/s`** (`4,791.2 ms` on 128 diverse tokens before prefill overhaul) to **`48.01–52.16 tok/s`** (`128 tok`, `ple=94.31 ms`), **`81.10 tok/s`** (`256 tok`, `--max-chunk 256`, `moe_vram=4352M`), **`108.24 tok/s`** (`512 tok`, `--max-chunk 512`, `moe_vram=4224M`), and up to **`131.81–183.42 tok/s`** on `--bench-prefill 256` (`Hello`). (Note: on 48 GiB macOS under `--moe-ram-mb 0`, back-to-back 37.5 GiB reads can still induce OS page-cache pressure unless `--moe-ram-mb 17408` is passed, where `131.81 tok/s` prefill / `17.68 tok/s` decode was measured.)

#### Pass C: Split-K Decode GEMV, 128-bit Vectorization & Zero-Copy Wave Paging (`--moe-vram-mb 4352 --moe-ram-mb 17408`)

Implemented across [hi2_v5_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/hi2_v5_gfx900.hip), [qwen4_hc_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/qwen4_hc_gfx900.hip), [common_ops_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/common_ops_gfx900.hip), [qwen4_moe_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/qwen4_moe_gfx900.hip), [expert_pager.zig](file:///Users/kletorch/Projects/Infra/hix1/src/mem/expert_pager.zig), and [runner.zig](file:///Users/kletorch/Projects/Infra/hix1/src/model/qwen4/runner.zig):
- **`hix2_v5_gemv_a8_k4` (`4-wave split-K`, `256` threads/WG)**: Splits `K` across 4 Wave64s with LDS reduction (`v=43, s=45, 0B-scratch`) when `m == 1` and `K >= 512` (verified bit-exact vs `hix2_v5_gemv_a8` in `qwen4_v5_gemv_k4_exact`), paired with software-pipelined `nb == 4` loads in `hix2_v5_gemv_a8` (`v=39, s=60`).
- **128-bit `uint4` + SLC Vectorization**: Vectorized `hix2_qwen4_hc_down_silu_inj_f16`, `hix2_qwen4_hc_up_gate_mix_f16`, and `hix2_dense_gemv_f16` (`m == 1` `use_slc`). (Controlled A/B check: toggling `uint4` off reproduces **48/48 exact baseline token IDs** on `"Explain how AMD Vega 56 Wave64 differs from RDNA Wave32:"` at `21.24–22.76 tok/s` decode / `208.65 tok/s` warm `256`-tok prefill; enabling `uint4` shifts one greedy logit tie on token 2 while adding `+3.4 tok/s` decode and keeping `--verify-qwen4 rel_l2=0.000e0`.)
- **Zero-Copy Router & Wave Staging + Compute/H2D Overlap**: Writes router IDs directly to mapped host-pinned `out_ids_mirror_va` (no D2H `copyAsync`), overlaps `advanceSharedExpert` with `q_copy` H2D via `prepareLayerExpertsBegin`, uses double-buffered host-pinned `WaveDescVas` + wave metadata in `io_stage_buf`, and hoists `!pair_q` `fw13` into `aux_x_i8_1`.

| Vega 56 (`--max-seq 4096 --moe-vram-mb 4352 --moe-ram-mb 17408 --ple-storage disk --max-chunk 256`) | Prefill | Decode (`31 steps`) | MoE Hit (`dec`) | Hipmac Counts (`128+32`, Peak VRAM `7,806.7 MiB`) |
|---|---:|---:|---:|---|
| Baseline (`128+32`, `HIPMAC_STATS=1`) | `100.09 tok/s` (`1,278.9 ms`) | `17.39 tok/s` (`57.51 ms/tok`) | `98.9%` (`166.5 MiB` H2D) | `43,081 dispatches, 7,415 copies, 10,752 fences, 10,854 doorbells` |
| Pass C (`128+32`, `HIPMAC_STATS=1`) | `93.03–93.74 tok/s` | `23.76–24.62 tok/s` (`40.62–42.08 ms/tok`) | `99.0–99.1%` (`139.2 MiB` H2D) | `43,079 dispatches, 5,931 copies, 10,621 fences, 10,722 doorbells` |
| **Pass D (`128+32`, `HIPMAC_STATS=1`)** | `108.28 tok/s` (`1,182.1 ms`) | **`29.51 tok/s`** (`33.89 ms/tok`, **+69.7%**) | `99.1%` (`137.7 MiB` H2D) | `43,039 dispatches, 5,871 copies, 10,549 fences, 10,650 doorbells` |
| Baseline (`256+32`) | `164.29 tok/s` (`1,558.3 ms`) | `17.89 tok/s` (`55.89 ms/tok`) | `98.9%` (`171.0 MiB` H2D) | `—` |
| Pass C (`256+32`) | `116.27–128.24 tok/s`* (`208.65 tok/s` warm RAM) | `24.05–24.75 tok/s` (`40.41–41.59 ms/tok`) | `99.3%` (`104.4–108.9 MiB` H2D) | `—` |
| **Pass D (`256+32`)** | **`197.07 tok/s`** (`1,299.1 ms`, **+20.0%**) | **`30.88 tok/s`** (`32.38 ms/tok`, **+72.6%**) | **`99.4%`** (`95.3 MiB` H2D) | `—` |

#### Pass D: `nb == 8` Pipelining, Occupancy/VGPR Optimization & Fusion (`30.88 tok/s` Decode)

Implemented across [hix2_qwen4_abi.h](file:///Users/kletorch/Projects/Infra/hix1/abi/hix2_qwen4_abi.h), [hi2_v5_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/hi2_v5_gfx900.hip), [qwen4_hc_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/qwen4_hc_gfx900.hip), [qwen4_moe_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/qwen4_moe_gfx900.hip), [qwen4_gdn_gfx900.hip](file:///Users/kletorch/Projects/Infra/hix1/kernels/hip/qwen4_gdn_gfx900.hip), [runner.zig](file:///Users/kletorch/Projects/Infra/hix1/src/model/qwen4/runner.zig), and [verify.zig](file:///Users/kletorch/Projects/Infra/hix1/src/model/qwen4/verify.zig):
- **`nb == 8` Software Pipelining + Scalar Uniforms & VGPR Trim (`hi2_v5_gfx900.hip`)**: Added 2-deep weight+input prefetch pipelining to `nb == 8` (covering `lm_head`, GDN `qkv/z/out`, QSA, and shared experts), hoisted `wave`/`eid`/`m_base`/`k_cols` via `hix2_readfirst_u32` (removing divergent `exec`-mask loops), and reused `q0,q1` in `nb == 4` unpack—dropping `hix2_v5_gemv_a8_k4` from `43` to **`22` VGPRs** (`0B-scratch`).
- **Multi-CU HyperConnections & Fused Combine+Norm (`qwen4_hc_gfx900.hip`)**: Added `hix2_qwen4_hc_combine_norm_f16` (`v=14`, fusing attention `hc_combine` + MLP `hc_norm` across 40 layers), added 256-thread split-K `hix2_qwen4_hc_down_silu_inj_k4_f16` (`v=23`), and pipelined `hc_up_gate_mix` across the 4 HC streams (`R=256, HC=4`).
- **Multi-CU Wave64-Exact Router & `m=1` GDN Recurrence**: Added `hix2_qwen4_router_logits_w64_f32` (`v=23`, exact 64-lane reduction across all 64 router WGs) + `hix2_qwen4_gdn_recurrence_m1_f32` (`v=23` vs `59`, doubling VGPR occupancy on `m=1` GDN recurrence), cutting decode GPU compute (`dec r_wait`) to `890.75–906.98 ms` (`-43.4%` vs `1,573–1,613 ms` baseline).

*\*Note: Under Pass C, pre-warmed `256`-tok prefill reached `208.65 tok/s` when the 15.5 GiB MoE RAM pool was hot, dipping to `116.27–128.24 tok/s` under ~4.2 GiB macOS memory compressor pressure; Pass D measured `197.07 tok/s` prefill and `30.88 tok/s` (`32.38 ms/tok`) decode cleanly.*
