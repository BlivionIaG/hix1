# Architecture

`hix1` brings zero-Python GPU inference to **AMD Vega (`gfx900`, GCN5 Wave64)** on Linux and macOS.

## 1. Adapting to `gfx900` (Wave64)

`gfx900` lacks RDNA hardware dot/matrix instructions (`v_dot4_i32_i8`, `v_dot2_f32_f16`, `v_wmma`) and always executes in **Wave64**. Every kernel in `hix1` is compiled offline to `.hsaco` and checked by `kernels/check_isa.py` (`<= 63` VGPRs, `0B` private scratch, Wave64, no RDNA instructions).

| Constraint on `gfx900` | How `hix1` Solves It |
|---|---|
| No `v_dot4_i32_i8` | Emulated INT8 dot4 (`sdot4_i8`) inside `hi2_v5_gfx900.hip` |
| No `v_dot2_f32_f16` / `v_wmma` | Explicit FP16-to-FP32 FMA inner loops and `64x64x16` LDS tiles (`4` Wave64s) |
| Native 64-lane wavefronts | `__shfl_xor(..., 64)` reductions + `ds_swizzle` 32-lane subwave FWHT (`rot_in=128`) |
| Limited 8 GiB HBM2 | 3-tier SLRU paging (`VRAM -> RAM -> Disk`) with automatic VRAM sizing |

## 2. Dual-OS Unified HAL (`src/hal/`)

```mermaid
flowchart TB
  App["Runner / Pager"] --> HAL["DeviceHAL (src/hal/device.zig)"]
  HAL -->|"Linux default"| KFD["kfd_aql.zig (/dev/kfd + DRM)"]
  HAL -->|"macOS / --backend hip"| HIP["hip_backend.zig (hip_thin.zig)"]
  KFD --> AQL["AQL Compute Ring"]
  KFD --> SDMA["SDMA v4.0 Copy Ring (blit fallback)"]
  KFD --> Sysfs["Multi-bank KFD VRAM topology"]
  HIP --> Hipmac["hipmac / libamdhip64"]
```

- **Linux `/dev/kfd` (`kfd_aql.zig`)**: Talks directly to kernel `/dev/kfd` and `/dev/dri/renderD*` with zero ROCm userspace (`hip` runtime not required). Drives AQL compute rings, hardware SDMA v4.0 copy rings (`KFD_IOC_QUEUE_TYPE_SDMA` with compute-blit fallback), GTT CWSR fallback when SVM is disabled, and multi-bank VRAM aggregation (`FB_PUBLIC` + `FB_PRIVATE` for non-ReBAR systems).
- **macOS `hipmac` (`hip_backend.zig`, `hip_thin.zig`)**: Dynamically loads `libamdhip64.dylib` (or `libamdhip64.so` with `--backend hip`), uses mapped host-pinned staging buffers (`hipHostMallocMapped`), non-blocking compute + async copy streams, `hipGraph` decode capture, and batched `HIPMAC_BATCH=64` doorbell submission.

## 3. Auto VRAM Sizing & 3-Tier Offloading

When `--moe-vram-mb` is `auto` (the default), `hix1` queries usable VRAM from the active HAL (`vram_bytes` / `vram_free_bytes`) and inspects `model.hix2pack` metadata before allocating arenas:

1. **Compute fixed budget**: Sums static (non-MoE) weights, `state_arena` (GDN states + paged QSA KV for `max_seq`), `scratch_arena`, and safety headroom (`320–512 MiB`).
2. **Full-VRAM fast path (24+ GiB)**: If full MoE weights + KV fit inside budget, offloading disables automatically (`--no-moe-offload`).
3. **Offload sizing (8–16 GiB)**: Assigns all remaining safe VRAM (aligned to `64 MiB`) to `MoeExpertPager`. For `Qwen4-35B-A3B` on 8 GiB Vega 56 (`8055 MiB` free):
   - `--max-seq 131072`: `non_moe = 5899 MiB` -> `--moe-vram-mb 1792` (`30` experts/layer)
   - `--max-seq 4096`: `non_moe = 3310 MiB` -> `--moe-vram-mb 4352` (`74` experts/layer)
4. **Infeasible check**: If requested `--max-seq` exceeds available VRAM even with minimum active experts, exits cleanly with an exact breakdown and suggested `--max-seq`.

### Expert & KV Paging (`src/mem/`)

- **Entropy-weighted slot allocation**: Uses `<model_dir>/moe_profile.bin` to give high-entropy layers more VRAM slots (`vpage.allocateLayerSlots`).
- **Auto-calibration + EWMA**: On first run without `moe_profile.bin`, calibrates on sample passages, pre-warms hot experts into SLRU `.protected`, and updates counts via `0.95` EWMA decay every 1,024 tokens.
- **Advisory prefetch (`--moe-prefetch`)**: Tracks `layer l -> layer l+1` co-activations and pulls into clean probationary/free slots without evicting `.protected` experts.
- **Ping-pong prefill waves**: When a prefill chunk needs more unique experts than fit in a layer's cache, double-buffered half-waves overlap `q_copy` H2D DMA with `q_compute` execution.
- **Zero-copy decode staging**: Router writes top-k IDs directly to mapped host-pinned `io_stage_buf`, eliminating D2H copy launches.
- **3-tier KV cache (`kv_pager.zig`, `radix_tree.zig`, `kv_offload.zig`)**: Manages paged 16-token blocks, SLRU prefix reuse, and live sequence preemption swap-out / swap-in.

## 4. Qwen4 Hybrid Runtime Pipeline

Each `Qwen4-35B-A3B` layer alternates **3 GDN linear-attention layers** and **1 Sparse Full-Attention (QSA) layer**, wrapped in HyperConnections (`HC=4`, `R=256`) and per-layer embeddings (`PLE` on disk via parallel `DiskPleReader`, or RAM):

- **GEMV (`m=1` decode)**: `hix2_v5_gemv_a8_k4` (4-wave split-K, `22` VGPRs) for `K >= 512`, paired with `hix2_v5_gemv_a8` (`nb=4`/`nb=8` software pipelining), `hix2_qwen4_router_logits_w64_f32` (64-lane exact), `hix2_qwen4_gdn_recurrence_m1_f32` (`23` VGPRs), and `hix2_qwen4_hc_combine_norm_f16`.
- **GEMM (`m >= 32` prefill)**: `hix2_dense_gemm_f16` (`64x64x16`) and `hix2_v5_gemm_a8` (`63` VGPRs) with barrier-free VGPR GDN recurrence (`hix2_qwen4_gdn_recurrence_fast_f32`).

## 5. Repository Layout

```text
hix1/
├── .github/workflows/         # CI (tests + ISA audit + distroless) and v* release workflow
├── Dockerfile                 # Multi-stage ROCm builder -> gcr.io/distroless/static-debian13
├── abi/                       # C/Zig shared ABI headers (hix2_abi.h, Qwen4, hi2_v5, Wave64)
├── docs/                      # Architecture and benchmark documentation
├── kernels/
│   ├── check_isa.py           # Offline llvm-readobj/llvm-objdump Wave64 + 0B-scratch ISA gate
│   └── hip/                   # 9 gfx900 HIP modules (80 kernels total)
├── src/
│   ├── hal/                   # Unified HAL: kfd_aql (Linux /dev/kfd + SDMA), hip_backend, hip_thin
│   ├── loader/                # safetensors, hix2pack streaming, hi2_v5, hf_tokenizer, model_config
│   ├── mem/                   # 3-tier vpage, radix_tree, kv_pager, kv_offload, expert_pager/profile
│   ├── model/
│   │   ├── vektor1.zig        # Vektor-1 async loader, FA2 prefill, hipGraph decode
│   │   └── qwen4/             # Qwen4 config, packer, PLE disk/RAM, runner + auto VRAM, verify
│   ├── tokenizer/             # Fast C/Zig BPE tokenizer
│   ├── util/                  # Portable macOS/Linux POSIX wrappers & sampling
│   ├── main.zig               # Unified CLI
│   └── tests.zig              # 49 offline unit tests
└── build.zig                  # Offline hipcc + ISA audit + Zig 0.17.0 macOS/Linux targets
```

## 6. Cross-Compiling for Linux `/dev/kfd`

```zsh
# Cross-compile Linux x86_64 ELF from macOS
zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast
```

On a Linux host with `/dev/kfd`, build natively with `zig build -Doptimize=ReleaseFast`. Pass `--backend hip` only if explicitly targeting an external `libamdhip64.so`.
