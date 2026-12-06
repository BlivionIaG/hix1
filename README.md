# hix1

Bare-metal **Zig (`0.17.0`)** LLM inference engine for **AMD Vega (`gfx900`, Wave64)** GPUs. Runs natively on **Linux (`/dev/kfd` zero-ROCm)** and **macOS (`hipmac`)** with zero Python, offline-audited `.hsaco` kernels (`0B` scratch), **128K default context**, and **automatic VRAM sizing**.

## Supported Models & Quantization

| Model | Formats / Quant | Default Context | Measured Vega 56 (`8 GiB`) Speed |
|---|---|---:|---|
| **Qwen4 (`35B-A3B`)** | `hi2_v5` (I2 / I3 / I4 sub-4-bit), `FP16` activations & KV | `131,072` (up to `1M`) | **20.9 tok/s** dec, **192 tok/s** prefill (128K auto) · **30.9 tok/s** dec (4K) |
| **Vektor-1 (`132M`)** | `FP16` weights & KV (global + SWA-1024) | `32,768` | **456 tok/s** (`B=1`) · **4,932 tok/s** aggregate (`B=194`) |

## Architecture Overview

```mermaid
flowchart LR
  CLI["CLI / Engine"] --> Runner["Qwen4 / Vektor-1 Runner"]
  Runner --> Mem["3-Tier Pager (VRAM / RAM / Disk)"]
  Mem --> HAL["Unified HAL"]
  HAL --> Linux["Linux /dev/kfd (AQL + SDMA v4.0)"]
  HAL --> macOS["macOS hipmac (HIP / Async Copy)"]
  Linux --> Kernels["gfx900 Wave64 .hsaco (80 kernels)"]
  macOS --> Kernels
```

## Quick Start

Requires **Zig `0.17.0`**, **LLVM** (`llvm-objdump`, `llvm-readobj`), and a `gfx900` **`hipcc`** toolchain.

```zsh
# 1. Build (on Linux, omit DEVELOPER_DIR=...)
DEVELOPER_DIR=/Library/Developer/CommandLineTools zig build -Doptimize=ReleaseFast

# 2. Run Qwen4-35B-A3B (128K context, auto VRAM sizing, disk PLE, first-run MoE auto-tune)
./zig-out/bin/hix1 \
  --model /path/to/Qwen4-35B-A3B-HI2-4bpw \
  --prompt "Explain how AMD Vega 56 Wave64 differs from RDNA Wave32:" \
  --max-new 256
```

First launch automatically packs `model.hix2pack` (if missing) and calibrates `<model_dir>/moe_profile.bin` when MoE offloading is active.

Optional variants:
- **Max 8 GiB decode speed (`~30 tok/s`)**: add `--max-seq 4096` (gives the auto-sizer ~4.4 GiB for cached MoE experts).
- **Low host RAM (`< 24 GiB`)**: add `--moe-ram-mb 8192`.
- **Docker (Linux `/dev/kfd`, zero ROCm in container)**:

```zsh
KFD_GID=$(stat -c '%g' /dev/kfd)
DRI_GID=$(stat -c '%g' /dev/dri/renderD128)
docker run --rm --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  -v /path/to/models:/models \
  ghcr.io/blivioniag/hix1:latest \
  --model /models/Qwen4-35B-A3B-HI2-4bpw --prompt "Hello" --max-new 128
```

## Supported Modes

| Flag | What It Does |
|---|---|
| *(default)* | Greedy text generation from `--prompt` or `--prompt-ids` |
| `--bench-qwen4` | Qwen4 prefill + decode benchmark (`--bench-prefill N`, `--bench-decode N`) |
| `--bench` / `--bench-scale` | Vektor-1 latency, context scaling (`--skip-ctx` to jump to batching) |
| `--profile-moe` | Build or update `moe_profile.bin` (`--profile-file PATH` optional) |
| `--pack-qwen4 OUT.hix2pack` | Pack HuggingFace Qwen4 safetensors into `.hix2pack` |
| `--verify-qwen4` / `--verify-batch` | Live GPU correctness suite against CPU/reference kernels |
| `--smoke` | Verify compute queue (`hix1_ping`) + copy queue (`SDMA` / async copy) |

## Key Toggles & Defaults

| Toggle | Default | Options / Effect |
|---|---|---|
| `--backend` | `auto` | `auto` (`kfd` on Linux, `hip` on macOS) · `kfd` · `hip` |
| `--arch` | `auto` | `auto` · `qwen4` · `vektor1` |
| `--max-seq` | `131072` (Qwen4) · `32768` (Vektor-1) | Maximum context length in tokens |
| `--max-chunk` | `256` | Prefill chunk size (`1..1024`) |
| `--moe-vram-mb` | `auto` | `auto` (fits 8 / 16 / 24+ GiB GPUs) · `N` (fixed MiB) · `0` (disable offload) |
| `--no-moe-offload` | `false` | Keep all MoE experts in VRAM (for 24+ GiB cards) |
| `--moe-ram-mb` | `0` | Host RAM pool for evicted experts (`0` = full model, `N` = capped + disk spill) |
| `--ple-storage` | `disk` | `disk` (parallel mmap) · `ram` · `auto` |
| `--moe-prefetch` / `--moe-no-prefetch` | `on` | Cross-layer co-activation + profile advisory prefetch |
| `--moe-lookahead` / `--moe-no-lookahead` | `off` | Synchronous speculative lookahead loads |
| `--kv-offload-ram-mb` / `--kv-offload-disk` | `0` / `null` | Tier-2 RAM and Tier-3 disk KV swap budgets |
| `--moe-profile` / `--no-moe-profile` | `<model>/moe_profile.bin` | Custom profile path or disable first-run calibration |
| `--no-graph` / `--no-pipeline` / `--no-cache` | `on` | Disable Vektor-1 `hipGraph`, lookahead decode, or system prefix cache |

## Documentation

- **[Architecture](docs/architecture.md)** — `gfx900` Wave64 adaptations, Linux `/dev/kfd` + SDMA v4.0 vs macOS `hipmac`, 3-tier paging, and repo layout.
- **[Benchmarks & Verification](docs/benchmarks.md)** — Vega 56 results (`Qwen4` and `Vektor-1`), unit tests, `--verify-qwen4`, and the 80-kernel ISA audit.
