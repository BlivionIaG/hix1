# Benchmarks & Verification

All measurements below were recorded on a **Radeon RX Vega 56 (`gfx900`, `8,176 MiB` HBM2)** with `hix1` (`ReleaseFast`).

## 1. Qwen4-35B-A3B (`BlivionIaG/Qwen4-35B-A3B-HI2-4bpw`)

Packed 35-file `42.9 GiB` checkpoint into `model.hix2pack` (`1,234` entries, `37.50 GiB`, `sha256_ok=true`, including `self_attn.indexer.index_qk_proj`).

### Zero-Config Auto VRAM Benchmarks

| Command Configuration | Auto MoE VRAM | Prefill (`256 tok`) | Decode (`31 steps`) | MoE Hit (`dec`) |
|---|---:|---:|---:|---:|
| **Default 128K** (`--max-seq 131072`, `ple=disk`, zero flags) | `1,792 MiB` (`30/layer`, `8,192` KV blk) | **`192.26 tok/s`** (`1,331.5 ms`) | **`20.93 tok/s`** (`47.78 ms/tok`) | `89.2%` |
| **4K Auto** (`--max-seq 4096`, `ple=disk`) | `4,352 MiB` (`74/layer`, `256` KV blk) | `112.49 tok/s`* | **`29.73 tok/s`** (`33.63 ms/tok`) | **`99.4%`** (`86.3 MiB` H2D) |
| **4K Tuned Peak** (`--max-seq 4096 --moe-vram-mb 4352 --moe-ram-mb 17408`) | `4,352 MiB` (`74/layer`) | **`197.07 tok/s`** (`1,299.1 ms`) | **`30.88 tok/s`** (`32.38 ms/tok`) | **`99.4%`** (`95.3 MiB` H2D) |

*\*Cold host-slab allocation on `--moe-ram-mb 0` (`37.5 GiB` page-cache pressure) affects initial prefill latency; warm RAM or `--moe-ram-mb 17408` reaches `197 tok/s`.*

### Optimization Progression (`--max-seq 4096 --moe-vram-mb 4352 --moe-ram-mb 17408`)

| Stage (`128+32` bench) | Prefill | Decode (`31 steps`) | Speedup vs Baseline |
|---|---:|---:|---:|
| Baseline (lookahead off, batched barriers) | `100.09 tok/s` | `17.39 tok/s` (`57.51 ms/tok`) | `1.00x` |
| **Pass C** (split-K `k4`, `uint4` HC/GEMV, zero-copy router/wave stage) | `93.74 tok/s` | `24.62 tok/s` (`40.62 ms/tok`) | `1.42x` |
| **Pass D** (`nb=8` pipeline, `22`-VGPR `k4`, fused `hc_combine_norm`, `router_w64`, `gdn_m1`) | **`108.28 tok/s`** | **`29.51 tok/s`** (`33.89 ms/tok`) | **`1.70x`** |

128K greedy text generation check (`--prompt "Explain how AMD Vega 56 Wave64 differs from RDNA Wave32:" --max-new 48`, `--max-seq 131072`, `--moe-vram-mb 1792` auto): loaded in `10.9s` (`8192/8192` KV blocks) and produced exact technical text with zero preemptions or OOM.

## 2. Vektor-1-132M-Instruct (`FP16`, `32K` Context)

### Latency & Prefix Cache (`--bench --max-seq 32768`)

- **Cold Load**: `94.9 ms` · **VRAM**: `625.2 MiB` (`KV=315.4 MiB @ 32768 ctx`, `124` graph nodes in 1 IB)
- **Prefill (`512 tok`)**: **`53.06 ms`** (**`9,650.4 tok/s`**)
- **Decode (`128 tok`, ctx `16..144`)**: **`456.2 tok/s`** (`2.19 ms/tok`, `1-lookahead` pipeline)
- **Decode (`128 tok`, ctx `512..640`)**: **`421.1 tok/s`** (`2.37 ms/tok`)
- **Prefix Cache (`96 tok`)**: `2.32 ms` restore · **`13.72 ms`** cached + `16 tok` TTFT (`0.0` logit diff)

### Context Scaling (`--bench-scale --max-seq 32768`, `B=1`)

| Context Window | Incremental Prefill | Prefill Speed | Decode Speed | Step Latency |
|---|---:|---:|---:|---:|
| `512 -> 576` | `+512 tok` (`55.89 ms`) | `9,161.7 tok/s` | `426.8 tok/s` | `2.34 ms/tok` |
| `4096 -> 4160` | `+1,984 tok` (`513.76 ms`) | `3,861.8 tok/s` | `338.7 tok/s` | `2.95 ms/tok` |
| `16384 -> 16448` | `+8,128 tok` (`4,465.33 ms`) | `1,820.2 tok/s` | `218.1 tok/s` | `4.59 ms/tok` |
| `32640 -> 32768` | `+16,192 tok` (`15,204.85 ms`) | `1,064.9 tok/s` | `170.8 tok/s` | `5.86 ms/tok` |

### Concurrency Scaling (`--bench-scale`, `512 -> 640` ctx/seq)

| `max_seq` | Max Batch `B` (`VRAM`) | `B=1` | `B=16` | `B=32` | `B=max` Aggregate |
|---:|---:|---:|---:|---:|---:|
| `32768` (`316.7 MiB/seq`) | `22` (`7,274.7 MiB`) | `420.6 tok/s` | `1,799.6 tok/s` | `—` | **`2,247.4 tok/s`** (`5.34x`, `102.2/user`) |
| `4096` (`64.3 MiB/seq`) | `112` (`7,505.0 MiB`) | `423.9 tok/s` | `1,800.7 tok/s` | `2,924.2 tok/s` | **`4,576.3 tok/s`** (`10.80x`, `40.9/user`) |
| `1024` (`37.3 MiB/seq`) | `194` (`7,533.4 MiB`) | `424.1 tok/s` | `1,805.3 tok/s` | `2,936.5 tok/s` | **`4,931.9 tok/s`** (`11.63x`, `25.4/user`) |

## 3. Correctness & Build Checks

- **Offline Unit Tests (`zig build test`)**: **`49/49 passed`** (HAL target parser, KFD multi-bank VRAM aggregation, SDMA v4.0 packet encoding/wrap-pad/chunking, `vpage` 3-tier slab & barriers, SLRU `radix_tree`, `kv_offload`, `hi2_v5`, streaming `safetensors`/`hix2pack`, `expert_profile`/`expert_pager`, Qwen4 auto VRAM planner & `ngram`, Vektor-1 RoPE/KV/prefix).
- **Linux Cross-Compile**: `zig build -Dtarget=x86_64-linux-gnu -Doptimize=ReleaseFast` builds clean `ELF x86_64`.
- **Live `--verify-qwen4` (`12/12` checks PASS)**:
  - `pack_qwen4_checkpoint`: `entries=121, sha256_ok=true`
  - `qwen4_e2e_forward`: `chunk3+2 vs single5 rel_l2=0.000e0`, exact tokens
  - `qwen4_e2e_ple_ram_vs_disk`: `rel_l2=0.000e0`, exact tokens
  - `qwen4_kv_radix_offload_3tier`: `demotions=11, spills=6, promotions=4, hits=1, exact=true`
  - `qwen4_kv_live_preempt_swap`: `preempts=1, swaps_out=1, swaps_in=1, exact=true`
  - `qwen4_combined_moe_and_kv_offload`: `moe_miss=748, moe_evict=716, kv_demote=13, kv_prom=4, exact=true`
  - `qwen4_dense_gemm_vs_gemv`: `max_diff=1.953e-3`
  - `qwen4_v5_gemv_k4_exact`, `qwen4_hc_down_k4_exact`, `qwen4_router_w64_exact`, `qwen4_gdn_m1_exact`: **`max_diff=0.000e0`**
  - `qwen4_prefill_m16_waves`: **`rel_l2=0.000e0`**, `3/3` tokens exact
- **Live `--verify-batch` (Vektor-1)**: Heterogeneous `B=2` RoPE + Tool-Call batch with `48/48 + 18/18` exact token & text parity.

## 4. Verified ISA Audit (`80` Kernels, `gfx900`, Wave64, `0B` Scratch)

`kernels/check_isa.py` gates every `zig build`: max `63` VGPRs (`hix2_v5_gemm_a8` / `hix2_v5_gemm_a8_splitk`), `0B` private scratch across all 9 `.hsaco` modules (`25` `vektor1`, `7` `hi2_v5`, `32` `qwen4_{hc,ple,gdn,qsa,moe}`, `15` `common_ops`, `1` `blit_copy`), zero `v_dot2`/`v_dot4`/`v_wmma`.

<details>
<summary>Full kernel VGPR / SGPR / Scratch audit output</summary>

- `blit_copy`: `hix2_blit_copy(v=14,s=20)`
- `common_ops`: `hix2_batch_copy_u32(v=10,s=16)`, `hix2_batched_dense_multi(v=57,s=56)`, `hix2_batched_softcap_argmax(v=15,s=32)`, `hix2_copy_bytes_u32(v=11,s=17)`, `hix2_copy_f32(v=4,s=11)`, `hix2_dense_gemm_f16(v=53,s=31)`, `hix2_dense_gemv_f16(v=24,s=32)`, `hix2_moe_weighted_accum_f32(v=23,s=20)`, `hix2_moe_weighted_sum_f32(v=21,s=57)`, `hix2_rms_norm_f32_to_f16(v=13,s=28)`, `hix2_sample_logits_f32(v=18,s=44)`, `hix2_softcap_argmax_f32(v=15,s=30)`, `hix2_softcap_argmax_final_f32(v=12,s=21)`, `hix2_softcap_argmax_part_f32(v=16,s=35)`, `hix2_softcap_argmax_val_f32(v=15,s=32)`
- `hi2_v5`: `hix2_v5_fwht_quant_i8(v=46,s=84)`, `hix2_v5_gemm_a8(v=63,s=60)`, `hix2_v5_gemm_a8_splitk(v=63,s=58)`, `hix2_v5_gemv_a8(v=39,s=60)`, `hix2_v5_gemv_a8_k4(v=22,s=61)`, `hix2_v5_splitk_reduce(v=18,s=28)`, `hix2_v5_unrot_out_128(v=15,s=16)`
- `qwen4_hc`: `hix2_qwen4_hc_combine_f16(v=11,s=20)`, `hix2_qwen4_hc_combine_norm_f16(v=14,s=29)`, `hix2_qwen4_hc_down_silu_inj_f16(v=24,s=35)`, `hix2_qwen4_hc_down_silu_inj_k4_f16(v=23,s=33)`, `hix2_qwen4_hc_expand_f16(v=8,s=16)`, `hix2_qwen4_hc_gate_mix_f16(v=17,s=28)`, `hix2_qwen4_hc_norm_f16(v=14,s=22)`, `hix2_qwen4_hc_silu_div_f16(v=23,s=23)`, `hix2_qwen4_hc_up_gate_mix_f16(v=42,s=51)`
- `qwen4_ple`: `hix2_qwen4_ple_conv_add_f16(v=27,s=41)`, `hix2_qwen4_ple_gate_f16(v=24,s=42)`
- `qwen4_gdn`: `hix2_qwen4_gdn_conv_silu_f16(v=31,s=21)`, `hix2_qwen4_gdn_norm_gate_f16(v=16,s=20)`, `hix2_qwen4_gdn_prep_f32(v=16,s=28)`, `hix2_qwen4_gdn_recurrence_f32(v=59,s=38)`, `hix2_qwen4_gdn_recurrence_fast_f32(v=39,s=36)`, `hix2_qwen4_gdn_recurrence_m1_f32(v=23,s=29)`, `hix2_qwen4_gdn_step_f32(v=44,s=54)`
- `qwen4_qsa`: `hix2_qwen4_qsa_attn_f16(v=23,s=52)`, `hix2_qwen4_qsa_attn_reduce_f16(v=17,s=54)`, `hix2_qwen4_qsa_attn_split_f16(v=23,s=54)`, `hix2_qwen4_qsa_idx_prep_f16(v=22,s=42)`, `hix2_qwen4_qsa_idx_ring_commit_f16(v=7,s=20)`, `hix2_qwen4_qsa_idx_topk(v=24,s=44)`, `hix2_qwen4_qsa_prep_f16(v=22,s=46)`
- `qwen4_moe`: `hix2_moe_sort_tiles_prefill(v=41,s=42)`, `hix2_qwen4_embed_int8_f16(v=5,s=18)`, `hix2_qwen4_moe_combine_f16(v=18,s=44)`, `hix2_qwen4_moe_hc_combine_f16(v=27,s=50)`, `hix2_qwen4_router_logits_w64_f32(v=23,s=33)`, `hix2_qwen4_router_topk8_f32(v=35,s=45)`, `hix2_qwen4_router_topk8_from_logits_f32(v=14,s=39)`
- `vektor1`: `hix1_argmax_rows_stage1_f32(v=8,s=24)`, `hix1_argmax_rows_stage2_f32(v=12,s=24)`, `hix1_argmax_stage2_f32(v=12,s=21)`, `hix1_attn_decode_reduce_gate_f32(v=13,s=26)`, `hix1_attn_decode_splitk_f16kv(v=30,s=56)`, `hix1_canon4_bias_f32(v=31,s=28)`, `hix1_canon4_qkv_prefill_f32(v=30,s=34)`, `hix1_canon_qkv_post_kv_f16_decode(v=34,s=56)`, `hix1_canon_resadd_ln_f32(v=30,s=30)`, `hix1_canon_swiglu_f32(v=23,s=20)`, `hix1_embed_f16(v=6,s=20)`, `hix1_fa2_prefill_swa_gate_f16kv(v=54,s=47)`, `hix1_gemm_f16_f32(v=20,s=20)`, `hix1_gemm_smallm_f16_f32(v=32,s=26)`, `hix1_gemm_tiled_f16_f32(v=52,s=21)`, `hix1_gemv_f16_f32(v=32,s=20)`, `hix1_layernorm_f32(v=23,s=26)`, `hix1_lm_head_argmax_stage1_f16_f32(v=44,s=36)`, `hix1_lm_head_softcap_f16_f32(v=32,s=20)`, `hix1_ping(v=2,s=11)`, `hix1_qkv_post_kv_write_f16kv(v=20,s=40)`, `hix1_residual_add_f32(v=5,s=18)`, `hix1_residual_mix_f32(v=7,s=22)`, `hix1_resmix_ln_f32(v=22,s=40)`, `hix1_swiglu_f32(v=10,s=14)`

</details>
