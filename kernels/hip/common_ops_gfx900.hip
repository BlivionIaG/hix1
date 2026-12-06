#include "hix2_abi.h"
#include "hix1_gfx900_common.h"

namespace {

__device__ __forceinline__ void softcap_argmax_impl(
    float* __restrict__ logits,
    uint32_t n,
    float softcap,
    float* __restrict__ out_val,
    uint32_t* __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (softcap > 0.0f) {
            v = tanhf(v / softcap) * softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (out_val != nullptr) *out_val = s_val[0];
        if (out_idx != nullptr) *out_idx = s_idx[0];
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_rms_norm_f32_to_f16(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ weight,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    float eps,
    uint32_t pad) {
    (void)pad;
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t off = static_cast<uint64_t>(t) * hidden_size;

    float sq = 0.0f;
    for (uint32_t h = tid; h < hidden_size; h += 256u) {
        float v = x0[off + h];
        if (x1 != nullptr) v += x1[off + h];
        sq += v * v;
    }
    const float mean_sq = hix2_block_sum_256_f32(sq, lds_red) / static_cast<float>(hidden_size);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (uint32_t h = tid; h < hidden_size; h += 256u) {
        float v = x0[off + h];
        if (x1 != nullptr) v += x1[off + h];
        float y = v * inv_rms;
        if (weight != nullptr) y *= weight[h];
        if (out_f32 != nullptr) out_f32[off + h] = y;
        if (out_f16 != nullptr) out_f16[off + h] = hix2_f2h_bits(y);
    }
}

// Grid=((n_rows + 1)/2, m_tokens), Block=(64) -> 2 subwave32 rows per Wave64
extern "C" __global__ __launch_bounds__(64)
void hix2_dense_gemv_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t use_slc) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (t >= m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t subwave = tid >> 5;
    const uint32_t sublane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 2u + subwave;
    if (row >= n_rows) return;

    const uint16_t* x_f16 = x + static_cast<uint64_t>(t) * k_cols;
    const uint16_t* w_f16 = w + static_cast<uint64_t>(row) * k_cols;

    float acc = 0.0f;
    if ((k_cols & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | reinterpret_cast<uint64_t>(w_f16)) & 15ull) == 0ull) {
        const uint4* x_v4 = reinterpret_cast<const uint4*>(x_f16);
        const uint4* w_v4 = reinterpret_cast<const uint4*>(w_f16);
        const uint32_t n_v4 = k_cols >> 3;
        for (uint32_t p = sublane; p < n_v4; p += 32u) {
            const uint4 xv = x_v4[p];
            const uint4 wv = hix2_load_uint4_slc(w_v4 + p, use_slc);
            acc = hix2_dot2_u32(xv.x, wv.x, acc);
            acc = hix2_dot2_u32(xv.y, wv.y, acc);
            acc = hix2_dot2_u32(xv.z, wv.z, acc);
            acc = hix2_dot2_u32(xv.w, wv.w, acc);
        }
    } else {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_f16);
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_f16);
        const uint32_t n_pairs = k_cols / 2u;
        if (use_slc != 0u) {
            for (uint32_t p = sublane; p < n_pairs; p += 32u) {
                const uint32_t wv = __builtin_nontemporal_load(w_u32 + p);
                acc = hix2_dot2_u32(x_u32[p], wv, acc);
            }
        } else {
            for (uint32_t p = sublane; p < n_pairs; p += 32u) {
                acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
            }
        }
    }
    acc = hix2_subwave32_sum_f32(acc);
    if (sublane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(t) * n_rows + row;
        if (out_f32 != nullptr) out_f32[out_idx] = acc;
        if (out_f16 != nullptr) out_f16[out_idx] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_batched_dense_multi(Hix2BatchedDenseMultiArgs args) {
    __shared__ uint4 x_lds[HIX2_MAX_BATCH_DECODE][64];

    const uint32_t b_base = static_cast<uint32_t>(blockIdx.y) * HIX2_MAX_BATCH_DECODE;
    if (args.m_batch == 0u || b_base >= args.m_batch) return;
    const uint32_t B_rem = args.m_batch - b_base;
    const uint32_t B = (B_rem > HIX2_MAX_BATCH_DECODE) ? HIX2_MAX_BATCH_DECODE : B_rem;

    uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x);
    uint32_t seg_i = 0u;
    for (; seg_i < args.num_segs; ++seg_i) {
        const uint32_t seg_tiles = (args.segs[seg_i].n_rows + 3u) >> 2;
        if (tile_idx < seg_tiles) break;
        tile_idx -= seg_tiles;
    }
    if (seg_i >= args.num_segs) return;

    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t subwave = tid >> 5;
    const uint32_t sublane = tid & 31u;
    const uint32_t row = tile_idx * 4u + subwave;
    const bool row_valid = (row < seg.n_rows);
    const uint32_t k_cols = args.k_cols;

    float acc[HIX2_MAX_BATCH_DECODE];
    #pragma unroll
    for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) acc[b] = 0.0f;

    if (seg.w_scale_va == 0u) {
        const uint32_t n_v4_tot = (k_cols + 7u) >> 3;
        const uint16_t* x_base = reinterpret_cast<const uint16_t*>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_tot; k_v4_base += 32u) {
            const uint32_t total_items = B * 32u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 5;
                const uint32_t lv4 = idx & 31u;
                const uint32_t gv4 = k_v4_base + lv4;
                x_lds[b][lv4] = (gv4 < n_v4_tot)
                    ? reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(b) * seg.ldx)[gv4]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t gv4 = k_v4_base + sublane;
            const bool active_k = row_valid && (gv4 < n_v4_tot);
            const uint4 w4 = active_k ? hix2_load_uint4_slc(w_row + gv4, args.use_slc) : make_uint4(0u, 0u, 0u, 0u);

            if (active_k) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 xv = x_lds[b][sublane];
                    float s = acc[b];
                    s = hix2_dot2_u32(xv.x, w4.x, s);
                    s = hix2_dot2_u32(xv.y, w4.y, s);
                    s = hix2_dot2_u32(xv.z, w4.z, s);
                    s = hix2_dot2_u32(xv.w, w4.w, s);
                    acc[b] = s;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            if (seg.out_f32 != 0u) {
                float* out_f = reinterpret_cast<float*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = hix2_subwave32_sum_f32(acc[b]);
                    if (sublane == 0u) out_f[static_cast<uint64_t>(b) * seg.ldo + row] = tot;
                }
            } else {
                uint16_t* out_h = reinterpret_cast<uint16_t*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = hix2_subwave32_sum_f32(acc[b]);
                    if (sublane == 0u) out_h[static_cast<uint64_t>(b) * seg.ldo + row] = hix2_f2h_bits(tot);
                }
            }
        }
    } else {
        const uint32_t n_v4_w = (k_cols + 15u) >> 4;
        const uint32_t n_v4_x = (k_cols + 7u) >> 3;
        const uint16_t* x_base = reinterpret_cast<const uint16_t*>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_w; k_v4_base += 32u) {
            const uint32_t x_v4_base = k_v4_base * 2u;
            const uint32_t total_items = B * 64u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t lv4 = idx & 63u;
                const uint32_t gxv4 = x_v4_base + lv4;
                x_lds[b][lv4] = (gxv4 < n_v4_x)
                    ? reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(b) * seg.ldx)[gxv4]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t gv4_w = k_v4_base + sublane;
            const bool active_k = row_valid && (gv4_w < n_v4_w);
            if (active_k) {
                const uint4 w4 = hix2_load_uint4_slc(w_row + gv4_w, args.use_slc);
                const uint32_t neg1152 = 0xE480E480u;
                auto dec_pair = [&](uint32_t w_u8_4, uint32_t sel) -> uint32_t {
                    const __half2 h = __hadd2(
                        __builtin_bit_cast(__half2, hix2_v_perm_u32(0x64646464u, w_u8_4, sel)),
                        __builtin_bit_cast(__half2, neg1152));
                    return __builtin_bit_cast(uint32_t, h);
                };
                const uint32_t d0 = dec_pair(w4.x, 0x04010400u);
                const uint32_t d1 = dec_pair(w4.x, 0x04030402u);
                const uint32_t d2 = dec_pair(w4.y, 0x04010400u);
                const uint32_t d3 = dec_pair(w4.y, 0x04030402u);
                const uint32_t d4 = dec_pair(w4.z, 0x04010400u);
                const uint32_t d5 = dec_pair(w4.z, 0x04030402u);
                const uint32_t d6 = dec_pair(w4.w, 0x04010400u);
                const uint32_t d7 = dec_pair(w4.w, 0x04030402u);

                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 xa = x_lds[b][sublane * 2u + 0u];
                    const uint4 xb = x_lds[b][sublane * 2u + 1u];
                    float s = acc[b];
                    s = hix2_dot2_u32(xa.x, d0, s);
                    s = hix2_dot2_u32(xa.y, d1, s);
                    s = hix2_dot2_u32(xa.z, d2, s);
                    s = hix2_dot2_u32(xa.w, d3, s);
                    s = hix2_dot2_u32(xb.x, d4, s);
                    s = hix2_dot2_u32(xb.y, d5, s);
                    s = hix2_dot2_u32(xb.z, d6, s);
                    s = hix2_dot2_u32(xb.w, d7, s);
                    acc[b] = s;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            const float row_sc = reinterpret_cast<const float*>(seg.w_scale_va)[row];
            if (seg.out_f32 != 0u) {
                float* out_f = reinterpret_cast<float*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = hix2_subwave32_sum_f32(acc[b]) * row_sc;
                    if (sublane == 0u) out_f[static_cast<uint64_t>(b) * seg.ldo + row] = tot;
                }
            } else {
                uint16_t* out_h = reinterpret_cast<uint16_t*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = hix2_subwave32_sum_f32(acc[b]) * row_sc;
                    if (sublane == 0u) out_h[static_cast<uint64_t>(b) * seg.ldo + row] = hix2_f2h_bits(tot);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_accum_f32(
    const uint16_t* __restrict__ expert_outs,
    const float* __restrict__ topk_weights,
    float* __restrict__ out_f32,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k,
    uint32_t pad) {
    (void)pad;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256u + static_cast<uint64_t>(threadIdx.x);
    const uint64_t total = static_cast<uint64_t>(m_tokens) * hidden_size;
    if (idx >= total) return;
    const uint64_t t = idx / hidden_size;
    const uint64_t h = idx - t * hidden_size;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float w = topk_weights[t * top_k + k];
        const float v = hix2_h_bits2f(expert_outs[(t * top_k + k) * hidden_size + h]);
        acc += w * v;
    }
    out_f32[idx] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_moe_weighted_sum_f32(
    uint64_t expert_outs_va,
    uint64_t router_wts_va,
    uint64_t out_f32_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t top_k) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 32u;
    if (c >= hidden_size || m_base >= m_tokens) return;
    const uint32_t m_end = ((m_base + 32u) < m_tokens) ? (m_base + 32u) : m_tokens;
    const uint16_t* eo = reinterpret_cast<const uint16_t*>(expert_outs_va);
    const float* wts = reinterpret_cast<const float*>(router_wts_va);
    float* dst = reinterpret_cast<float*>(out_f32_va);
    for (uint32_t m = m_base; m < m_end; ++m) {
        const uint64_t p_base = static_cast<uint64_t>(m) * top_k;
        float s = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            s += wts[p_base + k] * hix2_h_bits2f(eo[(p_base + k) * hidden_size + c]);
        }
        dst[static_cast<uint64_t>(m) * hidden_size + c] = s;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_copy_f32(uint64_t src_va, uint64_t dst_va, uint32_t count) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i < count) reinterpret_cast<float*>(dst_va)[i] = reinterpret_cast<const float*>(src_va)[i];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_copy_bytes_u32(Hix2CopyBytesU32Args args) {
    const uint32_t tid_g = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride_g = static_cast<uint32_t>(gridDim.x) * 256u;
    const uint32_t count = args.count_u32;
    const uint32_t vec_cnt = count >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(args.src_va);
    uint4* dst4 = reinterpret_cast<uint4*>(args.dst_va);
    for (uint32_t i = tid_g; i < vec_cnt; i += stride_g) dst4[i] = src4[i];
    const uint32_t tail_base = vec_cnt << 2;
    const uint32_t* src1 = reinterpret_cast<const uint32_t*>(args.src_va);
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(args.dst_va);
    for (uint32_t i = tail_base + tid_g; i < count; i += stride_g) dst1[i] = src1[i];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batch_copy_u32(Hix2BatchCopyArgs args) {
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    if (bid >= args.num_descs) return;
    const Hix2BatchCopyDesc d = reinterpret_cast<G_CPTR(Hix2BatchCopyDesc)>(args.descs_va)[bid];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t count = d.count_u32;
    const uint32_t vec_cnt = (((d.dst_va | d.src_va) & 15ull) == 0ull) ? (count >> 2) : 0u;
    uint4* dst4 = reinterpret_cast<uint4*>(d.dst_va);
    if (d.src_va == 0ull) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) dst4[i] = zero4;
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(d.dst_va);
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) dst1[i] = 0u;
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(d.src_va);
        for (uint32_t i = tid; i < vec_cnt; i += 256u) dst4[i] = src4[i];
        const uint32_t* src1 = reinterpret_cast<const uint32_t*>(d.src_va);
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(d.dst_va);
        for (uint32_t i = (vec_cnt << 2) + tid; i < count; i += 256u) dst1[i] = src1[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_f32(Hix2SoftcapArgmaxArgs args) {
    softcap_argmax_impl(
        reinterpret_cast<float*>(args.logits_va),
        args.vocab_size,
        args.softcap,
        nullptr,
        reinterpret_cast<uint32_t*>(args.out_tok_va));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_val_f32(
    uint64_t logits_va,
    uint64_t out_val_va,
    uint64_t out_idx_va,
    uint32_t vocab_size,
    float softcap) {
    softcap_argmax_impl(
        reinterpret_cast<float*>(logits_va),
        vocab_size,
        softcap,
        reinterpret_cast<float*>(out_val_va),
        reinterpret_cast<uint32_t*>(out_idx_va));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batched_softcap_argmax(Hix2BatchedSoftcapArgmaxArgs args) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= args.m_batch) return;
    float* logits = reinterpret_cast<float*>(args.logits_va) + static_cast<uint64_t>(b) * args.vocab_size;
    uint32_t* out_tok = reinterpret_cast<uint32_t*>(args.out_tok_va) + b;
    softcap_argmax_impl(logits, args.vocab_size, args.softcap, nullptr, out_tok);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_part_f32(Hix2SoftcapArgmaxPartArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride_g = static_cast<uint32_t>(gridDim.x) * 256u;
    const uint32_t n = args.vocab_size;
    float* logits = reinterpret_cast<float*>(args.logits_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = bid * 256u + tid; i < n; i += stride_g) {
        float v = logits[i];
        if (args.softcap > 0.0f) {
            v = tanhf(v / args.softcap) * args.softcap;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        reinterpret_cast<float*>(args.part_val_va)[bid] = s_val[0];
        reinterpret_cast<uint32_t*>(args.part_idx_va)[bid] = s_idx[0];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_softcap_argmax_final_f32(Hix2SoftcapArgmaxFinalArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.num_parts;
    const float* part_val = reinterpret_cast<const float*>(args.part_val_va);
    const uint32_t* part_idx = reinterpret_cast<const uint32_t*>(args.part_idx_va);

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = part_val[i];
        const uint32_t idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *reinterpret_cast<uint32_t*>(args.out_tok_va) = s_idx[0];
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_sample_logits_f32(Hix2SampleLogitsArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_win_tid;
    __shared__ float s_thr;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.vocab_size;
    if (n == 0u) return;
    const float sc = args.softcap;
    float* logits = reinterpret_cast<float*>(args.logits_va);

    float bv = -1.0e30f;
    float mv = 1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (isnan(v)) v = -1.0e30f;
        if (sc > 0.0f) {
            v = tanhf(v / sc) * sc;
            logits[i] = v;
        }
        if (v < mv) mv = v;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_cnt[tid] = bi;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_cnt[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_cnt[tid])) {
                s_val[tid] = ov;
                s_cnt[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float g_max = s_val[0];
    const uint32_t argmax_i = s_cnt[0];
    if (args.temperature <= 0.0f || args.top_k == 1u) {
        if (tid == 0u) *reinterpret_cast<uint32_t*>(args.out_tok_va) = argmax_i;
        return;
    }

    s_val[tid] = mv;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] < s_val[tid]) s_val[tid] = s_val[tid + stride];
        }
        __syncthreads();
    }
    const float g_min = s_val[0];

    float l_thr = g_min - 1.0f;
    if (args.top_k > 0u && args.top_k < n) {
        float lo = g_min;
        float hi = g_max;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t ge = 0u;
            for (uint32_t i = tid; i < n; i += 256u) {
                if (logits[i] >= mid) ++ge;
            }
            s_cnt[tid] = ge;
            __syncthreads();
            for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
                if (tid < stride) s_cnt[tid] += s_cnt[tid + stride];
                __syncthreads();
            }
            if (s_cnt[0] >= args.top_k) lo = mid; else hi = mid;
        }
        l_thr = lo;
    }

    const float inv_t = 1.0f / args.temperature;
    float sum_k = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= l_thr) sum_k += expf((v - g_max) * inv_t);
    }
    s_val[tid] = sum_k;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_val[tid] += s_val[tid + stride];
        __syncthreads();
    }
    const float tot_k = s_val[0];

    if (args.top_p > 0.0f && args.top_p < 1.0f && tot_k > 0.0f) {
        float lo = l_thr;
        float hi = g_max;
        const float target_sum = args.top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= mid) partial += expf((v - g_max) * inv_t);
            }
            s_val[tid] = partial;
            __syncthreads();
            for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
                if (tid < stride) s_val[tid] += s_val[tid + stride];
                __syncthreads();
            }
            if (s_val[0] >= target_sum) lo = mid; else hi = mid;
        }
        l_thr = lo;
    }
    if (tid == 0u) s_thr = l_thr;
    __syncthreads();
    const float final_thr = s_thr;

    float my_w = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= final_thr) my_w += expf((v - g_max) * inv_t);
    }
    s_val[tid] = my_w;
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < 256u; ++t) {
            acc += s_val[t];
            s_val[t] = acc;
        }
        const float tot_f = acc;
        const float u = (args.rand_u01 < 0.0f) ? 0.0f : ((args.rand_u01 >= 1.0f) ? 0.99999994f : args.rand_u01);
        const float tgt = u * tot_f;
        uint32_t wtid = 255u;
        for (uint32_t t = 0u; t < 256u; ++t) {
            if (s_val[t] >= tgt && (s_val[t] > (t == 0u ? 0.0f : s_val[t - 1u]))) {
                wtid = t;
                break;
            }
        }
        s_win_tid = wtid;
    }
    __syncthreads();

    if (tid == s_win_tid) {
        const float tot_f = s_val[255];
        if (!(tot_f > 0.0f)) {
            *reinterpret_cast<uint32_t*>(args.out_tok_va) = argmax_i;
            return;
        }
        const float u = (args.rand_u01 < 0.0f) ? 0.0f : ((args.rand_u01 >= 1.0f) ? 0.99999994f : args.rand_u01);
        const float tgt = u * tot_f;
        float cdf = (tid == 0u) ? 0.0f : s_val[tid - 1u];
        uint32_t picked = argmax_i;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= final_thr) {
                cdf += expf((v - g_max) * inv_t);
                picked = i;
                if (cdf >= tgt) break;
            }
        }
        *reinterpret_cast<uint32_t*>(args.out_tok_va) = picked;
    }
}

// 64x64x16 LDS-tiled FP16 GEMM (X[M,K] x W[N,K]^T -> out_f16/out_f32[M,N]).
// Grid=((n_rows + 63)/64, (m_tokens + 63)/64, 1), Block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_dense_gemm_f16(Hix2DenseGemmF16Args args) {
    __shared__ float As[16][68];
    __shared__ float Bs[16][68];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t n_base = static_cast<uint32_t>(blockIdx.x) * 64u;
    if (m_base >= args.m_tokens || n_base >= args.n_rows) return;

    const uint32_t M = args.m_tokens;
    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    G_CPTR(uint16_t) __restrict__ X = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint16_t) __restrict__ W = reinterpret_cast<G_CPTR(uint16_t)>(args.w_va);

    const uint32_t l_row = tid >> 2;
    const uint32_t l_col = (tid & 3u) << 2;
    const uint32_t ty = tid >> 4;
    const uint32_t tx = tid & 15u;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const uint32_t m_load = m_base + l_row;
    const uint32_t n_load = n_base + l_row;
    const bool vec_aligned = ((K & 3u) == 0u) && (((args.x_va | args.w_va) & 7ull) == 0ull);

    for (uint32_t kb = 0u; kb < K; kb += 16u) {
        if (m_load < M && kb + l_col < K) {
            G_CPTR(uint16_t) xp = X + static_cast<uint64_t>(m_load) * K + kb + l_col;
            if (vec_aligned && kb + l_col + 3u < K) {
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp);
                As[l_col + 0u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(xv.x & 0xFFFFu));
                As[l_col + 1u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(xv.x >> 16));
                As[l_col + 2u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(xv.y & 0xFFFFu));
                As[l_col + 3u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(xv.y >> 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    As[l_col + j][l_row] = (kb + l_col + j < K) ? hix2_h_bits2f(xp[j]) : 0.0f;
                }
            }
        } else {
            As[l_col + 0u][l_row] = 0.0f;
            As[l_col + 1u][l_row] = 0.0f;
            As[l_col + 2u][l_row] = 0.0f;
            As[l_col + 3u][l_row] = 0.0f;
        }

        if (n_load < N && kb + l_col < K) {
            G_CPTR(uint16_t) wp = W + static_cast<uint64_t>(n_load) * K + kb + l_col;
            if (vec_aligned && kb + l_col + 3u < K) {
                const uint2 wv = *reinterpret_cast<G_CPTR(uint2)>(wp);
                Bs[l_col + 0u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(wv.x & 0xFFFFu));
                Bs[l_col + 1u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(wv.x >> 16));
                Bs[l_col + 2u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(wv.y & 0xFFFFu));
                Bs[l_col + 3u][l_row] = hix2_h_bits2f(static_cast<uint16_t>(wv.y >> 16));
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    Bs[l_col + j][l_row] = (kb + l_col + j < K) ? hix2_h_bits2f(wp[j]) : 0.0f;
                }
            }
        } else {
            Bs[l_col + 0u][l_row] = 0.0f;
            Bs[l_col + 1u][l_row] = 0.0f;
            Bs[l_col + 2u][l_row] = 0.0f;
            Bs[l_col + 3u][l_row] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const float a0 = As[kk][ty + 0u];
            const float a1 = As[kk][ty + 16u];
            const float a2 = As[kk][ty + 32u];
            const float a3 = As[kk][ty + 48u];

            const float b0 = Bs[kk][tx + 0u];
            const float b1 = Bs[kk][tx + 16u];
            const float b2 = Bs[kk][tx + 32u];
            const float b3 = Bs[kk][tx + 48u];

            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
        }
        __syncthreads();
    }

    G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va);
    G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_f32_va);

    auto store_elem = [&](uint32_t rm, uint32_t rn, float val) {
        if (rm < M && rn < N) {
            const uint64_t idx = static_cast<uint64_t>(rm) * N + rn;
            if (out32 != nullptr) out32[idx] = val;
            if (out16 != nullptr) out16[idx] = hix2_f2h_bits(val);
        }
    };

    const uint32_t r0 = m_base + ty + 0u;
    const uint32_t r1 = m_base + ty + 16u;
    const uint32_t r2 = m_base + ty + 32u;
    const uint32_t r3 = m_base + ty + 48u;
    const uint32_t d0 = n_base + tx + 0u;
    const uint32_t d1 = n_base + tx + 16u;
    const uint32_t d2 = n_base + tx + 32u;
    const uint32_t d3 = n_base + tx + 48u;

    store_elem(r0, d0, c00); store_elem(r0, d1, c01); store_elem(r0, d2, c02); store_elem(r0, d3, c03);
    store_elem(r1, d0, c10); store_elem(r1, d1, c11); store_elem(r1, d2, c12); store_elem(r1, d3, c13);
    store_elem(r2, d0, c20); store_elem(r2, d1, c21); store_elem(r2, d2, c22); store_elem(r2, d3, c23);
    store_elem(r3, d0, c30); store_elem(r3, d1, c31); store_elem(r3, d2, c32); store_elem(r3, d3, c33);
}
