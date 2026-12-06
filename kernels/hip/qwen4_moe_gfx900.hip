#include "hix2_abi.h"
#include "hix1_gfx900_common.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_router_topk8_f32(Hix2Qwen4RouterTopk8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;

    __shared__ uint32_t sx_u32[2048];
    __shared__ float s_logits[512];

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(args.x_va) + static_cast<uint64_t>(t) * (H >> 1);
    const uint32_t h_words = H >> 1;
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(args.gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((args.gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 4u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            const uint4* sx4 = reinterpret_cast<const uint4*>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 64u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 64u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        const uint32_t n_chunks = (ne + 63u) >> 6;
        float max_v = -1.0e30f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 64u + lane;
            if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
        }
        max_v = hix2_wave_max_f32(max_v);

        float sum_exp = 0.0f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 64u + lane;
            if (e < ne) {
                const float ex = expf(s_logits[e] - max_v);
                s_logits[e] = ex;
                sum_exp += ex;
            }
        }
        sum_exp = hix2_wave_sum_f32(sum_exp);
        const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 64u + lane;
            if (e < ne) s_logits[e] *= inv_exp;
        }

        G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(t) * args.top_k;
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(t) * args.top_k;
        G_PTR(uint32_t) out_ids_mirror = (args.out_ids_mirror_va != 0ull)
            ? (reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_mirror_va) + static_cast<uint64_t>(t) * args.top_k)
            : nullptr;

        uint32_t used_mask = 0u;
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) {
            float bv = -1.0e30f;
            uint32_t be = 0xFFFFFFFFu;
            for (uint32_t j = 0u; j < n_chunks; ++j) {
                const uint32_t e = j * 64u + lane;
                if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                    const float p = s_logits[e];
                    if (p > bv || (p == bv && e < be)) {
                        bv = p;
                        be = e;
                    }
                }
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 64);
                const uint32_t oe = static_cast<uint32_t>(__shfl_xor(static_cast<int>(be), off, 64));
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    be = oe;
                }
            }
            if ((be & 63u) == lane && (be >> 6) < 8u) {
                used_mask |= (1u << (be >> 6));
            }
            if (lane == 0u) {
                out_ids[k] = be;
                if (out_ids_mirror != nullptr) out_ids_mirror[k] = be;
                const float w_sel = s_logits[be];
                out_wts[k] = w_sel;
                sum_w += w_sel;
            }
        }
        if (lane == 0u && args.norm_topk_prob != 0u) {
            const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (uint32_t k = 0u; k < args.top_k; ++k) out_wts[k] *= inv;
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void hix2_qwen4_router_topk8_from_logits_f32(Hix2Qwen4RouterFromLogitsArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u ||
        args.top_k == 0u || args.top_k > args.num_experts) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t ne = args.num_experts;
    const uint32_t n_chunks = (ne + 63u) >> 6;
    __shared__ float s_logits[512];

    G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(args.logits_va) + static_cast<uint64_t>(t) * ne;
    float max_v = -1.0e30f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 64u + lane;
        if (e < ne) {
            const float v = row[e];
            s_logits[e] = v;
            max_v = fmaxf(max_v, v);
        }
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 64u + lane;
        if (e < ne) {
            const float ex = expf(s_logits[e] - max_v);
            s_logits[e] = ex;
            sum_exp += ex;
        }
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 64u + lane;
        if (e < ne) s_logits[e] *= inv_exp;
    }

    G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_va) + static_cast<uint64_t>(t) * args.top_k;
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(args.out_weights_va) + static_cast<uint64_t>(t) * args.top_k;
    G_PTR(uint32_t) out_ids_mirror = (args.out_ids_mirror_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint32_t)>(args.out_ids_mirror_va) + static_cast<uint64_t>(t) * args.top_k)
        : nullptr;

    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 64u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float p = s_logits[e];
                if (p > bv || (p == bv && e < be)) {
                    bv = p;
                    be = e;
                }
            }
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oe = static_cast<uint32_t>(__shfl_xor(static_cast<int>(be), off, 64));
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if ((be & 63u) == lane && (be >> 6) < 8u) {
            used_mask |= (1u << (be >> 6));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            if (out_ids_mirror != nullptr) out_ids_mirror[k] = be;
            const float w_sel = s_logits[be];
            out_wts[k] = w_sel;
            sum_w += w_sel;
        }
    }
    if (lane == 0u && args.norm_topk_prob != 0u) {
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (uint32_t k = 0u; k < args.top_k; ++k) out_wts[k] *= inv;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_router_logits_w64_f32(Hix2Qwen4RouterLogitsW64Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t e = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    if (t >= args.m_tokens || e >= args.num_experts) return;

    const uint32_t H = hix2_readfirst_u32(args.hidden_size);
    G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) w_f16 = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_w_va) + static_cast<uint64_t>(e) * H;

    float acc = 0.0f;
    if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | reinterpret_cast<uint64_t>(w_f16)) & 15ull) == 0ull) {
        const uint32_t h_v4 = H >> 3;
        if (lane < h_v4) {
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_f16);
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(w_f16);
            uint4 xq = x4[lane];
            uint4 gq = hix2_load_uint4_slc(gw4 + lane, args.use_slc);
            for (uint32_t v = lane + 64u; v < h_v4; v += 64u) {
                const uint4 nxq = x4[v];
                const uint4 ngq = hix2_load_uint4_slc(gw4 + v, args.use_slc);
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
                xq = nxq;
                gq = ngq;
            }
            acc = hix2_dot2_u32(xq.x, gq.x, acc);
            acc = hix2_dot2_u32(xq.y, gq.y, acc);
            acc = hix2_dot2_u32(xq.z, gq.z, acc);
            acc = hix2_dot2_u32(xq.w, gq.w, acc);
        }
    } else if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_f16) | reinterpret_cast<uint64_t>(w_f16)) & 3ull) == 0ull) {
        const uint32_t h_words = H >> 1;
        G_CPTR(uint32_t) x2 = reinterpret_cast<G_CPTR(uint32_t)>(x_f16);
        G_CPTR(uint32_t) w2 = reinterpret_cast<G_CPTR(uint32_t)>(w_f16);
        if (args.use_slc != 0u) {
            for (uint32_t w = lane; w < h_words; w += 64u) {
                acc = hix2_dot2_u32(x2[w], __builtin_nontemporal_load(w2 + w), acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 64u) {
                acc = hix2_dot2_u32(x2[w], w2[w], acc);
            }
        }
    } else {
        for (uint32_t i = lane; i < H; i += 64u) {
            acc += hix2_h_bits2f(x_f16[i]) * hix2_h_bits2f(w_f16[i]);
        }
    }
    acc = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_logits_va)[static_cast<uint64_t>(t) * args.num_experts + e] = acc;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_combine_f16(Hix2Qwen4MoeCombineArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
    }
    const float sg = 1.0f / (1.0f + expf(-hix2_block_sum_256_f32(sg_dot, lds_red)));

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + static_cast<uint64_t>(t) * H;

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        out[i] = hix2_f2h_bits(acc);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_moe_hc_combine_f16(Hix2Qwen4MoeHcCombineArgs args) {
    __shared__ float lds_red[8];
    __shared__ float s_alpha[16];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.hc_count > 16u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t K = args.top_k;
    const uint32_t HC = args.hc_count;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_gate_w_va);
    float sg_dot = 0.0f;
    if ((H & 1u) == 0u && ((reinterpret_cast<uint64_t>(x_row) | reinterpret_cast<uint64_t>(sg_w)) & 3ull) == 0ull) {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
        const uint32_t n_pairs = H >> 1;
        for (uint32_t p = tid; p < n_pairs; p += 256u) {
            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
        }
    } else {
        for (uint32_t i = tid; i < H; i += 256u) {
            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
        }
    }
    const float sg = 1.0f / (1.0f + expf(-hix2_block_sum_256_f32(sg_dot, lds_red)));

    if (tid < HC) {
        const float inj_v = hix2_h_bits2f(
            reinterpret_cast<G_CPTR(uint16_t)>(args.inj_logits_va)[static_cast<uint64_t>(t) * HC + tid]) * args.inv_hc;
        s_alpha[tid] = 2.0f / (1.0f + expf(-inj_v));
    }
    __syncthreads();

    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(args.routed_outs_va) +
                              static_cast<uint64_t>(t) * K * H;
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(args.shared_out_va) + static_cast<uint64_t>(t) * H;
    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(args.router_wts_va) + static_cast<uint64_t>(t) * K;
    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(args.s_io_va) + static_cast<uint64_t>(t) * HC * H;

    for (uint32_t i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint32_t k = 0u; k < K; ++k) {
            acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
        }
        const float sub_f16 = hix2_round_f16_f(acc);
        for (uint32_t c = 0u; c < HC; ++c) {
            const uint64_t off = static_cast<uint64_t>(c) * H + i;
            const float cur = hix2_h_bits2f(s_io[off]);
            s_io[off] = hix2_f2h_bits(cur + s_alpha[c] * sub_f16);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_embed_int8_f16(Hix2Qwen4EmbedInt8Args args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t i = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (t >= args.m_tokens || i >= args.hidden_size) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;
    const int8_t q = reinterpret_cast<G_CPTR(int8_t)>(args.row_i8_va)[static_cast<uint64_t>(tok) * args.hidden_size + i];
    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.row_scale_va)[tok]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_f16_va)[static_cast<uint64_t>(t) * args.hidden_size + i] =
        hix2_f2h_bits(static_cast<float>(q) * sc);
}

// Native Wave64 Deterministic Ballot Counting Sort + CTA Schedule: grid=(1), block=(256)
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_sort_tiles_prefill(Hix2MoeSortTilesArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod = args.expert_mod;
    if (emod == 0u || emod > 512u) return;
    const uint32_t bm = args.tile_bm;
    const uint32_t* rids = reinterpret_cast<const uint32_t*>(args.router_ids_va);
    int32_t* sorted_ids = reinterpret_cast<int32_t*>(args.sorted_ids_va);
    Hix2MoeCtaInfo* cta_info = reinterpret_cast<Hix2MoeCtaInfo*>(args.cta_info_va);

    __shared__ uint32_t w_buf[4][512];
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_cta_off[512];

    for (uint32_t i = tid; i < 4u * emod; i += 256u) {
        const uint32_t w = i / emod;
        const uint32_t e = i - w * emod;
        w_buf[w][e] = 0u;
    }
    __syncthreads();

    const uint32_t per_wave = (((pairs + 3u) >> 2) + 63u) & ~63u;
    const uint32_t p_lo = wave * per_wave;
    const uint32_t p_hi = ((p_lo + per_wave) < pairs) ? (p_lo + per_wave) : pairs;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 64u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : 0xFFFFFFFFu;
        uint64_t rem = static_cast<uint64_t>(__ballot(p < p_hi));
        while (rem != 0ull) {
            const int leader = __ffsll(static_cast<long long>(rem)) - 1;
            const uint32_t target_e = static_cast<uint32_t>(__shfl(static_cast<int>(eid), leader, 64));
            const uint64_t mask = static_cast<uint64_t>(__ballot(p < p_hi && eid == target_e));
            if (lane == 0u) {
                w_buf[wave][target_e] += static_cast<uint32_t>(__popcll(mask));
            }
            rem &= ~mask;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t tot_ctas = 0u;
        for (uint32_t e = 0u; e < emod; ++e) {
            s_off[e] = acc;
            s_cta_off[e] = tot_ctas;
            uint32_t ecnt = 0u;
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t c = w_buf[w][e];
                w_buf[w][e] = acc + ecnt;
                ecnt += c;
            }
            s_cnt[e] = ecnt;
            acc += ecnt;
            tot_ctas += (ecnt + bm - 1u) / bm;
        }
        *reinterpret_cast<uint32_t*>(args.num_ctas_va) = tot_ctas;
    }
    __syncthreads();

    for (uint32_t e = tid; e < emod; e += 256u) {
        const uint32_t cnt = s_cnt[e];
        const uint32_t base_off = s_off[e];
        const uint32_t base_cta = s_cta_off[e];
        const uint32_t n_tiles = (cnt + bm - 1u) / bm;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t rem = cnt - t * bm;
            cta_info[base_cta + t].eid = static_cast<int32_t>(e);
            cta_info[base_cta + t].start = static_cast<int32_t>(base_off + t * bm);
            cta_info[base_cta + t].count = static_cast<int32_t>((rem < bm) ? rem : bm);
            cta_info[base_cta + t].pad = 0;
        }
    }

    const uint64_t lt_mask = (lane == 0u) ? 0ull : ((1ull << lane) - 1ull);
    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 64u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : 0xFFFFFFFFu;
        uint64_t rem = static_cast<uint64_t>(__ballot(p < p_hi));
        while (rem != 0ull) {
            const int leader = __ffsll(static_cast<long long>(rem)) - 1;
            const uint32_t target_e = static_cast<uint32_t>(__shfl(static_cast<int>(eid), leader, 64));
            const uint64_t mask = static_cast<uint64_t>(__ballot(p < p_hi && eid == target_e));
            const uint32_t base_w = w_buf[wave][target_e];
            if (p < p_hi && eid == target_e) {
                const uint32_t rank = static_cast<uint32_t>(__popcll(mask & lt_mask));
                sorted_ids[base_w + rank] = static_cast<int32_t>(p);
            }
            if (lane == 0u) {
                w_buf[wave][target_e] = base_w + static_cast<uint32_t>(__popcll(mask));
            }
            rem &= ~mask;
        }
    }
}
