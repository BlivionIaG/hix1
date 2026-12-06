#include "hix2_abi.h"
#include "hix1_hi2_v5_gfx900.h"

static constexpr int kV5GemvThreads = 64;
static constexpr int kV5GemmBM = 32;
static constexpr int kV5GemmBN = 256;
static constexpr int kV5GemmBK = 128;
static constexpr int kV5GemmNT = 256;

// ---------------------------------------------------------------------------
// 1. Fused (Optional SwiGLU) + inv_col_scale + FWHT-{128,256,512} + INT8 Quant
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8(Hix2FwhtQuantI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.n_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t subwave = tid >> 5;
    const uint32_t sublane = tid & 31u;

    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    uint32_t rot_in = args.rot_in;

    if (args.experts_desc_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
        if (raw_eid == 0xFFFFFFFFu) return;
        const uint32_t eid = raw_eid % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t k_cols = args.k_cols;
    const uint32_t tiles = k_cols >> 7;
    const uint32_t sw_mode = args.swiglu_mode;
    const uint32_t seed = args.seed;

    __shared__ float lds_fwht[8][128];
    __shared__ float s_am[8];

    auto load_and_rot_tile = [&](uint32_t t, float (&a)[4]) {
        if (t < tiles) {
            const uint32_t base_c = t * 128u + sublane * 4u;
            if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
                G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * k_cols;
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
                const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = base_c + static_cast<uint32_t>(i);
                    float v = hix2_h_bits2f(xh[i]);
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                    a[i] = v * hix2_rademacher_sign(seed, col_off + c);
                }
            } else {
                G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
                G_CPTR(uint16_t) up = gp + k_cols;
                const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
                const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
                const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv);
                const uint16_t* uh = reinterpret_cast<const uint16_t*>(&uv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = base_c + static_cast<uint32_t>(i);
                    const float g = hix2_h_bits2f(gh[i]);
                    const float u = hix2_h_bits2f(uh[i]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    float v = (sw_mode == HIX2_ACT_SWIGLU_SOFTCAPPED)
                        ? hix2_round_f16_f((tanhf(g / args.gate_cap) * args.gate_cap) * sig *
                                           (tanhf(u / args.up_cap) * args.up_cap))
                        : hix2_round_f16_f((g * sig) * u);
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                    a[i] = v * hix2_rademacher_sign(seed, col_off + c);
                }
            }
        } else {
            a[0] = 0.0f;
            a[1] = 0.0f;
            a[2] = 0.0f;
            a[3] = 0.0f;
        }
        hix2_fwht_rot_in_256_512(a, subwave, sublane, rot_in, lds_fwht);
    };

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    float am = 0.0f;
    if (tiles <= 32u) {
        float regs[4][4];
        uint32_t n_owned = 0u;
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + subwave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles && n_owned < 4u) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    regs[n_owned][i] = tmp[i];
                    am = fmaxf(am, fabsf(tmp[i]));
                }
                ++n_owned;
            }
        }
        am = hix2_subwave32_max_f32(am);
        if (sublane == 0u) s_am[subwave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        uint32_t idx = 0u;
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + subwave;
            if (t < tiles && idx < 4u) {
                const uint32_t base_c = t * 128u + sublane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_v5_pack_i8x4(regs[idx][0], regs[idx][1], regs[idx][2], regs[idx][3], inv);
                ++idx;
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    } else {
        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + subwave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
            }
        }
        am = hix2_subwave32_max_f32(am);
        if (sublane == 0u) s_am[subwave] = am;
        __syncthreads();

        float tok_am = s_am[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

        for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
            const uint32_t t = t_base + subwave;
            float tmp[4];
            load_and_rot_tile(t, tmp);
            if (t < tiles) {
                const uint32_t base_c = t * 128u + sublane * 4u;
                *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                    hix2_v5_pack_i8x4(tmp[0], tmp[1], tmp[2], tmp[3], inv);
            }
        }
        if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
// 2. Shared Output Unrotation (2 subwave-32 tiles per Wave64, 0 LDS)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_v5_unrot_out_128(Hix2UnrotOut128Args args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (tid >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = wave_idx / tiles_per_tok;
    const uint32_t t = wave_idx % tiles_per_tok;
    const uint32_t sublane = tid & 31u;
    const uint32_t tile_col = t * 128u + sublane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;

    float a[4];
    if (args.is_f32 != 0u) {
        const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.in_va) + off);
        a[0] = iv.x;
        a[1] = iv.y;
        a[2] = iv.z;
        a[3] = iv.w;
    } else {
        const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(args.in_va) + off);
        const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
    }

    hix2_fwht128_subwave32_regs(a, sublane);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= hix2_rademacher_sign(args.seed, args.row_off + tile_col + static_cast<uint32_t>(i));
    }

    if (args.is_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + off) =
            make_float4(a[0], a[1], a[2], a[3]);
    } else {
        const uint32_t lo = hix2_pack_h2_bits(a[0], a[1]);
        const uint32_t hi = hix2_pack_h2_bits(a[2], a[3]);
        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + off) = make_uint2(lo, hi);
    }
}

__device__ __forceinline__ uint16_t v5_scale_to_f16(int32_t acc, float rs, float xs) {
    float prod = static_cast<float>(acc) * (rs * xs);
    asm volatile("" : "+v"(prod));
    return hix2_f2h_bits(prod);
}

// ---------------------------------------------------------------------------
// 3. Zero-LDS Decode GEMV A8 (R_GROUP=64 uniform blocks, Wave64 coalesced)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kV5GemvThreads)
void hix2_v5_gemv_a8(Hix2V5GemvA8Args args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const bool is_routed = (args.router_ids_va != 0ull);

    uint32_t m_base = 0u;
    uint32_t n_m = 1u;
    uint32_t pid = 0u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);

    if (is_routed) {
        pid = static_cast<uint32_t>(blockIdx.y);
        if (pid >= args.m_tokens) return;
        const uint32_t eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod);
        desc = &desc[eid];
        m_base = hix2_readfirst_u32((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid);
        n_m = 1u;
    } else {
        m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
        if (m_base >= args.m_tokens) return;
        const uint32_t rem_m = args.m_tokens - m_base;
        n_m = (rem_m < 4u) ? rem_m : 4u;
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + tid;
    if (row >= r_total) return;

    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;

    G_CPTR(int32_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    const uint32_t use_slc = args.use_slc;

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    int32_t acc2 = 0;
    int32_t acc3 = 0;

    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        G_CPTR(uint32_t) w_p = w_blk + tid;
        if (n_m == 1u) {
            if (n_it > 0u) {
                uint32_t w0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                uint32_t w1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                uint32_t w2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                uint32_t w3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                uint4 x0 = x_v4[0u];
                w_p += 256u;
                for (uint32_t wi = 1u; wi < n_it; ++wi, w_p += 256u) {
                    const uint32_t nw0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                    const uint32_t nw1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                    const uint32_t nw2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                    const uint32_t nw3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                    const uint4 nx0 = x_v4[wi];
                    acc0 = sdot4_i8(static_cast<int32_t>(w0), static_cast<int32_t>(x0.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w1), static_cast<int32_t>(x0.y), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w2), static_cast<int32_t>(x0.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w3), static_cast<int32_t>(x0.w), acc0);
                    w0 = nw0;
                    w1 = nw1;
                    w2 = nw2;
                    w3 = nw3;
                    x0 = nx0;
                }
                acc0 = sdot4_i8(static_cast<int32_t>(w0), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w1), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w2), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w3), static_cast<int32_t>(x0.w), acc0);
            }
        } else {
            for (uint32_t wi = 0u; wi < n_it; ++wi, w_p += 256u) {
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc(w_p + 0u, use_slc));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc(w_p + 64u, use_slc));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc(w_p + 128u, use_slc));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc(w_p + 192u, use_slc));

                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                if (n_m > 1u) {
                    const uint4 x1 = x_v4[1u * n_it + wi];
                    acc1 = sdot4_i8(w0, static_cast<int32_t>(x1.x), acc1);
                    acc1 = sdot4_i8(w1, static_cast<int32_t>(x1.y), acc1);
                    acc1 = sdot4_i8(w2, static_cast<int32_t>(x1.z), acc1);
                    acc1 = sdot4_i8(w3, static_cast<int32_t>(x1.w), acc1);
                }
                if (n_m > 2u) {
                    const uint4 x2 = x_v4[2u * n_it + wi];
                    acc2 = sdot4_i8(w0, static_cast<int32_t>(x2.x), acc2);
                    acc2 = sdot4_i8(w1, static_cast<int32_t>(x2.y), acc2);
                    acc2 = sdot4_i8(w2, static_cast<int32_t>(x2.z), acc2);
                    acc2 = sdot4_i8(w3, static_cast<int32_t>(x2.w), acc2);
                }
                if (n_m > 3u) {
                    const uint4 x3 = x_v4[3u * n_it + wi];
                    acc3 = sdot4_i8(w0, static_cast<int32_t>(x3.x), acc3);
                    acc3 = sdot4_i8(w1, static_cast<int32_t>(x3.y), acc3);
                    acc3 = sdot4_i8(w2, static_cast<int32_t>(x3.z), acc3);
                    acc3 = sdot4_i8(w3, static_cast<int32_t>(x3.w), acc3);
                }
            }
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8);
        if (n_m == 1u) {
            G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
            G_CPTR(uint32_t) w_p = w_blk + tid;
            uint32_t wi = 0u;
            if (nw >= 4u) {
                uint32_t w0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                uint32_t w1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                uint32_t w2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                uint32_t w3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                uint4 xa = x_v4[0u];
                uint4 xb = x_v4[1u];
                w_p += 256u;
                wi = 4u;
                for (; wi + 3u < nw; wi += 4u, w_p += 256u) {
                    const uint32_t nw0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                    const uint32_t nw1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                    const uint32_t nw2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                    const uint32_t nw3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                    const uint4 nxa = x_v4[(wi >> 1) + 0u];
                    const uint4 nxb = x_v4[(wi >> 1) + 1u];
                    uint32_t q0, q1;
                    hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.y), acc0);
                    hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.w), acc0);
                    hix2_v5_unpack_i4_2(w2, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.y), acc0);
                    hix2_v5_unpack_i4_2(w3, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.w), acc0);
                    w0 = nw0;
                    w1 = nw1;
                    w2 = nw2;
                    w3 = nw3;
                    xa = nxa;
                    xb = nxb;
                }
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.y), acc0);
                hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.w), acc0);
                hix2_v5_unpack_i4_2(w2, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.y), acc0);
                hix2_v5_unpack_i4_2(w3, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.w), acc0);
            }
            for (; wi < nw; ++wi, w_p += 64u) {
                const uint32_t w = hix2_load_u32_slc(w_p, use_slc);
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
                const uint2 x0 = x_v2[wi];
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
            }
        } else {
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(wi) * 64u + tid, use_slc);
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
                const uint2 x0 = x_v2[wi];
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
                if (n_m > 1u) {
                    const uint2 x1 = x_v2[1u * nw + wi];
                    acc1 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x1.x), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x1.y), acc1);
                }
                if (n_m > 2u) {
                    const uint2 x2 = x_v2[2u * nw + wi];
                    acc2 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x2.x), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x2.y), acc2);
                }
                if (n_m > 3u) {
                    const uint2 x3 = x_v2[3u * nw + wi];
                    acc3 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x3.x), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x3.y), acc3);
                }
            }
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = 0u; gi < ng; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + tid, use_slc);
            const uint32_t w1 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + tid, use_slc);
            const uint32_t w2 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + tid, use_slc);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            const uint4 xa0 = x_v4[gi * 2u + 0u];
            const uint4 xb0 = x_v4[gi * 2u + 1u];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa0.w), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb0.w), acc0);
            if (n_m > 1u) {
                const uint4 xa1 = x_v4[1u * x4_stride + gi * 2u + 0u];
                const uint4 xb1 = x_v4[1u * x4_stride + gi * 2u + 1u];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa1.w), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 xa2 = x_v4[2u * x4_stride + gi * 2u + 0u];
                const uint4 xb2 = x_v4[2u * x4_stride + gi * 2u + 1u];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa2.w), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 xa3 = x_v4[3u * x4_stride + gi * 2u + 0u];
                const uint4 xb3 = x_v4[3u * x4_stride + gi * 2u + 1u];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa3.w), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb3.w), acc3);
            }
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(wi) * 64u + tid, use_slc);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
            if (n_m > 1u) {
                const uint4 x1 = x_v4[1u * nw + wi];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 x2 = x_v4[2u * nw + wi];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 x3 = x_v4[3u * nw + wi];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x3.w), acc3);
            }
        }
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);
    const uint64_t out_row_base = is_routed ? static_cast<uint64_t>(pid) : static_cast<uint64_t>(m_base);

    if (args.out_f32 != 0u) {
        G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        out32[(out_row_base + 0ull) * out_stride + row] = static_cast<float>(acc0) * (rs * x_sc[m_base + 0u]);
        if (n_m > 1u) out32[(out_row_base + 1ull) * out_stride + row] = static_cast<float>(acc1) * (rs * x_sc[m_base + 1u]);
        if (n_m > 2u) out32[(out_row_base + 2ull) * out_stride + row] = static_cast<float>(acc2) * (rs * x_sc[m_base + 2u]);
        if (n_m > 3u) out32[(out_row_base + 3ull) * out_stride + row] = static_cast<float>(acc3) * (rs * x_sc[m_base + 3u]);
    } else {
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        out16[(out_row_base + 0ull) * out_stride + row] = v5_scale_to_f16(acc0, rs, x_sc[m_base + 0u]);
        if (n_m > 1u) out16[(out_row_base + 1ull) * out_stride + row] = v5_scale_to_f16(acc1, rs, x_sc[m_base + 1u]);
        if (n_m > 2u) out16[(out_row_base + 2ull) * out_stride + row] = v5_scale_to_f16(acc2, rs, x_sc[m_base + 2u]);
        if (n_m > 3u) out16[(out_row_base + 3ull) * out_stride + row] = v5_scale_to_f16(acc3, rs, x_sc[m_base + 3u]);
    }
}

// ---------------------------------------------------------------------------
// 3b. 4-Wave Split-K Decode GEMV A8 (m == 1, 256 threads/WG = 4 Wave64s along K)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_k4(Hix2V5GemvA8Args args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const bool is_routed = (args.router_ids_va != 0ull);

    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);
    uint32_t m_base = hix2_readfirst_u32(pid);
    if (is_routed) {
        const uint32_t eid = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod);
        desc = &desc[eid];
        m_base = hix2_readfirst_u32((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid);
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t g_r = (r_total + 63u) >> 6;
    if (g >= g_r) return;

    const uint32_t row = g * 64u + lane;
    const bool row_active = (row < r_total);

    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;

    G_CPTR(int32_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    const uint32_t use_slc = args.use_slc;

    int32_t acc0 = 0;
    if (row_active) {
        if (nb == 8u) {
            const uint32_t n_it = k_cols >> 4;
            const uint32_t wi_start = (n_it * wave) >> 2;
            const uint32_t wi_end = (n_it * (wave + 1u)) >> 2;
            G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
            G_CPTR(uint32_t) w_p = w_blk + static_cast<uint64_t>(wi_start) * 256u + lane;
            if (wi_start < wi_end) {
                uint32_t w0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                uint32_t w1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                uint32_t w2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                uint32_t w3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                uint4 x0 = x_v4[wi_start];
                w_p += 256u;
                for (uint32_t wi = wi_start + 1u; wi < wi_end; ++wi, w_p += 256u) {
                    const uint32_t nw0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                    const uint32_t nw1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                    const uint32_t nw2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                    const uint32_t nw3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                    const uint4 nx0 = x_v4[wi];
                    acc0 = sdot4_i8(static_cast<int32_t>(w0), static_cast<int32_t>(x0.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w1), static_cast<int32_t>(x0.y), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w2), static_cast<int32_t>(x0.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(w3), static_cast<int32_t>(x0.w), acc0);
                    w0 = nw0;
                    w1 = nw1;
                    w2 = nw2;
                    w3 = nw3;
                    x0 = nx0;
                }
                acc0 = sdot4_i8(static_cast<int32_t>(w0), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w1), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w2), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(w3), static_cast<int32_t>(x0.w), acc0);
            }
        } else if (nb == 4u) {
            const uint32_t nw = k_cols >> 3;
            const uint32_t wi_start = (nw * wave) >> 2;
            const uint32_t wi_end = (nw * (wave + 1u)) >> 2;
            const uint32_t cb0 = desc->cb4_i8[0];
            const uint32_t cb1 = desc->cb4_i8[1];
            const uint32_t cb2 = desc->cb4_i8[2];
            const uint32_t cb3 = desc->cb4_i8[3];
            G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8);
            G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
            G_CPTR(uint32_t) w_p = w_blk + static_cast<uint64_t>(wi_start) * 64u + lane;
            uint32_t wi = wi_start;
            if ((wi & 1u) == 0u && (wi + 3u < wi_end)) {
                uint32_t w0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                uint32_t w1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                uint32_t w2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                uint32_t w3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                uint4 xa = x_v4[(wi >> 1) + 0u];
                uint4 xb = x_v4[(wi >> 1) + 1u];
                w_p += 256u;
                wi += 4u;
                for (; wi + 3u < wi_end; wi += 4u, w_p += 256u) {
                    const uint32_t nw0 = hix2_load_u32_slc(w_p + 0u, use_slc);
                    const uint32_t nw1 = hix2_load_u32_slc(w_p + 64u, use_slc);
                    const uint32_t nw2 = hix2_load_u32_slc(w_p + 128u, use_slc);
                    const uint32_t nw3 = hix2_load_u32_slc(w_p + 192u, use_slc);
                    const uint4 nxa = x_v4[(wi >> 1) + 0u];
                    const uint4 nxb = x_v4[(wi >> 1) + 1u];
                    uint32_t q0, q1;
                    hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.y), acc0);
                    hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.w), acc0);
                    hix2_v5_unpack_i4_2(w2, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.x), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.y), acc0);
                    hix2_v5_unpack_i4_2(w3, cb0, cb1, cb2, cb3, q0, q1);
                    acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.z), acc0);
                    acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.w), acc0);
                    w0 = nw0;
                    w1 = nw1;
                    w2 = nw2;
                    w3 = nw3;
                    xa = nxa;
                    xb = nxb;
                }
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.y), acc0);
                hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xa.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xa.w), acc0);
                hix2_v5_unpack_i4_2(w2, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.y), acc0);
                hix2_v5_unpack_i4_2(w3, cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xb.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xb.w), acc0);
            }
            for (; wi < wi_end; ++wi, w_p += 64u) {
                const uint32_t w = hix2_load_u32_slc(w_p, use_slc);
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
                const uint2 x0 = x_v2[wi];
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
            }
        } else if (nb == 3u) {
            const uint32_t ng = k_cols >> 5;
            const uint32_t gi_start = (ng * wave) >> 2;
            const uint32_t gi_end = (ng * (wave + 1u)) >> 2;
            const uint32_t cb3_pos = desc->cb3_i8_pos;
            const uint32_t cb3_neg = desc->cb3_i8_neg;
            G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
            for (uint32_t gi = gi_start; gi < gi_end; ++gi) {
                const uint32_t w0 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + lane, use_slc);
                const uint32_t w1 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + lane, use_slc);
                const uint32_t w2 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + lane, use_slc);
                uint32_t q[8];
                hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
                const uint4 xa0 = x_v4[gi * 2u + 0u];
                const uint4 xb0 = x_v4[gi * 2u + 1u];
                acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa0.w), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb0.w), acc0);
            }
        } else {
            const uint32_t nw = k_cols >> 4;
            const uint32_t wi_start = (nw * wave) >> 2;
            const uint32_t wi_end = (nw * (wave + 1u)) >> 2;
            const uint32_t cb2_i8 = desc->cb2_i8;
            G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
            for (uint32_t wi = wi_start; wi < wi_end; ++wi) {
                const uint32_t w = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(wi) * 64u + lane, use_slc);
                uint32_t q[4];
                hix2_v5_unpack_i2_4(w, cb2_i8, q);
                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
            }
        }
    }

    __shared__ int32_t s_acc[4][64];
    s_acc[wave][lane] = acc0;
    __syncthreads();

    if (wave == 0u && row_active) {
        const int32_t total = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
        const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
        const float xs = x_sc[m_base];
        const uint64_t out_row_base = is_routed ? static_cast<uint64_t>(pid) : static_cast<uint64_t>(m_base);
        const uint64_t out_idx = out_row_base * static_cast<uint64_t>(args.out_stride) + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[out_idx] = static_cast<float>(total) * (rs * xs);
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_idx] = v5_scale_to_f16(total, rs, xs);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Native Wave64 Prefill GEMM A8: BM=32, BN=256 (4x64 rows), BK=128, NT=256
// ---------------------------------------------------------------------------
template <bool SPLIT_K>
__device__ __forceinline__ void v5_gemm_a8_impl(Hix2V5GemmA8Args args) {
    const bool is_routed = (args.cta_info_va != 0ull);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = ci.start;
        ci_count = ci.count;
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
        desc = &desc[eid];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(kV5GemmBM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(m_start);
        ci_count = static_cast<int32_t>((rem < static_cast<uint32_t>(kV5GemmBM)) ? rem : static_cast<uint32_t>(kV5GemmBM));
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t g_r = (r_total + 63u) >> 6;
    if (by * 4u >= g_r) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = hix2_readfirst_u32(static_cast<uint32_t>(tid) >> 6);
    const uint32_t lane = static_cast<uint32_t>(tid) & 63u;
    const uint32_t g = by * 4u + wave;
    const bool wave_active = (g < g_r);

    constexpr int kCPR = kV5GemmBK / 16; // 8 uint4s per row -> 32*8 = 256 = kV5GemmNT
    __shared__ __attribute__((aligned(16))) int8_t lds_a[kV5GemmBM * kV5GemmBK];
    __shared__ int32_t sh_id[kV5GemmBM];
    __shared__ int32_t sh_xrow[kV5GemmBM];
    __shared__ float sh_xsc[kV5GemmBM];

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < kV5GemmBM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        if constexpr (!SPLIT_K) {
            sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    __syncthreads();

    uint32_t nb = 8u;
    G_CPTR(uint32_t) w_blk = nullptr;
    if (wave_active) {
        nb = hix2_readfirst_u32(
            static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
        const uint32_t blk_off = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
        w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    }
    const int nrg = static_cast<int>((ci_count + 7) >> 3);
    const int nrows = (kV5GemmBM < (nrg * 8)) ? kV5GemmBM : (nrg * 8);
    const int nchunks = static_cast<int>(k_cols) / kV5GemmBK;
    int ck_start = 0;
    int ck_end = nchunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = args.split_k;
        const int ck_per = (nchunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < nchunks) ? cand : nchunks;
    }

    int32_t acc[kV5GemmBM];
    #pragma unroll
    for (int m = 0; m < kV5GemmBM; ++m) acc[m] = 0;

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    const int64_t k_i64 = static_cast<int64_t>(k_cols);
    for (int ck = ck_start; ck < ck_end; ++ck) {
        const int64_t k0 = static_cast<int64_t>(ck) * kV5GemmBK;
        const int r = tid / kCPR;
        const int ch = tid - r * kCPR;
        const int xrow = sh_xrow[r];
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (xrow >= 0 && r < nrows) {
            v = *reinterpret_cast<G_CPTR(uint4)>(
                x_i8 + static_cast<int64_t>(xrow) * k_i64 + k0 + ch * 16);
        }
        *reinterpret_cast<uint4*>(lds_a + r * kV5GemmBK + ch * 16) = v;
        __syncthreads();

        if (wave_active) {
            #pragma unroll 1
            for (int step = 0; step < 16; ++step) {
                uint32_t q0 = 0u, q1 = 0u;
                if (nb == 8u) {
                    const uint64_t step_off = static_cast<uint64_t>(ck * 16 + step) * 2u * 64u;
                    q0 = w_blk[step_off + lane];
                    q1 = w_blk[step_off + 64u + lane];
                } else if (nb == 4u) {
                    const uint64_t step_off = static_cast<uint64_t>(ck * 16 + step) * 64u;
                    const uint32_t w0 = w_blk[step_off + lane];
                    hix2_v5_unpack_i4_2(w0, desc->cb4_i8[0], desc->cb4_i8[1], desc->cb4_i8[2], desc->cb4_i8[3], q0, q1);
                } else if (nb == 3u) {
                    const uint32_t g3 = static_cast<uint32_t>(ck * 4 + (step >> 2));
                    const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                    const uint32_t cb3_pos = desc->cb3_i8_pos;
                    const uint32_t cb3_neg = desc->cb3_i8_neg;
                    const int sub = step & 3;
                    uint32_t s0, s1;
                    if (sub == 0) {
                        const uint32_t w0 = w_blk[goff + lane];
                        s0 = w0 & 0x07070707u;
                        s1 = (w0 >> 3) & 0x07070707u;
                    } else if (sub == 1) {
                        const uint32_t w0 = w_blk[goff + lane];
                        const uint32_t w1 = w_blk[goff + 64u + lane];
                        s0 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x01010101u) << 2);
                        s1 = (w1 >> 1) & 0x07070707u;
                    } else if (sub == 2) {
                        const uint32_t w1 = w_blk[goff + 64u + lane];
                        const uint32_t w2 = w_blk[goff + 128u + lane];
                        s0 = (w1 >> 4) & 0x07070707u;
                        s1 = ((w1 >> 7) & 0x01010101u) | ((w2 & 0x03030303u) << 1);
                    } else {
                        const uint32_t w2 = w_blk[goff + 128u + lane];
                        s0 = (w2 >> 2) & 0x07070707u;
                        s1 = (w2 >> 5) & 0x07070707u;
                    }
                    q0 = hix2_v_perm_u32(cb3_neg, cb3_pos, s0);
                    q1 = hix2_v_perm_u32(cb3_neg, cb3_pos, s1);
                } else {
                    const uint64_t step_off = static_cast<uint64_t>(ck * 8 + (step >> 1)) * 64u;
                    const uint32_t w0 = w_blk[step_off + lane];
                    const uint32_t cb2_i8 = desc->cb2_i8;
                    const uint32_t sh = static_cast<uint32_t>((step & 1) * 4);
                    q0 = hix2_v_perm_u32(cb2_i8, cb2_i8, (w0 >> sh) & 0x03030303u);
                    q1 = hix2_v_perm_u32(cb2_i8, cb2_i8, (w0 >> (sh + 2u)) & 0x03030303u);
                }

                const int8_t* a_step = lds_a + step * 8;
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    if (rg < nrg) {
                        #pragma unroll
                        for (int mi = 0; mi < 8; ++mi) {
                            const int m = rg * 8 + mi;
                            const uint2 av = *reinterpret_cast<const uint2*>(a_step + m * kV5GemmBK);
                            int32_t c0 = acc[m];
                            c0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(av.x), c0);
                            c0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(av.y), c0);
                            acc[m] = c0;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!wave_active) return;

    const uint32_t row = g * 64u + lane;
    if (row >= r_total) return;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
            if (rg < nrg) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int m = rg * 8 + mi;
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        part[static_cast<int64_t>(pid) * out_stride + row] = acc[m];
                    }
                }
            }
        }
    } else {
        const float sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
        if (args.out_f32 != 0u) {
            G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            out32[static_cast<int64_t>(pid) * out_stride + row] = static_cast<float>(acc[m]) * (sc * xm);
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            out16[static_cast<int64_t>(pid) * out_stride + row] = v5_scale_to_f16(acc[m], sc, xm);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(kV5GemmNT, 4)
void hix2_v5_gemm_a8(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT, 4)
void hix2_v5_gemm_a8_splitk(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<true>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_splitk_reduce(Hix2V5SplitKReduceArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.r_total || m >= args.m_tokens) return;

    G_CPTR(int32_t) part = reinterpret_cast<G_CPTR(int32_t)>(args.partial_va);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + row;

    int32_t acc = 0;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
    const float xm = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
    const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
    if (args.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = static_cast<float>(acc) * (rs * xm);
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = v5_scale_to_f16(acc, rs, xm);
    }
}
