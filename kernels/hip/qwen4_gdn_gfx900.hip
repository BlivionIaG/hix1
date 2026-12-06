#include "hix2_abi.h"
#include "hix1_gfx900_common.h"

namespace {

__device__ __forceinline__ float block_sum_128(float v, int subwave, int sublane, float* s_red) {
    v = hix2_subwave32_sum_f32(v);
    if (sublane == 0) s_red[subwave] = v;
    __syncthreads();
    const float sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return sum;
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_f16(Hix2Qwen4GdnConvSiluArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0];
    uint16_t h1 = st[1];
    uint16_t h2 = st[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
    }

    if (args.update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_step_f32(Hix2Qwen4GdnStepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_v_heads || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_y[128];
    __shared__ float s_red[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;
    const uint32_t z_stride = args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) z_base = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_CPTR(uint16_t) norm_w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float nw = hix2_h_bits2f(norm_w_p[tid]);

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float inv_q = rsqrtf(block_sum_128(qf * qf, subwave, sublane, s_red) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf(block_sum_128(kf * kf, subwave, sublane, s_red) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[sublane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[sublane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;

        for (int j = subwave; j < 128; j += 4) {
            G_PTR(f32x4) s_ptr = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j) * 128u) + sublane;
            f32x4 s4 = *s_ptr;
            s4 *= decay;
            const float v_pred = hix2_subwave32_sum_f32(
                s4[0] * k4[0] + s4[1] * k4[1] + s4[2] * k4[2] + s4[3] * k4[3]);
            const float vj = hix2_h_bits2f(v_row[j]);
            const float delta = beta * (vj - v_pred);
            s4 += delta * k4;
            if (args.update_state != 0u) *s_ptr = s4;
            const float yj = hix2_subwave32_sum_f32(
                s4[0] * q4[0] + s4[1] * q4[1] + s4[2] * q4[2] + s4[3] * q4[3]);
            if (sublane == 0) s_y[j] = yj;
        }
        __syncthreads();

        const float yv = s_y[tid];
        const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, subwave, sublane, s_red) / 128.0f + args.eps);
        const float normed = (yv * inv_rms_y) * nw;
        const float zv = hix2_h_bits2f(z_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid]);
        const float sig_z = 1.0f / (1.0f + expf(-zv));
        const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
        out_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid] = hix2_f2h_bits(normed * gate);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_recurrence_f32(Hix2Qwen4GdnRecurrenceArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || tile >= 8u || args.head_dim != 128u || args.m_tokens == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    const uint32_t j0 = tile * 16u + static_cast<uint32_t>(subwave);
    const uint32_t j1 = j0 + 4u;
    const uint32_t j2 = j0 + 8u;
    const uint32_t j3 = j0 + 12u;

    G_PTR(f32x4) p0 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j0) * 128u) + sublane;
    G_PTR(f32x4) p1 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j1) * 128u) + sublane;
    G_PTR(f32x4) p2 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j2) * 128u) + sublane;
    G_PTR(f32x4) p3 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j3) * 128u) + sublane;

    f32x4 s0 = *p0;
    f32x4 s1 = *p1;
    f32x4 s2 = *p2;
    f32x4 s3 = *p3;

    auto step_row = [&](f32x4& sr, uint32_t j, G_CPTR(uint16_t) v_row, G_PTR(float) y_row,
                        f32x4 k4, f32x4 q4, float decay, float beta) {
        sr *= decay;
        const float v_pred = hix2_subwave32_sum_f32(
            sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
        const float vj = hix2_h_bits2f(v_row[j]);
        const float delta = beta * (vj - v_pred);
        sr += delta * k4;
        const float yj = hix2_subwave32_sum_f32(
            sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
        if (sublane == 0) y_row[j] = yj;
    };

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float inv_q = rsqrtf(block_sum_128(qf * qf, subwave, sublane, s_red) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf(block_sum_128(kf * kf, subwave, sublane, s_red) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[sublane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[sublane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;
        G_PTR(float) y_row = y_raw_base + (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u;

        step_row(s0, j0, v_row, y_row, k4, q4, decay, beta);
        step_row(s1, j1, v_row, y_row, k4, q4, decay, beta);
        step_row(s2, j2, v_row, y_row, k4, q4, decay, beta);
        step_row(s3, j3, v_row, y_row, k4, q4, decay, beta);
        __syncthreads();
    }

    if (args.update_state != 0u) {
        *p0 = s0;
        *p1 = s1;
        *p2 = s2;
        *p3 = s3;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_recurrence_m1_f32(Hix2Qwen4GdnRecurrenceArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || tile >= 16u || args.head_dim != 128u || args.m_tokens == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;

    G_CPTR(uint16_t) qkv_row = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) y_row = reinterpret_cast<G_PTR(float)>(args.y_raw_va) + static_cast<uint64_t>(hv) * 128u;

    const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
    const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);
    const float inv_q = rsqrtf(block_sum_128(qf * qf, subwave, sublane, s_red) + args.eps) * args.q_scale;
    const float inv_k = rsqrtf(block_sum_128(kf * kf, subwave, sublane, s_red) + args.eps);
    s_q[tid] = qf * inv_q;
    s_k[tid] = kf * inv_k;
    __syncthreads();

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float av = hix2_h_bits2f(a_base[hv]);
    const float bv = hix2_h_bits2f(b_base[hv]);
    const float x_dt = av + dt_b;
    const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
    const float decay = expf(neg_exp_a_log * sp);
    const float beta = 1.0f / (1.0f + expf(-bv));

    const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[sublane * 4]);
    const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[sublane * 4]);
    G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;

    for (uint32_t r = 0u; r < 2u; ++r) {
        const uint32_t j = tile * 8u + r * 4u + static_cast<uint32_t>(subwave);
        G_PTR(f32x4) p_st = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j) * 128u) + sublane;
        f32x4 sr = *p_st;
        sr *= decay;
        const float v_pred = hix2_subwave32_sum_f32(
            sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
        const float vj = hix2_h_bits2f(v_row[j]);
        const float delta = beta * (vj - v_pred);
        sr += delta * k4;
        if (args.update_state != 0u) *p_st = sr;
        const float yj = hix2_subwave32_sum_f32(
            sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
        if (sublane == 0) y_row[j] = yj;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_norm_gate_f16(Hix2Qwen4GdnNormGateArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || t >= args.m_tokens || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;

    __shared__ float s_red[4];

    const uint64_t elem_off = (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u + tid;
    const float yv = reinterpret_cast<G_CPTR(float)>(args.y_raw_va)[elem_off];
    const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, subwave, sublane, s_red) / 128.0f + args.eps);
    const float nw = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va)[tid]);
    const float normed = (yv * inv_rms_y) * nw;
    const float zv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.z_va)[elem_off]);
    const float sig_z = 1.0f / (1.0f + expf(-zv));
    const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[elem_off] = hix2_f2h_bits(normed * gate);
}

// Grid=(num_v_heads, m_tokens, 1), Block=(128, 1, 1): precomputes normalized Q/K per K-head and decay/beta per V-head.
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_prep_f32(Hix2Qwen4GdnPrepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || t >= args.m_tokens || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;
    __shared__ float s_red[4];

    if (hv < args.num_k_heads) {
        const uint32_t k_off = args.num_k_heads * 128u;
        const uint32_t qkv_stride = 2u * k_off + args.num_v_heads * 128u;
        G_CPTR(uint16_t) qkv_row = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va) + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hv * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hv * 128u + tid]);
        const float inv_q = rsqrtf(block_sum_128(qf * qf, subwave, sublane, s_red) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf(block_sum_128(kf * kf, subwave, sublane, s_red) + args.eps);
        const uint64_t out_off = (static_cast<uint64_t>(t) * args.num_k_heads + hv) * 128u + tid;
        reinterpret_cast<G_PTR(float)>(args.q_norm_va)[out_off] = qf * inv_q;
        reinterpret_cast<G_PTR(float)>(args.k_norm_va)[out_off] = kf * inv_k;
    }

    if (tid == 0) {
        const uint64_t s_off = static_cast<uint64_t>(t) * args.num_v_heads + hv;
        const float av = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.a_va)[s_off]);
        const float bv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.b_va)[s_off]);
        const float neg_exp_a_log = -expf(reinterpret_cast<G_CPTR(float)>(args.a_log_va)[hv]);
        const float dt_b = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va)[hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        reinterpret_cast<G_PTR(float)>(args.decay_va)[s_off] = expf(neg_exp_a_log * sp);
        reinterpret_cast<G_PTR(float)>(args.beta_va)[s_off] = 1.0f / (1.0f + expf(-bv));
    }
}

// Barrier-free VGPR recurrence over precomputed q_norm/k_norm/decay/beta (0 __syncthreads(), 0 LDS).
extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_recurrence_fast_f32(Hix2Qwen4GdnRecurrenceFastArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || tile >= 8u || args.head_dim != 128u || args.m_tokens == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int subwave = tid >> 5;
    const int sublane = tid & 31;

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t v_off = 2u * args.num_k_heads * 128u;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(f32x4) qn_base = reinterpret_cast<G_CPTR(f32x4)>(args.q_norm_va);
    G_CPTR(f32x4) kn_base = reinterpret_cast<G_CPTR(f32x4)>(args.k_norm_va);
    G_CPTR(float) decay_p = reinterpret_cast<G_CPTR(float)>(args.decay_va);
    G_CPTR(float) beta_p = reinterpret_cast<G_CPTR(float)>(args.beta_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va);

    const uint32_t j0 = tile * 16u + static_cast<uint32_t>(subwave);
    const uint32_t j1 = j0 + 4u;
    const uint32_t j2 = j0 + 8u;
    const uint32_t j3 = j0 + 12u;

    G_PTR(f32x4) p0 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j0) * 128u) + sublane;
    G_PTR(f32x4) p1 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j1) * 128u) + sublane;
    G_PTR(f32x4) p2 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j2) * 128u) + sublane;
    G_PTR(f32x4) p3 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j3) * 128u) + sublane;

    f32x4 s0 = *p0;
    f32x4 s1 = *p1;
    f32x4 s2 = *p2;
    f32x4 s3 = *p3;

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        const uint64_t hk_idx = (static_cast<uint64_t>(t) * args.num_k_heads + hk) * 32u + sublane;
        const uint64_t hv_idx = static_cast<uint64_t>(t) * args.num_v_heads + hv;
        const f32x4 k4 = kn_base[hk_idx];
        const f32x4 q4 = qn_base[hk_idx];
        const float decay = decay_p[hv_idx];
        const float beta = beta_p[hv_idx];
        G_CPTR(uint16_t) v_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride + v_off + hv * 128u;
        G_PTR(float) y_row = y_raw_base + hv_idx * 128u;

        s0 *= decay;
        s1 *= decay;
        s2 *= decay;
        s3 *= decay;

        const float vj0 = hix2_h_bits2f(v_row[j0]);
        const float vj1 = hix2_h_bits2f(v_row[j1]);
        const float vj2 = hix2_h_bits2f(v_row[j2]);
        const float vj3 = hix2_h_bits2f(v_row[j3]);

        const float vp0 = hix2_subwave32_sum_f32(s0[0] * k4[0] + s0[1] * k4[1] + s0[2] * k4[2] + s0[3] * k4[3]);
        const float vp1 = hix2_subwave32_sum_f32(s1[0] * k4[0] + s1[1] * k4[1] + s1[2] * k4[2] + s1[3] * k4[3]);
        const float vp2 = hix2_subwave32_sum_f32(s2[0] * k4[0] + s2[1] * k4[1] + s2[2] * k4[2] + s2[3] * k4[3]);
        const float vp3 = hix2_subwave32_sum_f32(s3[0] * k4[0] + s3[1] * k4[1] + s3[2] * k4[2] + s3[3] * k4[3]);

        s0 += (beta * (vj0 - vp0)) * k4;
        s1 += (beta * (vj1 - vp1)) * k4;
        s2 += (beta * (vj2 - vp2)) * k4;
        s3 += (beta * (vj3 - vp3)) * k4;

        const float y0 = hix2_subwave32_sum_f32(s0[0] * q4[0] + s0[1] * q4[1] + s0[2] * q4[2] + s0[3] * q4[3]);
        const float y1 = hix2_subwave32_sum_f32(s1[0] * q4[0] + s1[1] * q4[1] + s1[2] * q4[2] + s1[3] * q4[3]);
        const float y2 = hix2_subwave32_sum_f32(s2[0] * q4[0] + s2[1] * q4[1] + s2[2] * q4[2] + s2[3] * q4[3]);
        const float y3 = hix2_subwave32_sum_f32(s3[0] * q4[0] + s3[1] * q4[1] + s3[2] * q4[2] + s3[3] * q4[3]);

        if (sublane == 0) {
            y_row[j0] = y0;
            y_row[j1] = y1;
            y_row[j2] = y2;
            y_row[j3] = y3;
        }
    }

    if (args.update_state != 0u) {
        *p0 = s0;
        *p1 = s1;
        *p2 = s2;
        *p3 = s3;
    }
}
