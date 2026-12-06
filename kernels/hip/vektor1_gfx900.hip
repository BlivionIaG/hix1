/* Bare-metal Wave64 inference kernels for Vektor-1 on AMD Vega 56 (gfx900).
 * Every kernel runs strictly in Wave64 with 0B private scratch memory. */

#include <hip/hip_runtime.h>
#include "kernel_args.h"

typedef float f4 __attribute__((ext_vector_type(4)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float w64_sum(float v) {
    for (int m = 32; m > 0; m >>= 1) {
        v += __shfl_xor(v, m, 64);
    }
    return v;
}

static __device__ __forceinline__ void w64_max_pair(float &v, uint32_t &idx) {
    for (int m = 32; m > 0; m >>= 1) {
        float ov = __shfl_xor(v, m, 64);
        uint32_t oi = __shfl_xor(idx, m, 64);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void hix1_ping(
    uint32_t *out,
    uint32_t magic
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = magic;
    }
}

/* x[s, c] = x0[s, c] = (float)wte[toks[s], c] */
extern "C" __global__ __launch_bounds__(256) void hix1_embed_f16(
    const _Float16 *wte,
    const uint32_t *toks,
    float *x,
    float *x0,
    uint32_t S,
    uint32_t C
) {
    uint32_t s = blockIdx.y;
    if (s >= S) return;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    uint32_t tid = toks[s];
    float v = (float)wte[(size_t)tid * C + c];
    size_t dst = (size_t)s * C + c;
    x[dst] = v;
    x0[dst] = v;
}

/* Optional U-Net boundary snapshot + pre-layer residual mix:
 *   if (do_save) save_bound[idx] = x[idx];
 *   x[idx] = a * x[idx] + b * x0[idx] + (has_skip ? g * skip[idx] : 0.0f);
 */
extern "C" __global__ __launch_bounds__(256) void hix1_residual_mix_f32(
    float *x,
    const float *x0,
    const float *skip,
    float *save_bound,
    float a,
    float b,
    float g,
    uint32_t has_skip,
    uint32_t do_save,
    uint32_t N
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float cur = x[idx];
    if (do_save) {
        save_bound[idx] = cur;
    }
    float res = a * cur + b * x0[idx];
    if (has_skip) {
        res += g * skip[idx];
    }
    x[idx] = res;
}

/* Standard mean-subtracted LayerNorm (matches torch.nn.functional.layer_norm):
 * 1 Wave64 per token row s (C = 768 -> 12 elements per lane).
 */
extern "C" __global__ __launch_bounds__(64) void hix1_layernorm_f32(
    const float *x,
    const float *w,
    const float *b,
    float *out,
    uint32_t S,
    uint32_t C,
    float eps
) {
    uint32_t s = blockIdx.x;
    if (s >= S) return;
    uint32_t lane = threadIdx.x;
    const float *xr = x + (size_t)s * C;
    float *orow = out + (size_t)s * C;

    if (C == 768u) {
        float regs[12];
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            float v = xr[lane + i * 64u];
            regs[i] = v;
            sum += v;
        }
        float mean = w64_sum(sum) * (1.0f / 768.0f);
        float vsum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            float d = regs[i] - mean;
            vsum += d * d;
        }
        float inv_std = rsqrtf(w64_sum(vsum) * (1.0f / 768.0f) + eps);
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            uint32_t c = lane + i * 64u;
            orow[c] = (regs[i] - mean) * inv_std * w[c] + b[c];
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64) {
        sum += xr[c];
    }
    float mean = w64_sum(sum) / (float)C;

    float vsum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(w64_sum(vsum) / (float)C + eps);

    for (uint32_t c = lane; c < C; c += 64) {
        orow[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
    }
}

/* Fused single-token / batched-decode boundary snapshot + residual_mix + LayerNorm (ln1).
 * Grid: (B, 1, 1), Block: 64.
 */
extern "C" __global__ __launch_bounds__(64) void hix1_resmix_ln_f32(
    float *x,
    const float *x0,
    const float *skip,
    float *save_bound,
    const float *ln_w,
    const float *ln_b,
    float *out,
    float a,
    float b,
    float g,
    uint32_t has_skip,
    uint32_t do_save,
    uint32_t C,
    float eps
) {
    uint32_t batch_idx = blockIdx.x;
    uint32_t lane = threadIdx.x;
    size_t row_off = (size_t)batch_idx * C;
    float *xr = x + row_off;
    const float *x0r = x0 + row_off;
    const float *skr = skip + row_off;
    float *svr = save_bound + row_off;
    float *outr = out + row_off;

    if (C == 768u) {
        float regs[12];
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            uint32_t c = lane + i * 64u;
            float cur = xr[c];
            if (do_save) svr[c] = cur;
            float res = a * cur + b * x0r[c];
            if (has_skip) res += g * skr[c];
            xr[c] = res;
            regs[i] = res;
            sum += res;
        }
        float mean = w64_sum(sum) * (1.0f / 768.0f);
        float vsum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            float d = regs[i] - mean;
            vsum += d * d;
        }
        float inv_std = rsqrtf(w64_sum(vsum) * (1.0f / 768.0f) + eps);
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            uint32_t c = lane + i * 64u;
            outr[c] = (regs[i] - mean) * inv_std * ln_w[c] + ln_b[c];
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64u) {
        float cur = xr[c];
        if (do_save) svr[c] = cur;
        float res = a * cur + b * x0r[c];
        if (has_skip) res += g * skr[c];
        xr[c] = res;
        sum += res;
    }
    float mean = w64_sum(sum) / (float)C;
    float vsum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64u) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(w64_sum(vsum) / (float)C + eps);
    for (uint32_t c = lane; c < C; c += 64u) {
        outr[c] = (xr[c] - mean) * inv_std * ln_w[c] + ln_b[c];
    }
}

/* Fallback single/few-row GEMM/GEMV: Y[S, R] = X[S, K] (f32) @ W[R, K]^T (f16). */
extern "C" __global__ __launch_bounds__(256) void hix1_gemm_f16_f32(
    const float *X,
    const _Float16 *W,
    float *Y,
    uint32_t S,
    uint32_t R,
    uint32_t K
) {
    uint32_t s = blockIdx.y;
    if (s >= S) return;
    uint32_t wave_in_blk = threadIdx.x >> 6;
    uint32_t lane = threadIdx.x & 63u;
    uint32_t r = blockIdx.x * 4u + wave_in_blk;
    if (r >= R) return;

    const f4 *xv = (const f4 *)(X + (size_t)s * K);
    const h4 *wv = (const h4 *)(W + (size_t)r * K);
    uint32_t nvec = K >> 2;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t idx = lane; idx < nvec; idx += 64u) {
        f4 a = xv[idx];
        h4 b = wv[idx];
        acc0 += a[0] * (float)b[0];
        acc1 += a[1] * (float)b[1];
        acc2 += a[2] * (float)b[2];
        acc3 += a[3] * (float)b[3];
    }
    float total = w64_sum((acc0 + acc1) + (acc2 + acc3));
    if (lane == 0) {
        Y[(size_t)s * R + r] = total;
    }
}

/* Prefill Tiled LDS GEMM: Y[S, R] = X[S, K] (f32) @ W[R, K]^T (f16).
 * BM = 64, BN = 64, BK = 16, 4x4 outer product per thread (16 explicit accumulators).
 * Grid: ((R + 63) / 64, (S + 63) / 64, 1), Block: 256 (4 Wave64s).
 */
extern "C" __global__ __launch_bounds__(256) void hix1_gemm_tiled_f16_f32(
    const float *X,
    const _Float16 *W,
    float *Y,
    uint32_t S,
    uint32_t R,
    uint32_t K
) {
    __shared__ float As[16][68];
    __shared__ float Bs[16][68];

    uint32_t tid = threadIdx.x;
    uint32_t m_base = blockIdx.y * 64u;
    uint32_t n_base = blockIdx.x * 64u;

    uint32_t l_row = tid >> 2;         // 0..63
    uint32_t l_col = (tid & 3u) << 2;  // 0, 4, 8, 12

    uint32_t ty = tid >> 4;            // 0..15
    uint32_t tx = tid & 15u;           // 0..15

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    uint32_t m_load = m_base + l_row;
    uint32_t n_load = n_base + l_row;

    for (uint32_t kb = 0; kb < K; kb += 16u) {
        if (m_load < S && kb + l_col < K) {
            f4 xv = *(const f4 *)(X + (size_t)m_load * K + kb + l_col);
            As[l_col + 0u][l_row] = xv[0];
            As[l_col + 1u][l_row] = xv[1];
            As[l_col + 2u][l_row] = xv[2];
            As[l_col + 3u][l_row] = xv[3];
        } else {
            As[l_col + 0u][l_row] = 0.0f;
            As[l_col + 1u][l_row] = 0.0f;
            As[l_col + 2u][l_row] = 0.0f;
            As[l_col + 3u][l_row] = 0.0f;
        }

        if (n_load < R && kb + l_col < K) {
            h4 wv = *(const h4 *)(W + (size_t)n_load * K + kb + l_col);
            Bs[l_col + 0u][l_row] = (float)wv[0];
            Bs[l_col + 1u][l_row] = (float)wv[1];
            Bs[l_col + 2u][l_row] = (float)wv[2];
            Bs[l_col + 3u][l_row] = (float)wv[3];
        } else {
            Bs[l_col + 0u][l_row] = 0.0f;
            Bs[l_col + 1u][l_row] = 0.0f;
            Bs[l_col + 2u][l_row] = 0.0f;
            Bs[l_col + 3u][l_row] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0; kk < 16u; ++kk) {
            float a0 = As[kk][ty + 0u];
            float a1 = As[kk][ty + 16u];
            float a2 = As[kk][ty + 32u];
            float a3 = As[kk][ty + 48u];

            float b0 = Bs[kk][tx + 0u];
            float b1 = Bs[kk][tx + 16u];
            float b2 = Bs[kk][tx + 32u];
            float b3 = Bs[kk][tx + 48u];

            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
        }

        __syncthreads();
    }

    uint32_t r0 = m_base + ty + 0u;
    uint32_t r1 = m_base + ty + 16u;
    uint32_t r2 = m_base + ty + 32u;
    uint32_t r3 = m_base + ty + 48u;
    uint32_t n0 = n_base + tx + 0u;
    uint32_t n1 = n_base + tx + 16u;
    uint32_t n2 = n_base + tx + 32u;
    uint32_t n3 = n_base + tx + 48u;

    if (r0 < S) {
        if (n0 < R) Y[(size_t)r0 * R + n0] = c00;
        if (n1 < R) Y[(size_t)r0 * R + n1] = c01;
        if (n2 < R) Y[(size_t)r0 * R + n2] = c02;
        if (n3 < R) Y[(size_t)r0 * R + n3] = c03;
    }
    if (r1 < S) {
        if (n0 < R) Y[(size_t)r1 * R + n0] = c10;
        if (n1 < R) Y[(size_t)r1 * R + n1] = c11;
        if (n2 < R) Y[(size_t)r1 * R + n2] = c12;
        if (n3 < R) Y[(size_t)r1 * R + n3] = c13;
    }
    if (r2 < S) {
        if (n0 < R) Y[(size_t)r2 * R + n0] = c20;
        if (n1 < R) Y[(size_t)r2 * R + n1] = c21;
        if (n2 < R) Y[(size_t)r2 * R + n2] = c22;
        if (n3 < R) Y[(size_t)r2 * R + n3] = c23;
    }
    if (r3 < S) {
        if (n0 < R) Y[(size_t)r3 * R + n0] = c30;
        if (n1 < R) Y[(size_t)r3 * R + n1] = c31;
        if (n2 < R) Y[(size_t)r3 * R + n2] = c32;
        if (n3 < R) Y[(size_t)r3 * R + n3] = c33;
    }
}

/* Small-M / batched decode LDS GEMM: Y[S, R] = (add_to_y ? Y[S, R] : 0) + X[S, K] @ W[R, K]^T.
 * BM = 32, BN = 32, BK = 16, 2x2 explicit register tile, optional residual accumulation.
 * Grid: ((R + 31) / 32, (S + 31) / 32, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_gemm_smallm_f16_f32(
    const float *X,
    const _Float16 *W,
    float *Y,
    uint32_t S,
    uint32_t R,
    uint32_t K,
    uint32_t add_to_y
) {
    __shared__ float As[16][36];
    __shared__ float Bs[16][36];

    uint32_t tid = threadIdx.x;
    uint32_t m_base = blockIdx.y * 32u;
    uint32_t n_base = blockIdx.x * 32u;

    uint32_t is_b = tid >> 7;         // 0 = load As, 1 = load Bs
    uint32_t lt = tid & 127u;
    uint32_t l_row = lt >> 2;         // 0..31
    uint32_t l_col = (lt & 3u) << 2;  // 0, 4, 8, 12

    uint32_t ty = tid >> 4;           // 0..15
    uint32_t tx = tid & 15u;          // 0..15

    float c00 = 0.0f, c01 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f;

    uint32_t m_load = m_base + l_row;
    uint32_t n_load = n_base + l_row;

    for (uint32_t kb = 0u; kb < K; kb += 16u) {
        if (!is_b) {
            if (m_load < S && kb + l_col < K) {
                f4 xv = *(const f4 *)(X + (size_t)m_load * K + kb + l_col);
                As[l_col + 0u][l_row] = xv[0];
                As[l_col + 1u][l_row] = xv[1];
                As[l_col + 2u][l_row] = xv[2];
                As[l_col + 3u][l_row] = xv[3];
            } else {
                As[l_col + 0u][l_row] = 0.0f;
                As[l_col + 1u][l_row] = 0.0f;
                As[l_col + 2u][l_row] = 0.0f;
                As[l_col + 3u][l_row] = 0.0f;
            }
        } else {
            if (n_load < R && kb + l_col < K) {
                h4 wv = *(const h4 *)(W + (size_t)n_load * K + kb + l_col);
                Bs[l_col + 0u][l_row] = (float)wv[0];
                Bs[l_col + 1u][l_row] = (float)wv[1];
                Bs[l_col + 2u][l_row] = (float)wv[2];
                Bs[l_col + 3u][l_row] = (float)wv[3];
            } else {
                Bs[l_col + 0u][l_row] = 0.0f;
                Bs[l_col + 1u][l_row] = 0.0f;
                Bs[l_col + 2u][l_row] = 0.0f;
                Bs[l_col + 3u][l_row] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            float a0 = As[kk][ty + 0u];
            float a1 = As[kk][ty + 16u];
            float b0 = Bs[kk][tx + 0u];
            float b1 = Bs[kk][tx + 16u];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }
        __syncthreads();
    }

    uint32_t r0 = m_base + ty;
    uint32_t r1 = m_base + ty + 16u;
    uint32_t n0 = n_base + tx;
    uint32_t n1 = n_base + tx + 16u;

    if (r0 < S) {
        if (n0 < R) Y[(size_t)r0 * R + n0] = add_to_y ? (Y[(size_t)r0 * R + n0] + c00) : c00;
        if (n1 < R) Y[(size_t)r0 * R + n1] = add_to_y ? (Y[(size_t)r0 * R + n1] + c01) : c01;
    }
    if (r1 < S) {
        if (n0 < R) Y[(size_t)r1 * R + n0] = add_to_y ? (Y[(size_t)r1 * R + n0] + c10) : c10;
        if (n1 < R) Y[(size_t)r1 * R + n1] = add_to_y ? (Y[(size_t)r1 * R + n1] + c11) : c11;
    }
}

/* Vectorized 128-bit multi-row decode GEMV: Y[R] = (add_to_y ? Y[R] : 0) + X[K] @ W[R, K]^T.
 * 4 Wave64s/WG, 2 output rows per Wave64 (8 rows/WG). Grid: ((R + 7) / 8, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void hix1_gemv_f16_f32(
    const float *X,
    const _Float16 *W,
    float *Y,
    uint32_t R,
    uint32_t K,
    uint32_t add_to_y
) {
    uint32_t wave_in_blk = threadIdx.x >> 6;
    uint32_t lane = threadIdx.x & 63u;
    uint32_t r0 = blockIdx.x * 8u + wave_in_blk * 2u;
    uint32_t r1 = r0 + 1u;
    if (r0 >= R) return;

    const f4 *xv = (const f4 *)X;
    const h8 *wv0 = (const h8 *)(W + (size_t)r0 * K);
    const h8 *wv1 = (r1 < R) ? (const h8 *)(W + (size_t)r1 * K) : wv0;
    uint32_t nvec8 = K >> 3;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t idx = lane; idx < nvec8; idx += 64u) {
        f4 x0 = xv[idx * 2u];
        f4 x1 = xv[idx * 2u + 1u];
        h8 w0 = wv0[idx];
        acc0 += x0[0] * (float)w0[0] + x0[1] * (float)w0[1]
              + x0[2] * (float)w0[2] + x0[3] * (float)w0[3]
              + x1[0] * (float)w0[4] + x1[1] * (float)w0[5]
              + x1[2] * (float)w0[6] + x1[3] * (float)w0[7];
        if (r1 < R) {
            h8 w1 = wv1[idx];
            acc1 += x0[0] * (float)w1[0] + x0[1] * (float)w1[1]
                  + x0[2] * (float)w1[2] + x0[3] * (float)w1[3]
                  + x1[0] * (float)w1[4] + x1[1] * (float)w1[5]
                  + x1[2] * (float)w1[6] + x1[3] * (float)w1[7];
        }
    }

    float sum0 = w64_sum(acc0);
    float sum1 = (r1 < R) ? w64_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Y[r0] = add_to_y ? (Y[r0] + sum0) : sum0;
        if (r1 < R) {
            Y[r1] = add_to_y ? (Y[r1] + sum1) : sum1;
        }
    }
}

/* Causal Canon-4 depthwise conv + optional bias, with stateful 3-row tail per layer/site.
 * Prefill & multi-token path.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_canon4_bias_f32(
    const float *in_u,
    const float *w_canon,
    const float *bias,
    float *tail,
    float *out_y,
    uint32_t S,
    uint32_t stride_in,
    uint32_t in_off,
    uint32_t stride_out,
    uint32_t out_off,
    uint32_t Ch,
    uint32_t has_bias,
    uint32_t bias_off
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Ch) return;

    const float *wc = w_canon + (size_t)c * 4u;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float bval = has_bias ? bias[bias_off + c] : 0.0f;

    float t3 = tail[0u * Ch + c];
    float t2 = tail[1u * Ch + c];
    float t1 = tail[2u * Ch + c];

    for (uint32_t s = 0; s < S; ++s) {
        float u = in_u[(size_t)s * stride_in + in_off + c];
        float y = u + (w0 * u + w1 * t1 + w2 * t2 + w3 * t3) + bval;
        out_y[(size_t)s * stride_out + out_off + c] = y;
        t3 = t2;
        t2 = t1;
        t1 = u;
    }

    tail[0u * Ch + c] = t3;
    tail[1u * Ch + c] = t2;
    tail[2u * Ch + c] = t1;
}

/* Parallel Q+K+V Canon-4 + bias for prefill (zero warp divergence for C % 256 == 0).
 * Grid: ((2 * C + v_rows + 255) / 256, 1, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_canon4_qkv_prefill_f32(
    const float *in_u,
    const float *w_cq,
    const float *w_ck,
    const float *w_cv,
    const float *bias,
    float *tail_q,
    float *tail_k,
    float *tail_v,
    float *out_q,
    float *out_k,
    float *out_v,
    uint32_t S,
    uint32_t C,
    uint32_t v_rows
) {
    uint32_t total = 2u * C + v_rows;
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;

    const float *w_base;
    float *tail_base;
    float *out_base;
    uint32_t lc;
    uint32_t ch;
    if (g < C) {
        w_base = w_cq;
        tail_base = tail_q;
        out_base = out_q;
        lc = g;
        ch = C;
    } else if (g < 2u * C) {
        w_base = w_ck;
        tail_base = tail_k;
        out_base = out_k;
        lc = g - C;
        ch = C;
    } else {
        w_base = w_cv;
        tail_base = tail_v;
        out_base = out_v;
        lc = g - 2u * C;
        ch = v_rows;
    }

    const float *wc = w_base + (size_t)lc * 4u;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float bval = bias[g];

    float t3 = tail_base[0u * ch + lc];
    float t2 = tail_base[1u * ch + lc];
    float t1 = tail_base[2u * ch + lc];

    for (uint32_t s = 0; s < S; ++s) {
        float u = in_u[(size_t)s * total + g];
        float y = u + (w0 * u + w1 * t1 + w2 * t2 + w3 * t3) + bval;
        out_base[(size_t)s * ch + lc] = y;
        t3 = t2;
        t2 = t1;
        t1 = u;
    }

    tail_base[0u * ch + lc] = t3;
    tail_base[1u * ch + lc] = t2;
    tail_base[2u * ch + lc] = t1;
}

/* Fused batched decode (S == 1 per seq) Canon4(o) + attn_out.b + residual_add + LayerNorm(ln2).
 * Grid: (B, 1, 1), Block: 64.
 */
extern "C" __global__ __launch_bounds__(64) void hix1_canon_resadd_ln_f32(
    const float *o_in,
    const float *w_canon_o,
    const float *attn_out_b,
    float *tail_o,
    float *x_inout,
    const float *ln2_w,
    const float *ln2_b,
    float *out_a,
    uint32_t C,
    float eps
) {
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x;
    const float *or_in = o_in + (size_t)b * C;
    float *to = tail_o + (size_t)b * (3u * C);
    float *xr = x_inout + (size_t)b * C;
    float *oa = out_a + (size_t)b * C;

    if (C == 768u) {
        float regs[12];
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            uint32_t c = lane + i * 64u;
            const float *wc = w_canon_o + (size_t)c * 4u;
            float t3 = to[0u * 768u + c];
            float t2 = to[1u * 768u + c];
            float t1 = to[2u * 768u + c];
            float u = or_in[c];
            float y = u + (wc[0] * u + wc[1] * t1 + wc[2] * t2 + wc[3] * t3) + attn_out_b[c];
            to[0u * 768u + c] = t2;
            to[1u * 768u + c] = t1;
            to[2u * 768u + c] = u;

            float xnew = xr[c] + y;
            xr[c] = xnew;
            regs[i] = xnew;
            sum += xnew;
        }
        float mean = w64_sum(sum) * (1.0f / 768.0f);
        float vsum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            float d = regs[i] - mean;
            vsum += d * d;
        }
        float inv_std = rsqrtf(w64_sum(vsum) * (1.0f / 768.0f) + eps);
        #pragma unroll
        for (uint32_t i = 0; i < 12u; ++i) {
            uint32_t c = lane + i * 64u;
            oa[c] = (regs[i] - mean) * inv_std * ln2_w[c] + ln2_b[c];
        }
        return;
    }

    float sum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64u) {
        const float *wc = w_canon_o + (size_t)c * 4u;
        float t3 = to[0u * C + c];
        float t2 = to[1u * C + c];
        float t1 = to[2u * C + c];
        float u = or_in[c];
        float y = u + (wc[0] * u + wc[1] * t1 + wc[2] * t2 + wc[3] * t3) + attn_out_b[c];
        to[0u * C + c] = t2;
        to[1u * C + c] = t1;
        to[2u * C + c] = u;
        float xnew = xr[c] + y;
        xr[c] = xnew;
        sum += xnew;
    }
    float mean = w64_sum(sum) / (float)C;
    float vsum = 0.0f;
    for (uint32_t c = lane; c < C; c += 64u) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(w64_sum(vsum) / (float)C + eps);
    for (uint32_t c = lane; c < C; c += 64u) {
        oa[c] = (xr[c] - mean) * inv_std * ln2_w[c] + ln2_b[c];
    }
}

/* Fused batched decode (S == 1 per seq) Canon4(m) + fc.b + SwiGLU.
 * Grid: ((hid + 255) / 256, B, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_canon_swiglu_f32(
    const float *h_in,
    const float *w_canon_m,
    const float *fc_b,
    float *tail_m,
    float *out_swiglu,
    uint32_t hid
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hid) return;

    uint32_t fc = hid * 2u;
    uint32_t c_up = hid + c;
    const float *hin = h_in + (size_t)b * fc;
    float *tm = tail_m + (size_t)b * (3u * fc);
    float *osw = out_swiglu + (size_t)b * hid;

    const float *wg = w_canon_m + (size_t)c * 4u;
    float g3 = tm[0u * fc + c];
    float g2 = tm[1u * fc + c];
    float g1 = tm[2u * fc + c];
    float ug = hin[c];
    float gt = ug + (wg[0] * ug + wg[1] * g1 + wg[2] * g2 + wg[3] * g3) + fc_b[c];
    tm[0u * fc + c] = g2;
    tm[1u * fc + c] = g1;
    tm[2u * fc + c] = ug;

    const float *wu = w_canon_m + (size_t)c_up * 4u;
    float u3 = tm[0u * fc + c_up];
    float u2 = tm[1u * fc + c_up];
    float u1 = tm[2u * fc + c_up];
    float uu = hin[c_up];
    float up = uu + (wu[0] * uu + wu[1] * u1 + wu[2] * u2 + wu[3] * u3) + fc_b[c_up];
    tm[0u * fc + c_up] = u2;
    tm[1u * fc + c_up] = u1;
    tm[2u * fc + c_up] = uu;

    osw[c] = (gt / (1.0f + expf(-gt))) * up;
}

/* Prefill QK-Norm -> half-split YaRN RoPE -> Value Residual + SkipV1 -> FP16 KV cache write.
 * k_cache, v_cache layout: [H, cap_slots, D] (_Float16).
 */
extern "C" __global__ __launch_bounds__(64) void hix1_qkv_post_kv_write_f16kv(
    float *q_buf,
    const float *k_buf,
    const float *v_own_buf,
    float *v1_buf,
    const float *rope_cos,
    const float *rope_sin,
    _Float16 *k_cache,
    _Float16 *v_cache,
    int32_t *kpos,
    uint32_t S,
    uint32_t pos,
    uint32_t layer_idx,
    uint32_t H,
    uint32_t cap_slots,
    uint32_t window,
    float qk_scale,
    float qk_eps
) {
    uint32_t h = blockIdx.x;
    uint32_t s = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (h >= H || s >= S) return;

    uint32_t C = H * 64u;
    size_t qk_idx = (size_t)s * C + (size_t)h * 64u + d;

    float qv = q_buf[qk_idx];
    float kv = k_buf[qk_idx];

    float q_rms = rsqrtf(w64_sum(qv * qv) * (1.0f / 64.0f) + qk_eps);
    float k_rms = rsqrtf(w64_sum(kv * kv) * (1.0f / 64.0f) + qk_eps);
    qv *= qk_scale * q_rms;
    kv *= k_rms;

    float q_partner = __shfl_xor(qv, 32, 64);
    float k_partner = __shfl_xor(kv, 32, 64);
    uint32_t pair = d & 31u;
    size_t r_idx = (size_t)(pos + s) * 32u + pair;
    float cs = rope_cos[r_idx];
    float sn = rope_sin[r_idx];

    float q_rot = (d < 32u) ? (qv * cs + q_partner * sn) : (qv * cs - q_partner * sn);
    float k_rot = (d < 32u) ? (kv * cs + k_partner * sn) : (kv * cs - k_partner * sn);

    q_buf[qk_idx] = q_rot;

    float vv;
    if (layer_idx == 0u) {
        vv = v_own_buf[qk_idx];
        v1_buf[qk_idx] = vv;
    } else {
        uint32_t half_h = H >> 1;
        if (h < half_h) {
            size_t own_idx = (size_t)s * (half_h * 64u) + (size_t)h * 64u + d;
            vv = 0.5f * v_own_buf[own_idx] + 0.5f * v1_buf[qk_idx];
        } else {
            vv = v1_buf[qk_idx];
        }
    }

    uint32_t abs_p = pos + s;
    uint32_t slot = (window == 0u) ? abs_p : (abs_p % cap_slots);
    size_t kv_dst = ((size_t)h * cap_slots + slot) * 64u + d;
    k_cache[kv_dst] = (_Float16)k_rot;
    v_cache[kv_dst] = (_Float16)vv;

    if (h == 0u && d == 0u) {
        kpos[slot] = (int32_t)abs_p;
    }
}

/* Fused single-token (S == 1) Canon4+Bias(Q,K,V) -> QK-Norm -> YaRN RoPE -> SkipV1 -> FP16 KV write.
 * Reads pos = d_pos[0] from device memory (HIP-Graph safe!). Grid: (H, 1, 1), Block: 64.
 */
extern "C" __global__ __launch_bounds__(64) void hix1_canon_qkv_post_kv_f16_decode(
    const float *qkv,
    const float *w_cq,
    const float *w_ck,
    const float *w_cv,
    const float *qkv_b,
    float *tail_q,
    float *tail_k,
    float *tail_v,
    float *v1_buf,
    const float *rope_cos,
    const float *rope_sin,
    float *q_buf,
    _Float16 *k_cache,
    _Float16 *v_cache,
    int32_t *kpos,
    const uint32_t *d_pos,
    uint32_t layer_idx,
    uint32_t H,
    uint32_t cap_slots,
    uint32_t window,
    float qk_scale,
    float qk_eps
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (h >= H) return;

    uint32_t C = H * 64u;
    uint32_t c = h * 64u + d;
    uint32_t pos = d_pos[b];
    uint32_t half_h = H >> 1;
    uint32_t v_rows = (layer_idx == 0u) ? C : (half_h * 64u);
    uint32_t qkv_stride = 2u * C + v_rows;

    const float *qkv_b_row = qkv + (size_t)b * qkv_stride;
    float *tq = tail_q + (size_t)b * (3u * C);
    float *tk = tail_k + (size_t)b * (3u * C);
    float *tv = tail_v + (size_t)b * (3u * v_rows);
    float *v1b = v1_buf + (size_t)b * C;
    float *qb = q_buf + (size_t)b * C;
    _Float16 *kc = k_cache + ((size_t)b * H + h) * cap_slots * 64u;
    _Float16 *vc = v_cache + ((size_t)b * H + h) * cap_slots * 64u;
    int32_t *kp = kpos + (size_t)b * cap_slots;

    // Q canon4 + bias
    const float *wcq = w_cq + (size_t)c * 4u;
    float q3 = tq[0u * C + c];
    float q2 = tq[1u * C + c];
    float q1 = tq[2u * C + c];
    float uq = qkv_b_row[c];
    float qv = uq + (wcq[0] * uq + wcq[1] * q1 + wcq[2] * q2 + wcq[3] * q3) + qkv_b[c];
    tq[0u * C + c] = q2;
    tq[1u * C + c] = q1;
    tq[2u * C + c] = uq;

    // K canon4 + bias
    const float *wck = w_ck + (size_t)c * 4u;
    float k3 = tk[0u * C + c];
    float k2 = tk[1u * C + c];
    float k1 = tk[2u * C + c];
    float uk = qkv_b_row[C + c];
    float kv = uk + (wck[0] * uk + wck[1] * k1 + wck[2] * k2 + wck[3] * k3) + qkv_b[C + c];
    tk[0u * C + c] = k2;
    tk[1u * C + c] = k1;
    tk[2u * C + c] = uk;

    // QK-norm + half-split RoPE
    float q_rms = rsqrtf(w64_sum(qv * qv) * (1.0f / 64.0f) + qk_eps);
    float k_rms = rsqrtf(w64_sum(kv * kv) * (1.0f / 64.0f) + qk_eps);
    qv *= qk_scale * q_rms;
    kv *= k_rms;

    float q_partner = __shfl_xor(qv, 32, 64);
    float k_partner = __shfl_xor(kv, 32, 64);
    uint32_t pair = d & 31u;
    size_t r_idx = (size_t)pos * 32u + pair;
    float cs = rope_cos[r_idx];
    float sn = rope_sin[r_idx];

    float q_rot = (d < 32u) ? (qv * cs + q_partner * sn) : (qv * cs - q_partner * sn);
    float k_rot = (d < 32u) ? (kv * cs + k_partner * sn) : (kv * cs - k_partner * sn);
    qb[c] = q_rot;

    // V canon4 + bias + Value Residual / SkipV1
    float vv;
    if (layer_idx == 0u) {
        const float *wcv = w_cv + (size_t)c * 4u;
        float v3 = tv[0u * C + c];
        float v2 = tv[1u * C + c];
        float v1 = tv[2u * C + c];
        float uv = qkv_b_row[2u * C + c];
        vv = uv + (wcv[0] * uv + wcv[1] * v1 + wcv[2] * v2 + wcv[3] * v3) + qkv_b[2u * C + c];
        tv[0u * C + c] = v2;
        tv[1u * C + c] = v1;
        tv[2u * C + c] = uv;
        v1b[c] = vv;
    } else {
        if (h < half_h) {
            const float *wcv = w_cv + (size_t)c * 4u;
            float v3 = tv[0u * v_rows + c];
            float v2 = tv[1u * v_rows + c];
            float v1 = tv[2u * v_rows + c];
            float uv = qkv_b_row[2u * C + c];
            float v_own = uv + (wcv[0] * uv + wcv[1] * v1 + wcv[2] * v2 + wcv[3] * v3) + qkv_b[2u * C + c];
            tv[0u * v_rows + c] = v2;
            tv[1u * v_rows + c] = v1;
            tv[2u * v_rows + c] = uv;
            vv = 0.5f * v_own + 0.5f * v1b[c];
        } else {
            vv = v1b[c];
        }
    }

    uint32_t slot = (window == 0u) ? pos : (pos % cap_slots);
    size_t kv_dst = (size_t)slot * 64u + d;
    kc[kv_dst] = (_Float16)k_rot;
    vc[kv_dst] = (_Float16)vv;

    if (h == 0u && d == 0u) {
        kp[slot] = (int32_t)pos;
    }
}

/* FlashAttention-2 Prefill (S >= 1, FP16 KV) + AttnGate fusion.
 * BQ = 8 queries/WG (2 per Wave64), BK = 32 KV tile in LDS, D = 64.
 * Grid: (H, (S + 7) / 8, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_fa2_prefill_swa_gate_f16kv(
    const float *q_buf,
    const _Float16 *k_cache,
    const _Float16 *v_cache,
    const int32_t *kpos,
    const float *ln1_a,
    const float *attn_gate_w,
    float *y_out,
    uint32_t S,
    uint32_t pos,
    uint32_t H,
    uint32_t cap_slots,
    uint32_t active_slots,
    uint32_t window,
    float inv_sqrt_d
) {
    __shared__ float smem_K[32][64];
    __shared__ float smem_V[32][64];
    __shared__ int32_t smem_kpos[32];

    uint32_t h = blockIdx.x;
    uint32_t q_blk = blockIdx.y * 8u;
    if (h >= H || q_blk >= S) return;

    uint32_t tid = threadIdx.x;
    uint32_t w = tid >> 6;         // 0..3
    uint32_t d = tid & 63u;        // 0..63
    uint32_t C = H * 64u;
    float qscale = inv_sqrt_d * HIX1_LOG2E;

    uint32_t qs0 = q_blk + w * 2u + 0u;
    uint32_t qs1 = q_blk + w * 2u + 1u;

    float q0 = (qs0 < S) ? q_buf[(size_t)qs0 * C + h * 64u + d] * qscale : 0.0f;
    float q1 = (qs1 < S) ? q_buf[(size_t)qs1 * C + h * 64u + d] * qscale : 0.0f;

    float o0 = 0.0f, o1 = 0.0f;
    float m0 = -1e38f, m1 = -1e38f;
    float l0 = 0.0f, l1 = 0.0f;

    int32_t qi0 = (int32_t)(pos + qs0);
    int32_t qi1 = (int32_t)(pos + qs1);
    int32_t mk0 = (window == 0u) ? -1 : (qi0 - (int32_t)window);
    int32_t mk1 = (window == 0u) ? -1 : (qi1 - (int32_t)window);

    bool linear_slots = (window == 0u) || (pos + S <= cap_slots);
    int32_t qi_blk_min = (int32_t)(pos + q_blk);
    uint32_t qs_blk_last = (q_blk + 7u < S) ? (q_blk + 7u) : (S - 1u);
    int32_t qi_blk_max = (int32_t)(pos + qs_blk_last);

    size_t head_base = (size_t)h * cap_slots * 64u;
    uint32_t kv_t = tid >> 3;           // 0..31
    uint32_t kv_d8 = (tid & 7u) << 3;   // 0, 8, .., 56

    for (uint32_t tile_start = 0u; tile_start < active_slots; tile_start += 32u) {
        if (linear_slots) {
            if ((int32_t)tile_start > qi_blk_max) break;
            if (window != 0u && (int32_t)(tile_start + 31u) <= (qi_blk_min - (int32_t)window)) {
                continue;
            }
        }

        uint32_t g_slot = tile_start + kv_t;
        if (g_slot < active_slots) {
            size_t kv_off = head_base + (size_t)g_slot * 64u + kv_d8;
            h8 kv = *(const h8 *)(k_cache + kv_off);
            h8 vv = *(const h8 *)(v_cache + kv_off);
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                smem_K[kv_t][kv_d8 + j] = (float)kv[j];
                smem_V[kv_t][kv_d8 + j] = (float)vv[j];
            }
            if (kv_d8 == 0u) smem_kpos[kv_t] = kpos[g_slot];
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                smem_K[kv_t][kv_d8 + j] = 0.0f;
                smem_V[kv_t][kv_d8 + j] = 0.0f;
            }
            if (kv_d8 == 0u) smem_kpos[kv_t] = -1;
        }
        __syncthreads();

        uint32_t tile_rem = active_slots - tile_start;
        uint32_t tile_n = (tile_rem < 32u) ? tile_rem : 32u;

        for (uint32_t t = 0u; t < tile_n; t += 2u) {
            int32_t kj0 = smem_kpos[t + 0u];
            int32_t kj1 = smem_kpos[t + 1u];
            float kd0 = smem_K[t + 0u][d];
            float kd1 = smem_K[t + 1u][d];
            float vd0 = smem_V[t + 0u][d];
            float vd1 = smem_V[t + 1u][d];

            if (qs0 < S) {
                float d0 = w64_sum(q0 * kd0);
                float d1 = w64_sum(q0 * kd1);
                float s0 = (kj0 >= 0 && kj0 <= qi0 && (window == 0u || kj0 > mk0)) ? d0 : -1e38f;
                float s1 = (kj1 >= 0 && kj1 <= qi0 && (window == 0u || kj1 > mk0)) ? d1 : -1e38f;
                float mt = fmaxf(s0, s1);
                if (mt > -1e30f) {
                    float mn = fmaxf(m0, mt);
                    float al = (l0 > 0.0f) ? exp2f(m0 - mn) : 0.0f;
                    float p0 = (s0 > -1e30f) ? exp2f(s0 - mn) : 0.0f;
                    float p1 = (s1 > -1e30f) ? exp2f(s1 - mn) : 0.0f;
                    l0 = l0 * al + (p0 + p1);
                    o0 = o0 * al + p0 * vd0 + p1 * vd1;
                    m0 = mn;
                }
            }
            if (qs1 < S) {
                float d0 = w64_sum(q1 * kd0);
                float d1 = w64_sum(q1 * kd1);
                float s0 = (kj0 >= 0 && kj0 <= qi1 && (window == 0u || kj0 > mk1)) ? d0 : -1e38f;
                float s1 = (kj1 >= 0 && kj1 <= qi1 && (window == 0u || kj1 > mk1)) ? d1 : -1e38f;
                float mt = fmaxf(s0, s1);
                if (mt > -1e30f) {
                    float mn = fmaxf(m1, mt);
                    float al = (l1 > 0.0f) ? exp2f(m1 - mn) : 0.0f;
                    float p0 = (s0 > -1e30f) ? exp2f(s0 - mn) : 0.0f;
                    float p1 = (s1 > -1e30f) ? exp2f(s1 - mn) : 0.0f;
                    l1 = l1 * al + (p0 + p1);
                    o1 = o1 * al + p0 * vd0 + p1 * vd1;
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }

    if (qs0 < S) {
        float yd = (l0 > 0.0f) ? (o0 / l0) : 0.0f;
        float gt = (d < HIX1_GATE_DIMS)
            ? (ln1_a[(size_t)qs0 * C + d] * attn_gate_w[(size_t)h * HIX1_GATE_DIMS + d])
            : 0.0f;
        float g = 2.0f / (1.0f + expf(-w64_sum(gt)));
        y_out[(size_t)qs0 * C + h * 64u + d] = yd * g;
    }
    if (qs1 < S) {
        float yd = (l1 > 0.0f) ? (o1 / l1) : 0.0f;
        float gt = (d < HIX1_GATE_DIMS)
            ? (ln1_a[(size_t)qs1 * C + d] * attn_gate_w[(size_t)h * HIX1_GATE_DIMS + d])
            : 0.0f;
        float g = 2.0f / (1.0f + expf(-w64_sum(gt)));
        y_out[(size_t)qs1 * C + h * 64u + d] = yd * g;
    }
}

/* Split-KV FlashDecoding Stage 1 (S == 1 per seq, FP16 KV, HIP-Graph safe via d_pos[b]).
 * Grid: (H, HIX1_ATTN_SPLITS, B), Block: 64.
 */
extern "C" __global__ __launch_bounds__(64) void hix1_attn_decode_splitk_f16kv(
    const float *q_buf,
    const _Float16 *k_cache,
    const _Float16 *v_cache,
    const int32_t *kpos,
    const uint32_t *d_pos,
    float *part_m,
    float *part_l,
    float *part_o,
    uint32_t H,
    uint32_t cap_slots,
    uint32_t window,
    float inv_sqrt_d
) {
    uint32_t h = blockIdx.x;
    uint32_t sp = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t d = threadIdx.x;
    if (h >= H || sp >= HIX1_ATTN_SPLITS) return;

    uint32_t pos = d_pos[b];
    uint32_t next_pos = pos + 1u;
    uint32_t active_slots = (window == 0u) ? next_pos : ((next_pos < cap_slots) ? next_pos : cap_slots);

    uint32_t chunk = (active_slots + HIX1_ATTN_SPLITS - 1u) / HIX1_ATTN_SPLITS;
    uint32_t start = sp * chunk;
    uint32_t end = start + chunk;
    if (end > active_slots) end = active_slots;

    uint32_t split_idx = (b * H + h) * HIX1_ATTN_SPLITS + sp;
    if (start >= end) {
        part_o[(size_t)split_idx * 64u + d] = 0.0f;
        if (d == 0u) {
            part_m[split_idx] = -1e38f;
            part_l[split_idx] = 0.0f;
        }
        return;
    }

    float qd = q_buf[((size_t)b * H + h) * 64u + d] * (inv_sqrt_d * HIX1_LOG2E);
    int32_t qi = (int32_t)pos;
    int32_t min_k = (window == 0u) ? -1 : (qi - (int32_t)window);
    size_t head_base = ((size_t)b * H + h) * cap_slots * 64u;
    const int32_t *kp = kpos + (size_t)b * cap_slots;

    float m_max = -1e38f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    uint32_t slot = start;
    for (; slot + 4u <= end; slot += 4u) {
        int32_t kj0 = kp[slot + 0u];
        int32_t kj1 = kp[slot + 1u];
        int32_t kj2 = kp[slot + 2u];
        int32_t kj3 = kp[slot + 3u];

        size_t o0 = head_base + (size_t)(slot + 0u) * 64u + d;
        size_t o1 = o0 + 64u;
        size_t o2 = o1 + 64u;
        size_t o3 = o2 + 64u;

        float k0 = (float)k_cache[o0];
        float k1 = (float)k_cache[o1];
        float k2 = (float)k_cache[o2];
        float k3 = (float)k_cache[o3];

        float d0 = w64_sum(qd * k0);
        float d1 = w64_sum(qd * k1);
        float d2 = w64_sum(qd * k2);
        float d3 = w64_sum(qd * k3);

        float s0 = (kj0 >= 0 && kj0 <= qi && (window == 0u || kj0 > min_k)) ? d0 : -1e38f;
        float s1 = (kj1 >= 0 && kj1 <= qi && (window == 0u || kj1 > min_k)) ? d1 : -1e38f;
        float s2 = (kj2 >= 0 && kj2 <= qi && (window == 0u || kj2 > min_k)) ? d2 : -1e38f;
        float s3 = (kj3 >= 0 && kj3 <= qi && (window == 0u || kj3 > min_k)) ? d3 : -1e38f;

        float mt = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        if (mt > -1e30f) {
            float m_new = fmaxf(m_max, mt);
            float al = (l_sum > 0.0f) ? exp2f(m_max - m_new) : 0.0f;
            float p0 = (s0 > -1e30f) ? exp2f(s0 - m_new) : 0.0f;
            float p1 = (s1 > -1e30f) ? exp2f(s1 - m_new) : 0.0f;
            float p2 = (s2 > -1e30f) ? exp2f(s2 - m_new) : 0.0f;
            float p3 = (s3 > -1e30f) ? exp2f(s3 - m_new) : 0.0f;
            l_sum = l_sum * al + (p0 + p1 + p2 + p3);
            acc = acc * al
                + p0 * (float)v_cache[o0]
                + p1 * (float)v_cache[o1]
                + p2 * (float)v_cache[o2]
                + p3 * (float)v_cache[o3];
            m_max = m_new;
        }
    }

    for (; slot < end; ++slot) {
        int32_t kj = kp[slot];
        if (kj < 0 || kj > qi || (window != 0u && kj <= min_k)) continue;
        size_t off = head_base + (size_t)slot * 64u + d;
        float score = w64_sum(qd * (float)k_cache[off]);
        float m_new = fmaxf(m_max, score);
        float al = (l_sum > 0.0f) ? exp2f(m_max - m_new) : 0.0f;
        float bt = exp2f(score - m_new);
        l_sum = l_sum * al + bt;
        acc = acc * al + bt * (float)v_cache[off];
        m_max = m_new;
    }

    part_o[(size_t)split_idx * 64u + d] = acc;
    if (d == 0u) {
        part_m[split_idx] = m_max;
        part_l[split_idx] = l_sum;
    }
}

/* Split-KV FlashDecoding Stage 2: reduce 16 splits + fuse AttnGate. Grid: (H, B, 1), Block: 64. */
extern "C" __global__ __launch_bounds__(64) void hix1_attn_decode_reduce_gate_f32(
    const float *part_m,
    const float *part_l,
    const float *part_o,
    const float *ln1_a,
    const float *attn_gate_w,
    float *y_out,
    uint32_t H
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (h >= H) return;

    uint32_t base = (b * H + h) * HIX1_ATTN_SPLITS;
    float m_tot = -1e38f;
    float l_tot = 0.0f;
    float o_tot = 0.0f;

    #pragma unroll
    for (uint32_t sp = 0; sp < HIX1_ATTN_SPLITS; ++sp) {
        float l_sp = part_l[base + sp];
        if (l_sp <= 0.0f) continue;
        float m_sp = part_m[base + sp];
        float o_sp = part_o[(size_t)(base + sp) * 64u + d];
        float m_new = fmaxf(m_tot, m_sp);
        float w_old = (l_tot > 0.0f) ? exp2f(m_tot - m_new) : 0.0f;
        float w_sp = exp2f(m_sp - m_new);
        l_tot = l_tot * w_old + l_sp * w_sp;
        o_tot = o_tot * w_old + o_sp * w_sp;
        m_tot = m_new;
    }

    float yd = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const float *lna = ln1_a + (size_t)b * (H * 64u);
    float gt = (d < HIX1_GATE_DIMS)
        ? (lna[d] * attn_gate_w[(size_t)h * HIX1_GATE_DIMS + d])
        : 0.0f;
    float gd = w64_sum(gt);
    float g = 2.0f / (1.0f + expf(-gd));
    y_out[((size_t)b * H + h) * 64u + d] = yd * g;
}

/* SwiGLU (prefill path): out[s, c] = silu(in[s, c]) * in[s, hid + c] */
extern "C" __global__ __launch_bounds__(256) void hix1_swiglu_f32(
    const float *h_in,
    float *h_out,
    uint32_t S,
    uint32_t hid
) {
    uint32_t s = blockIdx.y;
    if (s >= S) return;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hid) return;

    const float *row = h_in + (size_t)s * (hid * 2u);
    float gt = row[c];
    float up = row[hid + c];
    float silu_gt = gt / (1.0f + expf(-gt));
    h_out[(size_t)s * hid + c] = silu_gt * up;
}

/* x[s, c] += y[s, c] + (has_bias ? bias[c] : 0.0f) */
extern "C" __global__ __launch_bounds__(256) void hix1_residual_add_f32(
    float *x,
    const float *y,
    const float *bias,
    uint32_t S,
    uint32_t C,
    uint32_t has_bias
) {
    uint32_t s = blockIdx.y;
    if (s >= S) return;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    size_t idx = (size_t)s * C + c;
    float b = has_bias ? bias[c] : 0.0f;
    x[idx] += y[idx] + b;
}

/* Vectorized h8 softcapped LM head: 4 Wave64s/WG, 2 rows/Wave64 (8 rows/WG). */
extern "C" __global__ __launch_bounds__(256) void hix1_lm_head_softcap_f16_f32(
    const float *z,
    const _Float16 *wte,
    float *logits_out,
    uint32_t V,
    uint32_t C,
    float softcap
) {
    uint32_t wave_in_blk = threadIdx.x >> 6;
    uint32_t lane = threadIdx.x & 63u;
    uint32_t v0 = blockIdx.x * 8u + wave_in_blk * 2u;
    uint32_t v1 = v0 + 1u;
    if (v0 >= V) return;

    const f4 *zv = (const f4 *)z;
    const h8 *wv0 = (const h8 *)(wte + (size_t)v0 * C);
    const h8 *wv1 = (v1 < V) ? (const h8 *)(wte + (size_t)v1 * C) : wv0;
    uint32_t nvec8 = C >> 3;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t idx = lane; idx < nvec8; idx += 64u) {
        f4 x0 = zv[idx * 2u];
        f4 x1 = zv[idx * 2u + 1u];
        h8 w0 = wv0[idx];
        acc0 += x0[0] * (float)w0[0] + x0[1] * (float)w0[1]
              + x0[2] * (float)w0[2] + x0[3] * (float)w0[3]
              + x1[0] * (float)w0[4] + x1[1] * (float)w0[5]
              + x1[2] * (float)w0[6] + x1[3] * (float)w0[7];
        if (v1 < V) {
            h8 w1 = wv1[idx];
            acc1 += x0[0] * (float)w1[0] + x0[1] * (float)w1[1]
                  + x0[2] * (float)w1[2] + x0[3] * (float)w1[3]
                  + x1[0] * (float)w1[4] + x1[1] * (float)w1[5]
                  + x1[2] * (float)w1[6] + x1[3] * (float)w1[7];
        }
    }

    float d0 = w64_sum(acc0);
    float d1 = (v1 < V) ? w64_sum(acc1) : 0.0f;
    if (lane == 0u) {
        logits_out[v0] = (softcap > 0.0f) ? (softcap * tanhf(d0 / softcap)) : d0;
        if (v1 < V) {
            logits_out[v1] = (softcap > 0.0f) ? (softcap * tanhf(d1 / softcap)) : d1;
        }
    }
}

/* Fused GPU argmax Stage 1 over wte (omits monotonic softcap tanhf).
 * 4 Wave64s/WG, 16 rows per Wave64 (64 rows/WG). Grid: ((V + 63) / 64, 1, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_lm_head_argmax_stage1_f16_f32(
    const float *z,
    const _Float16 *wte,
    float *part_val,
    uint32_t *part_idx,
    uint32_t V,
    uint32_t C
) {
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    uint32_t wave = threadIdx.x >> 6;
    uint32_t lane = threadIdx.x & 63u;
    uint32_t nvec8 = C >> 3;
    const f4 *zv = (const f4 *)z;

    float best_v = -1e38f;
    uint32_t best_i = 0xffffffffu;

    uint32_t base_v = blockIdx.x * 64u + wave * 16u;
    for (uint32_t p = 0u; p < 16u; p += 2u) {
        uint32_t v0 = base_v + p;
        uint32_t v1 = v0 + 1u;
        if (v0 >= V) break;

        const h8 *wv0 = (const h8 *)(wte + (size_t)v0 * C);
        const h8 *wv1 = (v1 < V) ? (const h8 *)(wte + (size_t)v1 * C) : wv0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t idx = lane; idx < nvec8; idx += 64u) {
            f4 x0 = zv[idx * 2u];
            f4 x1 = zv[idx * 2u + 1u];
            h8 w0 = wv0[idx];
            acc0 += x0[0] * (float)w0[0] + x0[1] * (float)w0[1]
                  + x0[2] * (float)w0[2] + x0[3] * (float)w0[3]
                  + x1[0] * (float)w0[4] + x1[1] * (float)w0[5]
                  + x1[2] * (float)w0[6] + x1[3] * (float)w0[7];
            if (v1 < V) {
                h8 w1 = wv1[idx];
                acc1 += x0[0] * (float)w1[0] + x0[1] * (float)w1[1]
                      + x0[2] * (float)w1[2] + x0[3] * (float)w1[3]
                      + x1[0] * (float)w1[4] + x1[1] * (float)w1[5]
                      + x1[2] * (float)w1[6] + x1[3] * (float)w1[7];
            }
        }
        float d0 = w64_sum(acc0);
        float d1 = (v1 < V) ? w64_sum(acc1) : -1e38f;
        if (lane == 0u) {
            if (d0 > best_v || (d0 == best_v && v0 < best_i)) {
                best_v = d0;
                best_i = v0;
            }
            if (v1 < V && (d1 > best_v || (d1 == best_v && v1 < best_i))) {
                best_v = d1;
                best_i = v1;
            }
        }
    }

    if (lane == 0u) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float bv = s_val[0];
        uint32_t bi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            float ov = s_val[w];
            uint32_t oi = s_idx[w];
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        part_val[blockIdx.x] = bv;
        part_idx[blockIdx.x] = bi;
    }
}

/* Fused GPU argmax Stage 2: reduces partials -> d_toks[0] and advances d_pos[0] += 1.
 * Grid: (1, 1, 1), Block: 256.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_argmax_stage2_f32(
    const float *part_val,
    const uint32_t *part_idx,
    uint32_t n_parts,
    uint32_t *d_toks,
    uint32_t *d_pos,
    uint32_t *h_pinned_tok
) {
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 6;
    uint32_t lane = tid & 63u;

    float bv = -1e38f;
    uint32_t bi = 0xffffffffu;
    for (uint32_t i = tid; i < n_parts; i += 256u) {
        float v = part_val[i];
        uint32_t idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }

    w64_max_pair(bv, bi);
    if (lane == 0u) {
        s_val[wave] = bv;
        s_idx[wave] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        float wv = s_val[0];
        uint32_t wi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            float ov = s_val[w];
            uint32_t oi = s_idx[w];
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        uint32_t cur_pos = d_pos[0];
        d_toks[0] = wi;
        d_pos[0] = cur_pos + 1u;
        if (h_pinned_tok != nullptr) {
            h_pinned_tok[cur_pos & 63u] = wi;
        }
    }
}

/* Batched 2-stage Argmax Stage 1 over precomputed logits[B, V].
 * Grid: (64, B, 1), Block: 256. n_parts == 64.
 */
extern "C" __global__ __launch_bounds__(256) void hix1_argmax_rows_stage1_f32(
    const float *logits,
    float *part_val,
    uint32_t *part_idx,
    uint32_t V,
    uint32_t n_parts
) {
    __shared__ float s_val[4];
    __shared__ uint32_t s_idx[4];

    uint32_t bx = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 6;
    uint32_t lane = tid & 63u;

    const float *row = logits + (size_t)b * V;
    uint32_t start = (uint32_t)(((size_t)V * bx) / n_parts);
    uint32_t end = (uint32_t)(((size_t)V * (bx + 1u)) / n_parts);

    float bv = -1e38f;
    uint32_t bi = 0xffffffffu;
    for (uint32_t i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }

    w64_max_pair(bv, bi);
    if (lane == 0u) {
        s_val[wave] = bv;
        s_idx[wave] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        float wv = s_val[0];
        uint32_t wi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            float ov = s_val[w];
            uint32_t oi = s_idx[w];
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        size_t dst = (size_t)b * n_parts + bx;
        part_val[dst] = wv;
        part_idx[dst] = wi;
    }
}

/* Batched 2-stage Argmax Stage 2: reduces 64 partials per seq -> d_toks[b], d_pos[b], h_pinned_tok[(pos&63)*B + b].
 * Grid: (B, 1, 1), Block: 64.
 */
extern "C" __global__ __launch_bounds__(64) void hix1_argmax_rows_stage2_f32(
    const float *part_val,
    const uint32_t *part_idx,
    uint32_t n_parts,
    uint32_t *d_toks,
    uint32_t *d_pos,
    uint32_t *h_pinned_tok,
    uint32_t B
) {
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x;

    float bv = -1e38f;
    uint32_t bi = 0xffffffffu;
    size_t base = (size_t)b * n_parts;
    for (uint32_t i = lane; i < n_parts; i += 64u) {
        float v = part_val[base + i];
        uint32_t idx = part_idx[base + i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    w64_max_pair(bv, bi);

    if (lane == 0u) {
        uint32_t cur_pos = d_pos[b];
        d_toks[b] = bi;
        d_pos[b] = cur_pos + 1u;
        if (h_pinned_tok != nullptr) {
            h_pinned_tok[(size_t)(cur_pos & 63u) * B + b] = bi;
        }
    }
}
