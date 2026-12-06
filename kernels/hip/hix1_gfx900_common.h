#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int HIX2_WAVE_SIZE = 64;

#if defined(__HIP_DEVICE_COMPILE__)
#define G_PTR(T) T __attribute__((address_space(1))) *
#define G_CPTR(T) const T __attribute__((address_space(1))) *
#else
#define G_PTR(T) T*
#define G_CPTR(T) const T*
#endif

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using v4u32 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v2h hix2_as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ uint16_t hix2_f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float hix2_h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float hix2_round_f16_f(float v) {
    return hix2_h_bits2f(hix2_f2h_bits(v));
}

__device__ __forceinline__ uint32_t hix2_pack_h2_bits(float lo, float hi) {
    return static_cast<uint32_t>(hix2_f2h_bits(lo)) |
           (static_cast<uint32_t>(hix2_f2h_bits(hi)) << 16);
}

__device__ __forceinline__ void hix2_unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = hix2_h_bits2f(static_cast<uint16_t>(word & 0xFFFFu));
    hi = hix2_h_bits2f(static_cast<uint16_t>(word >> 16));
}

// 32-lane subwave XOR via ds_swizzle (operates independently on lanes [0..31] and [32..63] on gfx900).
template <int Mask>
__device__ __forceinline__ float hix2_subwave32_xor_f32(float v) {
    static_assert(Mask >= 1 && Mask <= 16, "ds_swizzle mask must fit 5 bits");
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
}

template <int Mask>
__device__ __forceinline__ float hix2_shfl_xor_f32(float v) {
    if constexpr (Mask <= 16) {
        return hix2_subwave32_xor_f32<Mask>(v);
    } else {
        return __shfl_xor(v, Mask, 64);
    }
}

template <int Mask>
__device__ __forceinline__ int hix2_shfl_xor_i32(int v) {
    if constexpr (Mask <= 16) {
        return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1F);
    } else {
        return __shfl_xor(v, Mask, 64);
    }
}

template <int Mask>
__device__ __forceinline__ uint32_t hix2_shfl_xor_u32(uint32_t v) {
    if constexpr (Mask <= 16) {
        return static_cast<uint32_t>(
            __builtin_amdgcn_ds_swizzle(static_cast<int>(v), (Mask << 10) | 0x1F));
    } else {
        return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Mask, 64));
    }
}

__device__ __forceinline__ float hix2_subwave32_sum_f32(float v) {
    v += hix2_subwave32_xor_f32<16>(v);
    v += hix2_subwave32_xor_f32<8>(v);
    v += hix2_subwave32_xor_f32<4>(v);
    v += hix2_subwave32_xor_f32<2>(v);
    v += hix2_subwave32_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float hix2_subwave32_max_f32(float v) {
    v = fmaxf(v, hix2_subwave32_xor_f32<16>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<8>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<4>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<2>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float hix2_wave_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += hix2_subwave32_xor_f32<16>(v);
    v += hix2_subwave32_xor_f32<8>(v);
    v += hix2_subwave32_xor_f32<4>(v);
    v += hix2_subwave32_xor_f32<2>(v);
    v += hix2_subwave32_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float hix2_wave_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, hix2_subwave32_xor_f32<16>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<8>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<4>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<2>(v));
    v = fmaxf(v, hix2_subwave32_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t hix2_v_perm_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
    return __builtin_amdgcn_perm(src0, src1, sel);
}

// Emulated fdot2 (v2h -> f32) for gfx900 (no native v_dot2_f32_f16).
__device__ __forceinline__ float hix2_dot2_u32(uint32_t a, uint32_t b, float acc) {
    const float a0 = hix2_h_bits2f(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = hix2_h_bits2f(static_cast<uint16_t>(a >> 16));
    const float b0 = hix2_h_bits2f(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = hix2_h_bits2f(static_cast<uint16_t>(b >> 16));
    return acc + a0 * b0 + a1 * b1;
}

// Exact signed int8x4 dot-accumulate on gfx900 (no v_dot4_i32_i8 / sdot4).
__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc) {
    const int32_t a0 = static_cast<int32_t>(static_cast<int8_t>(a & 0xFF));
    const int32_t a1 = static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFF));
    const int32_t a2 = static_cast<int32_t>(static_cast<int8_t>((a >> 16) & 0xFF));
    const int32_t a3 = static_cast<int32_t>(static_cast<int8_t>(a >> 24));
    const int32_t b0 = static_cast<int32_t>(static_cast<int8_t>(b & 0xFF));
    const int32_t b1 = static_cast<int32_t>(static_cast<int8_t>((b >> 8) & 0xFF));
    const int32_t b2 = static_cast<int32_t>(static_cast<int8_t>((b >> 16) & 0xFF));
    const int32_t b3 = static_cast<int32_t>(static_cast<int8_t>(b >> 24));
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

__device__ __forceinline__ uint32_t hix2_readfirst_u32(uint32_t v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint4 hix2_load_uint4_slc(const uint4* __restrict__ p, uint32_t use_slc) {
    if (use_slc != 0u) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *p;
}

__device__ __forceinline__ float hix2_block_sum_256_f32(float v, float* lds_red) {
    v = hix2_wave_sum_f32(v);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    __syncthreads();
    if (lane == 0) {
        lds_red[wave] = v;
    }
    __syncthreads();
    return lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
}
