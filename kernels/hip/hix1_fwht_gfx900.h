#pragma once

#include "hix2_abi.h"
#include "hix1_gfx900_common.h"

__device__ __forceinline__ float hix2_rademacher_sign(uint32_t seed, uint32_t idx) {
    const uint32_t h = (seed ^ idx) * HIX2_HASH_MUL;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
}

template <int Mask>
__device__ __forceinline__ void hix2_fwht_bfly_step(float (&a)[4], uint32_t sublane) {
    const bool hi = (sublane & static_cast<uint32_t>(Mask)) != 0u;
    const float p0 = hix2_subwave32_xor_f32<Mask>(a[0]);
    const float p1 = hix2_subwave32_xor_f32<Mask>(a[1]);
    const float p2 = hix2_subwave32_xor_f32<Mask>(a[2]);
    const float p3 = hix2_subwave32_xor_f32<Mask>(a[3]);
    a[0] = hi ? (p0 - a[0]) : (a[0] + p0);
    a[1] = hi ? (p1 - a[1]) : (a[1] + p1);
    a[2] = hi ? (p2 - a[2]) : (a[2] + p2);
    a[3] = hi ? (p3 - a[3]) : (a[3] + p3);
}

// Each 32-lane subwave inside Wave64 holds 128 floats (4 per lane) and executes
// a self-contained FWHT-128 using ds_swizzle (masks 1..16).
__device__ __forceinline__ void hix2_fwht128_subwave32_regs(float (&a)[4], uint32_t sublane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    hix2_fwht_bfly_step<1>(a, sublane);
    hix2_fwht_bfly_step<2>(a, sublane);
    hix2_fwht_bfly_step<4>(a, sublane);
    hix2_fwht_bfly_step<8>(a, sublane);
    hix2_fwht_bfly_step<16>(a, sublane);

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= inv_sqrt128;
    }
}
