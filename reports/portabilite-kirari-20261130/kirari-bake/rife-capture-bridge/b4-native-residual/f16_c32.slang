#pragma once

float widen_half_bits(uint bits)
{
    uint sign = (bits & 0x8000) << 16;
    uint exp = (bits >> 10) & 31;
    uint fraction = bits & 0x3ff;
    if (exp == 0)
        return asfloat(sign | asuint(float(fraction) * 0x1p-24));
    if (exp == 31)
        return asfloat(sign | 0x7f800000 | (fraction << 13));
    return asfloat(sign | ((exp + 112) << 23) | (fraction << 13));
}

// Arrondi RTE suivi d'un élargissement immédiat, comme to_half2/pair dans le CUDA.
float round_half(float value)
{
    uint bits = asuint(value);
    uint sign = bits & 0x80000000;
    uint magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000)
        return asfloat(sign | 0x7fc00000);
    if (magnitude >= 0x477ff000)
        return asfloat(sign | 0x7f800000);
    if (magnitude >= 0x38800000)
        return asfloat(sign | ((magnitude + 0xfff + ((magnitude >> 13) & 1)) & 0x7fffe000));
    if (magnitude <= 0x33000000)
        return asfloat(sign);
    uint shift = 126 - (magnitude >> 23);
    uint fraction = (magnitude & 0x7fffff) | 0x800000;
    uint midpoint = 1u << (shift - 1);
    uint rounded = (fraction + midpoint - 1 + ((fraction >> shift) & 1)) >> shift;
    return asfloat(sign | asuint(float(rounded) * 0x1p-24));
}

float packed_weight(StructuredBuffer<uint> weights, uint k_slices, uint tap, uint slice, uint channel, uint k)
{
    uint lane = (channel % 8) * 4 + (k % 8) / 2;
    uint word_in_lane = ((channel / 8) % 2) * 2 + k / 8;
    uint word = weights[(((tap * k_slices + slice) * 2 + channel / 16) * 32 + lane) * 4 +
                                    word_in_lane];
    return widen_half_bits((word >> (16 * (k & 1))) & 0xffff);
}

