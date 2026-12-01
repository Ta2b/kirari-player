// Arrondi RTE observable entre les groupes K16 du MMA, comme dans gate_cat.
float half_rte(float value) {
    uint bits = asuint(value);
    uint sign = bits & 0x80000000u;
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return value;
    if (magnitude >= 0x477ff000u) return asfloat(sign | 0x7f800000u);
    if (magnitude >= 0x38800000u) {
        uint rounded = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) & ~0x1fffu;
        return asfloat(sign | rounded);
    }
    if (magnitude < 0x33000000u) return asfloat(sign);
    uint mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    uint shift = 126u - (magnitude >> 23);
    uint units = (mantissa + ((1u << (shift - 1)) - 1u) + ((mantissa >> shift) & 1u)) >> shift;
    return asfloat(sign | asuint(float(units) * 0x1p-24));
}

float decode_half(uint bits) {
    uint sign = (bits & 0x8000u) << 16;
    uint exponent = (bits >> 10) & 31u;
    uint mantissa = bits & 0x3ffu;
    if (exponent == 0) return asfloat(sign | asuint(float(mantissa) * 0x1p-24));
    uint high = exponent == 31 ? 255u : exponent + 112u;
    return asfloat(sign | (high << 23) | (mantissa << 13));
}

float weight(uint stage, uint co, uint k) {
    // Inverse de span_native::pack, sans transposer les poids entre CUDA et Vulkan.
    uint lane = (co & 7u) * 4 + ((k & 7u) >> 1);
    uint word = ((stage * 4 + co / 16) * 32 + lane) * 4;
    word += ((co & 8u) >> 2) + (k >> 3);
    return decode_half((packed_weights[word] >> ((k & 1u) * 16)) & 0xffffu);
}

