// Réécriture explicite, non traduite automatiquement : vraie colle pool TemporalFix RC11.
// Même uint pack et même ordre des additions FP32 que tfix_pool.comp.
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;
[[vk::binding(2, 0)]] StructuredBuffer<uint> shape;

// Match the existing GLSL pack/unpack instructions; no Int16/Float16 feature
// is required on the standalone generic Vulkan device.
float2 unpack_half(uint v) { return spirv_asm { result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $v; }; }
uint pack_half(float2 v) { return spirv_asm { result:$$uint = OpExtInst glsl450 PackHalf2x16 $v; }; }
float read_half(uint i) { return unpack_half(src[i / 2u])[i % 2u]; }
float pool(uint at) {
    uint w = shape[0], h = shape[1], plane = w * h;
    uint c = at / plane, p = at % plane, x = p % w, y = p / w;
    uint base = c * 4u * plane + 4u * y * w + 2u * x;
    precise float accum = read_half(base) + read_half(base + 1u);
    accum = accum + read_half(base + 2u * w);
    accum = accum + read_half(base + 2u * w + 1u);
    return accum * 0.25f;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = 2u * gid.x;
    if (i >= 3u * shape[0] * shape[1] || shape[7] != 1u) return;
    dst[(shape[2] + i) / 2u] = pack_half(float2(pool(i),pool(i + 1u)));
}
