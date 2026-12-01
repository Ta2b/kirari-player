// Port de span_native::conv_kernel<64, 48, 9, 1, kNhwc, kPixel, false, kF16>.
// Convolution directe puis DepthToSpace(4, CRD), dans le même dispatch.
#ifndef CPU_REPLAY
#define CPU_REPLAY 0
#endif
#ifndef PIXEL_SINK
#define PIXEL_SINK 0 // 0 NCHW FP16, 1 RGBA16 UNORM, 2 RGB10A2 UNORM.
#endif
#ifndef DUAL_OUTPUT
#define DUAL_OUTPUT 0
#endif
static const uint Channels = 64;
[[vk::binding(0, 0)]] StructuredBuffer<half> stem;  // S0 après conv_cat.
#if PIXEL_SINK == 0
[[vk::binding(1, 0)]] RWStructuredBuffer<half> result;
#elif CPU_REPLAY && PIXEL_SINK == 1
[[vk::binding(1, 0)]] RWStructuredBuffer<uint16_t> result;
#elif CPU_REPLAY
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> result;
#elif PIXEL_SINK == 1
[[vk::binding(1, 0)]] [[vk::image_format("rgba16")]] RWTexture2D<float4> result;
#else
[[vk::binding(1, 0)]] [[vk::image_format("rgb10_a2")]] RWTexture2D<float4> result;
#endif
[[vk::binding(2, 0)]] StructuredBuffer<uint> packed_weights;
[[vk::binding(3, 0)]] StructuredBuffer<float> bias;
[[vk::binding(4, 0)]] StructuredBuffer<uint> mask;
#if DUAL_OUTPUT
[[vk::binding(5, 0)]] RWStructuredBuffer<half> planar;
#endif

struct Params {
    uint width;
    uint height;
    uint row_begin;
    uint row_end;
    uint use_mask;
    uint surf_width;
    uint surf_height;
    uint dither;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

#include "../span-native-conv/packed_half.slang"

#if CPU_REPLAY
static float halo[9][Channels];
#else
groupshared float halo[9][Channels];
#endif

void load_tap(uint input, uint2 pixel) {
    uint tap = input / Channels;
    uint ci = input % Channels;
    int x = int(pixel.x) + int(tap % 3) - 1;
    int y = int(pixel.y) + int(tap / 3) - 1;
    bool valid = x >= 0 && y >= 0 && x < int(params.width) && y < int(params.height);
    if (!valid) { halo[tap][ci] = 0.0; return; }
    halo[tap][ci] = float(stem[(uint(y) * params.width + uint(x)) * Channels + ci]);
}

float weight48(uint stage, uint co, uint k) {
    uint lane = (co & 7u) * 4 + ((k & 7u) >> 1);
    uint word = ((stage * 3 + co / 16) * 32 + lane) * 4;
    word += ((co & 8u) >> 2) + (k >> 3);
    return decode_half((packed_weights[word] >> ((k & 1u) * 16)) & 0xffffu);
}

float conv(uint co) {
    precise float acc = 0.0;
    for (uint tap = 0; tap < 9; ++tap) {
        for (uint kc = 0; kc < 4; ++kc) {
            precise float work = acc;
            for (uint k = 0; k < 16; ++k)
                work += halo[tap][kc * 16 + k] * weight48(tap * 4 + kc, co, k);
            acc = half_rte(work);
        }
    }
    float finite_sum = isnan(acc) ? 0.0 : clamp(acc, -65504.0, 65504.0);
    float biased = finite_sum + bias[co];
    return half_rte(isnan(biased) ? 65504.0 : clamp(biased, -65504.0, 65504.0));
}

#if PIXEL_SINK != 0
float clamp_unit(float x) { return x > 0.0 ? min(x, 1.0) : 0.0; }
uint unorm16(float x) {
    precise float biased = clamp_unit(x) * 65535.0 + 0.5;
    return uint(biased);
}
uint ring_hash(uint2 coord, uint salt) {
    uint v = coord.x * 0x9e3779b1u ^ coord.y * 0x85ebca77u ^ salt * 0xc2b2ae3du;
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}
float ring_uniform(uint2 coord, uint salt) {
    return float(ring_hash(coord, salt) >> 8u) * 0x1p-24;
}
uint unorm10(float x, uint2 coord) {
    precise float biased = clamp_unit(x) * 1023.0 + 0.5;
    if (params.dither != 0) {
        precise float noise = (ring_uniform(coord, 5u) + ring_uniform(coord, 6u)) - 1.0;
        biased += noise;
    }
    return uint(clamp(biased, 0.0, 1023.0));
}
#endif

#if PIXEL_SINK == 0 || DUAL_OUTPUT
void store_planar(uint2 pos, float3 rgb) {
    uint width = 4u * params.width;
    uint plane = width * (4u * params.height);
    uint index = pos.y * width + pos.x;
    [unroll]
    for (uint c = 0; c < 3; ++c) {
        float value = rgb[c];
        uint offset = c * plane + index;
        __target_switch {
        case spirv:
#if DUAL_OUTPUT
            let destination = &planar[offset];
#else
            let destination = &result[offset];
#endif
            spirv_asm {
                %narrow : $$half = OpFConvert $value;
                OpDecorate %narrow FPRoundingMode 0;
                OpStore $destination %narrow;
            };
            break;
        default:
#if DUAL_OUTPUT
            planar[offset] = half(value);
#else
            result[offset] = half(value);
#endif
            break;
        }
    }
}
#endif

void store(uint2 source, uint subpixel) {
    uint2 pos = 4u * source + uint2(subpixel % 4u, subpixel / 4u);
#if PIXEL_SINK != 0
    const bool surface = pos.x < params.surf_width && pos.y < params.surf_height;
#if !DUAL_OUTPUT
    if (!surface) return;
#endif
#endif
    float r = conv(subpixel), g = conv(16u + subpixel), b = conv(32u + subpixel);
#if PIXEL_SINK == 0 || DUAL_OUTPUT
    store_planar(pos, float3(r, g, b));
#endif
#if PIXEL_SINK != 0
    if (!surface) return;
#if PIXEL_SINK == 1
    uint3 code = uint3(unorm16(r), unorm16(g), unorm16(b));
#if CPU_REPLAY
    uint index = 4u * (pos.y * params.surf_width + pos.x);
    result[index] = uint16_t(code.r);
    result[index + 1u] = uint16_t(code.g);
    result[index + 2u] = uint16_t(code.b);
    result[index + 3u] = uint16_t(65535u);
#else
    result[pos] = float4(float3(code) / 65535.0, 1.0);
#endif
#else
    uint3 code = uint3(unorm10(r, pos), unorm10(g, pos), unorm10(b, pos));
#if CPU_REPLAY
    result[pos.y * params.surf_width + pos.x] = code.r | (code.g << 10u) | (code.b << 20u) | (3u << 30u);
#else
    result[pos] = float4(float3(code) / 1023.0, 1.0);
#endif
#endif
#endif
}

bool active(uint3 group, out uint2 source) {
    source = uint2(group.x, params.row_begin + group.y);
    if (group.z != 0 || source.x >= params.width || source.y >= params.row_end) return false;
    if (params.use_mask != 0) {
        uint tile = (group.y / 8u) * ((params.width + 31u) / 32u) + group.x / 32u;
        return ((mask[tile / 32u] >> (tile % 32u)) & 1u) != 0;
    }
    return true;
}

#if CPU_REPLAY
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    uint2 source;
    if (!active(group, source)) return;
    for (uint i = 0; i < 9u * Channels; ++i) load_tap(i, source);
    for (uint subpixel = 0; subpixel < 16u; ++subpixel) store(source, subpixel);
}
#else
[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 group : SV_GroupID, uint subpixel : SV_GroupIndex) {
    uint2 source;
    if (!active(group, source)) return;
    for (uint i = subpixel; i < 9u * Channels; i += 16u) load_tap(i, source);
    GroupMemoryBarrierWithGroupSync();
    store(source, subpixel);
}
#endif
