// SPDX-License-Identifier: MPL-2.0
// Port des lectures et des calculs de fused_glue. Les vues FP32 de NCNN
// utilisent VkMat::cstep et propagent des valeurs FP16 exactes.

#if KIRARI_NCNN_F32
typedef float NetworkElement;
#else
typedef uint16_t NetworkElement;
#endif

[[vk::binding(0, 0)]] StructuredBuffer<uint16_t> pair_input;
[[vk::binding(1, 0)]] StructuredBuffer<NetworkElement> encode_a;
[[vk::binding(2, 0)]] StructuredBuffer<NetworkElement> encode_b;
[[vk::binding(3, 0)]] StructuredBuffer<NetworkElement> y0;
[[vk::binding(4, 0)]] StructuredBuffer<NetworkElement> y1;
[[vk::binding(5, 0)]] StructuredBuffer<NetworkElement> y2;
[[vk::binding(6, 0)]] StructuredBuffer<NetworkElement> y3;
[[vk::binding(7, 0)]] RWStructuredBuffer<NetworkElement> output_x;

struct GlueParams
{
    uint width, height, reduce, flows;
    uint pair_cstep, encode_a_cstep, encode_b_cstep, x_cstep;
    uint encode_pitch, x_pitch;
    uint scale0, scale1, scale2, scale3;
    uint pitch0, pitch1, pitch2, pitch3;
    uint cstep0, cstep1, cstep2, cstep3;
};

[[vk::push_constant]] ConstantBuffer<GlueParams> params;

// Conversion binary32 → binary16 RTE, y compris les sous-normaux et les égalités.
// L'arithmétique reste FP32 et la frontière FP16 est explicite à chaque arrondi CUDA.
uint half_bits(float value)
{
    uint bits = asuint(value);
    uint sign = (bits >> 16) & 0x8000;
    uint magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) return sign | 0x7e00;
    if (magnitude >= 0x477ff000) return sign | 0x7c00;
    if (magnitude >= 0x38800000)
        return sign | ((magnitude - 0x38000000 + 0xfff + ((magnitude >> 13) & 1)) >> 13);
    if (magnitude <= 0x33000000) return sign;
    uint shift = 126 - (magnitude >> 23);
    uint fraction = (magnitude & 0x7fffff) | 0x800000;
    uint midpoint = 1u << (shift - 1);
    return sign | ((fraction + midpoint - 1 + ((fraction >> shift) & 1)) >> shift);
}

float half_value(uint bits)
{
    uint sign = (bits & 0x8000) << 16;
    uint exponent = (bits >> 10) & 31;
    uint fraction = bits & 0x3ff;
    if (exponent == 31)
        return asfloat(sign | 0x7f800000 | (fraction << 13));
    if (exponent != 0)
        return asfloat(sign | ((exponent + 112) << 23) | (fraction << 13));
    if (fraction == 0)
        return asfloat(sign);
    uint first = uint(firstbithigh(fraction));
    return asfloat(sign | ((103 + first) << 23) | ((fraction << (23 - first)) & 0x7fffff));
}

float round_half(float value)
{
    return half_value(half_bits(value));
}

float read_net(NetworkElement value)
{
#if KIRARI_NCNN_F32
    // PNNX exécute en FP32. La colle voit l'équivalent de la sortie FP16 du réseau source.
    return round_half(value);
#else
    return half_value(uint(value));
#endif
}

void store_net(uint position, float value)
{
    uint bits = half_bits(value);
#if KIRARI_NCNN_F32
    output_x[position] = half_value(bits);
#else
    output_x[position] = uint16_t(bits);
#endif
}

struct Axis
{
    uint lo, hi;
    float weight;
};

Axis axis(float value, uint size)
{
    float bounded = isnan(value) ? 0.0 : clamp(value, 0.0, float(size - 1));
    uint lo = uint(bounded);
    return Axis(lo, min(lo + 1, size - 1), bounded - float(lo));
}

struct Tap
{
    Axis x, y;
};

float mix4(float a, float b, float c, float d, Tap t)
{
    precise float top = a * (1.0 - t.x.weight) + b * t.x.weight;
    precise float bottom = c * (1.0 - t.x.weight) + d * t.x.weight;
    precise float result = top * (1.0 - t.y.weight) + bottom * t.y.weight;
    return result;
}

uint tensor_index(uint pixel, uint channel, uint pitch, uint cstep)
{
    return pitch == 0 ? channel * cstep + pixel : pixel * pitch + channel;
}

struct Source
{
    uint width, height, scale, pitch, cstep;
};

Source get_source(uint index)
{
    uint4 scales = uint4(params.scale0, params.scale1, params.scale2, params.scale3);
    uint4 pitches = uint4(params.pitch0, params.pitch1, params.pitch2, params.pitch3);
    uint4 csteps = uint4(params.cstep0, params.cstep1, params.cstep2, params.cstep3);
    uint scale = scales[index];
    return Source(params.width / (2 * scale), params.height / (2 * scale), scale, pitches[index], csteps[index]);
}

float read_z(uint index, Source s, uint x, uint y, uint channel)
{
    uint yc = 4 * channel + 2 * (y & 1) + (x & 1);
    uint pixel = (y >> 1) * s.width + (x >> 1);
    uint offset;
#if KIRARI_NCNN_F32
    // VkMat pack4 : cstep est le pas de groupe en unités de quatre éléments.
    if (s.pitch == 4)
        offset = ((yc / 4) * s.cstep + pixel) * 4 + yc % 4;
    else
#endif
        offset = tensor_index(pixel, yc, s.pitch, s.cstep);
    switch (index)
    {
        case 0: return read_net(y0[offset]);
        case 1: return read_net(y1[offset]);
        case 2: return read_net(y2[offset]);
        default: return read_net(y3[offset]);
    }
}

float lift_z(uint index, Source s, Tap t, uint channel)
{
    return round_half(mix4(read_z(index, s, t.x.lo, t.y.lo, channel),
                           read_z(index, s, t.x.hi, t.y.lo, channel),
                           read_z(index, s, t.x.lo, t.y.hi, channel),
                           read_z(index, s, t.x.hi, t.y.hi, channel), t));
}

float read_rgb(uint x, uint y, uint channel)
{
    return half_value(uint(pair_input[channel * params.pair_cstep + y * params.width + x]));
}

float read_feature(uint frame, uint x, uint y, uint channel)
{
    uint cstep = frame == 0 ? params.encode_a_cstep : params.encode_b_cstep;
    uint offset = tensor_index(y * params.width + x, channel, params.encode_pitch, cstep);
    return frame == 0 ? read_net(encode_a[offset]) : read_net(encode_b[offset]);
}

void sample_point(uint x, uint y, out float value[28])
{
    float4 flow = float4(0.0);
    Source source = get_source(0);
    Tap grid;
    for (uint j = 0; j < params.flows; ++j)
    {
        source = get_source(j);
        float inv = 1.0 / float(source.scale);
        precise float zx = (float(x) + 0.5) * inv - 0.5;
        precise float zy = (float(y) + 0.5) * inv - 0.5;
        grid = Tap(axis(zx, source.width * 2), axis(zy, source.height * 2));
        [unroll]
        for (uint c = 0; c < 4; ++c)
        {
            precise float scaled = lift_z(j, source, grid, c) * float(source.scale);
            precise float sum = flow[c] + scaled;
            flow[c] = j == 0 ? scaled : round_half(sum);
        }
    }

    [unroll]
    for (uint frame = 0; frame < 2; ++frame)
    {
        precise float sx = float(x) + flow[2 * frame];
        precise float sy = float(y) + flow[2 * frame + 1];
        Tap t = Tap(axis(sx, params.width), axis(sy, params.height));
        [unroll]
        for (uint c = 0; c < 3; ++c)
        {
            uint channel = 3 * frame + c;
            value[channel] = round_half(mix4(read_rgb(t.x.lo, t.y.lo, channel),
                                              read_rgb(t.x.hi, t.y.lo, channel),
                                              read_rgb(t.x.lo, t.y.hi, channel),
                                              read_rgb(t.x.hi, t.y.hi, channel), t));
        }
        [unroll]
        for (uint c = 0; c < 4; ++c)
            value[6 + 4 * frame + c] = round_half(mix4(read_feature(frame, t.x.lo, t.y.lo, c),
                read_feature(frame, t.x.hi, t.y.lo, c), read_feature(frame, t.x.lo, t.y.hi, c),
                read_feature(frame, t.x.hi, t.y.hi, c), t));
    }
    value[14] = half_value(uint(pair_input[6 * params.pair_cstep]));
    [unroll]
    for (uint c = 0; c < 9; ++c)
        value[15 + c] = lift_z(params.flows - 1, source, grid, 4 + c);
    [unroll]
    for (uint c = 0; c < 4; ++c)
        value[24 + c] = round_half(flow[c] / float(params.reduce));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (params.reduce == 0 || params.flows < 1 || params.flows > 4 || id.z != 0)
        return;
    uint width = params.width / params.reduce;
    uint height = params.height / params.reduce;
    if (id.x >= width || id.y >= height)
        return;

    float v[28];
#if KIRARI_GLUE_SAMPLE_LOOP
    // Un seul appel après inlining. Les deux sommes par ligne gardent leurs propres arrondis.
    bool full = params.reduce == 1;
    uint2 origin = full ? id.xy : params.reduce * id.xy + params.reduce / 2 - 1;
    float row_first[28] = {}, row_top[28] = {};
    [loop]
    for (uint pick = 0; pick < (full ? 1u : 4u); ++pick)
    {
        uint2 at = origin + uint2(pick & 1, pick >> 1);
        sample_point(at.x, at.y, v);
        if (full)
            break;
        if ((pick & 1) == 0)
        {
            [unroll]
            for (uint k = 0; k < 28; ++k)
                row_first[k] = v[k];
        }
        else if (pick == 1)
        {
            [unroll]
            for (uint k = 0; k < 28; ++k)
            {
                precise float top = row_first[k] + v[k];
                row_top[k] = top;
            }
        }
        else
        {
            [unroll]
            for (uint k = 0; k < 28; ++k)
            {
                precise float bottom = row_first[k] + v[k];
                precise float sum = row_top[k] + bottom;
                v[k] = sum * 0.25;
            }
        }
    }
#else
    if (params.reduce == 1)
    {
        sample_point(id.x, id.y, v);
    }
    else
    {
        uint x = params.reduce * id.x + params.reduce / 2 - 1;
        uint y = params.reduce * id.y + params.reduce / 2 - 1;
        float a[28], b[28], c[28], d[28];
        sample_point(x, y, a);
        sample_point(x + 1, y, b);
        sample_point(x, y + 1, c);
        sample_point(x + 1, y + 1, d);
        // Ordre de sum_quad : XOR 1 sur x, puis XOR 2 sur y.
        [unroll]
        for (uint k = 0; k < 28; ++k)
        {
            precise float sum = (a[k] + b[k]) + (c[k] + d[k]);
            v[k] = sum * 0.25;
        }
    }
#endif

    uint pixel = id.y * width + id.x;
    if (params.x_pitch == 4)
    {
        // Le bloc CUDA natif laisse seulement le flot. En NCNN B4 consomme tout X4.
        [unroll]
        for (uint c = 0; c < 4; ++c)
            store_net(pixel * 4 + c, v[24 + c]);
        return;
    }
    [unroll]
    for (uint c = 0; c < 28; ++c)
        store_net(tensor_index(pixel, c, params.x_pitch, params.x_cstep), v[c]);
    if (params.x_pitch == 32)
    {
        [unroll]
        for (uint c = 28; c < 32; ++c)
            store_net(pixel * 32 + c, 0.0);
    }
}
