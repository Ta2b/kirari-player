// Warp bilinéaire RIFE à l'instant estimé, dans la fenêtre active du mouvement.
[[vk::binding(0, 0)]] StructuredBuffer<half> image_a;
[[vk::binding(1, 0)]] StructuredBuffer<half> image_b;
[[vk::binding(2, 0)]] StructuredBuffer<half> flow;
[[vk::binding(3, 0)]] StructuredBuffer<half> mask;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> rgb;

[[vk::constant_id(0)]] const uint out_width = 1920;
[[vk::constant_id(1)]] const uint out_height = 1080;
[[vk::constant_id(2)]] const uint motion_row = 1920;
[[vk::constant_id(3)]] const uint flow_cstep = 2088960;
[[vk::constant_id(4)]] const uint area_x = 0;
[[vk::constant_id(5)]] const uint area_y = 4;
[[vk::constant_id(6)]] const uint area_width = 1920;
[[vk::constant_id(7)]] const uint area_height = 1080;
[[vk::constant_id(8)]] const uint a_cstep = 2088960;
[[vk::constant_id(9)]] const uint b_cstep = 2088960;
[[vk::constant_id(10)]] const uint a_base = 7680;
[[vk::constant_id(11)]] const uint b_base = 6274560;
[[vk::constant_id(12)]] const uint out_cstep = 2073600;
[[vk::constant_id(13)]] const uint image_repeat = 1;

struct Axis
{
    uint lo;
    uint hi;
    float fraction;
};

Axis axis(float coordinate, uint size)
{
    float t = isnan(coordinate) ? 0.0 : clamp(coordinate, 0.0, float(size - 1));
    uint lo = uint(t);
    return Axis(lo, min(lo + 1, size - 1), t - float(lo));
}

struct Taps
{
    uint i00;
    uint i10;
    uint i01;
    uint i11;
    float fx;
    float fy;
};

Taps taps(Axis x, Axis y, uint row, uint repeat)
{
    uint x0 = x.lo / repeat;
    uint x1 = x.hi / repeat;
    uint r0 = y.lo / repeat * row;
    uint r1 = y.hi / repeat * row;
    return Taps(r0 + x0, r0 + x1, r1 + x0, r1 + x1, x.fraction, y.fraction);
}

float sample_plane(StructuredBuffer<half> planes, uint base, Taps t)
{
    float p00 = float(planes[base + t.i00]);
    float p10 = float(planes[base + t.i10]);
    float p01 = float(planes[base + t.i01]);
    float p11 = float(planes[base + t.i11]);
    precise float top = p00 * (1.0 - t.fx) + p10 * t.fx;
    precise float bottom = p01 * (1.0 - t.fx) + p11 * t.fx;
    precise float result = top * (1.0 - t.fy) + bottom * t.fy;
    return result;
}

void store_half_rne(uint index, float value)
{
    let destination = &rgb[index];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= out_width || id.y >= out_height || id.z != 0)
        return;

    float sx = float(out_width) / float(area_width);
    float sy = float(out_height) / float(area_height);
    precise float x = float(id.x);
    precise float y = float(id.y);
    precise float u = (x + 0.5) / sx - 0.5;
    precise float v = (y + 0.5) / sy - 0.5;
    uint origin = area_y * motion_row + area_x;
    Taps current = taps(axis(u, area_width), axis(v, area_height), motion_row, 1);
    float ax = sample_plane(flow, origin, current);
    float ay = sample_plane(flow, flow_cstep + origin, current);
    float bx = sample_plane(flow, 2 * flow_cstep + origin, current);
    float by = sample_plane(flow, 3 * flow_cstep + origin, current);
    float weight = sample_plane(mask, origin, current);

    uint image_row = out_width / image_repeat;
    Taps shifted_a = taps(axis(x + sx * ax, out_width), axis(y + sy * ay, out_height), image_row, image_repeat);
    Taps shifted_b = taps(axis(x + sx * bx, out_width), axis(y + sy * by, out_height), image_row, image_repeat);
    uint pixel = id.y * out_width + id.x;
    [unroll]
    for (uint channel = 0; channel < 3; ++channel)
    {
        float va = sample_plane(image_a, a_base + channel * a_cstep, shifted_a);
        float vb = sample_plane(image_b, b_base + channel * b_cstep, shifted_b);
        precise float result = va * weight + vb * (1.0 - weight);
        store_half_rne(channel * out_cstep + pixel, result);
    }
}
