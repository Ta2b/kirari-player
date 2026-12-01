// Port de rife_input : deux vues RGB FP16 et la fenêtre centrée de CUDA.
[[vk::binding(0, 0)]] StructuredBuffer<uint16_t> image_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint16_t> image_b;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint16_t> pair;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1080;
[[vk::constant_id(2)]] const uint padded_width = 1920;
[[vk::constant_id(3)]] const uint padded_height = 1088;
[[vk::constant_id(4)]] const int left = 0;
[[vk::constant_id(5)]] const int top = 4;
[[vk::constant_id(6)]] const uint stride_a = 2073600;
[[vk::constant_id(7)]] const uint stride_b = 2073600;
[[vk::constant_id(8)]] const uint stride_pair = 2088960;
[[vk::constant_id(9)]] const uint planes = 11;
[[vk::constant_id(10)]] const uint mesh = 1;
[[vk::constant_id(11)]] const uint replicate = 0;

struct PairParams
{
    uint time_half;
    uint black_half;
};
[[vk::push_constant]] ConstantBuffer<PairParams> parameter;

// Arrondi binary32 → binary16 au pair, avant stockage du mot de la grille.
uint grid_half(float value)
{
    uint bits = asuint(value);
    uint sign = (bits >> 16) & 0x8000;
    uint magnitude = bits & 0x7fffffff;
    if (magnitude >= 0x38800000)
        return sign | ((magnitude - 0x38000000 + 0xfff + ((magnitude >> 13) & 1)) >> 13);
    if (magnitude <= 0x33000000)
        return sign;
    uint shift = 126 - (magnitude >> 23);
    uint fraction = (magnitude & 0x7fffff) | 0x800000;
    uint midpoint = 1u << (shift - 1);
    return sign | ((fraction + midpoint - 1 + ((fraction >> shift) & 1)) >> shift);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= padded_width || id.y >= padded_height || id.z != 0)
        return;
    uint dst = id.y * padded_width + id.x;
    int sx = int(id.x) - left;
    int sy = int(id.y) - top;
    bool inside = replicate != 0 || (sx >= 0 && sy >= 0 && sx < int(width) && sy < int(height));
    uint src = uint(clamp(sy, 0, int(height) - 1)) * width + uint(clamp(sx, 0, int(width) - 1));
    [unroll]
    for (uint channel = 0; channel < 3; ++channel)
    {
        uint a = inside ? uint(image_a[channel * stride_a + src]) : parameter.black_half;
        uint b = inside ? uint(image_b[channel * stride_b + src]) : parameter.black_half;
        pair[channel * stride_pair + dst] = uint16_t(a);
        pair[(3 + channel) * stride_pair + dst] = uint16_t(b);
    }
    if (planes <= 6)
        return;
    pair[6 * stride_pair + dst] = uint16_t(parameter.time_half);
    if (planes < 11 || mesh == 0)
        return;
    precise float x = 2.0 * float(id.x) / float(padded_width - 1) - 1.0;
    precise float y = 2.0 * float(id.y) / float(padded_height - 1) - 1.0;
    pair[7 * stride_pair + dst] = uint16_t(grid_half(x));
    pair[8 * stride_pair + dst] = uint16_t(grid_half(y));
    pair[9 * stride_pair + dst] = uint16_t(grid_half(2.0 / float(padded_width - 1)));
    pair[10 * stride_pair + dst] = uint16_t(grid_half(2.0 / float(padded_height - 1)));
}
