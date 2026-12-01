// Entrée CUDA de RIFE 4.25 avec encodeurs NCNN FP32 et sortie X0 planaire FP32.
#include "../rife_half_rne.slang"

[[vk::binding(0, 0)]] StructuredBuffer<half> pair;
[[vk::binding(1, 0)]] StructuredBuffer<float> encode_a;
[[vk::binding(2, 0)]] StructuredBuffer<float> encode_b;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> x0;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1088;
[[vk::constant_id(2)]] const uint reduce = 8;
[[vk::constant_id(3)]] const uint pair_cstep = 2088960;
[[vk::constant_id(4)]] const uint encode_a_cstep = 2088960;
[[vk::constant_id(5)]] const uint encode_b_cstep = 2088960;
[[vk::constant_id(6)]] const uint x_cstep = 32640;
[[vk::constant_id(7)]] const uint encode_a_pack = 1;
[[vk::constant_id(8)]] const uint encode_b_pack = 1;

float centered_box(float p00, float p10, float p01, float p11)
{
    precise float result = ((p00 + p10) + p01 + p11) * 0.25;
    return result;
}

float encoded_box(StructuredBuffer<float> image, uint pixel, uint channel, uint cstep, uint pack)
{
    uint base = pack == 1 ? channel * cstep + pixel : pixel * 4 + channel;
    // CUDA lit des encodages FP16. Chaque échantillon est arrondi avant l'addition.
    return centered_box(widen_half_rne(image[base]), widen_half_rne(image[base + pack]),
                        widen_half_rne(image[base + width * pack]),
                        widen_half_rne(image[base + (width + 1) * pack]));
}

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint out_width = width / reduce;
    uint out_height = height / reduce;
    if (id.x >= out_width || id.y >= out_height || id.z != 0)
        return;

    uint center = reduce / 2 - 1;
    uint px = reduce * id.x + center;
    uint py = reduce * id.y + center;
    uint i00 = py * width + px;
    uint pixel = id.y * out_width + id.x;

    [unroll]
    for (uint channel = 0; channel < 6; ++channel)
    {
        uint base = channel * pair_cstep + i00;
        float box = centered_box(float(pair[base]), float(pair[base + 1]),
                                 float(pair[base + width]), float(pair[base + width + 1]));
        x0[channel * x_cstep + pixel] = widen_half_rne(box);
    }

    [unroll]
    for (uint channel = 0; channel < 4; ++channel)
    {
        float a = encoded_box(encode_a, i00, channel, encode_a_cstep, encode_a_pack);
        float b = encoded_box(encode_b, i00, channel, encode_b_cstep, encode_b_pack);
        x0[(6 + channel) * x_cstep + pixel] = widen_half_rne(a);
        x0[(10 + channel) * x_cstep + pixel] = widen_half_rne(b);
    }

    // Le premier élément du plan 6 est déjà FP16, sa conversion est exacte.
    x0[14 * x_cstep + pixel] = float(pair[6 * pair_cstep]);
}
