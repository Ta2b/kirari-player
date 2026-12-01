// Port de fused_entry<false/true>. Les pas de plans sont exprimés en éléments FP16.
[[vk::binding(0, 0)]] StructuredBuffer<half> input_planes;
[[vk::binding(1, 0)]] StructuredBuffer<half> encode_a;
[[vk::binding(2, 0)]] StructuredBuffer<half> encode_b;
[[vk::binding(3, 0)]] RWStructuredBuffer<half> x0;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1088;
[[vk::constant_id(2)]] const uint reduce = 8;
[[vk::constant_id(3)]] const uint input_stride = 2088960;
[[vk::constant_id(4)]] const uint encode_stride = 2088960;
[[vk::constant_id(5)]] const uint output_stride = 32640;
[[vk::constant_id(6)]] const uint encode_hwc4 = 0;
[[vk::constant_id(7)]] const uint output_pitch = 16;

float centered_box(StructuredBuffer<half> source, uint base, uint pixel_stride)
{
    float p00 = float(source[base]);
    float p10 = float(source[base + pixel_stride]);
    float p01 = float(source[base + width * pixel_stride]);
    float p11 = float(source[base + (width + 1) * pixel_stride]);
    precise float result = ((p00 + p10) + p01 + p11) * 0.25;
    return result;
}

void store_half_rne(uint index, float value)
{
    let destination = &x0[index];
    // RTE (0) reproduit l'arrondi du stockage CUDA __float2half_rn/__floats2half2_rn.
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

void store_channel(uint pixel, uint channel, float value)
{
    uint address = output_pitch == 0 ? channel * output_stride + pixel : pixel * output_pitch + channel;
    store_half_rne(address, value);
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
        store_channel(pixel, channel, centered_box(input_planes, channel * input_stride + i00, 1));

    uint encode_pixel_stride = encode_hwc4 == 0 ? 1 : 4;
    [unroll]
    for (uint channel = 0; channel < 4; ++channel)
    {
        uint address = encode_hwc4 == 0 ? channel * encode_stride + i00 : 4 * i00 + channel;
        store_channel(pixel, channel + 6, centered_box(encode_a, address, encode_pixel_stride));
        store_channel(pixel, channel + 10, centered_box(encode_b, address, encode_pixel_stride));
    }

    // Le CUDA n'utilise que le premier élément du plan 6, même pour les pixels loin du coin.
    store_channel(pixel, 14, float(input_planes[6 * input_stride]));
    if (output_pitch != 0)
        store_channel(pixel, 15, 0.0);
}
