// Port de warp_blend<false, false> et Exact pour la recette CUDA SANS pan, pose ni surface.
// La fenêtre du mouvement couvre l'image entière à sa résolution. Les cstep appartiennent à NCNN.
[[vk::binding(0, 0)]] StructuredBuffer<half> image_a;
[[vk::binding(1, 0)]] StructuredBuffer<half> image_b;
[[vk::binding(2, 0)]] StructuredBuffer<half> flow;
[[vk::binding(3, 0)]] StructuredBuffer<half> mask;
[[vk::binding(4, 0)]] RWStructuredBuffer<half> output_image;

[[vk::constant_id(0)]] const uint width = 1;
[[vk::constant_id(1)]] const uint height = 1;
[[vk::constant_id(2)]] const uint image_stride = 1;
[[vk::constant_id(3)]] const uint flow_stride = 1;

struct Taps
{
    uint i00;
    uint i10;
    uint i01;
    uint i11;
    float fx;
    float fy;
};

Taps taps(float x, float y)
{
    // Comme fminf(fmaxf(d, 0), limite) du CUDA, un NaN se rabat sur zéro.
    x = isnan(x) ? 0.0 : min(max(x, 0.0), float(width - 1));
    y = isnan(y) ? 0.0 : min(max(y, 0.0), float(height - 1));
    uint x0 = uint(x);
    uint y0 = uint(y);
    uint x1 = min(x0 + 1, width - 1);
    uint y1 = min(y0 + 1, height - 1);
    uint r0 = y0 * width;
    uint r1 = y1 * width;
    return Taps(r0 + x0, r0 + x1, r1 + x0, r1 + x1, x - float(x0), y - float(y0));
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
    let destination = &output_image[index];
    // RTE (0) reproduit __float2half_rn à l'écriture. La décoration porte sur le résultat stocké.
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
    if (id.x >= width || id.y >= height || id.z != 0)
        return;

    uint pixel = id.y * width + id.x;
    // sx et sy valent 1 pour cette recette. Le centre de pixel dans le flot est donc (x, y).
    float x = float(id.x);
    float y = float(id.y);
    Taps current = taps(x, y);
    float ax = sample_plane(flow, 0, current);
    float ay = sample_plane(flow, flow_stride, current);
    float bx = sample_plane(flow, 2 * flow_stride, current);
    float by = sample_plane(flow, 3 * flow_stride, current);
    float weight = sample_plane(mask, 0, current);
    Taps shifted_a = taps(x + ax, y + ay);
    Taps shifted_b = taps(x + bx, y + by);

    [unroll]
    for (uint channel = 0; channel < 3; ++channel)
    {
        uint base = channel * image_stride;
        float va = sample_plane(image_a, base, shifted_a);
        float vb = sample_plane(image_b, base, shifted_b);
        precise float rgb = va * weight + vb * (1.0 - weight);
        store_half_rne(base + pixel, rgb);
    }
}
