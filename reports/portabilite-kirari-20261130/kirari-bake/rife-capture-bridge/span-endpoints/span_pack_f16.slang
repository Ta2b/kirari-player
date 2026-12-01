// Stocke le RGB planaire SPAN FP32 au format FP16 du consommateur de mouvement.
[[vk::binding(0, 0)]] StructuredBuffer<float> source;
[[vk::binding(1, 0)]] RWStructuredBuffer<half> target;

[[vk::constant_id(0)]] const uint width = 3840;
[[vk::constant_id(1)]] const uint height = 2160;
[[vk::constant_id(2)]] const uint source_cstep = 8294400;
[[vk::constant_id(3)]] const uint target_cstep = 8294400;

void store_half_rne(uint index, float value)
{
    let destination = &target[index];
    // Arrondi explicite du stockage, y compris les égalités, sans saturation de la couleur.
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
}

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height || id.z >= 3)
        return;

    uint pixel = id.y * width + id.x;
    store_half_rne(id.z * target_cstep + pixel, source[id.z * source_cstep + pixel]);
}
