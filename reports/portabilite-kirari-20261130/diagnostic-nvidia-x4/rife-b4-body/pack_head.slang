// Range une vue NCNN FP32 en HWC FP16 pour la tête B4.
[[vk::binding(0, 0)]] StructuredBuffer<float> source;
[[vk::binding(1, 0)]] RWStructuredBuffer<half> target;

[[vk::constant_id(0)]] const uint pixels = 130560;
[[vk::constant_id(1)]] const uint source_cstep = 130560;
[[vk::constant_id(2)]] const uint source_elempack = 4;
[[vk::constant_id(3)]] const uint first_channel = 0;
[[vk::constant_id(4)]] const uint target_channels = 32;

void store_half_rte(uint index, float value)
{
#if KIRARI_PACK_CPU
    target[index] = half(value);
#else
    let destination = &target[index];
    spirv_asm {
        %converted : $$half = OpFConvert $value;
        OpDecorate %converted FPRoundingMode 0;
        OpStore $destination %converted;
    };
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint index = id.x;
    if (index >= pixels * target_channels)
        return;
    const uint pixel = index / target_channels;
    const uint channel = first_channel + index % target_channels;
    // cstep compte des éléments packés, depuis l'offset de la vue du descripteur.
    const uint from = ((channel / source_elempack) * source_cstep + pixel) *
                      source_elempack + channel % source_elempack;
    store_half_rte(index, source[from]);
}
