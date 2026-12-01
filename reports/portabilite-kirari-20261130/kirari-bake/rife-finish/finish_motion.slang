// RIFE motion : fin de rife_finish.cuh et fused_finish, sans warp RGB.
#include "../rife_half_rne.slang"

#ifndef X_F16
#define X_F16 0
#endif
#ifndef Y_F16
#define Y_F16 0
#endif

#if X_F16
[[vk::binding(0, 0)]] StructuredBuffer<half> last_x;
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> last_x;
#endif
#if Y_F16
[[vk::binding(1, 0)]] StructuredBuffer<half> last_y;
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> last_y;
#endif
[[vk::binding(2, 0)]] RWStructuredBuffer<half> flow;
[[vk::binding(3, 0)]] RWStructuredBuffer<half> mask;

struct Params
{
    uint width;
    uint height;
    uint x_cstep;
    uint y_cstep;
    uint flow_cstep;
    uint x_pitch;
    uint y_pitch;
    uint x_pack;
    uint y_pack;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// NCNN compte le cstep en pixels d'un groupe de canaux. Le pitch CUDA compte
// les éléments scalaires au sein d'un pixel, avec tous ses canaux contigus.
uint packed_index(uint pixel, uint channel, uint cstep, uint pack)
{
    return (channel / pack * cstep + pixel) * pack + channel % pack;
}

float accumulated(uint pixel, uint component)
{
    uint index;
    if (params.x_pitch != 0)
    {
        uint first_channel = params.x_pitch == 4 ? 0 : 24;
        index = pixel * params.x_pitch + first_channel + component;
    }
    else
    {
        index = packed_index(pixel, 24 + component, params.x_cstep, params.x_pack);
    }
#if X_F16
    return float(last_x[index]);
#else
    return widen_half_rne(last_x[index]);
#endif
}

float block_delta(uint pixel, uint channel)
{
    uint index = params.y_pitch != 0
        ? pixel * params.y_pitch + channel
        : packed_index(pixel, channel, params.y_cstep, params.y_pack);
#if Y_F16
    return float(last_y[index]);
#else
    return widen_half_rne(last_y[index]);
#endif
}

void store_flow(uint index, float value)
{
    __target_switch
    {
    case spirv:
        let destination = &flow[index];
        spirv_asm {
            %converted : $$half = OpFConvert $value;
            OpDecorate %converted FPRoundingMode 0;
            OpStore $destination %converted;
        };
        break;
    default:
        flow[index] = half(value);
        break;
    }
}

void store_mask(uint index, float value)
{
    __target_switch
    {
    case spirv:
        let destination = &mask[index];
        spirv_asm {
            %converted : $$half = OpFConvert $value;
            OpDecorate %converted FPRoundingMode 0;
            OpStore $destination %converted;
        };
        break;
    default:
        mask[index] = half(value);
        break;
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.width || id.y >= params.height || id.z != 0)
        return;

    uint pixel = id.y * params.width + id.x;
    uint parity = 2 * (id.y & 1) + (id.x & 1);
    uint block_pixel = (id.y >> 1) * (params.width >> 1) + (id.x >> 1);
    [unroll]
    for (uint component = 0; component < 4; ++component)
    {
        precise float value = accumulated(pixel, component) + block_delta(block_pixel, 4 * component + parity);
        store_flow(component * params.flow_cstep + pixel, value);
    }
    float logit = block_delta(block_pixel, 16 + parity);
    precise float weight = 1.0 / (1.0 + exp(-logit));
    store_mask(pixel, weight);
}
