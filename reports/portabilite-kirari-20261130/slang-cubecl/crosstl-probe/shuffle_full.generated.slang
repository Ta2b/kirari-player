[[vk::binding(0, 0)]] RWStructuredBuffer<float> input : register(u0, space0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output : register(u1, space0);
// Compute Shader
[numthreads(32, 1, 1)]
[shader("compute")]
void shuffle_full(uint3 gl_LocalInvocationID : SV_GroupThreadID, uint gl_LocalInvocationIndex : SV_GroupIndex)
{
    static groupshared float cgl_warp_exchange_0[32];
    uint lane = gl_LocalInvocationID.x;
    float cgl_warp_value_0 = input[lane];
    uint cgl_warp_lane_0 = gl_LocalInvocationIndex ^ uint(1) & 31u;
    cgl_warp_exchange_0[gl_LocalInvocationIndex] = cgl_warp_value_0;
    GroupMemoryBarrierWithGroupSync();
    float cgl_warp_result_0 = cgl_warp_exchange_0[cgl_warp_lane_0];
    GroupMemoryBarrierWithGroupSync();
    output[lane] = cgl_warp_result_0;
}

