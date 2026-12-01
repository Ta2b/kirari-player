[[vk::binding(0, 0)]] RWStructuredBuffer<float> input : register(u0, space0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output : register(u1, space0);
// Compute Shader
[numthreads(64, 1, 1)]
[shader("compute")]
void shared_probe(uint3 gl_WorkGroupID : SV_GroupID, uint3 gl_LocalInvocationID : SV_GroupThreadID)
{
    static groupshared float tile[64];
    uint lane = gl_LocalInvocationID.x;
    tile[lane] = input[((gl_WorkGroupID.x * uint3(WorkgroupSize()).x) + lane)];
    AllMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();
    AllMemoryBarrier();
    output[((gl_WorkGroupID.x * uint3(WorkgroupSize()).x) + lane)] = tile[lane] + tile[((lane + 1) % 64)];
}

