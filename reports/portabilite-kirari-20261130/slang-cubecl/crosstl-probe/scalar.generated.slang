[[vk::binding(0, 0)]] RWStructuredBuffer<float> input : register(u0, space0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output : register(u1, space0);
[[vk::binding(2, 0)]] cbuffer scalar_Args : register(b2) {
    uint n;
};

// Compute Shader
[numthreads(64, 1, 1)]
[shader("compute")]
void scalar(uint3 gl_GlobalInvocationID : SV_DispatchThreadID)
{
    uint i = gl_GlobalInvocationID.x;
    if (i < n)
    {
        float x = input[i] * 0.75 - 0.125;
        output[i] = (x > 0.0 ? x : x * 0.125);
    }
}

