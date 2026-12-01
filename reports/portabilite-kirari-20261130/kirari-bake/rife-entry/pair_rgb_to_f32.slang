// Vue des trois plans de l'une des images CUDA, élargie pour l'encodeur NCNN FP32.
[[vk::binding(0, 0)]] StructuredBuffer<half> pair;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> rgb;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1088;
[[vk::constant_id(2)]] const uint pair_cstep = 2088960;
[[vk::constant_id(3)]] const uint first_channel = 0;
[[vk::constant_id(4)]] const uint rgb_cstep = 2088960;

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height || id.z >= 3)
        return;

    uint pixel = id.y * width + id.x;
    rgb[id.z * rgb_cstep + pixel] = float(pair[(first_channel + id.z) * pair_cstep + pixel]);
}
