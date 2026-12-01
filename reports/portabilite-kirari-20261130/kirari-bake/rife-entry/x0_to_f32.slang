// Pont pour un B0 NCNN FP32 pack1. L'arrondi FP16 a déjà été effectué par rife_entry.slang.
[[vk::binding(0, 0)]] StructuredBuffer<half> x0;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> ncnn_input;

[[vk::constant_id(0)]] const uint width = 240;
[[vk::constant_id(1)]] const uint height = 136;
[[vk::constant_id(2)]] const uint input_stride = 32640;
[[vk::constant_id(3)]] const uint input_pitch = 16;
[[vk::constant_id(4)]] const uint output_stride = 32640;

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height || id.z >= 15)
        return;

    uint pixel = id.y * width + id.x;
    uint address = input_pitch == 0 ? id.z * input_stride + pixel : pixel * input_pitch + id.z;
    ncnn_input[id.z * output_stride + pixel] = float(x0[address]);
}
