[[vk::binding(0, 0)]] RWStructuredBuffer<float> interleaved;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> planar;

[[vk::constant_id(0)]] const uint width = 1;
[[vk::constant_id(1)]] const uint height = 1;
[[vk::constant_id(2)]] const uint channel_stride = 1;
[[vk::constant_id(3)]] const uint output = 0;

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height || id.z >= 3)
        return;

    uint pixel = id.y * width + id.x;
    uint interleaved_index = pixel * 3 + id.z;
    uint planar_index = id.z * channel_stride + pixel;
    if (output != 0)
        interleaved[interleaved_index] = planar[planar_index];
    else
    {
        planar[planar_index] = interleaved[interleaved_index];
        uint plane_size = width * height;
        if (pixel + 1 == plane_size)
            for (uint padding = plane_size; padding < channel_stride; ++padding)
                planar[id.z * channel_stride + padding] = 0.0;
    }
}
