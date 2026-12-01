// Extrait une image RGB source du backing FP16 de la paire RIFE, sans changer ses valeurs.
[[vk::binding(0, 0)]] StructuredBuffer<half> pair;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> image;

[[vk::constant_id(0)]] const uint width = 1920;
[[vk::constant_id(1)]] const uint height = 1080;
[[vk::constant_id(2)]] const uint pair_row = 1920;
[[vk::constant_id(3)]] const uint pair_cstep = 2088960;
[[vk::constant_id(4)]] const uint crop_x = 0;
[[vk::constant_id(5)]] const uint crop_y = 4;
[[vk::constant_id(6)]] const uint first_channel = 0;
[[vk::constant_id(7)]] const uint image_cstep = 2073600;

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height || id.z >= 3)
        return;

    uint address = (first_channel + id.z) * pair_cstep + (crop_y + id.y) * pair_row + crop_x + id.x;
    image[id.z * image_cstep + id.y * width + id.x] = float(pair[address]);
}
