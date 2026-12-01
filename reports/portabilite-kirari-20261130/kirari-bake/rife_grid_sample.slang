// GridSample 2D RIFE. Image, grille [2,H,W] et sortie planaires après conversion NCNN.
// Les deux ONNX utilisent bilinear, border et align_corners=1.
[[vk::binding(0, 0)]] StructuredBuffer<float> source_image;
[[vk::binding(1, 0)]] StructuredBuffer<float> grid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> warped_image;

[[vk::constant_id(0)]] const uint source_width = 1;
[[vk::constant_id(1)]] const uint source_height = 1;
[[vk::constant_id(2)]] const uint source_channel_stride = 1;
[[vk::constant_id(3)]] const uint output_width = 1;
[[vk::constant_id(4)]] const uint output_height = 1;
[[vk::constant_id(5)]] const uint output_channel_stride = 1;
[[vk::constant_id(6)]] const uint grid_channel_stride = 1;
[[vk::constant_id(7)]] const uint channels = 1;

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= output_width || id.y >= output_height || id.z >= channels)
        return;

    uint pixel = id.y * output_width + id.x;
    uint last_x = source_width - 1;
    uint last_y = source_height - 1;
    float x = clamp((grid[pixel] + 1.0) * float(last_x) * 0.5, 0.0, float(last_x));
    float y = clamp((grid[grid_channel_stride + pixel] + 1.0) * float(last_y) * 0.5, 0.0, float(last_y));
    uint x0 = uint(floor(x));
    uint x1 = min(x0 + 1, last_x);
    uint y0 = uint(floor(y));
    uint y1 = min(y0 + 1, last_y);
    float fx = x - float(x0);
    float fy = y - float(y0);
    uint base = id.z * source_channel_stride;
    float upper_left = source_image[base + y0 * source_width + x0];
    float upper_right = source_image[base + y0 * source_width + x1];
    float lower_left = source_image[base + y1 * source_width + x0];
    float lower_right = source_image[base + y1 * source_width + x1];
    float top = lerp(upper_left, upper_right, fx);
    float bottom = lerp(lower_left, lower_right, fx);
    uint output_base = id.z * output_channel_stride;
    warped_image[output_base + pixel] = lerp(top, bottom, fy);

    uint plane_size = output_width * output_height;
    if (pixel + 1 == plane_size)
        for (uint padding = plane_size; padding < output_channel_stride; ++padding)
            warped_image[output_base + padding] = 0.0;
}
