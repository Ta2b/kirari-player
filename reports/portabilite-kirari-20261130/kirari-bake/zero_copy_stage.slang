[[vk::binding(0, 0)]] RWStructuredBuffer<float> tensor;

[[vk::constant_id(0)]] const uint channel_stride = 1;
[[vk::constant_id(1)]] const uint plane_size = 1;
[[vk::constant_id(2)]] const uint channel_count = 1;
[[vk::constant_id(3)]] const uint consume = 0;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    uint address = dispatch_id.x;
    if (address >= channel_stride * channel_count)
        return;

    uint channel = address / channel_stride;
    uint within_plane = address % channel_stride;
    if (consume == 0)
    {
        uint logical = channel * plane_size + within_plane;
        // ReLU vectorise par quatre. Initialiser également le bourrage des plans.
        tensor[address] = within_plane < plane_size ? float(int(logical % 17) - 8) : -1000.0;
    }
    else if (within_plane < plane_size)
    {
        tensor[address] = 3.0 * tensor[address] + float(channel * 5 + 1);
    }
}
