// Contrôle de conversion isolé, Conv directe + biais. ABI logique HWC / OIHW / C.
[[vk::binding(0, 0)]] StructuredBuffer<half> activation;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output;

struct Shape { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Shape> shape;

[numthreads(128, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    uint co = id % OUTPUT_CHANNELS;
    uint pixel = id / OUTPUT_CHANNELS;
    uint y = pixel / shape.width;
    if (y >= shape.height) return;
    uint x = pixel % shape.width;
    float sum = 0.0;
    for (uint ky = 0; ky < KERNEL_SIZE; ++ky) {
        int sy = int(y) + int(ky) - KERNEL_SIZE / 2;
        if (sy < 0 || sy >= int(shape.height)) continue;
        for (uint kx = 0; kx < KERNEL_SIZE; ++kx) {
            int sx = int(x) + int(kx) - KERNEL_SIZE / 2;
            if (sx < 0 || sx >= int(shape.width)) continue;
            uint first = (uint(sy) * shape.width + uint(sx)) * INPUT_CHANNELS;
            for (uint ci = 0; ci < INPUT_CHANNELS; ++ci) {
                uint w = ((co * INPUT_CHANNELS + ci) * KERNEL_SIZE + ky) * KERNEL_SIZE + kx;
                sum += float(activation[first + ci]) * float(weights[w]);
            }
        }
    }
    output[id] = sum + bias[co];
}
