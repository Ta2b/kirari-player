// Projection de contrôle des trois canaux ReLU en RGB planaire, à pas dense.
// Cette sonde teste le ring et la durée de vie, avec des codes normalisés exacts en FP16.
#ifndef P010_PROFILE
#define P010_PROFILE 0
#endif
#if P010_PROFILE
static const float Normalize = 0x1p-9;
#else
static const float Normalize = 0x1p-7;
#endif

struct Shape {
    uint width;
    uint height;
    uint cstep;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> tensor;
[[vk::binding(1, 0)]] RWStructuredBuffer<half> rgb;
[[vk::push_constant]] ConstantBuffer<Shape> shape;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint pixel = id.x;
    if (pixel >= shape.width * shape.height) return;
    [unroll]
    for (uint c = 0; c < 3; ++c) {
        float value = tensor[c * shape.cstep + pixel] * Normalize;
        let destination = &rgb[c * shape.width * shape.height + pixel];
        spirv_asm {
            %narrow : $$half = OpFConvert $value;
            OpDecorate %narrow FPRoundingMode 0;
            OpStore $destination %narrow;
        };
    }
}
