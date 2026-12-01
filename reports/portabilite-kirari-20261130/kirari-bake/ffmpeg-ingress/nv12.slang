// Plan Y entier, puis UV entrelacé. Dépliage des codes, sans interprétation couleur.
struct Shape {
    uint width;
    uint height;
    uint cstep;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> nv12;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> tensor;
[[vk::push_constant]] ConstantBuffer<Shape> shape;

#ifndef P010_PROFILE
#define P010_PROFILE 0
#endif
#if P010_PROFILE
uint byteAt(uint index) {
    // Une VkBufferImageCopy conserve les conteneurs LE de 16 bits, six bits bas inutilisés.
    return (nv12[index >> 1] >> ((index & 1u) * 16u + 6u)) & 1023u;
}
static const float Center = 512.0;
#else
uint byteAt(uint index) {
    return (nv12[index >> 2] >> ((index & 3) * 8)) & 255;
}

static const float Center = 128.0;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint plane = shape.width * shape.height;
    uint pixel = id.x;
    if (pixel >= plane) return;
    uint x = pixel % shape.width;
    uint y = pixel / shape.width;
    uint uv = plane + (y / 2) * shape.width + (x & ~1u);
    tensor[pixel] = float(byteAt(pixel)) - Center;
    tensor[shape.cstep + pixel] = float(byteAt(uv)) - Center;
    tensor[2 * shape.cstep + pixel] = float(byteAt(uv + 1)) - Center;
}
