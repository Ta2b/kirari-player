// Sonde scalaire, f32. Un thread par élément HWC de sortie.
// Contrat des buffers : fixture.py. Aucune allocation ni dépendance de runtime.
[[vk::binding(0, 0)]] StructuredBuffer<float> data;
[[vk::binding(1, 0)]] StructuredBuffer<uint> shape;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> result;
[[vk::binding(3, 0)]] StructuredBuffer<float> convOutput;
[[vk::binding(4, 0)]] StructuredBuffer<float> warpOutput;

float convolution(uint x, uint y, uint co, uint width, uint height, uint channels)
{
    float sum = data[shape[5]+co];
    for (uint ky = 0; ky < 3; ++ky) {
        int sy = int(y)+int(ky)-1;
        if (sy < 0 || sy >= int(height)) continue;
        for (uint kx = 0; kx < 3; ++kx) {
            int sx = int(x)+int(kx)-1;
            if (sx < 0 || sx >= int(width)) continue;
            for (uint ci = 0; ci < channels; ++ci) {
                uint w = ((co*channels+ci)*3+ky)*3+kx;
                sum += data[(uint(sy)*width+uint(sx))*channels+ci]*data[shape[4]+w];
            }
        }
    }
    return sum;
}

float bilinear(uint x, uint y, uint c, uint width, uint height, uint channels)
{
    uint p = y*width+x;
    float u = clamp(float(x)+data[shape[3]+2*p], 0.0f, float(width-1));
    float v = clamp(float(y)+data[shape[3]+2*p+1], 0.0f, float(height-1));
    uint left = uint(floor(u));
    uint top = uint(floor(v));
    uint right = min(left+1, width-1);
    uint bottom = min(top+1, height-1);
    float a = u-float(left);
    float b = v-float(top);
    float t0 = lerp(data[(top*width+left)*channels+c], data[(top*width+right)*channels+c], a);
    float t1 = lerp(data[(bottom*width+left)*channels+c], data[(bottom*width+right)*channels+c], a);
    return lerp(t0, t1, b);
}

uint elementId(uint3 tid, uint count)
{
    // Une grille 2D respecte aussi la limite WebGPU de 65535 groupes par axe.
    uint groupsX = min((count+63)/64, 32768u);
    return tid.x + tid.y*groupsX*64;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void conv(uint3 tid : SV_DispatchThreadID)
{
    uint width = shape[0], height = shape[1], channels = shape[2];
    uint i = elementId(tid, width*height*channels);
    if (i >= width*height*channels) return;
    uint p = i/channels;
    result[i] = convolution(p%width, p/width, i%channels, width, height, channels);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void warp(uint3 tid : SV_DispatchThreadID)
{
    uint width = shape[0], height = shape[1], channels = shape[2];
    uint i = elementId(tid, width*height*channels);
    if (i >= width*height*channels) return;
    uint p = i/channels;
    result[i] = bilinear(p%width, p/width, i%channels, width, height, channels);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fused(uint3 tid : SV_DispatchThreadID)
{
    uint width = shape[0], height = shape[1], channels = shape[2];
    uint i = elementId(tid, width*height*channels);
    if (i >= width*height*channels) return;
    uint p = i/channels;
    float a = convolution(p%width, p/width, i%channels, width, height, channels);
    float w = bilinear(p%width, p/width, i%channels, width, height, channels);
    float g = data[shape[6]+p];
    float leaky = a >= 0.0f ? a : a*0.125f;
    result[i] = g*w+(1.0f-g)*leaky;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mix(uint3 tid : SV_DispatchThreadID)
{
    uint width = shape[0], height = shape[1], channels = shape[2];
    uint i = elementId(tid, width*height*channels);
    if (i >= width*height*channels) return;
    float a = convOutput[i];
    float w = warpOutput[i];
    float g = data[shape[6]+i/channels];
    float leaky = a >= 0.0f ? a : a*0.125f;
    result[i] = g*w+(1.0f-g)*leaky;
}
