struct Parameters {
#include "convolution_parameters.inc"
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;
[[vk::binding(0, 0)]] StructuredBuffer<float> pixels;
[[vk::binding(1, 0)]] StructuredBuffer<float> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> biases;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values;
float pixel_at(int index) { return pixels[index]; }
float weight_at(int index) { return weights[index]; }
float bias_at(int index) { return biases[index]; }
void store_value(int index, float value) {
  output_values[index] = p.round_half != 0 ? f16tof32(f32tof16(value)) : value;
}
#include "convolution.inc"
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) { convolution(int(dispatch_id.x)); }
