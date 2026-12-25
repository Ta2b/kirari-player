// What the tests of the fused engines' kernels (RIFE, DistilDRBA) share: FP16 buffers written and read in
// double, a recording run to its end, a score, and what the pieces read and write, in double: the first Conv
// of a block, its output stored by phase.
#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {

// Rounded to FP16.
double half_of(double v);
std::vector<double> halves_of(const std::vector<double>& values);

Buffer half_buffer(NetRig& rig, std::size_t count);
Buffer upload_half(NetRig& rig, const std::vector<double>& values);
std::vector<double> download_half(NetRig& rig, const Buffer& buffer, std::size_t count);
// The same for a zone that only the device reaches.
void write_half(NetRig& rig, const BufferView& to, const std::vector<double>& values);
std::vector<double> read_half(NetRig& rig, const BufferView& from);

// Runs what body records, and waits for its end.
std::unique_ptr<Recording> run_recorded(NetRig& rig, const std::function<Done(Recorder&)>& body);

// PSNR relative to the largest |want|, and the maximum difference.
double psnr_of(const std::vector<double>& got, const std::vector<double>& want, double& worst);

// Y (52 planes of h × w) stored by phase as its piece writes it (kRifeYHalves, output_by_phase): at pixel (y
// >> 1, x >> 1) of F, spatial phase 2 (y & 1) + (x & 1), then for each phase p of the DepthToSpace the
// channels 4 c + p, padded to 16 with zeros.
std::vector<double> by_phase(const std::vector<double>& planes, int h, int w);

// The first Conv of a block (3 × 3, stride 2, padding 1, LeakyRelu) in double on X in planes of h × w: output
// in Nhwc (head.out_channels channels) at half the size, rounded up.
std::vector<double> head_conv_of(const net::ConvHead& head, const std::vector<double>& x, int h, int w);

// A 3 × 3 Conv with normal weights and biases, whose outputs keep about the size of its inputs.
net::ConvHead random_conv(int in, int out, float alpha, std::mt19937& rng);
// A 3 × 3 Conv of padding 1 in double, zeros outside, and its LeakyRelu, on planes of h × w: in planes too.
std::vector<double> convolved(const net::ConvHead& conv, const std::vector<double>& x, int h, int w,
                              int stride = 1);

// The weights of a head or of a tail on the device, for a kernel on cooperative matrices.
TakenWeights uploaded(NetRig& rig, const std::expected<KernelWeights, Refusal>& matrix, int channels);

}  // namespace kirari::gpu::vk::test
