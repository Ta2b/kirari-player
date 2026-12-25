// What the tests of the fused engines' kernels (RIFE, DistilDRBA) share: FP16 buffers written and read in
// double, a recording run to its end, a score, and what the pieces read and write, in double: the first Conv
// of a block, its output stored by phase.
#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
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

// The weights of a head or of a tail on the device, for a kernel on cooperative matrices.
TakenWeights uploaded(NetRig& rig, const std::expected<KernelWeights, Refusal>& matrix, int channels);

}  // namespace kirari::gpu::vk::test
