// SPAN's blocks on the kernels that keep their weights in registers (net/conv_relay.h), for their tests
// (net_conv_relay_test.cpp) and those of the waves (net_tune_waves_test.cpp): a card that takes them, a small
// trunk, and the forms in which a device runs them.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {

// A GeForce RTX of so many units.
net::Target relay_target(std::uint32_t units = 60);

inline constexpr std::size_t kBandWords = 30;  // of the push block of these kernels, which no other one has

bool relay_kernel(const net::KernelChoice& choice);

// The new kernel offered to this node, if there is one; it is never the first.
std::optional<net::KernelChoice> relay_offer(const lower::Graph& graph, std::size_t node,
                                             const net::Target& target);

// SPAN's trunk in small: a 1 × 1 from the image, blocks of three 3 × 3 and a 1 × 1 whose gate ends them, and
// the 1 × 1 that reads the first of these outputs, the last two and that of the first block, joined.
lower::Graph span_trunk(std::int64_t channels, int blocks, std::int64_t height, std::int64_t width);

// The whole network in small: these blocks after a 3 × 3 over the 2 × 2 values that the image has for each
// pixel, then the 1 × 1 back to as many channels and the 3 × 3 that gives 4 × 4 values for each. cells: the
// order of the first ones.
lower::Graph small_span(std::int64_t channels, int blocks, std::int64_t height, std::int64_t width,
                        lower::BlockMode cells = lower::BlockMode::Dcr);

// Layers that waves take in several chains: two of 64 channels, one to 128, three that come back to 64, of
// which two read these 128 in two launches, then a stride, which no kernel by bands of rows has, and two more
// over half the rows. The second layer of each chain adds what the first one gives.
lower::Graph three_chains(std::int64_t height, std::int64_t width);

// The choices of a graph with the new kernels wherever they are offered, those of the ends (net/conv_ends.h)
// included; around them, the direct ones.
std::vector<net::KernelChoice> relay_choices(const lower::Graph& graph, const net::Target& target);

// These choices lowered with every run of their layers as one chain in so many waves; 1: layer after layer.
net::Program lower_waves(const lower::Graph& graph, const std::vector<net::KernelChoice>& choices,
                         const net::Target& target, std::uint32_t waves);

// The forms of these kernels that a device runs, with the target that asks for each: their products written
// out, then the shipped ones if it is a card that takes them (device/profile.h). Before the pipelines, like
// matrix_forms; skips the test without float16.
struct RelayForm {
  net::MatrixForm form = net::MatrixForm::Emulated;
  net::Target target;
};
std::vector<RelayForm> relay_forms(NetRig& rig, std::uint32_t units);

// A CPU driver compiles each of these modules for seconds, at its first dispatch.
inline constexpr std::chrono::seconds kRelayTimeout{120};

}  // namespace kirari::gpu::vk::test
