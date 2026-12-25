// The held_stride variant of a float16 Conv: 3 × 3 of stride 2 whose weights stay in the registers of a group
// from the first row of its share of the image to the last (net_conv_held_stride_f16p.comp), on packed
// float16 products. For the first layers of the blocks of RIFE on the cards without cooperative matrices
// whose groups hold a few hundred invocations (Target::resident). The sums stay in float16:
// "held_stride_f16p", reduced precision (tune/autotune.h, low_precision). Internal to the lowering
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kHeldStride = "held_stride_f16p";

// How a group shares the products of a row of four outputs: each invocation keeps the weights of the nine
// taps from a pair of input channels to eight output channels.
struct HeldStrideShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;
  std::uint32_t owners = 1;  // packs of eight output channels of a group
  std::uint32_t rounds = 0;  // of sums, from invocation to invocation, before they leave the registers

  // Invocations of eight output channels: one per pair of input channels, by eights.
  std::uint32_t seats() const { return (cin + 15) / 16 * 8; }
  std::uint32_t lanes() const { return seats() * owners; }
  std::uint32_t subgroups() const { return (lanes() + kSubgroup - 1) / kSubgroup; }
  std::uint32_t shares() const { return cout / (8 * owners); }  // of the output channels, a group each
  std::uint32_t shared_bytes() const;
  bool whole() const { return cin > 0 && owners > 0 && cout % (8 * owners) == 0 && cout > 0 && rounds <= 2; }

  static constexpr std::uint32_t kHeld = 72;      // registers of weights of an invocation
  static constexpr std::uint32_t kSubgroup = 32;  // invocations
};

// The cut of a layer, if one fits the device. A group of a single subgroup, whose barriers cost nothing,
// where it holds the inputs of two packs of outputs or more: on a T4, 28 → 48 takes 0.170 ms by groups of 32
// invocations, 0.196 by groups of 96. Beyond, the largest group up to five subgroups, as full as they can be:
// 64 → 128 takes 0.068 ms by 128 invocations, 0.091 by 64 and 0.098 by 32. Two rounds of sums where the
// inputs fill a subgroup (0.065 ms), otherwise one.
std::optional<HeldStrideShape> held_stride_cut(std::uint32_t cin, std::uint32_t cout, const Target& target);

// The candidate, added to out where the node suits it and the device holds it: tuning {owners, rounds,
// groups}.
void add_held_stride_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out);

// A 3 × 3 of stride 2, pad 1, on Nhwc16 tensors, its residual included, without fused DepthToSpace.
bool held_stride_suits(const lower::Graph& graph, const lower::Node& node);

// ONNX weights [cout][cin][3][3] in the order of the kernel, in float16 (bits): share of the output channels,
// four consecutive registers, invocation. Also those of a glue of fused RIFE (nets/rife/held.h).
std::vector<std::uint16_t> held_stride_weights(std::span<const float> weights, const HeldStrideShape& shape);

}  // namespace kirari::gpu::vk::net::detail
