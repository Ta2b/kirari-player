// The held_wino variant of a float16 Conv: 3 × 3 of stride 1 by Winograd, F(4, 3) on the rows and F(2, 3) on
// the columns (Lavin and Gray, arXiv:1509.09308), whose transformed weights stay in the registers of a whole
// group (net_conv_held_wino.glsl): 24 products for eight pixels instead of 72. For the cards without
// cooperative matrices whose groups hold a few hundred invocations (Target::resident). On packed halves, the
// points round in float16 before the products and the sums stay in it: "held_wino_f16p", reduced precision
// (tune/autotune.h, low_precision). On floats, "held_wino_float", for the cards that compute no halves
// (Target::resident_floats). Internal to the lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kHeldWino = "held_wino_f16p";
inline constexpr std::string_view kHeldWinoFloats = "held_wino_float";

// How a group shares the products of a cell, 4 × 2 pixels at 24 points: each invocation keeps the weights of
// one point, from a part of the input channels to a few pairs of output channels. The settings carry the
// names of the constants of the shader.
struct HeldWinoShape {
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;
  std::uint32_t outs = 1;    // packs of eight output channels of a group; 0: four channels, all there are
  std::uint32_t parts = 1;   // of the input channels, each to invocations of its own
  std::uint32_t across = 1;  // cells of a step, side by side
  std::uint32_t pairs = 1;   // of output channels of an invocation
  std::uint32_t run = 1;     // packs of eight input channels summed in float16 before they are added up
  bool floats = false;       // the points, the weights and the sums, instead of halves
  std::uint32_t slots = 2;   // units in shared memory; 1: twice the cells across, for one more barrier

  std::uint32_t packs() const { return cin / 8 / parts; }     // of eight input channels of an invocation
  std::uint32_t held() const { return 8 * packs() * pairs; }  // pairs of weights of an invocation
  std::uint32_t registers() const { return held() * (floats ? 2 : 1); }  // that they take
  // Registers of the sums that wait in an invocation for the middle of a step.
  std::uint32_t waiting() const { return slots == 1 ? across * pairs * (floats ? 2 : 1) : 0; }
  std::uint32_t side() const { return outs == 0 ? 2 : 4 * outs; }  // pairs of output channels of a group
  std::uint32_t lanes() const { return kPoints * parts * side() / pairs; }
  std::uint32_t shared_bytes() const;
  // Whether the channels divide, whether the shader adds up as many packs, and whether the invocations are
  // enough for the pairs of input channels of a step, by whole subgroups of 32, then for its rows of output
  // channels.
  bool whole() const;

  static constexpr std::uint32_t kPoints = 24;
  static constexpr std::uint32_t kMostPacks = 12;  // the calls of add_pack
  friend bool operator==(const HeldWinoShape&, const HeldWinoShape&) = default;
};
// The cut of a layer on a device, and the groups that a unit runs well at once.
HeldWinoShape held_wino_shape(std::uint32_t cin, std::uint32_t cout, bool floats, const Target& target);
std::uint32_t held_wino_groups(const HeldWinoShape& shape);

// The candidate, added to out where the node suits it (resident_wino_suits, net/conv_resident_wino.h; or a
// last layer whose four channels are the phases of an image twice as large) and the device holds it: tuning
// {outs, parts, across, pairs, run, groups}, then slots where it is not 2.
void add_held_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out);

// ONNX weights [cout][cin][3][3] at the points, in the order of the kernel: share of the output channels,
// sixteen bytes of consecutive registers, invocation.
std::vector<std::byte> held_wino_weights(const lower::Tensor& w, const HeldWinoShape& shape);

}  // namespace kirari::gpu::vk::net::detail
