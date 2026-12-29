// The resident variants of a float16 Conv with stride 1: weights kept in the registers of one subgroup, from
// the first column of a strip to the last, and pairs of input channels passed from lane to lane
// (net_conv_resident.glsl), without shared memory or barrier. For cards without cooperative matrices
// (Target::resident): AMD, whose vector instructions read the register of another lane of the row of 16
// within the product itself (DPP), and NVIDIA. "resident": float16 pairs in float sums, "resident_f16p":
// packed float16 products and sums, reduced precision (tune/autotune.h, low_precision). Internal to the
// lowering (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kResident = "resident";
inline constexpr std::string_view kResidentPacked = "resident_f16p";

// What a group computes, and the counts that follow: those of the constants of net_conv_resident.glsl, under
// the same names. A group is one subgroup of lanes invocations, 32 or 64; in 64, each half holds half of the
// packs of 16 input channels.
struct ResidentShape {
  std::uint32_t kh = 1;
  std::uint32_t kw = 1;
  std::uint32_t cin = 0;
  std::uint32_t cout = 0;  // before a fused DepthToSpace
  bool wino = false;       // F(2,3) on the rows of a 3 × 3
  std::uint32_t lanes = 32;
  std::uint32_t outs = 1;  // packs of 16 output channels

  std::uint32_t packs() const;      // packs of 16 input channels of 32 lanes
  std::uint32_t own() const;        // those of one row of 16 lanes
  std::uint32_t odd() const;        // the one its two rows share, 0 or 1
  std::uint32_t wide() const;       // chunks of two packs
  std::uint32_t own_words() const;  // weight pairs of a lane and an output pack, without the shared pack
  std::uint32_t out_words() const;
  std::uint32_t words() const;   // weight pairs of a lane, one register each
  std::uint32_t groups() const;  // groups along the output channels
};

// Weight registers of a lane at most: with the sums, the inputs and the addresses, 256 registers in wave32
// and half in wave64 (three 3 × 3 shapes compiled by ACO, Mesa 26.3: 224 registers with 192 weights, 192 with
// 144, no spill). few: Target::few_registers, 48. Apple's compiler has 128 registers on M1 and 96 on M4: with
// 48 weights it spills at most 16 bytes on the first, with 64 or 72 it spills 176 to 370 (metal-tt,
// tools/vk/metal_registers.py).
std::uint32_t resident_max_words(std::uint32_t lanes, bool few = false);

// The subgroup size of the variant: 32 where the device lets it be required, otherwise 64; 0 if neither.
std::uint32_t resident_lanes(const Target& target);

// The shape of the node with these settings, nothing if the variant does not suit it: Target::resident,
// single group Conv of 1 or 3 rows and columns, stride and dilation 1 (Winograd: 3 × 3), float16 input in
// Nhwc16, constant weights that fit in the registers.
std::optional<ResidentShape> resident_shape(const lower::Graph& graph, const lower::Node& node,
                                            const Target& target, bool wino, std::uint32_t outs);

// The candidates, added to out, the usually best one first: tuning {Winograd, output packs, output columns
// per group}. Float sums under Target::f16_dot2, packed fp16 sums with float16 compute.
void add_resident_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                             std::vector<KernelChoice>& out);

// ONNX weights [cout][cin][kh][kw] to the pairs of the kernel: word i of lane l of group g in component i % 4
// of vector (g × words / 4 + i / 4) × lanes + l, the even input channel in the low half.
std::vector<std::byte> resident_weights(const lower::Tensor& w, const ResidentShape& shape);

}  // namespace kirari::gpu::vk::net::detail
