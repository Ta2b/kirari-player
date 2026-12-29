// What the kernels of ArtCNN do on a card, that of the lanes (shaders/artcnn.comp), that of the matrix units
// (shaders/artcnn_matrix.glsl) and those on held weights (nets/artcnn/held.h): the forms that they can take
// there, and how they cut a frame between their groups. Pure: from what the device allows and the size of the
// frame.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_held_wino.h"

namespace kirari::gpu::vk::artcnn {

// How the products of the lanes add up, hence the module and the order of the weights
// (shaders/artcnn_weights.glsl).
enum class Sums : std::uint8_t {
  Paired,  // in float, two products at a time (VK_VALVE_shader_mixed_float_dot_product)
  Float,   // the same in ordinary GLSL
  Half,    // in float16: twice the products of Float on a card without the paired one, and the matrix units
};

// Of the source; the output is twice as large.
struct Frame {
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  friend bool operator==(const Frame&, const Frame&) = default;
};

// The groups of a dispatch: each a strip of the frame over a piece of its height; with the matrix units, each
// an equal share of the strips laid end to end, `pieces` being one.
struct Groups {
  std::uint32_t strips = 0, pieces = 0;
};

// The five kernels on held weights: their constants and how they share a frame.
inline constexpr std::string_view kHeldHead = "artcnn_held_head", kHeldTail = "artcnn_held_tail",
                                  kHeldLayer = "net_conv_held_wino_f16p";
// The whole network on held weights in one kernel, with 16 channels.
inline constexpr std::string_view kHeldWhole = "artcnn_held_whole";
struct Whole {
  std::uint32_t wide = 38;  // columns of the first layer in a group
  static constexpr std::uint32_t kLayers = 5, kLanes = 192;
  std::uint32_t leaving() const { return wide - (2 * kLayers); }  // columns that a group gives
  std::uint32_t shared_bytes() const;
  std::vector<std::uint32_t> constants(std::uint32_t channels) const { return {kLanes, channels, wide}; }
  // cut: the rows of a group.
  Groups groups(const Frame& frame, std::uint32_t cut) const;
  friend bool operator==(const Whole&, const Whole&) = default;
};
struct Held {
  std::uint32_t across = 8;  // pairs of columns of a group of the first one
  std::uint32_t band = 14,
                step = 4;           // pairs of rows of a group of the last one; columns between two barriers
  net::detail::HeldWinoShape wide;  // the three layers between them
  bool signs = false;               // net::Target::nvidia_tiles
  std::uint32_t units = 0;          // compute units, supposed where the card does not count them

  std::uint32_t head_lanes(std::uint32_t channels) const { return (channels / 2 + 2) * across; }
  std::uint32_t tail_lanes(std::uint32_t channels) const { return (band + 2) * 4 * (channels / 8); }
  std::vector<std::uint32_t> head_constants(std::uint32_t channels) const;
  std::vector<std::uint32_t> tail_constants(std::uint32_t channels) const;
  // Of a group of the first one, which starts with three steps of two rows that give nothing: of 72, 136 and
  // 270, the best on a T4 at 1080p.
  static constexpr std::uint32_t kHeadRows = 72;
  Groups head_groups(const Frame& frame) const;
  std::uint32_t wide_groups() const;
  // cut: the columns of a group.
  Groups tail_groups(const Frame& frame, std::uint32_t cut) const;
  friend bool operator==(const Held&, const Held&) = default;
};

// A module and its constants.
struct Form {
  Sums sums = Sums::Half;
  std::uint32_t inputs = 0;    // of a product of the matrix units, 8 or 16; 0 if the lanes multiply
  std::uint32_t ahead = 0;     // products of a lane between the reading of a weight and its use, 0 to 3
  std::uint32_t channels = 0;  // of the network, 16 or 32
  std::uint32_t strip = 0;     // columns of a group, those that it loses at its edges included
  std::uint32_t subgroup = 0;  // required size; that of the lanes divides half a strip
  std::optional<Held> held;    // set for the kernels on held weights, which only have channels besides
  std::optional<Whole> whole;  // the same for the single one

  std::uint32_t lanes() const;
  // The shared memory of a group, in bytes, as the shaders declare it (artcnn_group.glsl; artcnn_matrix.glsl
  // and artcnn_matrix_rows.glsl).
  std::uint32_t shared_bytes() const;
  std::string_view shader() const;  // the first one of the kernels on held weights
  std::vector<std::string_view> modules() const;
  std::vector<std::uint32_t> constants() const;
  std::string key() const;  // all of the above
  friend bool operator==(const Form&, const Form&) = default;
};

// cut: the rows of a piece, an even number; with the matrix units, the number of groups; on held weights, the
// columns of a group of the last kernel, whose groups these are.
Groups groups_of(const Form& form, const Frame& frame, std::uint32_t cut);

// False where the lanes cannot win: float16 at 1/64 of the speed (GTX 10), registers too few for the kernel,
// which it spills into memory (Intel; compiled off card with Mesa's compiler). Apple's chips: never tried.
bool suits(GpuFamily family);

// The forms that the device can run: that of its matrix units, or else that of the lanes, then the kernels on
// held weights where its driver keeps them in registers (net::Target::resident); none if it misses
// float16 computation or storage, a required subgroup size, enough shared memory or invocations. strict:
// float sums only, which the matrix units do not have here.
std::vector<Form> forms(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                        bool strict);

// The cuts worth a run on the card. For the lanes, the best heights by calculation, for as many groups at
// once as a card may take; with the matrix units, a group for each compute unit, whose shared memory it
// fills. compute_units: net::Target::compute_units.
std::vector<std::uint32_t> cuts(const Form& form, const Frame& frame, std::uint32_t compute_units);

// The small frame of the check on the card, and its cut: every border, every corner, a group that starts in
// the middle of a strip, at the parity of `frame`.
struct Sample {
  Frame frame;
  std::uint32_t cut = 0;
};
Sample sample_of(const Form& form, const Frame& frame);

}  // namespace kirari::gpu::vk::artcnn
