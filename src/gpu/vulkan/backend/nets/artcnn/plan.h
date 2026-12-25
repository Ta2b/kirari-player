// What the kernel of ArtCNN (shaders/artcnn.comp) does on a card: the forms that it can take there, and how
// it cuts a frame into strips and pieces. Pure: from what the device allows and the size of the frame.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/device/profile.h"

namespace kirari::gpu::vk::artcnn {

// How the products of the lanes add up, hence the module and the order of the weights
// (shaders/artcnn_weights.glsl).
enum class Sums : std::uint8_t {
  Paired,  // in float, two products at a time (VK_VALVE_shader_mixed_float_dot_product)
  Float,   // the same in ordinary GLSL
  Half,    // in float16: twice the products of Float on a card without the paired one
};

// The matrix product of a subgroup, when the matrix units of the card make those of the wide layers
// (shaders/artcnn_tiles.glsl). Its sums are in float16 with Sums::Half, in float otherwise.
struct Tiles {
  std::uint32_t rows = 16;   // pairs of columns
  std::uint32_t inner = 16;  // channels read
  std::uint32_t cols = 16;   // channels made
  bool by_columns = false;   // the weights, stored by channel made instead of by channel read
  // One by subgroup, of this size.
  std::uint32_t subgroup() const { return rows * cols / 8; }
  friend bool operator==(const Tiles&, const Tiles&) = default;
};

// Of the source; the output is twice as large.
struct Frame {
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  friend bool operator==(const Frame&, const Frame&) = default;
};

// A module and its constants.
struct Form {
  Sums sums = Sums::Half;
  std::optional<Tiles> tiles;  // nothing: the lanes make all the products
  std::uint32_t ahead = 0;     // products between the reading of a weight and its use, 0 to 3
  std::uint32_t channels = 0;  // of the network, 16 or 32
  std::uint32_t strip = 0;     // columns of a group, those that it loses at its edges included
  std::uint32_t subgroup = 0;  // required size, which divides half a strip

  std::uint32_t lanes() const { return strip * (channels / 16); }
  std::string_view shader() const;
  std::vector<std::uint32_t> constants() const;
  std::string key() const;  // all of the above
  friend bool operator==(const Form&, const Form&) = default;
};

// The groups of a dispatch: a strip each, over a piece of the frame.
struct Groups {
  std::uint32_t strips = 0, pieces = 0;
};
// rows: of a piece, an even number.
Groups groups_of(const Form& form, const Frame& frame, std::uint32_t rows);

// The shared memory of a group, in bytes, as shaders/artcnn_group.glsl declares it.
std::uint32_t shared_bytes(std::uint32_t channels, std::uint32_t strip);

// False where the kernel cannot win: float16 at 1/64 of the speed (GTX 10), registers too few for it, which
// it spills into memory (Intel; compiled off card with Mesa's compiler). Apple's chips: never tried.
bool suits(GpuFamily family);

// The forms that the device can run, the one of the matrix units first; none if it misses float16
// computation or storage, a required subgroup size, enough shared memory or invocations. strict: float sums
// only, and no matrix units that nobody has identified.
std::vector<Form> forms(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                        bool strict);

// The heights of piece worth a run on the card, in even rows: the best ones by calculation, for as many
// groups at once as a card may take. compute_units: DeviceCaps::compute_units, 0 if unknown.
std::vector<std::uint32_t> heights(const Form& form, const Frame& frame, std::uint32_t compute_units);

}  // namespace kirari::gpu::vk::artcnn
