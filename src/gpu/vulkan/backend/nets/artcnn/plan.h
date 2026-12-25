// What the kernels of ArtCNN do on a card, that of the lanes (shaders/artcnn.comp), that of the lanes that
// keep their weights in their registers (shaders/artcnn_held.comp) and that of the matrix units
// (shaders/artcnn_matrix.glsl): the forms that they can take there, and how they cut a frame between their
// groups. Pure: from what the device allows and the size of the frame.
#pragma once

#include <cstdint>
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
  Half,  // in float16: twice the products of Float on a card without the paired one; the only sums of the two
         // other kernels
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
  std::uint32_t inputs = 0;    // of a product of the matrix units, 8 or 16; 0 if the lanes multiply
  bool held = false;           // the lanes keep their weights in their registers
  std::uint32_t ahead = 0;     // products of a lane between the reading of a weight and its use, 0 to 3
  std::uint32_t channels = 0;  // of the network, 16 or 32
  std::uint32_t strip = 0;     // columns of a group, those that it loses at its edges included
  std::uint32_t subgroup = 0;  // required size; that of the lanes divides half a strip

  // Whether the strips of the frame are laid end to end, a group having an equal share of them; otherwise it
  // has a strip over a piece of the height.
  bool end_to_end() const { return held || inputs != 0; }
  std::uint32_t lanes() const;
  // The shared memory of a group, in bytes, as the shaders declare it (artcnn_group.glsl;
  // artcnn_held_group.glsl; artcnn_matrix.glsl and artcnn_matrix_rows.glsl).
  std::uint32_t shared_bytes() const;
  std::string_view shader() const;
  std::vector<std::uint32_t> constants() const;
  std::string key() const;  // all of the above
  friend bool operator==(const Form&, const Form&) = default;
};

// The groups of a dispatch: each a strip of the frame over a piece of its height; with the strips laid end to
// end, each a share of them, `pieces` being one.
struct Groups {
  std::uint32_t strips = 0, pieces = 0;
};
// cut: the rows of a piece, an even number; with the strips laid end to end, the number of groups.
Groups groups_of(const Form& form, const Frame& frame, std::uint32_t cut);

// False where the lanes cannot win: float16 at 1/64 of the speed (GTX 10), registers too few for the kernel,
// which it spills into memory (Intel; compiled off card with Mesa's compiler). Apple's chips: never tried.
bool suits(GpuFamily family);

// The forms that the device can run: that of its matrix units, or else that of the lanes, with their weights
// in their registers on a GeForce; none if it misses float16 computation or storage, a required subgroup
// size, enough shared memory or invocations. strict: float sums only, which only artcnn.comp has.
std::vector<Form> forms(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                        bool strict);

// The cuts worth a run on the card. For pieces of strips, the best heights by calculation, for as many groups
// at once as a card may take; for strips laid end to end, a group for each compute unit, whose shared memory
// it fills. compute_units: net::Target::compute_units.
std::vector<std::uint32_t> cuts(const Form& form, const Frame& frame, std::uint32_t compute_units);

// The small frame of the check on the card, and its cut: every border, every corner, a group that starts in
// the middle of a strip, at the parity of `frame`.
struct Sample {
  Frame frame;
  std::uint32_t cut = 0;
};
Sample sample_of(const Form& form, const Frame& frame);

}  // namespace kirari::gpu::vk::artcnn
