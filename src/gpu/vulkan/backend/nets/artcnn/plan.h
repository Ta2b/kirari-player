// What the kernel of ArtCNN (shaders/artcnn.comp) does on a card: how it sums, the strips and pieces that it
// cuts a frame into. Pure: from what the device allows and the size of the frame.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/device/profile.h"

namespace kirari::gpu::vk::artcnn {

// How the products add up, hence the module and the order of the weights (shaders/artcnn_weights.glsl).
enum class Sums : std::uint8_t {
  Paired,  // in float, two products at a time (VK_VALVE_shader_mixed_float_dot_product)
  Float,   // the same in ordinary GLSL
  Half,    // in float16: twice the products of Float on a card without the paired one
};

// Of the source; the output is twice as large.
struct Frame {
  std::uint32_t height = 0;
  std::uint32_t width = 0;
  friend bool operator==(const Frame&, const Frame&) = default;
};

struct Plan {
  Sums sums = Sums::Half;
  std::uint32_t ahead = 0;     // products between the reading of a weight and its use, 0 to 3
  std::uint32_t channels = 0;  // of the network, 16 or 32
  std::uint32_t strip = 0;     // columns of a group, those that it loses at its edges included
  std::uint32_t subgroup = 0;  // required size, which divides half a strip
  std::uint32_t rows = 0;      // of the frame, by piece
  std::uint32_t strips = 0, pieces = 0;

  std::uint32_t lanes() const { return strip * (channels / 16); }
  std::string_view shader() const;
  friend bool operator==(const Plan&, const Plan&) = default;
};

// The shared memory of a group, in bytes, as shaders/artcnn_group.glsl declares it.
std::uint32_t shared_bytes(std::uint32_t channels, std::uint32_t strip);

// False where the kernel cannot win: float16 at 1/64 of the speed (GTX 10), registers too few for it, which
// it spills into memory (Intel; compiled off card with Mesa's compiler). Apple's chips: never tried.
bool suits(GpuFamily family);

// Nothing if the device cannot run the kernel: float16 computation or storage missing, no required subgroup
// size, shared memory or invocations too few. compute_units: DeviceCaps::compute_units, 0 if unknown.
// strict: float sums only.
std::optional<Plan> plan(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                         std::uint32_t compute_units, bool strict);

// The kernel of `plan`, its strip and its subgroup, for another frame, cut into pieces of `rows` rows, an
// even number.
Plan cut(Plan plan, const Frame& frame, std::uint32_t rows);

}  // namespace kirari::gpu::vk::artcnn
