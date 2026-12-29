// An input of RIFE or of DistilDRBA whose images stay where they are (KernelOps::rife_frames): of its planes,
// only the instant is written, until an engine asks for an image there (VulkanKernelOps::write_placed).
#pragma once

#include <array>
#include <span>

#include "gpu/vulkan/compute/kernel_types.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {

struct PlacedInput {
  // The columns that an engine reads at once: the frames and their window start on a multiple of them.
  static constexpr std::uint32_t kColumns = 8;

  std::array<TensorView, 2> frames;
  TensorView input;
  kernels::Window window;  // of the frames in the input
  float t = 0.0F;
  std::array<bool, 2> written{};  // the images that the planes of the input have too
  bool whole = false;             // so do all its other planes: any engine can read it
};

// Those of the inputs of a call, null where the planes hold everything.
using PlacedInputs = std::span<const PlacedInput* const>;

}  // namespace kirari::gpu::vk
