// The rounding of a SPIR-V module's float16 results. A module that does not say how it rounds leaves the
// choice to the driver, and they differ: NVIDIA's (580.82) rounds a float stored in float16 to the nearest
// value on Ada, toward zero on Turing (RTX 20, GTX 16). There, every tensor a network writes loses half a
// step on average, always on the same side: the motion GMFSS reads comes out a tenth of a pixel short
// (docs/engines.md, "Vulkan"). Asked for when the module is created rather than in the shaders: a device
// without the property (DeviceCaps::float16_to_nearest) refuses a module that asks for it.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace kirari::gpu::vk {

// The module with its float16 results rounded to the nearest value, ties to even (RoundingModeRTE), at each
// of its entry points. As it is if it has no float16 type, if it already says how it rounds them, if it is
// older than SPIR-V 1.4 (the mode is not in the core) or unreadable.
std::vector<std::uint32_t> spirv_float16_to_nearest(std::span<const std::uint32_t> words);

}  // namespace kirari::gpu::vk
