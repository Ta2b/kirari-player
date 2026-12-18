// What a SPIR-V module promises about its storage buffers: the bindings (set 0) that all its variables
// declare readonly (NonWritable decoration on the variable or on each member of its block). The Recorder only
// places a barrier between two dispatches if one writes what the other touches: two reads of the same buffer,
// or of the dummy buffer of an unused binding, overlap.
#pragma once

#include <cstdint>
#include <span>

namespace kirari::gpu::vk {

// One bit per binding from 0 to 63; 0 for an unreadable module (everything then counts as written).
std::uint64_t spirv_readonly_bindings(std::span<const std::uint32_t> words);

}  // namespace kirari::gpu::vk
