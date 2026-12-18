// The verdict of the native CUDA kernels in the chain (engines/kernel_verdict.h): the SPAN loaded under CUDA
// is compared with the Vulkan reference of the same model at the work size; a refusal moves the chain to
// Vulkan, says so in the log and on screen, and is kept so as not to start again at each opening.
//
// A design choice, kept on measurement: the verdict runs at opening, before playback, and not on a separate
// thread once playback has started. Cold, 1.1 s in 1080p (the largest input of SPAN ×2) and 0.7 s in 720p on
// an RTX 4070 Ti, under the 2 s per chain budget; nothing afterwards as long as the verdict key (card,
// driver, module, model, size) does not change. A separate thread would add a switch in the middle of
// playback to save at most a second. The player's library is one for the whole chain, so a refusal sends all
// networks to Vulkan, not only SPAN. RIFE, DistilDRBA, TemporalFix and GMFSS are not judged yet (multiple
// inputs, or no Vulkan manifest for GMFSS).
#pragma once

#include <expected>

#include "app/play/live/chain_setup.h"

namespace kirari::app::play {

enum class KernelCheck : std::uint8_t {
  Passed,   // conforming output, or verdict kept as conforming
  Refused,  // under the threshold: the chain must move to Vulkan
  Skipped,  // not under CUDA, turned off (--no-kernel-check, Advanced box) or without a Vulkan reference
};

// The verdict of c's SPAN (c.engine, already loaded). Nothing is judged outside the CUDA backend.
KernelCheck check_span_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                               const PlaySettings& settings);

// p.library and c.backend move to the Vulkan library; the loaded SPAN and its variant are released. Refusals:
// no Vulkan installed, or it refuses the device.
std::expected<void, Refusal> move_chain_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c);

}  // namespace kirari::app::play
