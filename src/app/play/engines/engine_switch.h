// The Engines tab: SPAN and RIFE move to another installed engine without restarting the player. The chosen
// engine becomes the networks' preferred one (settings.toml); its library is then tried first, and Vulkan
// stays the fallback if it refuses the GPU.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <vector>

#include "core/engines.h"
#include "core/settings.h"

namespace kirari::app::play {

// The engine of a backend library, by its name ("kirari_backend_cuda.so"); nothing for a file that is not
// one.
std::optional<core::EngineId> engine_of_library(const std::filesystem::path& library);

// taken plays in place of refused at an opening, and that leaves CUDA for Vulkan: a preset's chain, built for
// CUDA's tier, is too heavy there.
bool leaves_cuda(const std::filesystem::path& refused, const std::filesystem::path& taken);

// The network engines whose library is among candidates, without duplicates, in the tab's order: Vulkan,
// CUDA.
std::vector<core::EngineId> switchable_engines(std::span<const std::filesystem::path> candidates);

// settings with id chosen, installed and preferred for SPAN and RIFE.
core::Settings using_engine(core::Settings settings, core::EngineId id);

// candidates, the library of the networks' preferred engine first; the others keep their order.
std::vector<std::filesystem::path> preferred_first(std::vector<std::filesystem::path> candidates,
                                                   const core::Settings& engines);

}  // namespace kirari::app::play
