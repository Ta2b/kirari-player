// The Engines tab: SPAN and RIFE move to another installed engine without restarting the player. The chosen
// engine becomes the networks' preferred one (settings.toml); its library is then tried first, and Vulkan
// stays the fallback if it refuses the GPU.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/engines.h"
#include "core/settings.h"
#include "core/types.h"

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

// The engines of installed that a card of this machine can play: CUDA wants the Tensor cores of the rendering
// card, or an RTX elsewhere in the machine, which the "Graphics card" box can choose.
std::vector<core::EngineId> offered_engines(std::vector<core::EngineId> installed, bool tensor_cores,
                                            std::span<const std::string> cards);
// Among these device names, an NVIDIA RTX under its own driver.
bool names_an_rtx(std::span<const std::string> cards);

// The engine asked for stays preferred: it opened, or the user can lift its refusal by updating the driver or
// by rendering with the RTX that is elsewhere in the machine. Otherwise each launch would announce it
// missing.
bool keeps_engine_choice(core::EngineId asked, std::optional<core::EngineId> opened,
                         std::optional<RefusalCode> refusal, bool rtx_elsewhere);

// settings with id chosen, installed and preferred for SPAN and RIFE.
core::Settings using_engine(core::Settings settings, core::EngineId id);

// candidates, the library of the networks' preferred engine first; the others keep their order.
std::vector<std::filesystem::path> preferred_first(std::vector<std::filesystem::path> candidates,
                                                   const core::Settings& engines);

}  // namespace kirari::app::play
