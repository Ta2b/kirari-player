// A library's network engine and its choice; the contract is in engine_switch.h.
#include "app/play/engines/engine_switch.h"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <utility>

#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// The network engines, in the tab's order, and the word of their library.
constexpr std::array<std::pair<std::string_view, core::EngineId>, 3> kLibraries{{
    {"vulkan", core::EngineId::Vulkan},
    {"metal", core::EngineId::Metal},
    {"cuda", core::EngineId::Cuda},
}};
constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

}  // namespace

std::optional<core::EngineId> engine_of_library(const std::filesystem::path& library) {
  const std::string file = core::to_utf8(library.filename());
  if (!file.contains("kirari_backend_")) return std::nullopt;
  for (const auto& [word, id] : kLibraries) {
    if (file.contains(word)) return id;
  }
  return std::nullopt;
}

bool leaves_cuda(const std::filesystem::path& refused, const std::filesystem::path& taken) {
  return engine_of_library(refused) == core::EngineId::Cuda &&
         engine_of_library(taken) == core::EngineId::Vulkan;
}

std::vector<core::EngineId> switchable_engines(std::span<const std::filesystem::path> candidates) {
  std::vector<core::EngineId> out;
  for (const auto& entry : kLibraries) {
    const core::EngineId id = entry.second;
    if (std::ranges::any_of(candidates, [&](const auto& path) { return engine_of_library(path) == id; }))
      out.push_back(id);
  }
  return out;
}

bool names_an_rtx(std::span<const std::string> cards) {
  return std::ranges::any_of(
      cards, [](const std::string& card) { return card.contains("RTX") && !card.contains("NVK"); });
}

std::vector<core::EngineId> offered_engines(std::vector<core::EngineId> installed, bool tensor_cores,
                                            std::span<const std::string> cards) {
  if (!tensor_cores && !names_an_rtx(cards)) std::erase(installed, core::EngineId::Cuda);
  return installed;
}

bool keeps_engine_choice(core::EngineId asked, std::optional<core::EngineId> opened,
                         std::optional<RefusalCode> refusal, bool rtx_elsewhere) {
  return opened == asked || refusal == RefusalCode::SdkRejected || rtx_elsewhere;
}

core::Settings using_engine(core::Settings settings, core::EngineId id) {
  if (!std::ranges::contains(settings.chosen_engines, id)) settings.chosen_engines.push_back(id);
  if (!std::ranges::contains(settings.installed_engines, id)) settings.installed_engines.push_back(id);
  settings.preferred[usage(core::Usage::Upscale)] = id;
  settings.preferred[usage(core::Usage::Interpolate)] = id;
  return settings;
}

std::vector<std::filesystem::path> preferred_first(std::vector<std::filesystem::path> candidates,
                                                   const core::Settings& engines) {
  const std::optional<core::EngineId> preferred = engines.preferred[usage(core::Usage::Upscale)];
  if (!preferred) return candidates;
  std::ranges::stable_partition(candidates,
                                [&](const auto& path) { return engine_of_library(path) == preferred; });
  return candidates;
}

}  // namespace kirari::app::play
