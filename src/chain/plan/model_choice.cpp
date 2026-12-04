// Le choix des modèles SPAN et RIFE d'une lecture ; le contrat est dans model_choice.h.
#include "chain/plan/model_choice.h"

#include <algorithm>
#include <string_view>

namespace kirari::app::play {

std::span<const std::string_view> rife_preference(const GpuFacts& gpu) {
  if ((gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores) || (gpu.vendor == GpuVendor::Amd && gpu.wmma))
    return kRifeForRtx;
  return kRifeForOthers;
}

std::vector<RifeEntry> rife_menu(const std::vector<std::string>& available) {
  std::vector<RifeEntry> menu;
  menu.reserve(kRifeCatalogue.size());
  for (const std::string_view file : kRifeCatalogue)
    menu.push_back({.file = std::string(file), .present = std::ranges::contains(available, file)});
  return menu;
}

}  // namespace kirari::app::play
