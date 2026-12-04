// Les noms stables des moteurs (engine_names.h).
#include "core/engine_names.h"

#include <algorithm>
#include <array>
#include <utility>

namespace kirari::core {
namespace {

constexpr std::array<std::pair<std::string_view, EngineId>, 2> kEngineNames{{
    {"vulkan", EngineId::Vulkan},
    {"cuda", EngineId::Cuda},
}};
// Les moteurs retirés (engines.h), et les SDK de RTX HDR, retiré : un ancien fichier les nomme encore.
constexpr std::array<std::string_view, 11> kRetiredEngines{
    "migraphx", "openvino", "directml", "rtx_video_sdk", "maxine_vfx", "metal",
    "coreml",   "zml",      "hip",      "slang",         "triton"};

}  // namespace

std::string_view engine_name(EngineId engine) {
  for (const auto& [name, id] : kEngineNames)
    if (id == engine) return name;
  return "";
}

std::optional<EngineId> parse_engine(std::string_view name) {
  if (name == "tensorrt") return EngineId::Cuda;
  for (const auto& [known, id] : kEngineNames)
    if (known == name) return id;
  return std::nullopt;
}

bool retired_engine(std::string_view name) {
  return std::ranges::contains(kRetiredEngines, name);
}

}  // namespace kirari::core
