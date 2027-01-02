// The stable engine names (engine_names.h).
#include "core/engine_names.h"

#include <algorithm>
#include <array>
#include <utility>

namespace kirari::core {
namespace {

constexpr std::array<std::pair<std::string_view, EngineId>, 3> kEngineNames{{
    {"vulkan", EngineId::Vulkan},
    {"metal", EngineId::Metal},
    {"cuda", EngineId::Cuda},
}};
// The retired engines (engines.h), and the SDKs of RTX HDR, retired: an old file still names them.
constexpr std::array<std::string_view, 10> kRetiredEngines{
    "migraphx", "openvino", "directml", "rtx_video_sdk", "maxine_vfx",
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
