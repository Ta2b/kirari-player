// The stable engine names, written in settings.toml, the saved benches and the command line.
#pragma once

#include <optional>
#include <span>
#include <string_view>

#include "core/engines.h"

namespace kirari::core {

std::string_view engine_name(EngineId engine);  // "vulkan", "cuda"
// "tensorrt", the old name of the CUDA module, reads as EngineId::Cuda.
std::optional<EngineId> parse_engine(std::string_view name);
// A retired engine ("migraphx", "openvino", "directml", "rtx_video_sdk"…): its name is recognized in an old
// file and dropped silently (engines.h).
bool retired_engine(std::string_view name);
// The same names, the one list: the libraries of these engines an old version left are never opened
// (app/play/engines/engine_switch.h).
std::span<const std::string_view> retired_engines();

}  // namespace kirari::core
