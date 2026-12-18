// The refusal of a key of the settings file, shared by the validation (settings.cpp) and the reading
// (settings_toml.cpp).
#pragma once

#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "core/types.h"

namespace kirari::app::play {

// The key, "audio.delay_ms", in Refusal::key, which the lenient reading sets aside without reading the text
// again; the detail starts with it.
inline std::unexpected<Refusal> refuse_key(RefusalCode code, std::string key, std::string_view rest = {}) {
  std::string detail = key;
  detail += rest;
  return std::unexpected(Refusal{.code = code, .detail = std::move(detail), .key = std::move(key)});
}

}  // namespace kirari::app::play
