// The refusal of a key of the settings file, shared by the validation (settings.cpp) and the reading
// (settings_toml.cpp).
#pragma once

#include <expected>
#include <format>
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

// A value the lenient reading sets aside, "section.key (reason)": the interface shows the key alone
// (ignored_values_note), the log both.
inline std::string set_aside_text(const Refusal& refusal) {
  std::string_view reason = refusal.detail;
  if (reason.starts_with(refusal.key)) reason.remove_prefix(refusal.key.size());
  if (reason.starts_with(": ")) reason.remove_prefix(2);
  return std::format("{} ({})", refusal.key, reason.empty() ? "wrong type" : reason);
}

}  // namespace kirari::app::play
