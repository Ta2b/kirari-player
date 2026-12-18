// settings.toml (application settings): arbitrary text, accepted or refused without crashing; accepted
// settings are rewritten, and the rewrite reads back identically.
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/settings.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

int kirari::fuzz::settings(const std::uint8_t* data, std::size_t size) {
  const std::string_view text(reinterpret_cast<const char*>(data), size);
  const auto settings = kirari::core::parse_settings(text);
  if (!settings) return 0;
  const auto written = kirari::core::format_settings(*settings);
  kirari::fuzz::require(written.has_value(), "read settings are rewritten");
  const auto again = kirari::core::parse_settings(*written);
  kirari::fuzz::require(again.has_value(), "the rewrite is read back");
  kirari::fuzz::require(*again == *settings, "the rewrite keeps the settings");
  return 0;
}
