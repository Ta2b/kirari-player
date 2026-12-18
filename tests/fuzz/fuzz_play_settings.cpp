// play.toml (player settings): arbitrary text, accepted or refused without crashing, by the strict read and
// by the lenient read, the player's (load_settings); accepted settings are within their ranges, are
// rewritten, and the rewrite reads back identically.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/settings/settings.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

int kirari::fuzz::play_settings(const std::uint8_t* data, std::size_t size) {
  namespace play = kirari::app::play;
  const std::string_view text(reinterpret_cast<const char*>(data), size);
  const auto round_trip = [](const play::PlaySettings& settings) {
    kirari::fuzz::require(play::validate(settings).has_value(), "des réglages lus sont dans leurs plages");
    const auto again = play::parse_settings(play::format_settings(settings));
    kirari::fuzz::require(again.has_value(), "la réécriture se relit");
    kirari::fuzz::require(*again == settings, "la réécriture garde les réglages");
  };
  const auto strict = play::parse_settings(text);
  if (strict) round_trip(*strict);
  std::vector<std::string> dropped;
  const auto lenient = play::parse_settings_lenient(text, &dropped);
  if (lenient) round_trip(*lenient);
  // What the strict read accepts, the lenient one reads the same, without discarding anything.
  if (strict) {
    kirari::fuzz::require(lenient.has_value() && *lenient == *strict, "lecture tolérante = lecture stricte");
    kirari::fuzz::require(dropped.empty(), "rien d'écarté d'un fichier valide");
  }
  return 0;
}
