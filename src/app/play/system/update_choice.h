// The player's update choices: enums, read and written by their name in play.toml ([updates] mode,
// frequency), plus strings compared everywhere. The update is only a notification: an old "auto" reads as
// "notify", and the channel key (Pre-releases channel) is ignored (settings_toml.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::app::play {

enum class UpdateMode : std::uint8_t { Notify, Never };  // "Notify me" is the default
enum class UpdateFrequency : std::uint8_t { Launch, Daily, Weekly };

inline constexpr std::array<std::string_view, 2> kUpdateModeNames{"notify", "never"};
inline constexpr std::array<std::string_view, 3> kUpdateFrequencyNames{"launch", "daily", "weekly"};

constexpr std::string_view name(UpdateMode v) {
  return kUpdateModeNames.at(static_cast<std::size_t>(v));
}
constexpr std::string_view name(UpdateFrequency v) {
  return kUpdateFrequencyNames.at(static_cast<std::size_t>(v));
}

// The choice named text; std::nullopt for an unknown name.
template <typename Choice, std::size_t N>
constexpr std::optional<Choice> choice_named(const std::array<std::string_view, N>& names,
                                             std::string_view text) {
  for (std::size_t i = 0; i < N; ++i)
    if (names[i] == text) return static_cast<Choice>(i);
  return std::nullopt;
}

}  // namespace kirari::app::play
