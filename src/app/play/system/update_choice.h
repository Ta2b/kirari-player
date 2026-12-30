// The player's update choices: enums, read and written by their name in play.toml ([general] update_mode,
// update_frequency, update_channel). "Ask before installing" keeps the name "notify" that the versions which
// only announced wrote, so their play.toml keeps asking.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::app::play {

// Nothing happens without the user seeing it (update_screen.h). Ask, the default: at launch, a newer version
// is offered on a screen, installed only on "Install now". Auto: at launch, a newer version is downloaded and
// installed with its progress on screen, then the player restarts on it. Never: no check. A copy the player
// cannot replace (system package) is only announced, even in Auto.
enum class UpdateMode : std::uint8_t { Ask, Auto, Never };
enum class UpdateFrequency : std::uint8_t { Launch, Daily, Weekly };
// Which versions are offered. Stable, the default: the final ones. Test: the pre-releases (-rc.N) too, and
// the final version that ends them.
enum class UpdateChannel : std::uint8_t { Stable, Test };

inline constexpr std::array<std::string_view, 3> kUpdateModeNames{"notify", "auto", "never"};
inline constexpr std::array<std::string_view, 3> kUpdateFrequencyNames{"launch", "daily", "weekly"};
inline constexpr std::array<std::string_view, 2> kUpdateChannelNames{"stable", "test"};

constexpr std::string_view name(UpdateMode v) {
  return kUpdateModeNames.at(static_cast<std::size_t>(v));
}
constexpr std::string_view name(UpdateFrequency v) {
  return kUpdateFrequencyNames.at(static_cast<std::size_t>(v));
}
constexpr std::string_view name(UpdateChannel v) {
  return kUpdateChannelNames.at(static_cast<std::size_t>(v));
}

}  // namespace kirari::app::play
