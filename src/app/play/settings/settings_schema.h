// play.toml, version 2: one entry per setting, in menu order (section, key, PlaySettings field, application
// mode). Reading, writing and the report of changed settings all come from this table (settings_schema.cpp):
// adding a setting to the file means adding a line to it. A file of an older version is set aside at loading
// as play.toml.v<N>, the defaults replace it (load_settings).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// What a setting changed alone requires, from the defaults, with a video open and RIFE loaded
// (change_between): live, reopening the video, restarting the player; Varies, depending on the state (the
// factor, the preset, the motion engine), which change_between alone decides.
enum class SettingApply : std::uint8_t { Live, Reload, Restart, Varies };

// A key of the file, without its reading: for the menu, the tests and the report.
struct SettingKey {
  std::string_view section;
  std::string_view name;
  SettingApply apply = SettingApply::Live;
};

// The keys of play.toml, in the order the file writes them (the menu's).
std::vector<SettingKey> setting_keys();

// Does this key's value differ between a and b? copy_setting puts `from`'s value into `to`.
bool setting_differs(const SettingKey& key, const PlaySettings& a, const PlaySettings& b);
void copy_setting(const SettingKey& key, const PlaySettings& from, PlaySettings& to);
// The names an enum writes to the file, in the order of its values; empty for another key.
std::vector<std::string> setting_names(const SettingKey& key);

}  // namespace kirari::app::play
