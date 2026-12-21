// play.toml version 2 (settings_schema.h): each key written once, in table order; when missing, it keeps its
// default; changed alone, it asks for what the table announces (change_between).
#include "app/play/settings/settings_schema.h"

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/settings/settings_schema_toml.h"

namespace kirari::app::play {
namespace {

toml::table default_table() {
  return settings_table(PlaySettings{});
}

ChangeCost cost_of(SettingApply apply) {
  switch (apply) {
    case SettingApply::Live:
      return ChangeCost::Live;
    case SettingApply::Reload:
      return ChangeCost::Reopen;
    case SettingApply::Restart:
      return ChangeCost::Restart;
    case SettingApply::Varies:
      break;
  }
  return ChangeCost::None;
}

// Another value for this node, of the same type: the boolean inverted, the number shifted, the enumeration at
// the next name (names, setting_names), a free text replaced by a language code; null for a list.
bool changed(toml::node& node, int step, const std::vector<std::string>& names = {}) {
  if (auto* text = node.as_string(); text != nullptr && !names.empty()) {
    const auto at = std::ranges::find(names, text->get());
    if (at == names.end()) return false;
    const auto count = static_cast<int>(names.size());
    const int index = static_cast<int>(at - names.begin());
    *text = names[static_cast<std::size_t>((((index + step) % count) + count) % count)];
    return true;
  }
  if (auto* text = node.as_string()) {  // a free text: a language code, which reading may refuse
    *text = step == 1 ? "ja" : (step == -1 ? "en" : "fr");
    return true;
  }
  if (auto* b = node.as_boolean()) {
    *b = !b->get();
    return true;
  }
  if (auto* i = node.as_integer()) {
    *i = i->get() + step;
    return true;
  }
  if (auto* f = node.as_floating_point()) {
    *f = f->get() + 0.05 * step;
    return true;
  }
  return false;
}

}  // namespace

TEST_CASE("play.toml v2: each key written once, in table order", "[app][settings][schema]") {
  const std::string text = format_settings(PlaySettings{});
  CHECK(text.find("version = 2\n") != std::string::npos);
  std::size_t last = 0;
  std::string_view section;
  std::size_t section_at = 0;
  for (const SettingKey& key : setting_keys()) {
    CAPTURE(key.section, key.name);
    if (key.section != section) {
      section = key.section;
      section_at = text.find(std::format("\n[{}]\n", key.section));
      REQUIRE(section_at != std::string::npos);
      CHECK(section_at >= last);
      last = section_at;
    }
    const std::size_t at = text.find(std::format("\n{} = ", key.name), section_at);
    REQUIRE(at != std::string::npos);
    CHECK(at > last);
    const std::size_t next_section = text.find("\n[", at + 1);
    const std::size_t twice = text.find(std::format("\n{} = ", key.name), at + 1);
    CHECK((twice == std::string::npos || twice > next_section));
    last = at;
  }
  const auto back = parse_settings(text);
  REQUIRE(back);
  CHECK(*back == PlaySettings{});
}

TEST_CASE("play.toml: an unknown section whose name needs quotes stays valid TOML (E35-01)",
          "[app][settings][schema]") {
  toml::table root = default_table();
  root.insert("my section", toml::table{{"kept", 1}});
  root.insert("a\"b", toml::table{{"kept", 2}});
  const std::string text = ordered_text(root);
  const auto back = toml::parse(text);
  REQUIRE(back);
  CHECK(back.table()["my section"]["kept"].value<int>() == 1);
  CHECK(back.table()["a\"b"]["kept"].value<int>() == 2);
  CHECK(back.table()["audio"].is_table());  // the known sections stay bare
  CHECK(text.contains("\n[audio]\n"));
}

TEST_CASE("play.toml v2: a missing key keeps its default", "[app][settings][schema]") {
  for (const SettingKey& key : setting_keys()) {
    CAPTURE(key.section, key.name);
    toml::table root = default_table();
    REQUIRE(root[key.section].as_table()->erase(key.name));
    const auto read = settings_from_table(root);
    REQUIRE(read);
    CHECK(*read == PlaySettings{});
  }
}

TEST_CASE("play.toml v2: a key changed alone reads back and costs what the table announces",
          "[app][settings][schema]") {
  int tried = 0;
  for (const SettingKey& key : setting_keys()) {
    for (const int step : {1, -1, 10}) {
      toml::table root = default_table();
      toml::node* node = root[key.section].as_table()->get(key.name);
      REQUIRE(node != nullptr);
      if (!changed(*node, step, setting_names(key))) break;
      const auto read = settings_from_table(root);
      if (!read || !setting_differs(key, PlaySettings{}, *read)) continue;  // out of range, or rounded
      CAPTURE(key.section, key.name, step);
      ++tried;
      // Only this key changed, and it reads back as is. The language and the language version also set the
      // languages they choose (settings_from_table): their copy alone does not follow them.
      PlaySettings copied;
      copy_setting(key, *read, copied);
      const bool derived = key.section == "languages" && (key.name == "version" || key.name == "own");
      if (derived) copied.language_presets = read->language_presets;
      CHECK(copied == *read);
      const auto again = parse_settings(format_settings(*read));
      REQUIRE(again);
      CHECK(*again == *read);
      if (key.apply != SettingApply::Varies)
        CHECK(change_between(PlaySettings{}, *read, true).cost == cost_of(key.apply));
      break;
    }
  }
  CHECK(tried > 50);  // booleans and numbers; texts and lists apart
}

// A setting changed in the menu is applied live (live_part copies it, so it is saved) or announced
// (change_between asks to reopen or restart), never lost, in the sixteen states the menu can start from:
// engine loaded or not, upscaling, interpolation, stabilization. A "Live" key is always copied.
TEST_CASE("play.toml v2: each changed key is applied or announced, in sixteen states",
          "[app][settings][schema]") {
  std::vector<PlaySettings> bases;
  for (const bool upscale : {true, false})
    for (const int factor : {0, 2})
      for (const TemporalFix fix : {TemporalFix::Off, TemporalFix::Normal}) {
        PlaySettings base;
        base.upscale = upscale;
        base.rife_factor = factor;
        base.rife_auto = false;
        base.temporal_fix = fix;
        bases.push_back(base);
      }
  int tried = 0;
  for (const SettingKey& key : setting_keys()) {
    for (const int step : {1, -1, 10}) {
      toml::table root = default_table();
      toml::node* node = root[key.section].as_table()->get(key.name);
      REQUIRE(node != nullptr);
      if (!changed(*node, step, setting_names(key))) break;
      const auto read = settings_from_table(root);
      if (!read || !setting_differs(key, PlaySettings{}, *read)) continue;
      for (const PlaySettings& base : bases) {
        PlaySettings wanted = base;
        copy_setting(key, *read, wanted);
        if (!setting_differs(key, base, wanted)) continue;
        for (const bool loaded : {true, false}) {
          CAPTURE(key.section, key.name, step, base.upscale, base.rife_factor, base.temporal_fix, loaded);
          ++tried;
          const bool applied = !setting_differs(key, live_part(base, wanted, loaded), wanted);
          const ChangeCost cost = change_between(base, wanted, loaded).cost;
          CHECK((applied || cost == ChangeCost::Reopen || cost == ChangeCost::Restart));
          if (key.apply == SettingApply::Live) CHECK(applied);
        }
      }
      break;
    }
  }
  CHECK(tried > 800);
}

TEST_CASE("play.toml: the removed or renamed keys of an old file are ignored", "[app][settings][schema]") {
  // general.theme_search now follows skip_button; video.turn_on_windows_hdr became video.system_hdr.
  const auto read = parse_settings(R"(version = 2
[general]
skip_button = true
theme_search = false
seek_previews = true
[video]
turn_on_windows_hdr = true
)");
  REQUIRE(read);
  CHECK(read->skip_button);
  CHECK(read->seek_previews);
  CHECK_FALSE(read->system_hdr);
  CHECK(read->screenshot_dir.empty());
  const auto renamed = parse_settings("version = 2\n[video]\nsystem_hdr = true\n");
  REQUIRE(renamed);
  CHECK(renamed->system_hdr);
}

}  // namespace kirari::app::play
