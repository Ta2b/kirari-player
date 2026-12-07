// play.toml version 2 (settings_schema.h) : chaque clé écrite une fois, dans l'ordre de la table ; absente,
// elle garde son défaut ; changée seule, elle demande ce que la table annonce (change_between).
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

// Une autre valeur pour ce nœud, de même type : le booléen inversé, le nombre décalé, l'énuméré au nom
// suivant (names, setting_names), un texte libre remplacé par un code de langue ; nul pour une liste.
bool changed(toml::node& node, int step, const std::vector<std::string>& names = {}) {
  if (auto* text = node.as_string(); text != nullptr && !names.empty()) {
    const auto at = std::ranges::find(names, text->get());
    if (at == names.end()) return false;
    const auto count = static_cast<int>(names.size());
    const int index = static_cast<int>(at - names.begin());
    *text = names[static_cast<std::size_t>((((index + step) % count) + count) % count)];
    return true;
  }
  if (auto* text = node.as_string()) {  // un texte libre : un code de langue, que la lecture peut refuser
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

TEST_CASE("play.toml v2 : chaque clé écrite une fois, dans l'ordre de la table", "[app][settings][schema]") {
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

TEST_CASE("play.toml v2 : une clé absente garde son défaut", "[app][settings][schema]") {
  for (const SettingKey& key : setting_keys()) {
    CAPTURE(key.section, key.name);
    toml::table root = default_table();
    REQUIRE(root[key.section].as_table()->erase(key.name));
    const auto read = settings_from_table(root);
    REQUIRE(read);
    CHECK(*read == PlaySettings{});
  }
}

TEST_CASE("play.toml v2 : une clé changée seule se relit et coûte ce que la table annonce",
          "[app][settings][schema]") {
  int tried = 0;
  for (const SettingKey& key : setting_keys()) {
    for (const int step : {1, -1, 10}) {
      toml::table root = default_table();
      toml::node* node = root[key.section].as_table()->get(key.name);
      REQUIRE(node != nullptr);
      if (!changed(*node, step, setting_names(key))) break;
      const auto read = settings_from_table(root);
      if (!read || !setting_differs(key, PlaySettings{}, *read)) continue;  // hors plage, ou arrondi
      CAPTURE(key.section, key.name, step);
      ++tried;
      // Seule cette clé a changé, et elle se relit telle quelle. La langue et la version des langues posent
      // aussi les langues qu'elles choisissent (settings_from_table) : leur copie seule ne les suit pas.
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
  CHECK(tried > 50);  // booléens et nombres ; textes et listes à part
}

// C2-04 : un réglage changé dans le menu est appliqué en direct (live_part le recopie, donc il s'enregistre)
// ou annoncé (change_between demande de rouvrir ou de relancer), jamais perdu, dans les seize états d'où le
// menu peut partir : moteur chargé ou non, agrandissement, interpolation, stabilisation. Une clé « Live »
// se recopie toujours.
TEST_CASE("play.toml v2 : chaque clé changée est appliquée ou annoncée, dans seize états",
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

TEST_CASE("play.toml : les clés retirées ou renommées d'un ancien fichier sont ignorées",
          "[app][settings][schema]") {
  // general.theme_search suit désormais skip_button ; video.turn_on_windows_hdr est devenue video.system_hdr.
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
