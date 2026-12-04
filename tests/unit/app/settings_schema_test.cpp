// play.toml version 2 (settings_schema.h) : chaque clé écrite une fois, dans l'ordre de la table ; absente,
// elle garde son défaut ; changée seule, elle demande ce que la table annonce (change_between).
#include "app/play/settings/settings_schema.h"

#include <format>
#include <string>
#include <string_view>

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

// Une autre valeur pour ce nœud, de même type : le booléen inversé, le nombre décalé ; nul pour un texte ou
// une liste, que ce test ne sait pas changer.
bool changed(toml::node& node, int step) {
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
      if (!changed(*node, step)) break;
      const auto read = settings_from_table(root);
      if (!read || !setting_differs(key, PlaySettings{}, *read)) continue;  // hors plage, ou arrondi
      CAPTURE(key.section, key.name, step);
      ++tried;
      // Seule cette clé a changé, et elle se relit telle quelle.
      PlaySettings copied;
      copy_setting(key, *read, copied);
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
