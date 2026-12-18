// The settings tree (settings_panel.h: settings_pages): its size, its consistency, and the references the
// other screens (first-run assistant) make to it.
#include <algorithm>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/loading_settings.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/wizard.h"

using namespace kirari::app::play;

TEST_CASE("le menu des réglages tient en cinq catégories, Général d'abord", "[settings][pages]") {
  const auto pages = settings_pages();
  CHECK(pages.size() <= 10);
  std::vector<std::string_view> categories;
  std::set<std::pair<std::string_view, std::string_view>> names;
  std::string_view previous;
  for (const SettingsPage& page : pages) {
    CHECK_FALSE(std::string_view(page.name).empty());
    CHECK(names.insert({page.category, page.name}).second);  // a tab is only given once per category
    // A category's tabs follow one another: the panel deduces the categories from the change of `category`.
    if (page.category != previous) {
      CHECK(std::ranges::find(categories, std::string_view(page.category)) == categories.end());
      categories.emplace_back(page.category);
    }
    previous = page.category;
  }
  CHECK(categories == std::vector<std::string_view>{"General", "Video", "Audio", "Languages", "Export"});
  // The panel opens on Video > General (settings_panel.h: page_ = 3).
  CHECK(pages[3].id == Page::VideoGeneral);
}

TEST_CASE("le menu des réglages garde les onglets que les autres écrans citent", "[settings][pages]") {
  const auto pages = settings_pages();
  const auto has = [&](std::string_view category, std::string_view name) {
    return std::ranges::any_of(pages, [&](const SettingsPage& page) {
      return std::string_view(page.category) == category && std::string_view(page.name) == name;
    });
  };
  CHECK(has("General", "Application"));
  CHECK(has("General", "On screen"));  // FPS and statistics
  CHECK(has("Video", "General"));      // the engine and the preset
  CHECK(has("Video", "Upscaling"));
  CHECK(has("Video", "Interpolation"));
  CHECK(has("Video", "Image"));  // colours and HDR
  CHECK(has("Languages", "Languages"));
  CHECK(has("Video", "General"));        // the engines' messages point to it (Settings > Video > General)
  CHECK(has("General", "Online"));       // everything that goes through the Internet, in one tab
  CHECK_FALSE(has("Video", "Engines"));  // the engine and the card are a box of Video > General
  CHECK_FALSE(has("General", "Export"));
}

TEST_CASE("le résumé de l'assistant renvoie à des pages qui existent", "[settings][pages][wizard]") {
  const auto pages = settings_pages();
  i18n::set_language(i18n::Language::French);  // the assistant's summary is still in French
  Wizard wizard = begin_wizard({}, 0);
  const auto lines = wizard_summary(wizard);
  REQUIRE(lines.size() >= 2);
  for (const std::string& line : lines) {
    const std::size_t open = line.rfind('(');
    const std::size_t close = line.rfind(')');
    REQUIRE(open != std::string::npos);
    REQUIRE(close > open);
    const std::string path = line.substr(open + 1, close - open - 1);
    const std::size_t arrow = path.find(" > ");
    REQUIRE(arrow != std::string::npos);  // "Category > Page"
    const std::string category = path.substr(0, arrow);
    const std::string name = path.substr(arrow + 3);
    INFO(line);
    CHECK(std::ranges::any_of(pages, [&](const SettingsPage& page) {
      return category == i18n::tr(page.category) && name == i18n::tr(page.name);
    }));
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("les notes gardent les guillemets et la ponctuation haute avec leur mot", "[settings][typo]") {
  using kirari::app::play::french_spaces;
  CHECK(french_spaces("bouton « Préparer » plus bas : voir") ==
        "bouton «\xC2\xA0Préparer\xC2\xA0» plus bas\xC2\xA0: voir");
  CHECK(french_spaces("Quoi ? Oui ! 3 % ; fin") == "Quoi\xC2\xA0? Oui\xC2\xA0! 3\xC2\xA0%\xC2\xA0; fin");
  CHECK(french_spaces("rien à changer") == "rien à changer");
  CHECK(french_spaces("") == "");
}

TEST_CASE("une infobulle se découpe en description, vitesse, qualité et recommandation", "[settings][tip]") {
  using kirari::app::play::panel::split_tip;
  const auto parts = split_tip(
      "In-between frames read the source with a sharper filter. Speed: about −3 %. Quality impact: minor "
      "gain. "
      "Recommended: on. RIFE only.");
  CHECK(parts.text == "In-between frames read the source with a sharper filter.");
  CHECK(parts.speed == "about −3 %");
  CHECK(parts.quality == "minor gain");
  CHECK(parts.recommended == "on");
  CHECK(parts.after == "RIFE only.");
  // The French markers, and a text without a marker stays whole.
  const auto french = split_tip("Un filtre plus net. Vitesse : environ −3 %. Recommandé : activé.");
  CHECK(french.speed == "environ −3 %");
  CHECK(french.recommended == "activé");
  CHECK(split_tip("Une phrase seule.").text == "Une phrase seule.");
}

TEST_CASE("le menu pendant une préparation rouvre avec les réglages qu'il a confirmés",
          "[settings][loading]") {
  PlaySettings current;
  LoadingChange change;
  CHECK_FALSE(change.stops());
  PlaySettings live = current;
  live.look_contrast = 20;
  change.live = live;
  CHECK_FALSE(change.stops());  // a live setting waits for playback, without stopping the preparation
  CHECK(change.settings_or(current) == live);
  PlaySettings reopen = live;
  reopen.work_height = 540;
  change.reopen = reopen;
  CHECK(change.stops());
  CHECK(change.settings_or(current) == reopen);
}
