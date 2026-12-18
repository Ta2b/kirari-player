// Anime4K in the model list (anime4k_choice.h): its name in play.toml, its label, when it replaces SPAN, what
// it asks for on a change and without a network engine.
#include "chain/plan/anime4k_choice.h"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/auto_config.h"
#include "core/settings.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Anime4K : deux entrées de la liste des modèles, à leur nom", "[app][anime4k]") {
  CHECK(anime4k_size("anime4k-fast") == render::Anime4kSize::Fast);
  CHECK(anime4k_size("anime4k-hq") == render::Anime4kSize::Quality);
  CHECK_FALSE(anime4k_size(""));
  CHECK_FALSE(anime4k_size("2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"));
  CHECK_FALSE(anime4k_size("Anime4K-fast"));  // the exact name in play.toml, not an approximation
  CHECK(model_label("anime4k-fast") == "Anime4K Fast");
  CHECK(model_label("anime4k-hq") == "Anime4K HQ");
}

TEST_CASE("Anime4K : il remplace SPAN quand l'agrandissement tourne, au mode de la source",
          "[app][anime4k]") {
  // 1080p reduced to 540p (Economy on a 1080p screen): C; kept at 1080p: A; 720p: B.
  const auto reduced = anime4k_choice("anime4k-fast", true, 1080, 540);
  REQUIRE(reduced);
  CHECK(*reduced == render::Anime4kChoice{.size = render::Anime4kSize::Fast, .mode = render::Anime4kMode::C});
  CHECK(anime4k_choice("anime4k-hq", true, 1080, 1080)->mode == render::Anime4kMode::A);
  CHECK(anime4k_choice("anime4k-hq", true, 720, 720)->size == render::Anime4kSize::Quality);
  CHECK(anime4k_choice("anime4k-hq", true, 720, 720)->mode == render::Anime4kMode::B);
  // Without upscaling (box unticked, or a source kept as is because "Restore line art" is off): nothing.
  CHECK_FALSE(anime4k_choice("anime4k-fast", false, 1080, 540));
  // An ONNX model: SPAN, not Anime4K.
  CHECK_FALSE(anime4k_choice("", true, 1080, 540));
}

TEST_CASE("Anime4K : se garde dans play.toml", "[app][anime4k][settings]") {
  PlaySettings s;
  s.model = std::string(kAnime4kQuality);
  s.work_height = 540;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(back->model == kAnime4kQuality);
}

TEST_CASE("Anime4K : passer de SPAN à lui rouvre la chaîne sans rien construire",
          "[app][anime4k][settings]") {
  PlaySettings span;
  PlaySettings shaders = span;
  shaders.model = std::string(kAnime4kFast);
  const Change change = change_between(span, shaders, false);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.contains("Anime4K"));
  CHECK_FALSE(change.reason.contains("built the first time"));
  // And going back to SPAN says it reloads.
  CHECK(change_between(shaders, span, false).reason.contains("SPAN reloads"));
}

TEST_CASE("Anime4K : sans moteur de réseau, son agrandissement reste", "[app][anime4k][first_run]") {
  const FrenchUi french;
  PlaySettings s;
  s.upscale = true;
  s.model = std::string(kAnime4kFast);
  s.rife_factor = 2;
  core::Settings none;
  none.first_run_done = true;
  none.chosen_engines.clear();
  std::vector<std::string> notes;
  const PlaySettings kept = within_engines(s, none, notes);
  CHECK(kept.upscale);           // shaders, not a network
  CHECK(kept.rife_factor == 0);  // RIFE does ask for an engine
  CHECK(notes.size() == 1);
  // An ONNX model loses its upscaling, as before.
  s.model.clear();
  CHECK_FALSE(within_engines(s, none, notes).upscale);
}

TEST_CASE("Anime4K : hors de l'Auto et du préréglage Économe tant que le banc n'a pas parlé",
          "[app][anime4k][auto]") {
  // kAnime4kInAuto (auto_config.h): Economy plays the source as is, without upscaling.
  STATIC_CHECK_FALSE(kAnime4kInAuto);
  PlaySettings s;
  s.preset = Preset::Economy;
  const ChainSettings economy =
      apply_preset(s, Machine{.tier = Tier::Economy, .display_height = 1080, .display_hz = 60.0},
                   core::SourceInfo{.width = 1920, .height = 1080, .fps = 23.976});
  CHECK_FALSE(economy.upscale);
  CHECK_FALSE(anime4k_size(economy.model));
}

}  // namespace
}  // namespace kirari::app::play
