// Anime4K in the model list (anime4k_choice.h): its name in play.toml, its label, when it replaces SPAN, what
// it asks for on a change and without a network engine.
#include "chain/plan/anime4k_choice.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/chain_settings.h"
#include "chain/plan/source_fit.h"
#include "chain/plan/work_size.h"
#include "core/settings.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Anime4K: two entries in the model list, under their name", "[app][anime4k]") {
  CHECK(anime4k_size("anime4k-fast") == render::Anime4kSize::Fast);
  CHECK(anime4k_size("anime4k-hq") == render::Anime4kSize::Quality);
  CHECK_FALSE(anime4k_size(""));
  CHECK_FALSE(anime4k_size("2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"));
  CHECK_FALSE(anime4k_size("Anime4K-fast"));  // the exact name in play.toml, not an approximation
  CHECK(model_label("anime4k-fast") == "Anime4K Fast");
  CHECK(model_label("anime4k-hq") == "Anime4K HQ");
}

TEST_CASE("Anime4K: it replaces SPAN when upscaling runs, in the source's mode", "[app][anime4k]") {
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

// The screen does not apply Anime4K to an HDR source: reduced to the working height, it would stay small.
TEST_CASE("Anime4K: an HDR source keeps its size", "[app][anime4k]") {
  const auto played = [](std::string_view model, bool hdr) {
    ChainSettings s;
    s.model = std::string(model);
    s.work_height = 720;
    return fit_upscaling(std::move(s), hdr);
  };
  for (const std::string_view model : kAnime4kModels) {
    const ChainSettings hdr = played(model, true);
    CHECK(chain_work_size(hdr, 3840, 2160) == WorkSize{3840, 2160});
    CHECK(chain_work_size(hdr, 1920, 1080) == WorkSize{1920, 1080});
    CHECK(chain_work_size(hdr, 7680, 4320) == WorkSize{3840, 2160});  // within 4K, as without upscaling
    CHECK_FALSE(anime4k_choice(hdr.model, span_runs(hdr, 2160), 2160, 2160));
    CHECK(chain_work_size(played(model, false), 3840, 2160) == WorkSize{1280, 720});
  }
  // SPAN does upscale an HDR source.
  CHECK(chain_work_size(played("", true), 3840, 2160) == WorkSize{1280, 720});
}

TEST_CASE("Anime4K: kept in play.toml", "[app][anime4k][settings]") {
  PlaySettings s;
  s.model = std::string(kAnime4kQuality);
  s.work_height = 540;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(back->model == kAnime4kQuality);
}

TEST_CASE("Anime4K: switching from SPAN to it reopens the chain without building anything",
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

TEST_CASE("Anime4K: without a network engine, its upscaling stays", "[app][anime4k][first_run]") {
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

TEST_CASE("Anime4K: outside Auto and the Economy preset as long as the bench has not spoken",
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
