// The upscaling engine the menu reads from a play.toml model, and the model it derives from it.
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/card_advice.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

TEST_CASE("upscaling: each catalog model has its engine and its variant", "[app][menu]") {
  CHECK(upscale_engine(kAnime4kFast) == UpscaleEngine::Anime4k);
  CHECK(upscale_engine(kAnime4kQuality) == UpscaleEngine::Anime4k);
  CHECK(upscale_engine(kLightestSpanModel) == UpscaleEngine::ArtCnn);
  CHECK(upscale_engine(kLightSpanModel) == UpscaleEngine::ArtCnn);
  for (std::size_t i = 0; i < 4; ++i)
    CHECK(upscale_engine(kSpanCatalogue.at(i)) == UpscaleEngine::AnimeJaNai);
  CHECK_FALSE(upscale_engine("a_trial.onnx"));

  CHECK(upscale_engine_model(UpscaleEngine::Anime4k, 1, false) == kAnime4kQuality);
  CHECK(upscale_engine_model(UpscaleEngine::ArtCnn, 0, true) == kLightestSpanModel);
  CHECK(upscale_engine_model(UpscaleEngine::AnimeJaNai, 0, false) == kSpanCatalogue[1]);
  CHECK(upscale_engine_model(UpscaleEngine::AnimeJaNai, 1, true) == kSpanCatalogue[2]);
  CHECK(is_sharp(upscale_engine_model(UpscaleEngine::AnimeJaNai, 0, true)));
}

TEST_CASE("upscaling: a play.toml from before the engines keeps its model", "[app][menu][settings]") {
  // The levels only wrote `upscale` and `model`: the same file reads back, on the right engine.
  const auto read =
      parse_settings("version = 2\n[upscaling]\nenabled = true\nmodel = \"2x_ArtCNN_C4F16_rgb_fp16.onnx\"\n");
  REQUIRE(read);
  CHECK(read->upscale);
  CHECK(upscale_engine(read->model) == UpscaleEngine::ArtCnn);
}

TEST_CASE("upscaling: without matrix units, ArtCNN chosen in the list is the light variant (E36-05)",
          "[app][menu]") {
  SettingsChoices choices;
  choices.default_model = std::string(kSpanCatalogue[1]);
  choices.models = {std::string(kSpanCatalogue[1]), std::string(kLightestSpanModel),
                    std::string(kLightSpanModel)};
  choices.slow_networks = true;
  CHECK(upscale_engine_pick(UpscaleEngine::ArtCnn, choices, false) == kLightestSpanModel);
  choices.slow_networks = false;  // with them, its recommended Standard variant
  CHECK(upscale_engine_pick(UpscaleEngine::ArtCnn, choices, false) == kLightSpanModel);
}

// The list marks what its tooltip advises: at the Economy level, "Recommended: upscaling off".
TEST_CASE("upscaling: at the Economy level, the list recommends Off and no engine", "[app][menu]") {
  SettingsChoices choices;
  choices.default_model = std::string(kSpanCatalogue[1]);
  const auto marked = [&](std::optional<UpscaleEngine> engine, bool exporting = false) {
    return upscale_engine_text(engine, choices, exporting).contains("(recommended)");
  };
  for (const bool slow : {true, false}) {
    CAPTURE(slow);
    choices.slow_networks = slow;
    const UpscaleEngine best = slow ? UpscaleEngine::ArtCnn : UpscaleEngine::AnimeJaNai;
    choices.machine_tier = static_cast<int>(Tier::Economy);
    CHECK(marked(std::nullopt));
    CHECK_FALSE(marked(best));
    CHECK(marked(best, true));  // an export does not have to keep up with playback
    CHECK_FALSE(marked(std::nullopt, true));
    choices.machine_tier = static_cast<int>(Tier::Fast);
    CHECK_FALSE(marked(std::nullopt));
    CHECK(marked(best));
  }
}

// A small card whose calibration holds the upscaling was still told to leave it off.
TEST_CASE("upscaling: a calibration decides what the menu recommends, over the card's level", "[app][menu]") {
  SettingsChoices choices;
  choices.default_model = std::string(kSpanCatalogue[1]);
  choices.machine_tier = static_cast<int>(Tier::Economy);
  choices.slow_networks = true;
  const auto measure = [&](ChainCandidate held, std::vector<CandidateTrial> tried, std::string_view model) {
    choices.profile = MachineCalibration{.chosen = held,
                                         .tried = std::move(tried),
                                         .models = {.span = std::string(model)},
                                         .engine = "vulkan"};
  };
  const auto marked = [&](std::optional<UpscaleEngine> engine, bool exporting = false) {
    return upscale_engine_text(engine, choices, exporting).contains("(recommended)");
  };
  const ChainCandidate both{.span = true, .rife = true, .height = 540};
  const ChainCandidate span{.span = true, .rife = false, .height = 720};
  const ChainCandidate rife{.span = false, .rife = true};
  const ChainCandidate neither{.span = false, .rife = false};

  // SPAN held, RIFE did not: the engine and the height measured.
  measure(span, {{.chain = both}, {.chain = span, .holds = true}}, kSpanCatalogue[1]);
  CHECK(marked(UpscaleEngine::AnimeJaNai));
  CHECK_FALSE(marked(UpscaleEngine::ArtCnn));
  CHECK_FALSE(marked(std::nullopt));
  CHECK(advice_line(choices, Advised::Model) ==
        "Recommended: " + model_label(std::string(kSpanCatalogue[1])) + " (measured on this PC).");
  CHECK(advice_line(choices, Advised::WorkHeight) == "Recommended: 720p (measured on this PC).");
  CHECK(advice_line(choices, Advised::InterpolationLevel) ==
        "Recommended: interpolation off (measured on this PC).");

  // Only the interpolation measured: the level still answers for the upscaling.
  measure(rife, {{.chain = rife, .holds = true}}, {});
  CHECK(marked(std::nullopt));
  CHECK(advice_line(choices, Advised::Model) == "Recommended: upscaling off (level Economy of this card).");
  CHECK(advice_line(choices, Advised::InterpolationLevel) ==
        "Recommended: RIFE 4.22 lite (measured on this PC).");

  // A stronger card on which nothing held: Auto plays the source, the menu says so.
  choices.machine_tier = static_cast<int>(Tier::Quality);
  measure(neither, {{.chain = both}, {.chain = span}}, {});
  CHECK(marked(std::nullopt));
  CHECK_FALSE(marked(UpscaleEngine::ArtCnn));
  CHECK(marked(UpscaleEngine::ArtCnn, true));  // an export does not have to keep up with playback

  // The profile of another card is not followed, nor advised.
  measure(span, {{.chain = span, .holds = true}}, kSpanCatalogue[1]);
  choices.profile->gpu = "another card";
  choices.calibration_host.gpu = "this card";
  CHECK_FALSE(card_advice(choices).measured);
}

TEST_CASE("upscaling: the ArtCNN variant recommended is the one the list sets", "[app][menu]") {
  SettingsChoices choices;
  choices.default_model = std::string(kSpanCatalogue[1]);
  choices.models = {std::string(kLightestSpanModel), std::string(kLightSpanModel)};
  for (const bool slow : {true, false}) {
    CAPTURE(slow);
    choices.slow_networks = slow;
    const auto recommended = [&](int variant) {
      return upscale_variant_text(UpscaleEngine::ArtCnn, variant, choices).contains("Recommended");
    };
    CHECK(recommended(0) == slow);
    CHECK(recommended(1) == !slow);
    CHECK(upscale_engine_pick(UpscaleEngine::ArtCnn, choices, false) ==
          upscale_engine_model(UpscaleEngine::ArtCnn, recommended(0) ? 0 : 1, false));
  }
}

}  // namespace kirari::app::play
