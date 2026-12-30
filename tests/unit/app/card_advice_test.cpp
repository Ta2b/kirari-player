// The menu's recommendations: what the Auto preset plays here, a calibration included; the lists and their
// tooltips say the same.
#include "app/play/ui/menu/card_advice.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/factor.h"
#include "chain/plan/gpu_tier.h"
#include "chain/plan/model_choice.h"
#include "panel_rig.h"

namespace kirari::app::play {
namespace {

constexpr ChainCandidate kBoth{.span = true, .rife = true, .height = 540};
constexpr ChainCandidate kSpanAlone{.span = true, .rife = false, .height = 720};
constexpr ChainCandidate kRifeAlone{.span = false, .rife = true};
constexpr ChainCandidate kNeither{.span = false, .rife = false};

SettingsChoices card(Tier tier, bool matrices = true) {
  SettingsChoices choices;
  choices.machine_tier = static_cast<int>(tier);
  choices.slow_networks = !matrices;
  choices.default_model = std::string(kDefaultSpanModel);
  choices.default_rife_model = kRife422LiteFile;
  choices.models = {std::string(kDefaultSpanModel), std::string(kLightestSpanModel)};
  choices.rife_models = {std::string(kRife422LiteFile), std::string(kRife425File)};
  choices.rife_available = true;
  choices.source_width = kTypicalSource.width;
  choices.source_height = kTypicalSource.height;
  choices.source_fps = kTypicalSource.fps;
  choices.display_height = 1440;
  choices.display_width = 2560;
  choices.display_hz = 144.0;
  return choices;
}

// The trials played before the one kept, that one last.
MachineCalibration measured(const std::vector<ChainCandidate>& tried, bool holds = true) {
  MachineCalibration profile{.chosen = holds ? tried.back() : kNeither, .engine = "vulkan"};
  for (const ChainCandidate& chain : tried)
    profile.tried.push_back({.chain = chain, .holds = holds && &chain == &tried.back()});
  return profile;
}

std::string advice(const PlaySettings& d, const SettingsChoices& choices, Advised what,
                   bool exporting = false) {
  return advice_line(card_advice(d, choices, exporting), what);
}

// The line of the upscaling list marked as recommended.
std::string marked(const PlaySettings& d, const SettingsChoices& choices, bool exporting = false) {
  const CardAdvice card = card_advice(d, choices, exporting);
  std::string found;
  for (const std::optional<UpscaleEngine> engine :
       {std::optional<UpscaleEngine>(), std::optional(UpscaleEngine::Anime4k),
        std::optional(UpscaleEngine::ArtCnn), std::optional(UpscaleEngine::AnimeJaNai)}) {
    const std::string text = upscale_engine_text(engine, choices, card);
    if (text.contains("(recommended)")) found += text;
  }
  return found;
}

}  // namespace

TEST_CASE("Advice: without a calibration, the chain of the card's level", "[app][menu][advice]") {
  const PlaySettings d;
  CHECK(marked(d, card(Tier::Economy)) == "Off (recommended)");
  CHECK(advice(d, card(Tier::Economy), Advised::Model) ==
        "Recommended: upscaling off (level Economy of this card).");
  CHECK(advice(d, card(Tier::Economy), Advised::InterpolationLevel) ==
        "Recommended: interpolation off (level Economy of this card).");
  CHECK(marked(d, card(Tier::Fast)) == "AnimeJaNai (recommended)");
  CHECK(marked(d, card(Tier::Fast, false)) == "ArtCNN (recommended)");
  CHECK(advice(d, card(Tier::Fast, false), Advised::Model) ==
        "Recommended: " + model_label(std::string(kLightestSpanModel)) + " (level Fast of this card).");
  CHECK(advice(d, card(Tier::Quality), Advised::WorkHeight) ==
        "Recommended: the source, up to 1080p (level Quality of this card).");
  CHECK(advice(d, card(Tier::Quality), Advised::InterpolationLevel) ==
        "Recommended: RIFE 4.25 (level Quality of this card).");
  CHECK(advice(d, card(Tier::Normal), Advised::InterpolationLevel) ==
        "Recommended: RIFE 4.22 lite (level Normal of this card).");
}

// A small card whose calibration holds the upscaling was still told to leave it off.
TEST_CASE("Advice: a calibration answers for the stages it measured", "[app][menu][advice]") {
  const PlaySettings d;
  SettingsChoices choices = card(Tier::Economy);
  choices.profile = measured({kBoth, kSpanAlone});
  CHECK(marked(d, choices) == "AnimeJaNai (recommended)");
  CHECK(advice(d, choices, Advised::Model) == "Recommended: the default model (measured on this PC).");
  CHECK(advice(d, choices, Advised::WorkHeight) == "Recommended: 720p (measured on this PC).");
  CHECK(advice(d, choices, Advised::InterpolationLevel) ==
        "Recommended: interpolation off (measured on this PC).");
  // Under Custom, what "Auto" chosen again would play.
  PlaySettings custom;
  custom.preset = Preset::Custom;
  custom.kernel_check = false;
  CHECK(advice(custom, choices, Advised::WorkHeight) == "Recommended: 720p (measured on this PC).");
  // A stronger card on which nothing held.
  choices = card(Tier::Quality);
  choices.profile = measured({kBoth, kSpanAlone, kRifeAlone}, false);
  CHECK(marked(d, choices) == "Off (recommended)");
}

// The profile was measured with other choices: Auto plays the estimate, and the advice with it.
TEST_CASE("Advice: a profile Auto does not follow is not advised", "[app][menu][advice]") {
  SettingsChoices choices = card(Tier::Normal);
  choices.profile = measured({kBoth, kRifeAlone});
  CHECK(marked({}, choices) == "Off (recommended)");
  PlaySettings still;
  still.auto_smoother = false;  // the upscaling alone was never measured
  CHECK(with_preset_chain(still, choices).upscale);
  CHECK(marked(still, choices) == "AnimeJaNai (recommended)");
  CHECK(advice(still, choices, Advised::Model) ==
        "Recommended: the default model (level Normal of this card).");

  choices = card(Tier::Economy);
  choices.profile = measured({kBoth, kSpanAlone});
  PlaySettings precise;
  precise.fast_precision = false;
  CHECK(marked(precise, choices) == "Off (recommended)");
  choices.calibration_host.gpu = "this card";
  choices.profile->gpu = "another card";
  CHECK(marked({}, choices) == "Off (recommended)");
}

// "480p (level Quality of this card)", where Quality plays the source, "interpolation off (level Ultra of
// this card)" on a 30 Hz screen: the value was right, its reason was not.
TEST_CASE("Advice: the reason given is the one that decided", "[app][menu][advice]") {
  constexpr ChainCandidate kSpan480{.span = true, .rife = false, .height = 480};
  // The upscaling measured alone, then "Auto: smoother motion" ticked: the calibration still bounds it.
  SettingsChoices choices = card(Tier::Quality);
  choices.profile = measured({kSpan480});
  CHECK(advice({}, choices, Advised::WorkHeight) == "Recommended: 480p (measured on this PC).");
  CHECK(advice({}, choices, Advised::InterpolationLevel) ==
        "Recommended: RIFE 4.25 (level Quality of this card).");
  choices.profile = measured({kSpan480}, false);
  CHECK(advice({}, choices, Advised::Model) == "Recommended: upscaling off (measured on this PC).");
  choices.profile = measured({kRifeAlone}, false);
  CHECK(advice({}, choices, Advised::InterpolationLevel) ==
        "Recommended: interpolation off (measured on this PC).");
  // Above the bound of the calibration, the level's own height.
  choices = card(Tier::Normal);
  choices.profile = measured({ChainCandidate{.span = true, .rife = false, .height = 1080}});
  CHECK(advice({}, choices, Advised::WorkHeight) == "Recommended: 720p (level Normal of this card).");
  // Economy raised by the upscaling measured alone: RIFE is neither the level's nor measured.
  choices = card(Tier::Economy);
  choices.profile = measured({kSpan480});
  CHECK(advice({}, choices, Advised::InterpolationLevel) == "Recommended: RIFE 4.22 lite");

  // The same card: the model comes from neither, the calibration measured another.
  choices.profile->models.span = std::string(kQualitySpanModel);
  CHECK(advice({}, choices, Advised::Model) == "Recommended: the default model");
  // What "kirari bench" found above the level.
  choices = card(Tier::Normal);
  choices.explored_work_height = 1080;
  choices.explored_rife_model = kRife425File;
  CHECK(advice({}, choices, Advised::WorkHeight) == "Recommended: the source, up to 1080p");
  CHECK(advice({}, choices, Advised::InterpolationLevel) == "Recommended: RIFE 4.25");

  // The screen decides, calibrated or not; an export does not depend on it.
  choices = card(Tier::Ultra);
  choices.display_hz = 30.0;
  const std::string unseen = "Recommended: interpolation off (this display shows no frame in between).";
  CHECK(advice({}, choices, Advised::InterpolationLevel) == unseen);
  choices.profile = measured({kSpanAlone});
  CHECK(advice({}, choices, Advised::InterpolationLevel) == unseen);
  CHECK(advice({}, choices, Advised::InterpolationLevel, true) ==
        "Recommended: RIFE 4.25 (level Ultra of this card).");
}

TEST_CASE("Advice: a stage left out of Auto is advised as if it were ticked", "[app][menu][advice]") {
  PlaySettings neither;
  neither.auto_sharper = false;
  neither.auto_smoother = false;
  CHECK_FALSE(with_preset_chain(neither, card(Tier::Normal)).upscale);
  CHECK(marked(neither, card(Tier::Normal)) == "AnimeJaNai (recommended)");
  CHECK(advice(neither, card(Tier::Normal), Advised::WorkHeight) ==
        "Recommended: 720p (level Normal of this card).");
  CHECK(advice(neither, card(Tier::Normal), Advised::InterpolationLevel) ==
        "Recommended: RIFE 4.22 lite (level Normal of this card).");
}

namespace {

bool interpolating(const PlaySettings& chain) {
  return factor_of(chain).num > factor_of(chain).den;
}

// The reasons against what they claim: bare is the chain of the card's level, without the calibration.
void check_reasons(const CardAdvice& card, const SettingsChoices& choices, const PlaySettings& bare) {
  const bool as_level[kAdvisedCount] = {
      card.upscales == bare.upscale && (!card.upscales || card.model == bare.model),
      card.upscales == bare.upscale && (!card.upscales || card.work_height == bare.work_height),
      card.interpolates == interpolating(bare) && (!card.interpolates || card.rife_model == bare.rife_model)};
  for (std::size_t i = 0; i < kAdvisedCount; ++i) {
    CAPTURE(i);
    const bool motion = i == static_cast<std::size_t>(Advised::InterpolationLevel);
    switch (card.reasons.at(i)) {
      case AdviceReason::Unstated:
        CHECK_FALSE(as_level[i]);
        break;
      case AdviceReason::CardLevel:
        CHECK(as_level[i]);
        break;
      case AdviceReason::Measured: {
        REQUIRE(choices.profile.has_value());
        const ChainCandidate& held = choices.profile->chosen;
        CHECK(std::ranges::any_of(choices.profile->tried, [&](const auto& trial) {
          return motion ? trial.chain.rife : trial.chain.span;
        }));
        CHECK((motion ? card.interpolates == held.rife : card.upscales == held.span));
        if (i == static_cast<std::size_t>(Advised::WorkHeight) && card.upscales)
          CHECK(card.work_height == held.height);
        break;
      }
      case AdviceReason::Display:
        CHECK((motion && choices.display_hz == 30.0 && !card.interpolates));
        break;
    }
  }
}

}  // namespace

TEST_CASE("Advice: the chain Auto plays, whatever the machine, the profile and the settings",
          "[app][menu][advice]") {
  const std::vector<std::optional<MachineCalibration>> profiles{std::nullopt,
                                                                measured({kBoth}),
                                                                measured({kBoth, kSpanAlone}),
                                                                measured({kBoth, kRifeAlone}),
                                                                measured({kSpanAlone}),
                                                                measured({kRifeAlone}),
                                                                measured({kSpanAlone}, false),
                                                                measured({kRifeAlone}, false),
                                                                measured({kBoth, kRifeAlone}, false)};
  int compared = 0;
  for (const Tier tier : {Tier::Economy, Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra})
    for (const double hz : {30.0, 60.0, 144.0})
      for (const bool matrices : {true, false})
        for (std::size_t p = 0; p < profiles.size(); ++p)
          for (int bits = 0; bits < 16; ++bits) {
            SettingsChoices choices = card(tier, matrices);
            choices.display_hz = hz;
            choices.profile = profiles[p];
            PlaySettings d;
            d.auto_sharper = (bits & 1) == 0;
            d.auto_smoother = (bits & 2) == 0;
            d.natural_lines = (bits & 4) != 0;
            d.fast_precision = (bits & 8) == 0;
            CAPTURE(static_cast<int>(tier), hz, matrices, p, bits);
            const PlaySettings plays = with_preset_chain(d, choices);
            const CardAdvice card = card_advice(d, choices, false);
            SettingsChoices uncalibrated = choices;
            uncalibrated.profile.reset();
            if (d.auto_sharper && d.auto_smoother)
              check_reasons(card, choices, with_preset_chain(d, uncalibrated));
            if (d.auto_sharper) {
              CHECK(card.upscales == plays.upscale);
              if (plays.upscale) CHECK(card.model == plays.model);
              if (plays.upscale) CHECK(card.work_height == plays.work_height);
              ++compared;
            }
            if (d.auto_smoother) {
              CHECK(card.interpolates == interpolating(plays));
              if (card.interpolates) CHECK(card.rife_model == plays.rife_model);
              ++compared;
            }
          }
  CHECK(compared == 5 * 3 * 2 * 9 * 16);
}

// An export does not have to keep up with playback: neither the level, the matrix units, the screen nor the
// calibration turn anything off.
TEST_CASE("Advice: the Export page recommends without the limits of playback", "[app][menu][advice]") {
  SettingsChoices choices = card(Tier::Normal, false);
  choices.display_hz = 30.0;
  choices.profile = measured({kBoth, kSpanAlone, kRifeAlone}, false);
  CHECK(marked({}, choices) == "Off (recommended)");
  CHECK(marked({}, choices, true) == "AnimeJaNai (recommended)");
  CHECK(advice({}, choices, Advised::Model, true) ==
        "Recommended: the default model (level Normal of this card).");
  CHECK(advice({}, choices, Advised::InterpolationLevel, true) ==
        "Recommended: RIFE 4.22 lite (level Normal of this card).");
  CHECK(marked({}, card(Tier::Economy), true) == "AnimeJaNai (recommended)");
  // Economy alone would leave the stage out: its name is no reason.
  CHECK(advice({}, card(Tier::Economy), Advised::Model, true) == "Recommended: the default model");

  // The real page.
  choices.source_file = "/no-such-folder/episode.mkv";
  choices.source_rate = {24000, 1001};
  PlaySettings playing;
  playing.preset = Preset::Custom;
  playing.upscale = true;
  playing.rife_factor = 2;
  test::PanelRig menu(playing, choices);
  menu.page(5, nullptr);
  menu.fold("Upscaling", 10);
  menu.fold("Interpolation", 10);
  CHECK(menu.text().contains("[ AnimeJaNai ] (recommended)"));
  CHECK_FALSE(menu.text().contains("[ Off ] (recommended)"));
}

// The list marked the default file, RIFE 4.22 lite, where its tooltip advised RIFE 4.25, or nothing at all.
TEST_CASE("Advice: the interpolation list marks what its tooltip advises", "[app][menu][advice]") {
  SettingsChoices choices = card(Tier::Quality);
  PlaySettings playing;
  playing.preset = Preset::Custom;
  playing.rife_model = kRife425File;
  playing.rife_factor = 2;
  const auto shown = [&] {
    test::PanelRig menu(playing, choices);
    menu.page(1, "Interpolation");
    return menu.text();
  };
  CHECK(shown().contains("[ 4.25 ] (recommended)"));
  choices.machine_tier = static_cast<int>(Tier::Economy);
  CHECK_FALSE(shown().contains("[ 4.25 ] (recommended)"));
  playing.rife_factor = 0;
  playing.rife_auto = false;
  CHECK(shown().contains("[ Off ] (recommended)"));
  choices.profile = measured({kBoth});  // RIFE holds, whatever the level says
  CHECK_FALSE(shown().contains("[ Off ] (recommended)"));
}

}  // namespace kirari::app::play
