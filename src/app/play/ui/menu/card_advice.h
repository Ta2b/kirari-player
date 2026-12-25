// What the tooltips and the lists of the Upscaling and Interpolation tabs recommend: the chain the Auto
// preset plays on this machine and this screen (auto_config.h: apply_preset), a calibration included. A 4070
// Ti and a 1080 Ti do not receive the same advice.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "app/play/settings/settings.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

struct SettingsChoices;

// What a recommendation answers for.
enum class Advised : std::uint8_t { Model, WorkHeight, InterpolationLevel };
inline constexpr std::size_t kAdvisedCount = 3;

// Why Auto plays the advised value; the tooltip only gives a reason that is true.
enum class AdviceReason : std::uint8_t {
  Unstated,   // none of the others alone: the level and the calibration both had a say
  CardLevel,  // what the card's level gives, without a calibration
  Measured,   // this display's calibration measured it
  Display,    // the display shows no frame in between
};

struct CardAdvice {
  Tier tier = Tier::Normal;
  bool upscales = false;
  std::string model;    // the SPAN advised; empty: the default model
  int work_height = 0;  // 0: the source as it is
  bool interpolates = false;
  std::string rife_model;
  std::array<AdviceReason, kAdvisedCount> reasons{};  // by Advised
};
// d: the settings as edited. Under Auto, what it plays with them; otherwise, what choosing Auto would play. A
// stage Auto was asked to leave out (auto_sharper, auto_smoother) is advised as if it were ticked. The video
// is a typical episode: the advice does not change with the one open. exporting: without the limits of
// playback, an export does not have to keep up with it.
CardAdvice card_advice(const PlaySettings& d, const SettingsChoices& choices, bool exporting);

std::string model_advice(const CardAdvice& card);
std::string work_height_advice(const CardAdvice& card);
std::string interpolation_level_advice(const CardAdvice& card);

// The recommendation sentence, the end of a tooltip (split_tip): "Recommended: {value} (level Fast of this
// card).", or its other reason.
std::string advice_line(const CardAdvice& card, Advised what);

}  // namespace kirari::app::play
