// The tooltips' recommendations according to the card: what this display's calibration found it holds, and
// without one the machine's tier (gpu_tier.h), ranked by power for kirari (docs/engines.md). A 4070 Ti and a
// 1080 Ti do not receive the same advice.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chain/plan/calibrated_chain.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

struct SettingsChoices;

struct CardAdvice {
  Tier tier = Tier::Normal;
  bool tensor_cores = false;   // an NVIDIA RTX: GMFSS and CUDA
  int display_height = 0;      // 0: unknown screen
  bool slow_networks = false;  // without matrix units: the Auto takes ArtCNN C4F16 (SettingsChoices)
  // The chain of the profile Auto follows with the choices it was measured with ("Back to the calibrated
  // profile"), whatever the current settings; nothing: the tier decides.
  std::optional<CalibratedChain> measured;

  bool upscales() const;  // for playback: an export does not have to keep up with it
  bool interpolates() const;
};
CardAdvice card_advice(const SettingsChoices& choices);

// The advised values, as the Auto preset sets them (auto_config.cpp).
std::string model_advice(const CardAdvice& card);        // the tier's model
std::string work_height_advice(const CardAdvice& card);  // the Auto's on this screen, or the source's
std::string interpolation_level_advice(const CardAdvice& card);
// The RIFE of the interpolation level advised, off or not.
std::string_view advised_rife_model(const CardAdvice& card);

// The recommendation sentence of an advised value for choices' card, the end of a tooltip (split_tip):
// "Recommended: {value} (level Fast of this card).", or measured on this PC.
enum class Advised : std::uint8_t { Model, WorkHeight, InterpolationLevel };
std::string advice_line(const SettingsChoices& choices, Advised what);

}  // namespace kirari::app::play
