// Upscaling at the top of the Video > Upscaling tab, arranged like interpolation: an engine list (Off,
// Anime4K, ArtCNN, AnimeJaNai), then the settings specific to the chosen engine, always at the same place:
// the variant (two buttons, from the lightest to the finest) and AnimeJaNai's lines. Nothing new in
// play.toml: engine and variant are read from `upscale` and `model`.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

enum class UpscaleEngine : std::uint8_t { Anime4k, ArtCnn, AnimeJaNai };

// A model's engine; nullopt: a model outside the catalogue (--model, a trial).
std::optional<UpscaleEngine> upscale_engine(std::string_view model);
// The model of an engine and a variant (0: the lightest), with or without Sharp1 when it has one.
std::string_view upscale_engine_model(UpscaleEngine engine, int variant, bool sharp);

// An engine's name in the list, or "Off" (nullopt), marked when it is the one recommended: the one the
// tooltip advises (model_advice), so "Off" at the Economy level. An export does not have to keep up with
// playback: its engine at every level.
std::string upscale_engine_text(std::optional<UpscaleEngine> engine, const SettingsChoices& choices,
                                bool exporting);
// The model the engine list sets when this engine is chosen (empty: none of its variants is installed).
std::string_view upscale_engine_pick(UpscaleEngine engine, const SettingsChoices& choices, bool sharp);
// A variant's line in the tooltip.
std::string upscale_variant_text(UpscaleEngine engine, int variant, const SettingsChoices& choices);

// The engine list and its tooltip; it turns upscaling on or off and sets the model.
void upscale_combo(PlaySettings& d, const SettingsChoices& choices);
// The current engine's variant: Fast or HQ, Light or Standard, Performance or Balanced.
void upscale_variant(PlaySettings& d, const SettingsChoices& choices);
// AnimeJaNai's lines (Sharp1); greyed for the other engines.
void lines_choice(PlaySettings& d, const SettingsChoices& choices);
// Is the model a Sharp1 variant of AnimeJaNai?
bool is_sharp(std::string_view model);
// Upscaling is running: on, with a model (nothing installed: Off).
bool upscale_on(const PlaySettings& d, const SettingsChoices& choices);

}  // namespace kirari::app::play
