// The content of the General > Application, General > On screen and Video > General tabs of the settings
// menu (settings_panel.cpp places them). The chain's tabs are in settings_chain_tabs.h, the HDR ones in
// settings_color_tabs.h, audio in settings_sound.h, subtitles in settings_subtitles.h, languages in
// settings_languages.h, export in settings_export.h.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_system.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/calibrated_chain.h"
#include "core/engines.h"

namespace kirari::app::play {

// General > Application: the interface language, the next episode, updates, the default player, the machine,
// the assistant and "Report a problem".
void application_page(PlaySettings& d, const SettingsChoices& choices, FontPicker& fonts, UpdateNote& updates,
                      SystemNote& system, std::vector<Input>& actions);
// General > Application > Advanced: the screenshot folder (screenshots, its input field). What goes through
// the Internet is in General > Online (settings_online.h).
void application_advanced(PlaySettings& d, FolderField& screenshots);
// General > Application > Advanced: "Reset all", and "Restore the settings from before the wizard" when
// the assistant kept a copy of them. True when one is chosen: the panel then reopens the video with these
// settings, without waiting for "Apply".
bool reset_section(PlaySettings& draft, const SettingsChoices& choices);
// What "Reset all" plays: every default but the interface language, with the chain the preset gives here.
PlaySettings reset_settings(const PlaySettings& current, const SettingsChoices& choices);
void statistics_page(PlaySettings& d);

// The machine the player passes to apply_preset when a video opens with d (player.cpp).
Machine panel_machine(const SettingsChoices& choices, const PlaySettings& d);
// A preset chosen in the list. Auto, with a profile it can follow: the settings the profile was measured
// with, as "Back to the calibrated profile" does; otherwise the choices as they are.
PlaySettings chosen_preset(PlaySettings d, Preset preset, const SettingsChoices& choices);
// The chain d's preset gives on this machine, this screen and this video (auto_config.h: apply_preset), the
// one a video opening would build.
PlaySettings with_preset_chain(PlaySettings d, const SettingsChoices& choices);
// A preset's name in the lists; Auto says what it follows: the calibration, or the machine's level.
std::string preset_text(const PlaySettings& d, Preset preset, const SettingsChoices& choices);
// The presets as the lines of an open list. True if one was chosen, its chain then in d.
bool preset_options(PlaySettings& d, const SettingsChoices& choices);
// The chain of this display's calibration, when Auto follows it with these settings: the comparison playback
// makes when a video opens (machine_playing), "Check the kernels" and the precision included.
std::optional<CalibratedChain> auto_follows(const SettingsChoices& choices, const PlaySettings& d);
// Why "Auto: sharper picture" and "Auto: smoother motion" change nothing on this machine (auto_plays_source);
// empty: they do.
std::string_view auto_stages_unavailable(const SettingsChoices& choices, const PlaySettings& d);

// Video > General: the preset, the calibration (its box, drawn by calibration), the HDR output, the engine
// and the card (engine_draft: settings_engines.h). Returns what calibration returns.
bool video_general_page(PlaySettings& d, const SettingsChoices& choices, std::vector<Input>& actions,
                        std::optional<core::EngineId>& engine_draft,
                        const std::function<bool()>& calibration);
// Video > General > Advanced: the final composition (filter, debanding), below stacked underneath (the
// calibration trials), and the OLED box next to it. Returns what below returns.
bool display_section(PlaySettings& d, const SettingsChoices& choices, const std::function<bool()>& below);

}  // namespace kirari::app::play
