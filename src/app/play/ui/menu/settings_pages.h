// The content of the General > Application, General > Statistics and Video > General tabs of the settings
// menu (settings_panel.cpp places them). The chain's tabs are in settings_chain_tabs.h, the HDR ones in
// settings_color_tabs.h, audio in settings_sound.h, languages in settings_languages.h, export in
// settings_export.h.
#pragma once

#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/settings_system.h"
#include "chain/plan/calibrated_chain.h"
#include "core/engines.h"

namespace kirari::app::play {

// General > Application: the interface language, the next episode, updates, the default player, the machine,
// the assistant and "Report a problem".
void application_page(PlaySettings& d, const SettingsChoices& choices, UpdateNote& updates,
                      SystemNote& system, std::vector<Input>& actions);
// General > Application > Advanced: the screenshot folder (screenshots, its input field). What goes through
// the Internet is in General > Online (settings_online.h).
void application_advanced(PlaySettings& d, FolderField& screenshots);
// General > Application > Advanced: "Reset all", and "Go back to the settings from before the assistant" when
// the assistant kept a copy of them. True when one is chosen: the panel then reopens the video with these
// settings, without waiting for "Apply".
bool reset_section(PlaySettings& draft, const SettingsChoices& choices);
// What "Reset all" plays: every default but the interface language, with the chain the preset gives here.
PlaySettings reset_settings(const PlaySettings& current, const SettingsChoices& choices);
void statistics_page(PlaySettings& d);

// The chain d's preset gives on this machine, this screen and this video (auto_config.h: apply_preset), the
// one a video opening would build.
PlaySettings with_preset_chain(PlaySettings d, const SettingsChoices& choices);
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
