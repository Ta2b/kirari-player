// The engines in the settings menu (Video > General and its Advanced): the SPAN and RIFE engine among those
// shipped (engine_switch.h), the assistant reopened without restarting the player, the built engines.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/ui/menu/settings_panel.h"
#include "core/engines.h"

namespace kirari::app::play {

// The path as Explorer gives it ("Copy as path" adds quotes): whitespace and double quotes on either side
// removed.
std::string clean_folder_text(std::string_view typed);
// A folder field and its "Default" button (empty): the input is taken once finished, if the path is complete,
// exists (or its parent) and is writable, which the disk says a few frames later; otherwise folder.problem
// says so under the field. id tells apart the fields of the same screen.
void folder_field(const char* id, std::string& value, FolderField& folder);
// Takes the input once the disk has answered, or says why not: folder_field in the menu, the panel for a
// question left behind by a page or a menu that is gone (SettingsPanel::folder_answer).
void take_folder(std::string& value, FolderField& folder);

// Video > General, the Engine box: the network engine (draft: chosen and not yet applied, nothing: the one in
// service; the panel's footer pushes UseEngine on "Apply") and the playback card (gpu).
void engine_section(const SettingsChoices& choices, std::optional<core::EngineId>& draft, std::string& gpu);
// Video > General > Advanced: "Check kernels" (kernel_check): under CUDA, the verdict against Vulkan; under
// Vulkan, the layer check and the end-to-end gate (gpu::BackendInit::kernel_check). The precision under
// Vulkan is in Upscaling > Advanced (vulkan_precision). Then "Raise the card's clock in motion", on a card
// that can be asked for it.
void engines_advanced(const SettingsChoices& choices, bool& kernel_check, bool& card_clock);

// At the top of Video > General: the stages the chain plays without (SPAN, interpolation refused or
// cancelled, notch brought back to Balanced), interpolation cut for lack of card power (motion_cut.h) and
// "Retry", which pushes RetryStages. Nothing when the requested chain is running.
void stages_note(const SettingsChoices& choices, std::vector<Input>& actions);

}  // namespace kirari::app::play
