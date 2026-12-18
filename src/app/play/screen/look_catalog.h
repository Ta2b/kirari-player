// The LUTs of the anime HDR grade: read from the user's "luts" folder, otherwise from the one shipped with
// the player, then composed according to the contrast and highlight sliders (docs/luts.md).
#pragma once

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/settings/settings.h"
#include "core/types.h"
#include "render/cube_lut.h"

namespace kirari::app::play {

// The folder of LUTs shipped with the player (luts/ next to its models), read after the user's.
std::filesystem::path shipped_luts_dir();

// The LUT of a file from the user's folder, otherwise from the shipped one. Named refusal if the file is
// missing or does not read.
std::expected<render::CubeLut, Refusal> load_look(const std::string& key,
                                                  const std::filesystem::path& luts_dir);

// The stack's files in slot order and their intensity: the anime HDR look alone (the look_contrast and
// look_highlight sliders). The look and look_layers keys of a play.toml from before 0.9 are ignored.
std::vector<LookLayer> look_slots(const PlaySettings& s);
// The anime HDR look: the base LUT, 3/7 of 7 × (1 + contrast/100) contrast LUTs, 1.5 × (1 + highlights/100)
// highlight LUTs, "skin fix", then the remaining 4/7 of the contrast; a fractional part is the last LUT at
// partial intensity. At 0 and 0: the default stack, 11 LUTs; with the sliders at 100: 19. There are always 19
// slots (render::kLookSlots), the extra ones at intensity 0: moving a slider does not rebuild the hook. The
// look's shader walks them one by one.
inline constexpr std::string_view kAnimeLookBase = "HDR grading base ver.9.0 33 point.cube";
inline constexpr std::string_view kAnimeLookContrast = "HDR-contrast-Enhancement-L.cube";
inline constexpr std::string_view kAnimeLookHighlight = "Highlight-Enhancement-L.cube";
inline constexpr std::string_view kAnimeLookSkin = "skin fix.cube";
inline constexpr std::size_t kAnimeContrastSlotsBefore = 6;  // 3/7 of 14
inline constexpr std::size_t kAnimeHighlightSlots = 3;       // 1,5 × 2
inline constexpr std::size_t kAnimeContrastSlotsAfter = 8;   // 4/7 of 14
static_assert(2 + kAnimeContrastSlotsBefore + kAnimeHighlightSlots + kAnimeContrastSlotsAfter <=
              render::kLookSlots);
std::vector<LookLayer> anime_look_layers(int contrast, int highlight);

// True if the two settings have the same stack of files (intensities do not count).
bool same_look_files(const PlaySettings& a, const PlaySettings& b);

}  // namespace kirari::app::play
