// The look's LUTs (interface in look_catalog.h): reading .cube files and the anime HDR look stack.
#include "app/play/screen/look_catalog.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <iterator>
#include <system_error>

#include <SDL3/SDL_filesystem.h>

#include "app/play/i18n/i18n.h"
#include "core/dir_entries.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

std::filesystem::path shipped_luts_dir() {
  // The LUTs shipped with the player: luts/ next to SDL_GetBasePath (Contents/Resources in Kirari.app), like
  // models/.
  const char* base = SDL_GetBasePath();
  // SDL's UTF-8 bytes read as UTF-8, without depending on Windows's code page.
  return base == nullptr ? std::filesystem::path() : core::path_from_utf8(base) / "luts";
}

std::expected<render::CubeLut, Refusal> load_look(const std::string& key,
                                                  const std::filesystem::path& luts_dir) {
  // A bare file name, in .cube: neither a separator nor Windows's "C:x.cube", which would point at a drive's
  // current folder.
  const std::filesystem::path name = core::path_from_utf8(key);
  const std::string extension = core::ascii_lower(core::to_utf8(name.extension()));
  if (key.empty() || key.find('/') != std::string::npos || key.find('\\') != std::string::npos ||
      key.find(':') != std::string::npos || name.filename() != name || extension != ".cube")
    return std::unexpected(Refusal{RefusalCode::FileUnreadable, "look : nom de fichier invalide"});
  std::filesystem::path path = luts_dir / name;
  std::ifstream file(path, std::ios::binary);
  if (!file) {  // not in the user's folder: the shipped one
    path = shipped_luts_dir() / name;
    file.open(path, std::ios::binary);
  }
  if (!file) return std::unexpected(Refusal{RefusalCode::FileUnreadable, "look : " + key + " introuvable"});
  // The size first: a huge file is not read whole only to be refused afterwards.
  std::error_code sized;
  if (const auto bytes = std::filesystem::file_size(path, sized); sized || bytes > render::kLutMaxBytes)
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "look : " + key + " trop grand"});
  const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto lut = render::parse_cube(text);
  if (!lut) {
    lut.error().detail = key + " : " + lut.error().detail;
    return std::unexpected(std::move(lut.error()));
  }
  // The black entries of an unused input gamut must not darken the edge of the useful area: this holds for
  // the shipped LUTs, which are known; the user's stays as they made it.
  const bool shipped = path.parent_path() == shipped_luts_dir();
  if (const std::size_t filled = shipped ? render::fill_unreachable(*lut) : 0; filled > 0)
    log_channel("app")->warn("look : {} : {} entrees inutilisees remplacees", key, filled);
  return lut;
}

std::vector<LookLayer> anime_look_layers(int contrast, int highlight) {
  // The default stack's order: base, 3/7 of the contrast, highlights, skin fix, 4/7 of the contrast. Each
  // group always has the number of slots of the sliders at 100, the unused ones at intensity 0 (skipped by
  // the shader): a slider only changes intensities, never the hook or its textures.
  const double c = 7.0 * (1.0 + std::clamp(contrast, -100, 100) / 100.0);
  const double h = 1.5 * (1.0 + std::clamp(highlight, -100, 100) / 100.0);
  std::vector<LookLayer> layers{LookLayer{std::string(kAnimeLookBase), 1.0}};
  const auto add = [&](std::string_view name, double units, std::size_t slots) {
    for (std::size_t i = 0; i < slots; ++i)
      layers.push_back(LookLayer{std::string(name), std::clamp(units - static_cast<double>(i), 0.0, 1.0)});
  };
  add(kAnimeLookContrast, c * 3.0 / 7.0, kAnimeContrastSlotsBefore);
  add(kAnimeLookHighlight, h, kAnimeHighlightSlots);
  layers.push_back(LookLayer{std::string(kAnimeLookSkin), 1.0});
  add(kAnimeLookContrast, c * 4.0 / 7.0, kAnimeContrastSlotsAfter);
  return layers;
}

std::vector<LookLayer> look_slots(const PlaySettings& s) {
  return anime_look_layers(s.look_contrast, s.look_highlight);
}

bool same_look_files(const PlaySettings& a, const PlaySettings& b) {
  const std::vector<LookLayer> first = look_slots(a);
  const std::vector<LookLayer> second = look_slots(b);
  return std::ranges::equal(first, second,
                            [](const LookLayer& x, const LookLayer& y) { return x.key == y.key; });
}

}  // namespace kirari::app::play
