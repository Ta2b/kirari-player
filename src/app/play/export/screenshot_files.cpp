// Where a screenshot goes (screenshot_files.h).
#include "app/play/export/screenshot_files.h"

#include <algorithm>
#include <format>
#include <optional>
#include <system_error>

#include "app/play/session/episode_name.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// Windows opens a device for these names, whatever the extension and the case ("aux.png", "Nul").
bool windows_reserved(std::string_view name) {
  const std::string_view base = core::trim(name.substr(0, name.find('.')));
  for (const std::string_view device : {"CON", "PRN", "AUX", "NUL"})
    if (core::iequal(base, device)) return true;
  if (base.size() != 4 || base[3] < '1' || base[3] > '9') return false;
  return core::iequal(base.substr(0, 3), "COM") || core::iequal(base.substr(0, 3), "LPT");
}

}  // namespace

std::string utf8_prefix(std::string_view text, std::size_t max_bytes) {
  if (text.size() <= max_bytes) return std::string(text);
  std::size_t cut = max_bytes;
  while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
  return std::string(text.substr(0, cut));
}

std::string file_name_safe(std::string_view name) {
  std::string out;
  for (const char c : name) {
    const bool control = static_cast<unsigned char>(c) < 0x20;
    out.push_back(control || std::string_view(R"(<>:"/\|?*)").find(c) != std::string_view::npos ? '_' : c);
  }
  out = utf8_prefix(out, kNameStemBytes);
  while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
  while (!out.empty() && out.front() == ' ') out.erase(out.begin());
  if (out.empty()) return "Kirari";
  return windows_reserved(out) ? "_" + out : out;
}

std::string screenshot_clock(std::int64_t position_us) {
  const std::int64_t ms = std::max<std::int64_t>(position_us, 0) / 1000;
  const std::int64_t seconds = ms / 1000;
  if (seconds >= 3600)
    return std::format("{}-{:02}-{:02}.{:03}", seconds / 3600, (seconds / 60) % 60, seconds % 60, ms % 1000);
  return std::format("{:02}-{:02}.{:03}", seconds / 60, seconds % 60, ms % 1000);
}

std::filesystem::path screenshot_path(const std::filesystem::path& folder, const std::filesystem::path& video,
                                      std::int64_t position_us,
                                      const std::function<bool(const std::filesystem::path&)>& taken) {
  const std::optional<EpisodeName> name = file_episode_name(video);
  const std::string series = name ? name->title : core::to_utf8(video.parent_path().filename());
  const std::filesystem::path dir = folder / core::path_from_utf8(file_name_safe(series));
  const std::string stem =
      std::format("{} {}", file_name_safe(core::to_utf8(video.stem())), screenshot_clock(position_us));
  std::filesystem::path file = dir / core::path_from_utf8(stem + ".png");
  std::error_code error;
  const auto used = [&](const std::filesystem::path& path) {
    return std::filesystem::exists(path, error) || (taken && taken(path));
  };
  for (int copy = 2; used(file) && copy < 1000; ++copy)
    file = dir / core::path_from_utf8(std::format("{} ({}).png", stem, copy));
  // Past "(999)", no name rather than replacing a screenshot already taken.
  return used(file) ? std::filesystem::path() : file;
}

}  // namespace kirari::app::play
