// Where a screenshot goes (screenshot_files.h).
#include "app/play/export/screenshot_files.h"

#include <algorithm>
#include <format>
#include <optional>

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

std::string file_name_safe(std::string_view name, std::size_t max_bytes) {
  std::string out;
  for (const char c : name) {
    const bool control = static_cast<unsigned char>(c) < 0x20;
    out.push_back(control || std::string_view(R"(<>:"/\|?*)").find(c) != std::string_view::npos ? '_' : c);
  }
  out = utf8_prefix(out, max_bytes);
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
                                      std::int64_t position_us, std::size_t max_path) {
  const std::optional<EpisodeName> name = file_episode_name(video);
  const std::string series = name ? name->title : core::to_utf8(video.parent_path().filename());
  const std::string stem = core::to_utf8(video.stem());
  const std::string instant = std::format(" {}.png", screenshot_clock(position_us));
  const auto path = [&](std::size_t series_bytes, std::size_t stem_bytes) {
    return folder / core::path_from_utf8(file_name_safe(series, series_bytes)) /
           core::path_from_utf8(file_name_safe(stem, stem_bytes) + instant);
  };
  constexpr std::size_t kCopy = 6;  // " (999)", which free_screenshot_path may add
  constexpr std::size_t kShortSeries = 40;
  const auto too_long = [&](const std::filesystem::path& file) {
    return max_path > kCopy && file.native().size() > max_path - kCopy;
  };
  std::filesystem::path file = path(kNameStemBytes, kNameStemBytes);
  if (!too_long(file)) return file;
  // Byte by byte: the system counts in its own characters. A folder too long by itself keeps its path, which
  // the write refuses with its reason.
  std::size_t stem_bytes = std::min(stem.size(), kNameStemBytes);
  file = path(kShortSeries, stem_bytes);
  while (too_long(file) && stem_bytes > 1) file = path(kShortSeries, --stem_bytes);
  return file;
}

std::filesystem::path free_screenshot_path(const std::filesystem::path& wanted,
                                           const std::function<bool(const std::filesystem::path&)>& taken) {
  if (!taken(wanted)) return wanted;
  const std::string stem = core::to_utf8(wanted.stem());
  for (int copy = 2; copy < 1000; ++copy) {
    std::filesystem::path file =
        wanted.parent_path() / core::path_from_utf8(std::format("{} ({}).png", stem, copy));
    if (!taken(file)) return file;
  }
  return {};  // no name rather than replacing a screenshot already taken
}

}  // namespace kirari::app::play
