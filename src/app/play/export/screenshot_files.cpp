// Où va une capture d'écran (screenshot_files.h).
#include "app/play/export/screenshot_files.h"

#include <algorithm>
#include <format>
#include <optional>
#include <system_error>

#include "app/play/session/episode_name.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

std::string file_name_safe(std::string_view name) {
  std::string out;
  for (const char c : name) {
    const bool control = static_cast<unsigned char>(c) < 0x20;
    out.push_back(control || std::string_view(R"(<>:"/\|?*)").find(c) != std::string_view::npos ? '_' : c);
  }
  while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
  while (!out.empty() && out.front() == ' ') out.erase(out.begin());
  return out.empty() ? std::string("Kirari") : out;
}

std::string screenshot_clock(std::int64_t position_us) {
  const std::int64_t ms = std::max<std::int64_t>(position_us, 0) / 1000;
  const std::int64_t seconds = ms / 1000;
  if (seconds >= 3600)
    return std::format("{}-{:02}-{:02}.{:03}", seconds / 3600, (seconds / 60) % 60, seconds % 60, ms % 1000);
  return std::format("{:02}-{:02}.{:03}", seconds / 60, seconds % 60, ms % 1000);
}

std::filesystem::path screenshot_path(const std::filesystem::path& pictures,
                                      const std::filesystem::path& video, std::int64_t position_us) {
  const std::optional<EpisodeName> name = file_episode_name(video);
  const std::string series = name ? name->title : core::to_utf8(video.parent_path().filename());
  const std::filesystem::path dir = pictures / "Kirari" / core::path_from_utf8(file_name_safe(series));
  const std::string stem =
      std::format("{} {}", file_name_safe(core::to_utf8(video.stem())), screenshot_clock(position_us));
  std::filesystem::path file = dir / core::path_from_utf8(stem + ".png");
  std::error_code error;
  for (int copy = 2; std::filesystem::exists(file, error) && copy < 1000; ++copy)
    file = dir / core::path_from_utf8(std::format("{} ({}).png", stem, copy));
  return file;
}

}  // namespace kirari::app::play
