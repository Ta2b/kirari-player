// The home screen's "Resume" list (recent_list.h).
#include "app/play/ui/recent_list.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/episode_name.h"
#include "app/play/ui/controls.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kSpaces = " \t_.-";

// Removes a closed tag at the head or the tail; true if it was removed.
bool strip_tag(std::string_view& text) {
  for (const auto& [open, close] : {std::pair{'[', ']'}, std::pair{'(', ')'}}) {
    if (text.size() > 1 && text.front() == open) {
      const std::size_t end = text.find(close);
      if (end != std::string_view::npos) {
        text = core::trim(text.substr(end + 1), kSpaces);
        return true;
      }
    }
    if (text.size() > 1 && text.back() == close) {
      const std::size_t start = text.rfind(open);
      if (start != std::string_view::npos) {
        text = core::trim(text.substr(0, start), kSpaces);
        return true;
      }
    }
  }
  return false;
}

// The name without the tags around it, its separators changed into spaces; empty when it only has tags.
std::string without_tags(const std::string& stem) {
  std::string_view text = core::trim(stem, kSpaces);
  while (strip_tag(text)) {
  }
  std::string title(text);
  std::ranges::replace(title, '_', ' ');
  // Dots or hyphens in place of spaces (Show.Name.S01E02, show-name-s01e02); an isolated dot ("Vol. 2") or a
  // hyphen between two words ("Re - 68") stays.
  if (std::ranges::count(title, ' ') == 0) std::ranges::replace(title, '.', ' ');
  if (std::ranges::count(title, ' ') == 0) std::ranges::replace(title, '-', ' ');
  // The season and the episode in capitals (s04e18 → S04E18), readable at a glance.
  for (std::size_t i = 0; i + 3 < title.size(); ++i) {
    const auto digit = [&](std::size_t k) {
      return k < title.size() && std::isdigit(static_cast<unsigned char>(title[k]));
    };
    const bool start = i == 0 || title[i - 1] == ' ';
    if (!start || (title[i] != 's' && title[i] != 'S') || !digit(i + 1)) continue;
    std::size_t e = i + 1;
    while (digit(e)) ++e;
    if (e + 1 < title.size() && (title[e] == 'e' || title[e] == 'E') && digit(e + 1)) {
      title[i] = 'S';
      title[e] = 'E';
    }
  }
  return title;
}

// "05", "12.5", "05B", "01-02" for a file of several episodes, "SP01" for a special.
std::string episode_text(const EpisodePlace& place) {
  std::string text = std::format("{}{:02}", place.season == 0 ? "SP" : "", place.episode);
  if (place.part > 0 && place.part <= 3) {
    text += static_cast<char>('A' + place.part - 1);  // thousandths too small for a half episode
  } else if (place.part > 0) {
    std::string decimals = std::format(".{:03}", place.part);
    while (decimals.ends_with('0')) decimals.pop_back();
    text += decimals;
  }
  if (place.last > place.episode) text += std::format("-{:02}", place.last);
  return text;
}

// Does title read as the episode at this place? The year aside, as "(2019)" at the end of a name is a tag,
// and the way its numbers were joined, as the title can write "2-05" as "S2 - 05".
bool reads_as(std::string_view title, std::string_view folder, const EpisodePlace& place) {
  std::optional<EpisodePlace> read = episode_place(title, folder);
  if (!read) return false;
  read->year = place.year;
  read->pair = place.pair;
  return *read == place;
}

}  // namespace

std::string recent_title(const std::filesystem::path& file) {
  std::string stem = core::to_utf8(file.stem());
  const std::string folder = naming_folder(file.parent_path());
  std::string title = without_tags(stem);
  const std::optional<EpisodePlace> place = episode_place(stem, folder);
  if (!place) return title.empty() ? stem : title;
  if (!title.empty() && reads_as(title, folder, *place)) return title;
  // The number, or the title itself, was in the brackets: "[Group] Show [05][1080p]", "[Group][Show][05]". It
  // is written back in the first form that reads as the file.
  const std::optional<EpisodeName> name = episode_name(stem, folder);
  const std::string number = episode_text(*place);
  for (const std::string& series : {title, name ? name->title : std::string()}) {
    if (series.empty()) continue;
    for (const std::string& season : {std::string(), std::format(" S{}", place->season)})
      if (std::string written = std::format("{}{} - {}", series, season, number);
          reads_as(written, folder, *place))
        return written;
  }
  return stem;
}

std::vector<RecentRow> recent_rows(const std::vector<RecentVideo>& videos) {
  std::vector<RecentRow> rows;
  rows.reserve(videos.size());
  for (const RecentVideo& video : videos) {
    RecentRow row{.file = video.file, .title = recent_title(video.file), .position_us = video.position_us};
    if (video.duration_us > 0) {
      const std::int64_t left = std::max<std::int64_t>(video.duration_us - video.position_us, 0);
      row.progress = std::clamp(static_cast<float>(video.position_us) / static_cast<float>(video.duration_us),
                                0.0F, 1.0F);
      row.remaining =
          i18n::tr_format("{} min left", std::max<std::int64_t>((left + 59'999'999) / 60'000'000, 1));
    } else {
      row.remaining = i18n::tr_format("Stopped at {}", format_clock(video.position_us, video.position_us));
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace kirari::app::play
