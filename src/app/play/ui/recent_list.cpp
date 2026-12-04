// La liste « Reprendre » de l'accueil (recent_list.h).
#include "app/play/ui/recent_list.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <string_view>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kSpaces = " \t_.-";

std::string_view strip_separators(std::string_view text) {
  const std::size_t first = text.find_first_not_of(kSpaces);
  if (first == std::string_view::npos) return {};
  return text.substr(first, text.find_last_not_of(kSpaces) - first + 1);
}

// Retire une étiquette fermée en tête ou en queue ; vrai si elle a été retirée.
bool strip_tag(std::string_view& text) {
  for (const auto& [open, close] : {std::pair{'[', ']'}, std::pair{'(', ')'}}) {
    if (text.size() > 1 && text.front() == open) {
      const std::size_t end = text.find(close);
      if (end != std::string_view::npos) {
        text = strip_separators(text.substr(end + 1));
        return true;
      }
    }
    if (text.size() > 1 && text.back() == close) {
      const std::size_t start = text.rfind(open);
      if (start != std::string_view::npos) {
        text = strip_separators(text.substr(0, start));
        return true;
      }
    }
  }
  return false;
}

std::string clock(std::int64_t us) {
  const std::int64_t s = us / 1'000'000;
  return s >= 3600 ? std::format("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
                   : std::format("{}:{:02}", s / 60, s % 60);
}

}  // namespace

std::string recent_title(const std::filesystem::path& file) {
  const std::string stem = core::to_utf8(file.stem());
  std::string_view text = strip_separators(stem);
  while (strip_tag(text)) {
  }
  if (text.empty()) return stem;
  std::string title(text);
  std::ranges::replace(title, '_', ' ');
  // Des points ou des tirets en guise d'espaces (Show.Name.S01E02, show-name-s01e02) ; un point isolé
  // (« Vol. 2 ») ou un tiret entre deux mots (« Re - 68 ») reste.
  if (std::ranges::count(title, ' ') == 0) std::ranges::replace(title, '.', ' ');
  if (std::ranges::count(title, ' ') == 0) std::ranges::replace(title, '-', ' ');
  // La saison et l'épisode en capitales (s04e18 → S04E18), lisibles d'un coup d'œil.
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

std::vector<RecentRow> recent_rows(const std::vector<RecentVideo>& videos) {
  std::vector<RecentRow> rows;
  rows.reserve(videos.size());
  for (const RecentVideo& video : videos) {
    RecentRow row{.file = video.file, .title = recent_title(video.file)};
    if (video.duration_us > 0) {
      const std::int64_t left = std::max<std::int64_t>(video.duration_us - video.position_us, 0);
      row.progress = std::clamp(static_cast<float>(video.position_us) / static_cast<float>(video.duration_us),
                                0.0F, 1.0F);
      row.remaining =
          i18n::tr_format("{} min left", std::max<std::int64_t>((left + 59'999'999) / 60'000'000, 1));
    } else {
      row.remaining = i18n::tr_format("Stopped at {}", clock(video.position_us));
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace kirari::app::play
