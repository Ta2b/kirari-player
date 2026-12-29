// The series and the episode a title names (series_heading.h).
#include "app/play/ui/series_heading.h"

#include <optional>

#include "app/play/i18n/i18n.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

const SeriesHeading& series_heading(const std::string& title) {
  static std::string of;
  static i18n::Language language = i18n::Language::English;
  static SeriesHeading known;
  if (of == title && language == i18n::language()) return known;
  of = title;
  language = i18n::language();
  known = {.series = title, .episode = {}};
  if (const std::optional<EpisodeName> name = episode_name(title);
      name && !name->film && !name->title.empty()) {
    known.series = name->title;
    known.episode = i18n::tr_format("Episode {}", name->episode);
    if (name->season > 1) known.episode = i18n::tr_format("Season {} · ", name->season) + known.episode;
  }
  return known;
}

}  // namespace kirari::app::play
