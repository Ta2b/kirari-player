// The series and the episode a title names, as the living room's theme writes them: the series in large
// letters, "Season 2 · Episode 5" under it.
#pragma once

#include <string>

namespace kirari::app::play {

struct SeriesHeading {
  std::string series;   // the whole title for a film, or a name without a number
  std::string episode;  // empty then
};
// Kept for the last title asked: it is drawn at each frame.
const SeriesHeading& series_heading(const std::string& title);

}  // namespace kirari::app::play
