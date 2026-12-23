// Continuous numbering in the lists (list_numbering.h).
#include "app/play/session/list_numbering.h"

#include <algorithm>

namespace kirari::app::play {

bool in_series(const NumberedEpisode& seen, int offset) {
  const int episode = seen.episode - offset;
  return episode >= 1 && (seen.episodes <= 0 || episode <= seen.episodes);
}

bool needs_offset(const NumberedEpisode& seen) {
  return seen.episode > seen.progress + 1 || !in_series(seen, 0);
}

Numbering numbering_of(const NumberedEpisode& seen, const EarlierParts& parts) {
  std::vector<int> fits = parts.before;
  // A folder numbered beyond the series, when it has earlier parts, runs on from them: not from 1.
  const bool runs_on = !parts.before.empty() && seen.episodes > 0 && seen.highest > seen.episodes;
  if (!runs_on) fits.push_back(0);
  std::erase_if(fits, [&](int offset) { return !in_series(seen, offset); });
  if (fits.empty()) return {.fits = false};
  // Each clue only decides between offsets it does not refuse altogether.
  const auto prefer = [&](const auto& agrees) {
    if (std::ranges::any_of(fits, agrees)) std::erase_if(fits, [&](int offset) { return !agrees(offset); });
  };
  if (seen.lowest > 0)
    prefer([&](int offset) {
      return seen.lowest > offset && (seen.episodes <= 0 || seen.highest - offset <= seen.episodes);
    });
  // One more than aired: a release may come out a little before the official broadcast.
  if (parts.aired > 0) prefer([&](int offset) { return seen.episode - offset <= parts.aired + 1; });
  prefer([&](int offset) { return seen.episode - offset == seen.progress + 1; });
  // Beyond the series, a folder whose first file follows the earlier parts starts with the series.
  const bool beyond = !in_series(seen, 0);
  if (beyond) prefer([&](int offset) { return seen.lowest == offset + 1; });
  if (fits.size() == 1 && (fits.front() != 0 || parts.complete)) return {.offset = fits.front()};
  // Several offsets left: the number cannot be written. Silent when the list is past it with any of them.
  const auto ahead = [&](int offset) { return seen.episode - offset > seen.progress; };
  return {.fits = !beyond || std::ranges::none_of(fits, ahead)};
}

}  // namespace kirari::app::play
