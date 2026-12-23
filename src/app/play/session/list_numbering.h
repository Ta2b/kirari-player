// Continuous numbering in the lists: a release may number a sequel on from the parts before it, so that "Spy
// x Family - 13" is the first episode of "Part 2", which AniList and MyAnimeList count from 1. The offset of
// a folder is the number of episodes before its series in that numbering (0: the names count from 1 too). It
// is deduced here from the parts AniList lists before the series (anilist_parts.h), or stays unknown: then
// the series is never marked completed by a jump (list_sync.h). Rules only, without network nor file.
#pragma once

#include <optional>
#include <vector>

namespace kirari::app::play {

// The parts before a series.
struct EarlierParts {
  std::vector<int> before;  // the episodes of the last part before it, then of the last two…
  bool complete = false;    // no other part could explain the number: 0 is a sure answer too
  int aired = 0;            // of the series itself while it airs; 0: not said
};

// An episode watched, as its name numbers it, and what is known around it.
struct NumberedEpisode {
  int episode = 0;
  int progress = 0;  // where the list is
  int episodes = 0;  // of the series; 0: unknown
  int lowest = 0;    // the smallest and largest numbers of the series' files in the folder
  int highest = 0;
};

// The number falls inside the series with this offset.
bool in_series(const NumberedEpisode& seen, int offset);
// The number is not the list's next episode: its offset matters before anything is written.
bool needs_offset(const NumberedEpisode& seen);

struct Numbering {
  // False: with no offset is the number an episode of the series, or several offsets make it one the list
  // does not have yet and nothing decides between them.
  bool fits = true;
  std::optional<int> offset;  // the only one that agrees with what is known; nothing when several do
  bool operator==(const Numbering&) const = default;
};
Numbering numbering_of(const NumberedEpisode& seen, const EarlierParts& parts);

}  // namespace kirari::app::play
