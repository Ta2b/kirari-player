// The parts before a series on AniList (its PREQUEL relations, one after the other), for the numbering of a
// folder (list_numbering.h). Public questions, without the user's token: only AniList's own number of the
// series goes over the network.
#pragma once

#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

#include "app/play/session/list_numbering.h"
#include "app/play/system/web_query.h"
#include "core/types.h"

namespace kirari::app::play {

// The part just before a series.
struct Prequel {
  int id = 0;
  int episodes = 0;    // 0: unknown
  bool counts = true;  // false: a film or a special, which no release numbers with the episodes
  bool operator==(const Prequel&) const = default;
};

std::string anilist_parts_request(int media_id);
// The prequel in the answer: a series rather than a film or a special when there are both.
std::optional<Prequel> anilist_prequel(std::string_view answer);
// The episodes aired so far of a series that is airing; 0 otherwise.
int anilist_aired(std::string_view answer);

// The parts before the series, asked as far back as an episode numbered highest needs.
std::expected<EarlierParts, Refusal> ask_earlier_parts(int media_id, int highest, const WebQueries& web,
                                                       const std::stop_token& stop);

}  // namespace kirari::app::play
