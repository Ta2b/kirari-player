// What the list tracking (list_tracker.h) has to say: an episode sent, or why nothing was. One sentence for
// each, the same on the video (list_notices.h) and in the menu.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "app/play/i18n/i18n.h"
#include "app/play/session/list_accounts.h"

namespace kirari::app::play {

enum class ListOutcome : std::uint8_t {
  Moved,      // the list is one or more episodes further
  Completed,  // with its last episode
  // The last episode by a jump, the numbering unknown (list_numbering.h): written, the series left open.
  LeftOpen,
  OutsideSeries,  // a number the series does not have, the numbering unknown: nothing is written
  SignedOut,      // the token is refused: the account needs reconnecting
  Refused,        // the service refuses this entry for good: not sent again
  UnknownSeries,  // AniList, which finds the series of a folder, has none of this title: nothing is tracked
};

struct ListSent {
  ListService service = ListService::AniList;
  ListOutcome outcome = ListOutcome::Moved;
  int episode = 0;  // Moved, LeftOpen: its number in the series; OutsideSeries: in the file name
  // UnknownSeries: as read in the file name. Otherwise the series, when it is not the one on screen.
  std::string title = {};
  bool operator==(const ListSent&) const = default;
};

// The user has something to do, or the list was left behind.
bool list_trouble(const ListSent& sent);

// For the log.
std::string_view list_outcome_name(ListOutcome outcome);
std::string_view list_service_name(ListService service);
// services: whom it is about, one name or several for the same news.
i18n::Translated list_sentence(const ListSent& sent, std::string_view services);
i18n::Translated list_sentence(const ListSent& sent);

}  // namespace kirari::app::play
