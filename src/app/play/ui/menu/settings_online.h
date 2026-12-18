// General > Online: everything that goes through the Internet or is shown elsewhere, gathered in one tab and
// off by default. The AniList and MyAnimeList lists moved forward at each watched episode (list_tracker.h):
// each account's connection (list_login_job.h) comes before its checkbox, the authorization page opens in the
// browser, then the token is pasted (AniList) or the return comes on its own (MyAnimeList); during playback,
// the series kept for the folder and "Change". Then the themes searched online and the Discord activity.
#pragma once

#include <array>
#include <filesystem>
#include <memory>

#include "app/play/session/list_login_job.h"
#include "app/play/session/list_tracker.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

struct ListsNote {
  std::unique_ptr<ListLoginJob> job;  // created at the section's first view
  std::array<char, 2048> anilist_pasted{};
  std::array<char, 2048> mal_pasted{};
  bool anilist_opened = false;  // AniList's page opened: the token field appears
  int seen_serial = 0;          // the connections already reported to tracking
                                // (ListTracker::accounts_changed)
};

void online_page(PlaySettings& d, ListsNote& lists, ListTracker* tracker,
                 const std::filesystem::path& settings_dir);

}  // namespace kirari::app::play
